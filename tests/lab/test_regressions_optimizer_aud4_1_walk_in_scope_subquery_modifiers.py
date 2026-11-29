import sqlite3
import unittest

import duckdb

from sqlglot import parse_one
from sqlglot.optimizer import optimize
from sqlglot.optimizer.eliminate_subqueries import eliminate_subqueries


class TestAUD41WalkInScopeSubqueryModifiers(unittest.TestCase):
    def test_duckdb_live_wrapper_order_by_preserved_across_optimizer_passes(self):
        con = duckdb.connect()
        try:
            con.execute("CREATE TABLE a (id INT, x INT)")
            con.execute("INSERT INTO a VALUES (1, 10), (2, -10)")
            con.execute("CREATE TABLE b (id INT, y INT)")
            con.execute("INSERT INTO b VALUES (1, 100), (2, 200)")
            con.execute("CREATE TABLE c (id INT, z INT)")
            con.execute("INSERT INTO c VALUES (1, 1000), (2, 2000)")
            schema = {
                "a": {"id": "INT", "x": "INT"},
                "b": {"id": "INT", "y": "INT"},
                "c": {"id": "INT", "z": "INT"},
            }

            queries = [
                # 1. merge_subqueries: CTE `src` merged into `a` must also rename `src.x` in wrapper ORDER BY
                "WITH src AS (SELECT id, x FROM a) SELECT src.id, ((SELECT b.id FROM b) ORDER BY src.x * b.y LIMIT 1) AS picked FROM src ORDER BY src.id",
                # 2. pushdown_projections: `src.x` referenced only in wrapper ORDER BY must not be pruned
                "WITH src AS (SELECT id, x FROM a LIMIT 10) SELECT src.id, ((SELECT b.id FROM b) ORDER BY src.x * b.y LIMIT 1) AS picked FROM src ORDER BY src.id",
                # 3. eliminate_subqueries: derived table `d` containing scalar subquery with correlated wrapper ORDER BY must not hoist
                "SELECT a.id FROM a WHERE EXISTS (SELECT 1 FROM (SELECT b.id FROM b WHERE ((SELECT b2.id FROM b AS b2) ORDER BY a.x * b2.y LIMIT 1) = b.id LIMIT 1) AS d)",
                # 4. LATERAL modifier-wrapped subquery referencing merged / non-merged CTE `src.x`
                "WITH src AS (SELECT id, x FROM a) SELECT src.id, d.id FROM src CROSS JOIN LATERAL ((SELECT b.id FROM b) ORDER BY src.x * b.y LIMIT 1) AS d ORDER BY src.id",
                "WITH src AS (SELECT id, x FROM a LIMIT 10) SELECT src.id, d.id FROM src CROSS JOIN LATERAL ((SELECT b.id FROM b) ORDER BY src.x * b.y LIMIT 1) AS d ORDER BY src.id",
                # 5. Derived table modifier-wrapped subquery referencing correlated outer `a.x` inside EXISTS
                "SELECT a.id FROM a WHERE EXISTS (SELECT 1 FROM ((SELECT b.id FROM b) ORDER BY a.x * b.y LIMIT 1) AS d)",
                # 6. Unqualified inner/outer columns and output alias inside wrapper ORDER BY
                "SELECT a.id, ((SELECT b.id FROM b) ORDER BY y LIMIT 1) AS picked FROM a ORDER BY a.id",
                "SELECT a.id, ((SELECT b.id FROM b) ORDER BY x * y LIMIT 1) AS picked FROM a ORDER BY a.id",
                "SELECT a.id, ((SELECT b.id AS k FROM b) ORDER BY k DESC LIMIT 1) AS picked FROM a ORDER BY a.id",
                # 7. Subquery inside wrapper ORDER BY referencing outer `src.x`
                "WITH src AS (SELECT id, x FROM a LIMIT 10) SELECT src.id, ((SELECT b.id FROM b) ORDER BY (SELECT src.x * b.y) LIMIT 1) AS picked FROM src ORDER BY src.id",
                # 8. Correlated SetOperation wrapper ORDER BY referencing outer `src.x`
                "WITH src AS (SELECT id, x FROM a) SELECT src.id, (((SELECT b.id FROM b) UNION ALL (SELECT b.id FROM b)) ORDER BY src.x * id LIMIT 1) AS picked FROM src ORDER BY src.id",
                "WITH src AS (SELECT id, x FROM a LIMIT 10) SELECT src.id, (((SELECT b.id FROM b) UNION ALL (SELECT b.id FROM b)) ORDER BY src.x * id LIMIT 1) AS picked FROM src ORDER BY src.id",
                # 9. Derived-table/CTE column alias list renaming output referenced by wrapper/direct ORDER BY (Select & SetOperation)
                "SELECT * FROM ((SELECT -a.id AS id FROM a) ORDER BY id DESC LIMIT 1) AS s(k)",
                "SELECT * FROM (SELECT -a.id AS id FROM a ORDER BY id DESC LIMIT 1) AS s(k)",
                "WITH cte(k) AS ((SELECT -a.id AS id FROM a) ORDER BY id DESC LIMIT 1) SELECT * FROM cte",
                "SELECT * FROM (SELECT -a.id AS x, a.x AS y FROM a UNION ALL SELECT -b.id AS x, b.y AS y FROM b ORDER BY x DESC, y ASC LIMIT 2) AS s(k1, k2)",
                "SELECT * FROM (((SELECT -a.id AS id FROM a) UNION ALL (SELECT -b.id AS id FROM b)) ORDER BY id DESC LIMIT 1) AS s(k)",
                "SELECT * FROM (SELECT -a.id AS id FROM a UNION ALL SELECT -b.id AS id FROM b ORDER BY id DESC LIMIT 1) AS s(k)",
                "WITH cte(k) AS (((SELECT -a.id AS id FROM a) UNION ALL (SELECT -b.id AS id FROM b)) ORDER BY id DESC LIMIT 1) SELECT * FROM cte",
                "WITH cte(k) AS (SELECT -a.id AS id FROM a UNION ALL SELECT -b.id AS id FROM b ORDER BY id DESC LIMIT 1) SELECT * FROM cte",
                # 10. EXISTS / scalar subqueries inside wrapper ORDER BY must not unnest into an unrelated ancestor Select
                "SELECT a.id, ((SELECT b.id FROM b) ORDER BY CASE WHEN EXISTS (SELECT 1 FROM c WHERE c.id = b.id) THEN 0 ELSE 1 END, b.id LIMIT 1) AS picked FROM a ORDER BY a.id",
                "SELECT a.id, ((SELECT b.id FROM b) ORDER BY CASE WHEN EXISTS (SELECT 1 FROM c WHERE c.id = a.id AND c.id = b.id) THEN 0 ELSE 1 END, b.id LIMIT 1) AS picked FROM a ORDER BY a.id",
                "SELECT a.id FROM a WHERE ((SELECT b.id FROM b) ORDER BY CASE WHEN EXISTS (SELECT 1 FROM c WHERE c.id = b.id) THEN 0 ELSE 1 END, b.id LIMIT 1) = a.id ORDER BY a.id",
                "SELECT a.id FROM a WHERE a.id = ((SELECT b.id FROM b) ORDER BY CASE WHEN (SELECT MAX(c.z) FROM c WHERE c.id = b.id) = 1000 THEN 0 ELSE 1 END, b.id LIMIT 1)",
                "SELECT ((SELECT b.id FROM b) ORDER BY CASE WHEN (SELECT MAX(c.z) FROM c WHERE c.id = b.id) = 1000 THEN 0 ELSE 1 END, b.id LIMIT 1)",
                "SELECT a.id FROM a WHERE EXISTS (SELECT 1 FROM (SELECT b.id FROM b WHERE ((SELECT b2.id FROM b AS b2) ORDER BY CASE WHEN EXISTS (SELECT 1 FROM c WHERE c.id = a.id AND c.id = b2.id) THEN 0 ELSE 1 END, b2.id LIMIT 1) = b.id LIMIT 1) AS d)",
                # 11. SetOperation operand wrapper ORDER BY must be scoped to its operand (CTE merge, LATERAL, EXISTS)
                "WITH src AS (SELECT id, x FROM a) ((SELECT b.id FROM b) ORDER BY b.y DESC LIMIT 1) UNION ALL ((SELECT src.id FROM src) ORDER BY src.x DESC LIMIT 1)",
                "WITH src AS (SELECT id, x FROM a) SELECT src.id, d.id FROM src CROSS JOIN LATERAL (((SELECT b.id FROM b) ORDER BY src.x * b.y LIMIT 1) UNION ALL (SELECT 99 AS id)) AS d ORDER BY src.id, d.id",
                "SELECT a.id FROM a WHERE EXISTS (((SELECT b.id FROM b) ORDER BY a.x * b.y LIMIT 1) UNION ALL ((SELECT c.id FROM c) ORDER BY a.x * c.z LIMIT 1)) ORDER BY a.id",
                "SELECT a.id FROM a WHERE EXISTS (((SELECT b.id FROM b) ORDER BY CASE WHEN EXISTS (SELECT 1 FROM c WHERE c.id = b.id) THEN 0 ELSE 1 END, b.id LIMIT 1) UNION ALL (SELECT 99 AS id)) ORDER BY a.id",
            ]

            for sql in queries:
                raw = con.execute(sql).fetchall()
                opt = optimize(parse_one(sql, read="duckdb"), schema=schema, dialect="duckdb").sql(
                    "duckdb"
                )
                with self.subTest(mode="optimize", sql=sql):
                    self.assertEqual(raw, con.execute(opt).fetchall(), msg=f"OPT: {opt}")

            # Standalone eliminate_subqueries must also not hoist `d` in Case 3
            es_sql = "SELECT a.id FROM a WHERE EXISTS (SELECT 1 FROM (SELECT b.id FROM b WHERE ((SELECT b2.id FROM b AS b2) ORDER BY a.x * b2.y LIMIT 1) = b.id LIMIT 1) AS d)"
            es = eliminate_subqueries(parse_one(es_sql, read="duckdb")).sql("duckdb")
            self.assertEqual(
                con.execute(es_sql).fetchall(), con.execute(es).fetchall(), msg=f"ES: {es}"
            )
        finally:
            con.close()

    def test_sqlite_live_set_operation_cte_alias_list_order_by(self):
        con = sqlite3.connect(":memory:")
        try:
            con.executescript(
                "CREATE TABLE a (id INT, x INT); INSERT INTO a VALUES (1, 10), (2, -10);"
                "CREATE TABLE b (id INT, y INT); INSERT INTO b VALUES (1, 100), (2, 200);"
            )
            schema = {"a": {"id": "INT", "x": "INT"}, "b": {"id": "INT", "y": "INT"}}
            sql = "WITH cte(k) AS (SELECT -a.id AS id FROM a UNION ALL SELECT -b.id AS id FROM b ORDER BY id DESC LIMIT 1) SELECT * FROM cte"
            opt = optimize(parse_one(sql, read="sqlite"), schema=schema, dialect="sqlite").sql(
                "sqlite"
            )
            self.assertEqual(
                con.execute(sql).fetchall(), con.execute(opt).fetchall(), msg=f"OPT: {opt}"
            )
        finally:
            con.close()
