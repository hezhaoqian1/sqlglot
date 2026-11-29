import sqlite3
import unittest

import duckdb

from sqlglot import parse_one
from sqlglot.optimizer import optimize
from sqlglot.optimizer.eliminate_subqueries import eliminate_subqueries


class TestAUD36HoistUnqualifiedCorrelated(unittest.TestCase):
    def test_duckdb_live_unqualified_correlated_derived_tables_and_ctes_not_hoisted(self):
        con = duckdb.connect()
        try:
            con.execute("CREATE TABLE a (outer_id INT, val INT)")
            con.execute("INSERT INTO a VALUES (1, 10), (2, 20)")
            con.execute("CREATE TABLE b (id INT, x INT)")
            con.execute("INSERT INTO b VALUES (1, 100), (1, 150), (2, 200)")
            con.execute("CREATE TABLE c (id INT)")
            con.execute("INSERT INTO c VALUES (1), (2)")
            con.execute("CREATE TABLE a_struct (outer_id INT, st STRUCT(f INT))")
            con.execute("INSERT INTO a_struct VALUES (1, {'f': 1}), (2, {'f': 2})")
            con.execute("CREATE TABLE st (id INT)")
            con.execute("INSERT INTO st VALUES (99)")

            queries = [
                # LATERAL with unqualified correlated derived table (mergeable & non-mergeable)
                "SELECT a.outer_id, l.x FROM a CROSS JOIN LATERAL (SELECT s.x FROM (SELECT b.x FROM b WHERE b.id = outer_id) AS s) AS l",
                "SELECT a.outer_id, l.x FROM a CROSS JOIN LATERAL (SELECT s.x FROM (SELECT b.x FROM b WHERE b.id = outer_id ORDER BY b.x LIMIT 1) AS s) AS l",
                "SELECT a.outer_id, l.x FROM a CROSS JOIN LATERAL (SELECT s.x FROM (SELECT DISTINCT b.x FROM b WHERE b.id = outer_id) AS s) AS l",
                "SELECT a.outer_id, l.s1, l.s2 FROM a CROSS JOIN LATERAL (SELECT s1.x AS s1, s2.x AS s2 FROM (SELECT b.x FROM b WHERE b.id = outer_id) AS s1 JOIN (SELECT b.x FROM b WHERE b.id = outer_id) AS s2 ON s1.x = s2.x) AS l",
                # Nested correlated CTE and derived table depending on it inside LATERAL
                "SELECT a.outer_id, l.x FROM a CROSS JOIN LATERAL (WITH s AS (SELECT b.x FROM b WHERE b.id = outer_id) SELECT s.x FROM s) AS l",
                "SELECT a.outer_id, l.x FROM a CROSS JOIN LATERAL (WITH s AS (SELECT b.x FROM b WHERE b.id = outer_id) SELECT d.x FROM (SELECT s.x FROM s) AS d) AS l",
                # EXISTS, IN, scalar subquery, UNION inside EXISTS, and CTE wrapping EXISTS
                "SELECT a.outer_id FROM a WHERE EXISTS (SELECT 1 FROM (SELECT b.x FROM b WHERE b.id = outer_id) AS s)",
                "SELECT a.outer_id FROM a WHERE EXISTS (SELECT 1 FROM (SELECT t.x FROM (SELECT b.x FROM b WHERE b.id = outer_id) AS t) AS s)",
                "SELECT a.outer_id FROM a WHERE EXISTS (SELECT 1 FROM (SELECT b.x FROM b WHERE b.id = outer_id) AS s UNION ALL SELECT 1 FROM b WHERE b.id = 999)",
                "SELECT a.outer_id FROM a WHERE a.val IN (SELECT s.x - 90 FROM (SELECT b.x FROM b WHERE b.id = outer_id) AS s)",
                "SELECT a.outer_id, (SELECT MAX(s.x) FROM (SELECT b.x FROM b WHERE b.id = outer_id) AS s) AS mx FROM a",
                "WITH cte AS (SELECT a.outer_id FROM a WHERE EXISTS (SELECT 1 FROM (SELECT b.x FROM b WHERE b.id = outer_id) AS s)) SELECT cte.outer_id FROM cte",
                # SEMI JOIN ON EXISTS with unqualified correlated derived table
                "SELECT a.outer_id FROM a SEMI JOIN b ON a.outer_id = b.id AND EXISTS (SELECT 1 FROM (SELECT b2.x FROM b AS b2 WHERE b2.id = outer_id) AS s)",
                # Correlated nested CTEs inside derived tables / outer CTEs / UNION
                "SELECT a.outer_id FROM a WHERE EXISTS (SELECT 1 FROM (WITH inner_c AS (SELECT b.x FROM b WHERE b.id = outer_id) SELECT inner_c.x FROM inner_c) AS s)",
                "SELECT a.outer_id, l.x FROM a CROSS JOIN LATERAL (SELECT s.x FROM (WITH inner_c AS (SELECT b.x FROM b WHERE b.id = outer_id) SELECT inner_c.x FROM inner_c) AS s) AS l",
                "SELECT a.outer_id FROM a WHERE EXISTS (WITH outer_c AS (WITH inner_c AS (SELECT b.x FROM b WHERE b.id = outer_id) SELECT inner_c.x FROM inner_c) SELECT outer_c.x FROM outer_c)",
                "SELECT a.outer_id FROM a WHERE EXISTS (SELECT 1 FROM ((WITH inner_c AS (SELECT b.x FROM b WHERE b.id = a.outer_id) SELECT inner_c.x FROM inner_c) UNION ALL SELECT 1) AS s)",
                "SELECT a.outer_id FROM a WHERE EXISTS (SELECT 1 FROM (WITH inner_c AS (SELECT b.x FROM b WHERE b.id = a.outer_id) SELECT 1) AS s)",
                # Unqualified correlated columns in HAVING / QUALIFY / nested EXISTS HAVING
                "SELECT a.outer_id FROM a WHERE EXISTS (SELECT 1 FROM (SELECT b.id FROM b GROUP BY b.id HAVING outer_id = b.id) AS s)",
                "SELECT a.outer_id FROM a WHERE EXISTS (SELECT 1 FROM (SELECT b.id FROM b GROUP BY b.id HAVING COUNT(*) = outer_id) AS s)",
                "SELECT a.outer_id FROM a WHERE EXISTS (SELECT 1 FROM (SELECT b.id FROM b QUALIFY ROW_NUMBER() OVER (ORDER BY b.id) = outer_id) AS s)",
                "SELECT a.outer_id FROM a WHERE EXISTS (SELECT 1 FROM (SELECT b.id FROM b WHERE EXISTS (SELECT 1 FROM c GROUP BY c.id HAVING c.id = outer_id)) AS s)",
                # Shadowed table names across non-visible parent FROM scopes (nested CTE, non-lateral derived table, LATERAL, SEMI JOIN)
                "SELECT a.outer_id FROM a WHERE EXISTS (SELECT 1 FROM (WITH inner_c AS (SELECT b.x FROM b WHERE b.id = a.outer_id) SELECT inner_c.x FROM inner_c CROSS JOIN a) AS s)",
                "WITH cte_a AS (SELECT a.outer_id FROM a) SELECT cte_a.outer_id FROM cte_a WHERE EXISTS (SELECT 1 FROM (WITH inner_c AS (SELECT b.x FROM b WHERE b.id = cte_a.outer_id) SELECT inner_c.x FROM inner_c CROSS JOIN (SELECT 99 AS z) AS cte_a LIMIT 1) AS s)",
                "SELECT a.outer_id FROM a WHERE EXISTS (SELECT 1 FROM (SELECT t1.x FROM (SELECT b.x FROM b WHERE b.id = a.outer_id) AS t1 CROSS JOIN a LIMIT 1) AS s)",
                "SELECT a.outer_id FROM a WHERE EXISTS (SELECT 1 FROM (SELECT l1.x FROM LATERAL (SELECT b.x FROM b WHERE b.id = a.outer_id) AS l1 CROSS JOIN (SELECT 99 AS other_col) AS a LIMIT 1) AS s)",
                "SELECT a.outer_id FROM a WHERE EXISTS (SELECT 1 FROM (SELECT b.id FROM b SEMI JOIN a ON b.id = a.outer_id WHERE EXISTS (SELECT 1 FROM c WHERE c.id = a.outer_id) LIMIT 1) AS s)",
                # 3-part outer struct ref `a_struct.st.f` when inner derived table also joins table `st`
                "SELECT a_struct.outer_id FROM a_struct WHERE EXISTS (SELECT 1 FROM (SELECT b.x FROM b CROSS JOIN st WHERE b.id = a_struct.st.f LIMIT 1) AS s)",
                # Unqualified outer columns in HAVING/QUALIFY AggFunc/Window shadowing local SELECT alias
                "SELECT a.outer_id FROM a WHERE EXISTS (SELECT 1 FROM (SELECT COUNT(*) AS outer_id FROM b GROUP BY b.id HAVING SUM(outer_id) > 0) AS s)",
                "SELECT a.outer_id FROM a WHERE EXISTS (SELECT 1 FROM (SELECT 99 AS outer_id FROM b GROUP BY b.id HAVING MAX(outer_id) = 2) AS s)",
                "SELECT a.outer_id FROM a WHERE EXISTS (SELECT 1 FROM (SELECT ROW_NUMBER() OVER (ORDER BY b.id) AS outer_id FROM b QUALIFY SUM(outer_id) OVER () > 0) AS s)",
                # Unaliased derived tables, VALUES, PIVOT, and PIVOT + LATERAL must not crash
                "SELECT outer_id FROM (SELECT 1 AS outer_id) CROSS JOIN (SELECT 2 AS y) WHERE EXISTS (SELECT 1 FROM (SELECT x FROM b) AS s)",
                "SELECT 1 FROM (VALUES (1)) CROSS JOIN (VALUES (2)) WHERE EXISTS (SELECT 1 FROM (SELECT x FROM b) AS s)",
                "SELECT p.outer_id FROM (PIVOT a ON val USING COUNT(*)) AS p WHERE EXISTS (SELECT 1 FROM (SELECT x FROM b) AS s)",
                "SELECT p.outer_id, l.x FROM (PIVOT a ON val USING COUNT(*)) AS p CROSS JOIN LATERAL (SELECT s.x FROM (SELECT b.x FROM b WHERE b.id = outer_id) AS s) AS l",
            ]

            for sql in queries:
                raw = sorted(con.execute(sql).fetchall())
                es = eliminate_subqueries(parse_one(sql, read="duckdb")).sql("duckdb")
                with self.subTest(mode="eliminate_subqueries", sql=sql):
                    self.assertEqual(raw, sorted(con.execute(es).fetchall()), msg=f"ES: {es}")

                if (
                    "PIVOT" in sql
                    or "VALUES" in sql
                    or "(SELECT 1 AS outer_id)" in sql
                    or "SEMI JOIN a" in sql
                    or "AS cte_a LIMIT 1" in sql
                ):
                    continue
                opt_no_qcol = optimize(
                    parse_one(sql, read="duckdb"),
                    dialect="duckdb",
                    qualify_columns=False,
                    validate_qualify_columns=False,
                ).sql("duckdb")
                with self.subTest(mode="optimize_no_qualify_columns", sql=sql):
                    self.assertEqual(
                        raw,
                        sorted(con.execute(opt_no_qcol).fetchall()),
                        msg=f"OPT: {opt_no_qcol}",
                    )

            # Duplicate table alias in ancestor FROM/JOIN before qualify_tables must not crash
            dup_sql = "SELECT 1 FROM a JOIN a ON TRUE WHERE EXISTS (SELECT 1 FROM (SELECT b.x FROM b WHERE b.id = outer_id) AS s)"
            self.assertNotIn(
                "WITH s AS", eliminate_subqueries(parse_one(dup_sql, read="duckdb")).sql("duckdb")
            )
        finally:
            con.close()

    def test_duckdb_live_full_optimize_with_schema_nested_cte_and_having_qualify(self):
        con = duckdb.connect()
        try:
            con.execute("CREATE TABLE a (outer_id INT, val INT)")
            con.execute("INSERT INTO a VALUES (1, 10), (2, 20)")
            con.execute("CREATE TABLE b (id INT, x INT)")
            con.execute("INSERT INTO b VALUES (1, 100), (1, 150), (2, 200)")
            con.execute("CREATE TABLE c (id INT)")
            con.execute("INSERT INTO c VALUES (1), (2)")
            con.execute("CREATE TABLE a_struct (outer_id INT, st STRUCT(f INT))")
            con.execute("INSERT INTO a_struct VALUES (1, {'f': 1}), (2, {'f': 2})")
            con.execute("CREATE TABLE st (id INT)")
            con.execute("INSERT INTO st VALUES (99)")
            schema = {
                "a": {"outer_id": "INT", "val": "INT"},
                "b": {"id": "INT", "x": "INT"},
                "c": {"id": "INT"},
                "a_struct": {"outer_id": "INT", "st": "STRUCT<f INT>"},
                "st": {"id": "INT"},
            }

            queries = [
                # Correlated nested CTE (LIMIT / WITH RECURSIVE / root CTE outer ref)
                "SELECT a.outer_id FROM a WHERE EXISTS (SELECT 1 FROM (WITH inner_c AS (SELECT b.x FROM b WHERE b.id = a.outer_id) SELECT inner_c.x FROM inner_c LIMIT 1) AS s)",
                "SELECT a.outer_id FROM a WHERE EXISTS (SELECT 1 FROM (WITH RECURSIVE r(n) AS (SELECT a.outer_id UNION ALL SELECT n - 1 FROM r WHERE n > 1) SELECT r.n FROM r WHERE r.n = 2) AS s)",
                "WITH cte_a AS (SELECT a.outer_id FROM a) SELECT cte_a.outer_id FROM cte_a WHERE EXISTS (SELECT 1 FROM (WITH inner_c AS (SELECT b.x FROM b WHERE b.id = cte_a.outer_id) SELECT inner_c.x FROM inner_c LIMIT 1) AS s)",
                # Shadowed table names across non-visible parent FROM scopes under full optimize()
                "SELECT a.outer_id FROM a WHERE EXISTS (SELECT 1 FROM (WITH inner_c AS (SELECT b.x FROM b WHERE b.id = a.outer_id) SELECT inner_c.x FROM inner_c CROSS JOIN a) AS s)",
                "WITH cte_a AS (SELECT DISTINCT a.outer_id FROM a) SELECT cte_a.outer_id FROM cte_a WHERE EXISTS (SELECT 1 FROM (WITH inner_c AS (SELECT b.x FROM b WHERE b.id = cte_a.outer_id) SELECT inner_c.x FROM inner_c CROSS JOIN (SELECT 99 AS z) AS cte_a LIMIT 1) AS s)",
                "SELECT a.outer_id FROM a WHERE EXISTS (SELECT 1 FROM (SELECT t1.x FROM (SELECT b.x FROM b WHERE b.id = a.outer_id) AS t1 CROSS JOIN a LIMIT 1) AS s)",
                "SELECT a_struct.outer_id FROM a_struct WHERE EXISTS (SELECT 1 FROM (SELECT b.x FROM b CROSS JOIN st WHERE b.id = a_struct.st.f LIMIT 1) AS s)",
                # Unqualified correlated HAVING / QUALIFY / FILTER+HAVING / shadowed alias under full optimize()
                "SELECT a.outer_id FROM a WHERE EXISTS (SELECT 1 FROM (SELECT b.id FROM b GROUP BY b.id HAVING outer_id = b.id) AS s)",
                "SELECT a.outer_id FROM a WHERE EXISTS (SELECT 1 FROM (SELECT b.id FROM b GROUP BY b.id HAVING COUNT(*) = outer_id) AS s)",
                "SELECT a.outer_id FROM a WHERE EXISTS (SELECT 1 FROM (SELECT b.id FROM b QUALIFY ROW_NUMBER() OVER (ORDER BY b.id) = outer_id) AS s)",
                "SELECT a.outer_id FROM a WHERE EXISTS (SELECT 1 FROM (SELECT COUNT(*) FILTER (WHERE b.id = outer_id) AS cnt FROM b HAVING COUNT(*) FILTER (WHERE b.id = outer_id) > 0) AS s)",
                "SELECT a.outer_id FROM a WHERE EXISTS (SELECT 1 FROM (SELECT b.id FROM b WHERE EXISTS (SELECT 1 FROM c GROUP BY c.id HAVING c.id = outer_id)) AS s)",
                "SELECT a.outer_id FROM a WHERE EXISTS (SELECT 1 FROM (SELECT COUNT(*) AS outer_id FROM b GROUP BY b.id HAVING SUM(outer_id) > 0) AS s)",
                "SELECT a.outer_id FROM a WHERE EXISTS (SELECT 1 FROM (SELECT 99 AS outer_id FROM b GROUP BY b.id HAVING MAX(outer_id) = 2) AS s)",
                # Positive control: genuine local HAVING alias still optimizes and executes identically
                "SELECT a.outer_id FROM a WHERE EXISTS (SELECT 1 FROM (SELECT b.id AS outer_id FROM b GROUP BY b.id HAVING outer_id = 1) AS s)",
            ]

            for sql in queries:
                raw = sorted(con.execute(sql).fetchall())
                opt = optimize(parse_one(sql, read="duckdb"), schema=schema, dialect="duckdb").sql(
                    "duckdb"
                )
                with self.subTest(sql=sql):
                    self.assertEqual(raw, sorted(con.execute(opt).fetchall()), msg=f"OPT: {opt}")
        finally:
            con.close()

    def test_sqlite_live_unqualified_correlated_and_dml_hoisting(self):
        con = sqlite3.connect(":memory:")
        try:
            con.executescript(
                "CREATE TABLE a (outer_id INT, val INT);"
                "INSERT INTO a VALUES (1, 10), (2, 20);"
                "CREATE TABLE b (id INT, x INT);"
                "INSERT INTO b VALUES (1, 100), (2, 200);"
            )

            for sql in (
                "SELECT a.outer_id FROM a WHERE EXISTS (SELECT 1 FROM (SELECT b.x FROM b WHERE b.id = outer_id) AS s)",
                "SELECT a.outer_id, (SELECT MAX(s.x) FROM (SELECT b.x FROM b WHERE b.id = outer_id) AS s) FROM a",
                "SELECT a.outer_id FROM a WHERE EXISTS (WITH s AS (SELECT b.x FROM b WHERE b.id = outer_id) SELECT 1 FROM s)",
            ):
                raw = sorted(con.execute(sql).fetchall())
                tree = eliminate_subqueries(parse_one(sql, read="sqlite"))
                es = tree.sql("sqlite")
                with self.subTest(sql=sql):
                    self.assertIsNone(tree.args.get("with_"), msg=f"Unexpected root WITH: {es}")
                    self.assertEqual(raw, sorted(con.execute(es).fetchall()), msg=f"ES: {es}")

            # Unaliased derived tables in SQLite must not crash
            unaliased = "SELECT outer_id FROM (SELECT 1 AS outer_id) CROSS JOIN (SELECT 2 AS y) WHERE EXISTS (SELECT 1 FROM (SELECT x FROM b) AS s)"
            raw_u = sorted(con.execute(unaliased).fetchall())
            es_u = eliminate_subqueries(parse_one(unaliased, read="sqlite")).sql("sqlite")
            self.assertEqual(raw_u, sorted(con.execute(es_u).fetchall()), msg=f"ES: {es_u}")
        finally:
            con.close()

    def test_positive_controls_uncorrelated_and_dml_still_hoist(self):
        # Qualified uncorrelated derived table inside LATERAL still hoists cleanly
        self.assertEqual(
            eliminate_subqueries(
                parse_one(
                    "SELECT a.outer_id, l.x FROM a CROSS JOIN LATERAL (SELECT s.x FROM (SELECT b.x FROM b) AS s) AS l"
                )
            ).sql(),
            "WITH s AS (SELECT b.x FROM b) SELECT a.outer_id, l.x FROM a CROSS JOIN LATERAL (SELECT s.x FROM s AS s) AS l",
        )
        # Internally correlated derived table (referencing its own `b`, not outer `a`) still hoists
        self.assertEqual(
            eliminate_subqueries(
                parse_one(
                    "SELECT a.outer_id FROM a WHERE EXISTS (SELECT 1 FROM (SELECT b.id FROM b WHERE EXISTS (SELECT 1 FROM c WHERE c.id = b.id)) AS s)"
                )
            ).sql(),
            "WITH s AS (SELECT b.id FROM b WHERE EXISTS(SELECT 1 FROM c WHERE c.id = b.id)) SELECT a.outer_id FROM a WHERE EXISTS(SELECT 1 FROM s AS s)",
        )
        # Qualified HAVING in uncorrelated derived table still hoists cleanly
        self.assertEqual(
            eliminate_subqueries(
                parse_one(
                    "SELECT a.outer_id FROM a WHERE EXISTS (SELECT 1 FROM (SELECT b.id AS outer_id FROM b GROUP BY b.id HAVING b.id = 1) AS s)"
                )
            ).sql(),
            "WITH s AS (SELECT b.id AS outer_id FROM b GROUP BY b.id HAVING b.id = 1) SELECT a.outer_id FROM a WHERE EXISTS(SELECT 1 FROM s AS s)",
        )
        # No outer sources above EXISTS -> still hoists cleanly
        self.assertEqual(
            eliminate_subqueries(
                parse_one("SELECT 1 WHERE EXISTS (SELECT 1 FROM (SELECT x FROM b) AS s)")
            ).sql(),
            "WITH s AS (SELECT x FROM b) SELECT 1 WHERE EXISTS(SELECT 1 FROM s AS s)",
        )
        # DML value-position derived table still hoists inside the DML subquery
        self.assertEqual(
            eliminate_subqueries(
                parse_one("UPDATE t SET x = (SELECT a FROM (SELECT a FROM x) AS y)")
            ).sql(),
            "UPDATE t SET x = (WITH y AS (SELECT a FROM x) SELECT a FROM y AS y)",
        )
