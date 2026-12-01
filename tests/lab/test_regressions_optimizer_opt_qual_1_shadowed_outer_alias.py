import sqlite3
import unittest

import duckdb

from sqlglot import exp, parse_one
from sqlglot.errors import OptimizeError
from sqlglot.optimizer import optimize
from sqlglot.optimizer.helpers import SHADOWED_OUTER_META
from sqlglot.optimizer.qualify import qualify
from sqlglot.optimizer.qualify_columns import validate_qualify_columns


class TestOptQual1ShadowedOuterAlias(unittest.TestCase):
    def test_duckdb_live_shadowed_outer_correlated_columns(self):
        con = duckdb.connect()
        try:
            con.execute("CREATE TABLE a (id INT, v INT, arr INT[], st STRUCT(st INT, f INT))")
            con.execute(
                "INSERT INTO a VALUES (1, 2, [10, 20], {'st': 10, 'f': 1}), (2, 3, [30], {'st': 20, 'f': 2})"
            )
            con.execute("CREATE TABLE b (id INT, x INT, v INT)")
            con.execute("INSERT INTO b VALUES (1, 100, -999), (2, 200, -999)")
            con.execute("CREATE TABLE b_no_v (id INT, x INT)")
            con.execute("INSERT INTO b_no_v VALUES (1, 100), (2, 200)")
            con.execute("CREATE TABLE c (id INT, v INT)")
            con.execute("INSERT INTO c VALUES (1, 2), (2, 3)")
            con.execute("CREATE TABLE d_no_v (id INT)")
            con.execute("INSERT INTO d_no_v VALUES (1), (2)")
            con.execute("CREATE TABLE d_v (id INT, v INT)")
            con.execute("INSERT INTO d_v VALUES (1, 999), (2, 999)")
            con.execute("CREATE MACRO my_tvf(n) AS TABLE SELECT n AS val")

            schema = {
                "a": {"id": "INT", "v": "INT", "arr": "INT[]", "st": "STRUCT(st INT, f INT)"},
                "b": {"id": "INT", "x": "INT", "v": "INT"},
                "b_no_v": {"id": "INT", "x": "INT"},
                "c": {"id": "INT", "v": "INT"},
                "d_no_v": {"id": "INT"},
                "d_v": {"id": "INT", "v": "INT"},
            }

            queries = [
                # WHERE / EQ / renamed projection with shadowed outer alias
                "WITH a_cte AS (SELECT id, v FROM a) SELECT a_cte.id FROM a_cte WHERE EXISTS (SELECT 1 FROM b_no_v AS a_cte WHERE v > 2)",
                "WITH a_cte AS (SELECT id, v FROM a) SELECT a_cte.id FROM a_cte WHERE EXISTS (SELECT 1 FROM b_no_v AS a_cte WHERE a_cte.id = v)",
                "WITH a_cte AS (SELECT id, v + 0 AS v FROM a) SELECT a_cte.id FROM a_cte WHERE EXISTS (SELECT 1 FROM b_no_v AS a_cte WHERE a_cte.id = v)",
                # RANGE(v), UNNEST(arr), and non-GenerateSeries TVF aliasing themselves as shadowed outer alias
                "WITH a_cte AS (SELECT id, v FROM a) SELECT a_cte.id FROM a_cte WHERE EXISTS (SELECT 1 FROM range(v) AS a_cte(i) WHERE a_cte.i = 1)",
                "WITH a_cte AS (SELECT id, arr FROM a) SELECT a_cte.id FROM a_cte WHERE EXISTS (SELECT 1 FROM UNNEST(arr) AS a_cte(u) WHERE a_cte.u > 20)",
                "WITH a_cte AS (SELECT id, v FROM a) SELECT a_cte.id FROM a_cte WHERE EXISTS (SELECT 1 FROM my_tvf(v) AS a_cte WHERE a_cte.val > 2)",
                # ORDER BY and DISTINCT ON referencing shadowed outer column
                "WITH a_cte AS (SELECT id, v FROM a) SELECT a_cte.id, (SELECT a_cte.x FROM b_no_v AS a_cte ORDER BY v LIMIT 1) AS r FROM a_cte",
                "WITH a_cte AS (SELECT id, v FROM a) SELECT a_cte.id, (SELECT DISTINCT ON (v) a_cte.x FROM b_no_v AS a_cte ORDER BY v, a_cte.x LIMIT 1) AS r FROM a_cte",
                # LATERAL with shadowed WHERE / RANGE / UNNEST
                "WITH a_cte AS (SELECT id, v FROM a) SELECT a_cte.id, l.x FROM a_cte, LATERAL (SELECT a_cte.x FROM b_no_v AS a_cte WHERE v > 2) AS l",
                "WITH a_cte AS (SELECT id, v FROM a) SELECT a_cte.id, l.i FROM a_cte, LATERAL (SELECT a_cte.i FROM range(v) AS a_cte(i)) AS l",
                "WITH a_cte AS (SELECT id, arr FROM a) SELECT a_cte.id, l.u FROM a_cte, LATERAL (SELECT a_cte.u FROM UNNEST(arr) AS a_cte(u) WHERE a_cte.u > 20) AS l",
                # Multi-level nesting: nearest outer scope binding must not be hijacked by grandparent `d_v`
                "SELECT d_v.id FROM d_v WHERE EXISTS (SELECT 1 FROM a AS a_cte WHERE EXISTS (SELECT 1 FROM b_no_v AS a_cte WHERE v = 3))",
                "SELECT d_v.id FROM d_v WHERE EXISTS (WITH a_cte AS (SELECT id, v FROM a) SELECT 1 FROM a_cte WHERE EXISTS (SELECT 1 FROM b_no_v AS a_cte WHERE v = 3))",
                "WITH a_cte AS (SELECT id, v FROM a) SELECT a_cte.id FROM a_cte WHERE EXISTS (SELECT 1 FROM b_no_v AS a_cte WHERE EXISTS (SELECT 1 FROM d_no_v WHERE v > 2))",
                # Inner and sibling CTEs hiding base table column `b.v` must not merge and capture/collide with bare `v`
                "WITH a_cte AS (SELECT a.id, a.v FROM a), b_cte AS (SELECT b.id, b.x FROM b) SELECT a_cte.id FROM a_cte WHERE EXISTS (SELECT 1 FROM b_cte AS a_cte WHERE v > 0)",
                "WITH b_cte AS (SELECT b.id, b.x FROM b) SELECT a_cte.id FROM a AS a_cte CROSS JOIN b_cte WHERE EXISTS (SELECT 1 FROM b_no_v AS a_cte WHERE v > 2)",
                # pushdown_predicates and optimize_joins with shadowed WHERE / HAVING / QUALIFY / TVF
                "SELECT d_no_v.id FROM d_no_v JOIN b_no_v AS c2 ON d_no_v.id = c2.id JOIN a AS a_cte ON d_no_v.id = a_cte.id WHERE EXISTS (SELECT 1 FROM b_no_v AS a_cte WHERE v > 2 AND a_cte.id = c2.id)",
                "SELECT d_no_v.id FROM d_no_v JOIN b_no_v AS c2 ON d_no_v.id = c2.id JOIN a AS a_cte ON d_no_v.id = a_cte.id WHERE EXISTS (SELECT 1 FROM b_no_v AS a_cte WHERE a_cte.id = c2.id GROUP BY a_cte.id HAVING v > 2)",
                "SELECT d_no_v.id FROM d_no_v JOIN b_no_v AS c2 ON d_no_v.id = c2.id JOIN a AS a_cte ON d_no_v.id = a_cte.id WHERE EXISTS (SELECT 1 FROM b_no_v AS a_cte WHERE a_cte.id = c2.id QUALIFY ROW_NUMBER() OVER (ORDER BY a_cte.id) >= 1 AND v > 2)",
                "SELECT d_no_v.id FROM d_no_v JOIN b_no_v AS c2 ON d_no_v.id = c2.id JOIN a AS a_cte ON d_no_v.id = a_cte.id WHERE EXISTS (SELECT 1 FROM my_tvf(v) AS a_cte WHERE a_cte.val > 2 AND c2.id > 0)",
                "SELECT d_no_v.id FROM d_no_v CROSS JOIN a AS y_cte JOIN d_no_v AS z ON z.id = d_no_v.id AND y_cte.id = z.id AND EXISTS (SELECT 1 FROM b_no_v AS y_cte WHERE v > 2)",
                "SELECT d_no_v.id FROM d_no_v CROSS JOIN a AS y_cte JOIN d_no_v AS z ON z.id = d_no_v.id AND y_cte.id = z.id AND EXISTS (SELECT 1 FROM b_no_v AS y_cte GROUP BY y_cte.id HAVING v > 2)",
                "SELECT d_no_v.id FROM d_no_v CROSS JOIN a AS y_cte JOIN d_no_v AS z ON z.id = d_no_v.id AND y_cte.id = z.id AND EXISTS (SELECT 1 FROM b_no_v AS y_cte QUALIFY ROW_NUMBER() OVER (ORDER BY y_cte.id) >= 1 AND v > 2)",
                # unnest_subqueries and eliminate_joins with shadowed HAVING / QUALIFY
                "WITH a_cte AS (SELECT id, v FROM a) SELECT a_cte.id FROM a_cte WHERE a_cte.id IN (SELECT a_cte.id FROM b_no_v AS a_cte GROUP BY a_cte.id HAVING v > 2)",
                "WITH a_cte AS (SELECT id, v FROM a) SELECT a_cte.id FROM a_cte WHERE a_cte.id IN (SELECT a_cte.id FROM b_no_v AS a_cte QUALIFY ROW_NUMBER() OVER (ORDER BY a_cte.id) >= 1 AND v > 2)",
                "SELECT d_no_v.id FROM d_no_v CROSS JOIN (SELECT MAX(a.v) AS v FROM a) AS a_cte WHERE EXISTS (SELECT 1 FROM b_no_v AS a_cte GROUP BY a_cte.id HAVING v > 2)",
                "SELECT d_no_v.id FROM d_no_v CROSS JOIN (SELECT MAX(a.v) AS v FROM a) AS a_cte WHERE EXISTS (SELECT 1 FROM b_no_v AS a_cte QUALIFY ROW_NUMBER() OVER (ORDER BY a_cte.id) >= 1 AND v > 2)",
                # Outer struct column access `st.f` and `st.st` with shadowed outer alias
                "WITH a_cte AS (SELECT id, st FROM a) SELECT a_cte.id FROM a_cte WHERE EXISTS (SELECT 1 FROM b_no_v AS a_cte WHERE st.f = 2)",
                "WITH a_cte AS (SELECT id, st FROM a LIMIT 10) SELECT a_cte.id FROM a_cte WHERE EXISTS (SELECT 1 FROM b_no_v AS a_cte WHERE st.f = 2)",
                # Correlated derived table whose sibling shadows `a_cte`, scalar/derived SELECT v/(v)/((v))/st.st/V, UNION, and LIMIT CTE
                "WITH a_cte AS (SELECT id, v FROM a) SELECT a_cte.id FROM a_cte WHERE EXISTS (SELECT 1 FROM (SELECT 1 AS k WHERE v > 2) AS dt CROSS JOIN b_no_v AS a_cte)",
                "WITH a_cte AS (SELECT id, v FROM a) SELECT a_cte.id, (SELECT v FROM b_no_v AS a_cte LIMIT 1) AS r FROM a_cte",
                "WITH a_cte AS (SELECT id, v FROM a) SELECT a_cte.id, (SELECT (v) FROM b_no_v AS a_cte LIMIT 1) AS r FROM a_cte",
                "WITH a_cte AS (SELECT id, v FROM a) SELECT a_cte.id, (SELECT ((v)) FROM b_no_v AS a_cte LIMIT 1) AS r FROM a_cte",
                'WITH a_cte AS (SELECT id, v FROM a) SELECT a_cte.id, (SELECT "V" FROM b_no_v AS a_cte LIMIT 1) AS r FROM a_cte',
                "WITH a_cte AS (SELECT id, v FROM a) SELECT a_cte.id, (SELECT dt.v FROM (SELECT v FROM b_no_v AS a_cte LIMIT 1) AS dt) AS r FROM a_cte",
                "WITH a_cte AS (SELECT id, st FROM a) SELECT a_cte.id, (SELECT st.f FROM b_no_v AS a_cte LIMIT 1) AS r FROM a_cte",
                "WITH a_cte AS (SELECT id, st FROM a) SELECT a_cte.id, (SELECT st.st FROM b_no_v AS a_cte LIMIT 1) AS r FROM a_cte",
                "WITH a_cte AS (SELECT id, v FROM a) SELECT a_cte.id FROM a_cte WHERE EXISTS (SELECT 1 FROM b_no_v AS a_cte WHERE v > 2 UNION ALL SELECT 1 FROM b_no_v WHERE b_no_v.id = 999)",
                "WITH a_cte AS (SELECT id, v FROM a LIMIT 10) SELECT a_cte.id FROM a_cte WHERE EXISTS (SELECT 1 FROM b_no_v AS a_cte WHERE v > 2)",
            ]

            for sql in queries:
                raw = sorted(con.execute(sql).fetchall(), key=str)
                with self.subTest(sql=sql):
                    qual = qualify(
                        parse_one(sql, read="duckdb"), schema=schema, dialect="duckdb"
                    ).sql("duckdb")
                    opt = optimize(
                        parse_one(sql, read="duckdb"), schema=schema, dialect="duckdb"
                    ).sql("duckdb")
                    self.assertEqual(
                        raw, sorted(con.execute(qual).fetchall(), key=str), msg=f"QUAL: {qual}"
                    )
                    self.assertEqual(
                        raw, sorted(con.execute(opt).fetchall(), key=str), msg=f"OPT: {opt}"
                    )

            # Correlated struct star `st.*` with shadowed outer alias:
            # DuckDB does not expand struct stars (SUPPORTS_STRUCT_STAR_EXPANSION=False), so
            # verify live DuckDB qualify() execution plus BigQuery qualify() & optimize() expansion.
            for sql in (
                "WITH a_cte AS (SELECT id, st FROM a) SELECT a_cte.id FROM a_cte WHERE EXISTS (SELECT st.* FROM b_no_v AS a_cte)",
                "WITH a_cte AS (SELECT id, st FROM a LIMIT 10) SELECT a_cte.id FROM a_cte WHERE EXISTS (SELECT st.* FROM b_no_v AS a_cte)",
            ):
                raw = sorted(con.execute(sql).fetchall(), key=str)
                with self.subTest(struct_star_sql=sql):
                    qual = qualify(
                        parse_one(sql, read="duckdb"), schema=schema, dialect="duckdb"
                    ).sql("duckdb")
                    self.assertIn('SELECT "st".* FROM "b_no_v" AS "a_cte"', qual)
                    self.assertEqual(
                        raw, sorted(con.execute(qual).fetchall(), key=str), msg=f"QUAL: {qual}"
                    )
                    bq_opt = optimize(
                        parse_one(sql, read="bigquery"), schema=schema, dialect="bigquery"
                    ).sql("bigquery")
                    self.assertIn("`st`.`st` AS `st`, `st`.`f` AS `f`", bq_opt)
        finally:
            con.close()

    def test_sqlite_live_shadowed_outer_correlated_columns(self):
        con = sqlite3.connect(":memory:")
        try:
            con.executescript(
                """
                CREATE TABLE a (id INT, v INT, js TEXT);
                INSERT INTO a VALUES (1, 2, '[10]'), (2, 3, '[20, 30]');
                CREATE TABLE b (id INT, x INT, v INT);
                INSERT INTO b VALUES (1, 100, -999), (2, 200, -999);
                CREATE TABLE b_no_v (id INT, x INT);
                INSERT INTO b_no_v VALUES (1, 100), (2, 200);
                CREATE TABLE d_no_v (id INT);
                INSERT INTO d_no_v VALUES (1), (2);
                CREATE TABLE d_v (id INT, v INT);
                INSERT INTO d_v VALUES (1, 999), (2, 999);
                """
            )
            schema = {
                "a": {"id": "INT", "v": "INT", "js": "TEXT"},
                "b": {"id": "INT", "x": "INT", "v": "INT"},
                "b_no_v": {"id": "INT", "x": "INT"},
                "d_no_v": {"id": "INT"},
                "d_v": {"id": "INT", "v": "INT"},
            }

            queries = [
                "WITH a_cte AS (SELECT id, v FROM a) SELECT a_cte.id FROM a_cte WHERE EXISTS (SELECT 1 FROM b_no_v AS a_cte WHERE v > 2)",
                "WITH a_cte AS (SELECT id, v FROM a) SELECT a_cte.id FROM a_cte WHERE EXISTS (SELECT 1 FROM b_no_v AS a_cte WHERE a_cte.id = v)",
                "WITH a_cte AS (SELECT id, v FROM a) SELECT a_cte.id, (SELECT a_cte.x FROM b_no_v AS a_cte ORDER BY v LIMIT 1) AS r FROM a_cte",
                "WITH a_cte AS (SELECT a.id, a.v FROM a), b_cte AS (SELECT b.id, b.x FROM b) SELECT a_cte.id FROM a_cte WHERE EXISTS (SELECT 1 FROM b_cte AS a_cte WHERE v > 0)",
                "SELECT d_v.id FROM d_v WHERE EXISTS (SELECT 1 FROM a AS a_cte WHERE EXISTS (SELECT 1 FROM b_no_v AS a_cte WHERE v = 3))",
                "SELECT d_no_v.id FROM d_no_v JOIN b_no_v AS c2 ON d_no_v.id = c2.id JOIN a AS a_cte ON d_no_v.id = a_cte.id WHERE EXISTS (SELECT 1 FROM b_no_v AS a_cte WHERE v > 2 AND a_cte.id = c2.id)",
                "SELECT d_no_v.id FROM d_no_v JOIN b_no_v AS c2 ON d_no_v.id = c2.id JOIN a AS a_cte ON d_no_v.id = a_cte.id WHERE EXISTS (SELECT 1 FROM b_no_v AS a_cte WHERE a_cte.id = c2.id GROUP BY a_cte.id HAVING v > 2)",
                "WITH a_cte AS (SELECT id, v FROM a) SELECT a_cte.id FROM a_cte WHERE a_cte.id IN (SELECT a_cte.id FROM b_no_v AS a_cte GROUP BY a_cte.id HAVING v > 2)",
                "SELECT d_no_v.id FROM d_no_v CROSS JOIN (SELECT MAX(a.v) AS v FROM a) AS a_cte WHERE EXISTS (SELECT 1 FROM b_no_v AS a_cte GROUP BY a_cte.id HAVING v > 2)",
                "WITH a_cte AS (SELECT id, js FROM a) SELECT a_cte.id FROM a_cte WHERE EXISTS (SELECT 1 FROM json_each(js) AS a_cte WHERE a_cte.value > 15)",
                "WITH a_cte AS (SELECT id, v FROM a LIMIT 10) SELECT a_cte.id FROM a_cte WHERE EXISTS (SELECT 1 FROM b_no_v AS a_cte WHERE v > 2)",
                "WITH a_cte AS (SELECT id, v FROM a) SELECT a_cte.id, (SELECT v FROM b_no_v AS a_cte LIMIT 1) AS r FROM a_cte",
            ]

            for sql in queries:
                raw = sorted(con.execute(sql).fetchall(), key=str)
                with self.subTest(sql=sql):
                    qual = qualify(
                        parse_one(sql, read="sqlite"), schema=schema, dialect="sqlite"
                    ).sql("sqlite")
                    opt = optimize(
                        parse_one(sql, read="sqlite"), schema=schema, dialect="sqlite"
                    ).sql("sqlite")
                    self.assertEqual(
                        raw, sorted(con.execute(qual).fetchall(), key=str), msg=f"QUAL: {qual}"
                    )
                    self.assertEqual(
                        raw, sorted(con.execute(opt).fetchall(), key=str), msg=f"OPT: {opt}"
                    )
        finally:
            con.close()

    def test_validation_and_positive_controls(self):
        schema = {
            "a": {"id": "INT", "v": "INT"},
            "b": {"id": "INT", "x": "INT"},
            "c": {"id": "INT", "v": "INT"},
        }

        # Positive control: unshadowed correlated column is still qualified
        unshadowed = qualify(
            parse_one(
                "WITH a_cte AS (SELECT id, v FROM a) SELECT a_cte.id FROM a_cte WHERE EXISTS (SELECT 1 FROM b WHERE v > 2)",
                read="duckdb",
            ),
            schema=schema,
            dialect="duckdb",
        ).sql("duckdb")
        self.assertIn('WHERE "a_cte"."v" > 2', unshadowed)

        # Positive control: canonicalize_table_aliases avoids shadowing and qualifies cleanly
        canon = qualify(
            parse_one(
                "WITH a_cte AS (SELECT id, v FROM a) SELECT a_cte.id FROM a_cte WHERE EXISTS (SELECT 1 FROM b AS a_cte WHERE v > 2)",
                read="duckdb",
            ),
            schema=schema,
            dialect="duckdb",
            canonicalize_table_aliases=True,
        ).sql("duckdb")
        self.assertIn('WHERE "_2"."v" > 2', canon)

        # Re-qualifying a previously-shadowed AST (including HAVING/QUALIFY) with canonicalize_table_aliases=True
        # must wipe stale SHADOWED_OUTER_META and qualify every column cleanly
        for sql in (
            "WITH a_cte AS (SELECT id, v FROM a) SELECT a_cte.id FROM a_cte WHERE EXISTS (SELECT 1 FROM b AS a_cte WHERE v > 2)",
            "WITH a_cte AS (SELECT id, v FROM a) SELECT a_cte.id FROM a_cte WHERE EXISTS (SELECT 1 FROM b AS a_cte GROUP BY a_cte.id HAVING v > 2)",
            "WITH a_cte AS (SELECT id, v FROM a) SELECT a_cte.id FROM a_cte WHERE EXISTS (SELECT 1 FROM b AS a_cte QUALIFY ROW_NUMBER() OVER (ORDER BY a_cte.id) >= 1 AND v > 2)",
        ):
            first = qualify(parse_one(sql, read="duckdb"), schema=schema, dialect="duckdb")
            self.assertTrue(
                any(col.meta_get(SHADOWED_OUTER_META) for col in first.find_all(exp.Column))
            )
            second = qualify(
                first, schema=schema, dialect="duckdb", canonicalize_table_aliases=True
            )
            self.assertFalse(any(not col.table for col in second.find_all(exp.Column)))
            self.assertFalse(
                any(col.meta_get(SHADOWED_OUTER_META) for col in second.find_all(exp.Column))
            )

        # Negative controls: genuinely unresolved or ambiguous columns still fail validation
        with self.assertRaises(OptimizeError):
            qualify(
                parse_one(
                    "SELECT a_cte.id FROM a AS a_cte WHERE EXISTS (SELECT 1 FROM b AS a_cte WHERE bogus > 2)",
                    read="duckdb",
                ),
                schema=schema,
                dialect="duckdb",
            )

        with self.assertRaises(OptimizeError):
            qualify(
                parse_one(
                    "SELECT a_cte.id FROM a AS a_cte CROSS JOIN c WHERE EXISTS (SELECT 1 FROM b AS a_cte WHERE v > 2)",
                    read="duckdb",
                ),
                schema=schema,
                dialect="duckdb",
            )

        # Direct validate_qualify_columns without qualify_columns must still reject unqualified columns
        with self.assertRaises(OptimizeError):
            validate_qualify_columns(
                parse_one(
                    "SELECT a_cte.id FROM a AS a_cte WHERE EXISTS (SELECT 1 FROM b AS a_cte WHERE v > 2)"
                )
            )

        # Root-scope leak rejection: stale SHADOWED_OUTER_META on a non-correlated root column must still fail
        leaked = parse_one("SELECT v FROM a AS a")
        leaked.find(exp.Column).meta[SHADOWED_OUTER_META] = True
        with self.assertRaises(OptimizeError):
            validate_qualify_columns(leaked)


if __name__ == "__main__":
    unittest.main()
