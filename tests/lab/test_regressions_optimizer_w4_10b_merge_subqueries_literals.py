import sqlite3
import unittest

import duckdb

import sqlglot
from sqlglot.optimizer import optimize
from sqlglot.optimizer.merge_subqueries import merge_subqueries
from sqlglot.optimizer.qualify import qualify


class TestRegressionsOptimizerW410bMergeSubqueriesLiterals(unittest.TestCase):
    def test_duckdb_merge_subqueries_never_inlines_positional_literals(self):
        con = duckdb.connect()
        try:
            con.execute(
                "CREATE TABLE t (a INT, b INT); INSERT INTO t VALUES (1, 30), (2, 20), (3, 10);"
            )
            schema = {"t": {"a": "INT", "b": "INT"}}

            cases = [
                (
                    "DISTINCT ON (2)",
                    "SELECT DISTINCT ON (sub.c) sub.a, sub.b FROM (SELECT 2 AS c, a, b FROM t) AS sub ORDER BY sub.a",
                ),
                (
                    "CTE DISTINCT ON (2)",
                    "WITH sub AS (SELECT 2 AS c, a, b FROM t) SELECT DISTINCT ON (sub.c) sub.a, sub.b FROM sub ORDER BY sub.a",
                ),
                (
                    "DISTINCT ON ((2))",
                    "SELECT DISTINCT ON (sub.c) sub.a, sub.b FROM (SELECT (2) AS c, a, b FROM t) AS sub ORDER BY sub.a",
                ),
                (
                    "DISTINCT ON ('x')",
                    "SELECT DISTINCT ON (sub.c) sub.a, sub.b FROM (SELECT 'x' AS c, a, b FROM t) AS sub ORDER BY sub.a",
                ),
                (
                    "DISTINCT ON (TRUE)",
                    "SELECT DISTINCT ON (sub.c) sub.a, sub.b FROM (SELECT TRUE AS c, a, b FROM t) AS sub ORDER BY sub.a",
                ),
                (
                    "DISTINCT ON (NULL)",
                    "SELECT DISTINCT ON (sub.c) sub.a, sub.b FROM (SELECT NULL AS c, a, b FROM t) AS sub ORDER BY sub.a",
                ),
                (
                    "DISTINCT ON (-sub.c)",
                    "SELECT DISTINCT ON (-sub.c) sub.a, sub.b FROM (SELECT 2 AS c, a, b FROM t) AS sub ORDER BY sub.a",
                ),
                (
                    "ORDER BY 'x'",
                    "SELECT sub.a, sub.b FROM (SELECT 'x' AS c, a, b FROM t) AS sub ORDER BY sub.c, sub.a",
                ),
                (
                    "ORDER BY TRUE",
                    "SELECT sub.a, sub.b FROM (SELECT TRUE AS c, a, b FROM t) AS sub ORDER BY sub.c, sub.a",
                ),
                (
                    "ORDER BY NULL",
                    "SELECT sub.a, sub.b FROM (SELECT NULL AS c, a, b FROM t) AS sub ORDER BY sub.c, sub.a",
                ),
                (
                    "ORDER BY (2)",
                    "SELECT sub.a, sub.b FROM (SELECT (2) AS c, a, b FROM t) AS sub ORDER BY sub.c, sub.a",
                ),
                (
                    "ORDER BY -sub.c (c=2)",
                    "SELECT sub.a, sub.b FROM (SELECT 2 AS c, a, b FROM t) AS sub ORDER BY -sub.c, sub.a",
                ),
                (
                    "ORDER BY sub.c COLLATE NOCASE (c='x')",
                    "SELECT sub.a, sub.b FROM (SELECT 'x' AS c, a, b FROM t) AS sub ORDER BY sub.c COLLATE NOCASE, sub.a",
                ),
                (
                    "GROUP BY (1) unprojected",
                    "SELECT COUNT(*) FROM (SELECT (1) AS c, a FROM t) AS sub GROUP BY sub.c",
                ),
                (
                    "GROUP BY (1) projected",
                    "SELECT sub.c, COUNT(*) FROM (SELECT (1) AS c, a FROM t) AS sub GROUP BY sub.c",
                ),
                (
                    "ARRAY_AGG ORDER BY 'x'",
                    "SELECT ARRAY_AGG(sub.a ORDER BY sub.c) FROM (SELECT 'x' AS c, a FROM t) AS sub",
                ),
                (
                    "WITHIN GROUP ORDER BY 1.5",
                    "SELECT PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY sub.c) FROM (SELECT 1.5 AS c, a FROM t) AS sub",
                ),
                (
                    "inner ORDER BY (2)",
                    "SELECT sub.a, sub.b FROM (SELECT (2) AS c, a, b FROM t ORDER BY c, a) AS sub",
                ),
                (
                    "inner ORDER BY 'x'",
                    "SELECT sub.a, sub.b FROM (SELECT 'x' AS c, a, b FROM t ORDER BY c, a) AS sub",
                ),
                (
                    "inner ORDER BY 1 targeting unaliased 'x'",
                    "SELECT sub.a, sub.b FROM (SELECT 'x', a, b FROM t ORDER BY 1, a) AS sub",
                ),
                (
                    "inner ORDER BY 1 targeting unaliased NULL",
                    "SELECT sub.a, sub.b FROM (SELECT NULL, a, b FROM t ORDER BY 1, a) AS sub",
                ),
                (
                    "inner ORDER BY (2) reversed in outer",
                    "SELECT sub.a, sub.b FROM (SELECT b, a FROM t ORDER BY (2)) AS sub",
                ),
                (
                    "inner ORDER BY (1) reversed in outer",
                    "SELECT sub.a, sub.b FROM (SELECT b, a FROM t ORDER BY (1)) AS sub",
                ),
                (
                    "correlated EXISTS ORDER BY 'x'",
                    "SELECT sub.a, sub.b FROM (SELECT 'x' AS c, a, b FROM t) AS sub WHERE EXISTS (SELECT 1 FROM t AS t2 ORDER BY sub.c) ORDER BY sub.a",
                ),
                (
                    "correlated scalar ORDER BY 2",
                    "SELECT sub.a, sub.b FROM (SELECT 2 AS c, a, b FROM t) AS sub WHERE (SELECT t2.a FROM t AS t2 ORDER BY sub.c, t2.a LIMIT 1) = 1 ORDER BY sub.a",
                ),
                (
                    "correlated nested derived ORDER BY 2",
                    "SELECT sub.a FROM (SELECT 2 AS c, a FROM t) AS sub WHERE (SELECT t2.a FROM (SELECT t3.a, t3.b FROM t AS t3 ORDER BY sub.c, t3.a LIMIT 1) AS t2) = 1 ORDER BY sub.a",
                ),
                (
                    "correlated DISTINCT ON (2)",
                    "SELECT sub.a, (SELECT DISTINCT ON (sub.c) t2.a FROM t AS t2 ORDER BY t2.a LIMIT 1) FROM (SELECT 2 AS c, a, b FROM t) AS sub ORDER BY sub.a",
                ),
                (
                    "correlated EXISTS GROUP BY 1",
                    "SELECT sub.a FROM (SELECT 1 AS c, a FROM t) AS sub WHERE EXISTS (SELECT COUNT(*) FROM t AS t2 GROUP BY sub.c) ORDER BY sub.a",
                ),
                (
                    "correlated scalar GROUP BY 2",
                    "SELECT sub.a, (SELECT t2.a FROM t AS t2 GROUP BY t2.a, sub.c ORDER BY t2.a LIMIT 1) FROM (SELECT 2 AS c, a, b FROM t) AS sub ORDER BY sub.a",
                ),
                (
                    "correlated HAVING EXISTS GROUP BY 1 with outer GROUP BY",
                    "SELECT sub.a, sub.c, COUNT(*) FROM (SELECT 1 AS c, a FROM t) AS sub GROUP BY sub.a, sub.c HAVING EXISTS (SELECT COUNT(*) FROM t AS t2 GROUP BY sub.c) ORDER BY sub.a",
                ),
                (
                    "correlated UNION ALL branch ORDER BY 2",
                    "SELECT sub.a FROM (SELECT 2 AS c, a FROM t) AS sub WHERE EXISTS ((SELECT t2.a FROM t AS t2 ORDER BY sub.c, t2.a LIMIT 1) UNION ALL SELECT t3.a FROM t AS t3) ORDER BY sub.a",
                ),
                (
                    "merged sub.c + 0 protected by W4-10 simplify guard",
                    "SELECT sub.a, sub.b FROM (SELECT 2 AS c, a, b FROM t) AS sub ORDER BY sub.c + 0, sub.a",
                ),
            ]

            for label, sql in cases:
                with self.subTest(label=label):
                    orig = con.execute(sql).fetchall()
                    opt_sql = optimize(sql, schema=schema, dialect="duckdb").sql("duckdb")
                    self.assertEqual(con.execute(opt_sql).fetchall(), orig, f"opt: {opt_sql}")

            # Direct merge_subqueries check when outer selects fewer columns than inner ORDER BY (2)
            sql = "SELECT sub.a FROM (SELECT b, a FROM t ORDER BY (2)) AS sub"
            orig = con.execute(sql).fetchall()
            merged_sql = merge_subqueries(
                qualify(sqlglot.parse_one(sql, read="duckdb"), schema=schema, dialect="duckdb")
            ).sql("duckdb")
            self.assertEqual(con.execute(merged_sql).fetchall(), orig, f"merged: {merged_sql}")
        finally:
            con.close()

    def test_sqlite_merge_subqueries_never_inlines_positional_literals(self):
        con = sqlite3.connect(":memory:")
        try:
            con.executescript(
                "CREATE TABLE t (a INT, b INT); INSERT INTO t VALUES (1, 30), (2, 20), (3, 10);"
            )
            schema = {"t": {"a": "INT", "b": "INT"}}

            cases = [
                "SELECT sub.a, sub.b FROM (SELECT (2) AS c, a, b FROM t) AS sub ORDER BY sub.c, sub.a",
                "SELECT sub.a, sub.b FROM (SELECT 2 AS c, a, b FROM t) AS sub ORDER BY -sub.c, sub.a",
                "SELECT sub.a, sub.b FROM (SELECT 2 AS c, a, b FROM t) AS sub ORDER BY sub.c COLLATE NOCASE, sub.a",
                "SELECT COUNT(*) FROM (SELECT (1) AS c, a FROM t) AS sub GROUP BY sub.c",
                "SELECT sub.c, COUNT(*) FROM (SELECT (1) AS c, a FROM t) AS sub GROUP BY sub.c",
                "SELECT sub.a, sub.b FROM (SELECT (2) AS c, a, b FROM t ORDER BY c, a) AS sub",
                "SELECT sub.a, sub.b FROM (SELECT b, a FROM t ORDER BY (2)) AS sub",
                "SELECT sub.a, sub.b FROM (SELECT b, a FROM t ORDER BY 2 COLLATE NOCASE) AS sub",
                "SELECT sub.a FROM (SELECT 1 AS c, a FROM t) AS sub WHERE EXISTS (SELECT COUNT(*) FROM t AS t2 GROUP BY sub.c) ORDER BY sub.a",
            ]

            for sql in cases:
                with self.subTest(sql=sql):
                    orig = con.execute(sql).fetchall()
                    opt_sql = optimize(sql, schema=schema, dialect="sqlite").sql("sqlite")
                    self.assertEqual(con.execute(opt_sql).fetchall(), orig, f"opt: {opt_sql}")

            for sql in (
                "SELECT sub.a FROM (SELECT b, a FROM t ORDER BY (2)) AS sub",
                "SELECT sub.a FROM (SELECT b, a FROM t ORDER BY 2 COLLATE NOCASE) AS sub",
            ):
                with self.subTest(direct_merge=sql):
                    orig = con.execute(sql).fetchall()
                    merged_sql = merge_subqueries(
                        qualify(
                            sqlglot.parse_one(sql, read="sqlite"), schema=schema, dialect="sqlite"
                        )
                    ).sql("sqlite")
                    self.assertEqual(
                        con.execute(merged_sql).fetchall(), orig, f"merged: {merged_sql}"
                    )
        finally:
            con.close()

    def test_positive_controls_still_merge_non_positional_literal_uses(self):
        schema = {"t": {"a": "INT", "b": "INT"}}

        merged_expr = merge_subqueries(
            qualify(
                sqlglot.parse_one(
                    "SELECT sub.a FROM (SELECT 2 AS c, a FROM t) AS sub ORDER BY sub.a + sub.c"
                ),
                schema=schema,
            )
        )
        self.assertEqual(
            merged_expr.sql(),
            'SELECT "t"."a" AS "a" FROM "t" AS "t" ORDER BY "t"."a" + (2)',
        )

        merged_group = merge_subqueries(
            qualify(
                sqlglot.parse_one(
                    "SELECT sub.c, COUNT(*) AS n FROM (SELECT (1) AS c, a FROM t) AS sub GROUP BY sub.c"
                ),
                schema=schema,
            )
        )
        self.assertEqual(
            merged_group.sql(),
            'SELECT (1) AS "c", COUNT(*) AS "n" FROM "t" AS "t" GROUP BY 1',
        )

        merged_where = merge_subqueries(
            qualify(
                sqlglot.parse_one(
                    "SELECT sub.a FROM (SELECT 'x' AS c, a FROM t) AS sub WHERE sub.c = 'x' ORDER BY sub.a"
                ),
                schema=schema,
            )
        )
        self.assertEqual(
            merged_where.sql(),
            'SELECT "t"."a" AS "a" FROM "t" AS "t" WHERE (\'x\') = \'x\' ORDER BY "t"."a"',
        )

        # Non-positional GROUP BY expression still merges cleanly
        merged_coalesce_group = merge_subqueries(
            qualify(
                sqlglot.parse_one(
                    "SELECT COUNT(*) AS n FROM (SELECT 1 AS c, a FROM t) AS sub GROUP BY COALESCE(sub.a, sub.c)"
                ),
                schema=schema,
            )
        )
        self.assertEqual(
            merged_coalesce_group.sql(),
            'SELECT COUNT(*) AS "n" FROM "t" AS "t" GROUP BY COALESCE("t"."a", 1)',
        )

    def test_postgres_non_integer_literals_in_group_by_never_inlined_directly(self):
        schema = {"t": {"a": "INT", "b": "INT"}}

        # Unprojected non-integer literals block merge instead of emitting `GROUP BY 'x'|TRUE|NULL`
        for lit in ("'x'", "TRUE", "NULL"):
            with self.subTest(unprojected=lit):
                out = optimize(
                    f"SELECT COUNT(*) FROM (SELECT {lit} AS c, a FROM t) AS sub GROUP BY sub.c",
                    schema=schema,
                    dialect="postgres",
                ).sql("postgres")
                self.assertNotIn(f"GROUP BY {lit}", out)

        # Projected top-level outer GROUP BY rewrites to `GROUP BY 1` (valid in Postgres/BigQuery/Redshift)
        for lit in ("'x'", "TRUE", "NULL"):
            with self.subTest(projected=lit):
                out = optimize(
                    f"SELECT sub.c, COUNT(*) FROM (SELECT {lit} AS c, a FROM t) AS sub GROUP BY sub.c",
                    schema=schema,
                    dialect="postgres",
                ).sql("postgres")
                self.assertIn("GROUP BY 1", out)
                self.assertNotIn(f"GROUP BY {lit}", out)


if __name__ == "__main__":
    unittest.main()
