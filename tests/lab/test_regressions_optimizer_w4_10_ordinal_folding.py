import sqlite3
import unittest

import duckdb

import sqlglot
from sqlglot import exp
from sqlglot.optimizer import optimize
from sqlglot.optimizer.annotate_types import annotate_types
from sqlglot.optimizer.canonicalize import canonicalize
from sqlglot.optimizer.simplify import simplify


class TestRegressionsOptimizerW410OrdinalFolding(unittest.TestCase):
    def test_duckdb_order_by_distinct_on_group_by_never_fold_to_literals(self):
        con = duckdb.connect()
        try:
            con.execute(
                "CREATE TABLE t (a INT, b INT); INSERT INTO t VALUES (1, 30), (2, 20), (3, 10);"
            )
            con.execute(
                "CREATE TABLE t_asc (a INT, b INT); INSERT INTO t_asc VALUES (1, 10), (2, 20), (3, 30);"
            )
            schema = {
                "t": {"a": "INT", "b": "INT"},
                "t_asc": {"a": "INT", "b": "INT"},
            }

            cases = [
                ("ORDER BY 2 + 0", "SELECT t.a, t.b FROM t ORDER BY 2 + 0, t.a"),
                ("ORDER BY 1 + 1", "SELECT t.a, t.b FROM t ORDER BY 1 + 1, t.a"),
                (
                    "ORDER BY 2 + 0 DESC",
                    "SELECT t_asc.a, t_asc.b FROM t_asc ORDER BY 2 + 0 DESC, t_asc.a",
                ),
                ("ORDER BY (2 + 0)", "SELECT t.a, t.b FROM t ORDER BY (2 + 0), t.a"),
                ("ORDER BY -(2 + 0)", "SELECT t.a, t.b FROM t ORDER BY -(2 + 0), t.a"),
                (
                    "ORDER BY CASE WHEN TRUE THEN 2",
                    "SELECT t.a, t.b FROM t ORDER BY CASE WHEN TRUE THEN 2 ELSE 1 END, t.a",
                ),
                ("ORDER BY 0 + 0", "SELECT t.a, t.b FROM t ORDER BY 0 + 0, t.a"),
                ("ORDER BY 5 + 0", "SELECT t.a, t.b FROM t ORDER BY 5 + 0, t.a"),
                ("ORDER BY -2 + 0", "SELECT t.a, t.b FROM t ORDER BY -2 + 0, t.a"),
                ("ORDER BY 1.0 + 1.0", "SELECT t.a, t.b FROM t ORDER BY 1.0 + 1.0, t.a"),
                ("ORDER BY 'a' || 'b'", "SELECT t.a, t.b FROM t ORDER BY 'a' || 'b', t.a"),
                (
                    "ORDER BY ('a' || 'b') COLLATE NOCASE",
                    "SELECT t.a, t.b FROM t ORDER BY ('a' || 'b') COLLATE NOCASE, t.a",
                ),
                (
                    "ORDER BY CONCAT('a', 'b')",
                    "SELECT t.a, t.b FROM t ORDER BY CONCAT('a', 'b'), t.a",
                ),
                ("ORDER BY TRUE AND TRUE", "SELECT t.a, t.b FROM t ORDER BY TRUE AND TRUE, t.a"),
                ("ORDER BY NOT TRUE", "SELECT t.a, t.b FROM t ORDER BY NOT TRUE, t.a"),
                ("ORDER BY 1 = 1", "SELECT t.a, t.b FROM t ORDER BY 1 = 1, t.a"),
                (
                    "ORDER BY CAST(1 AS INT) = 1",
                    "SELECT t.a, t.b FROM t ORDER BY CAST(1 AS INT) = 1, t.a",
                ),
                (
                    "ORDER BY (t.a = 2 OR TRUE)",
                    "SELECT t.a, t.b FROM t ORDER BY (t.a = 2 OR TRUE), t.a",
                ),
                (
                    "ORDER BY (t.a = 2 AND FALSE)",
                    "SELECT t.a, t.b FROM t ORDER BY (t.a = 2 AND FALSE), t.a",
                ),
                (
                    "ORDER BY CASE WHEN TRUE THEN NULL",
                    "SELECT t.a, t.b FROM t ORDER BY CASE WHEN TRUE THEN NULL ELSE 1 END, t.a",
                ),
                ("ORDER BY CAST(2 AS INT)", "SELECT t.a, t.b FROM t ORDER BY CAST(2 AS INT), t.a"),
                (
                    "ORDER BY TRY_CAST(2 AS INT)",
                    "SELECT t.a, t.b FROM t ORDER BY TRY_CAST(2 AS INT), t.a",
                ),
                (
                    "ORDER BY -CAST(2 AS INT)",
                    "SELECT t.a, t.b FROM t ORDER BY -CAST(2 AS INT), t.a",
                ),
                (
                    "ORDER BY CAST(2 + 0 AS INT)",
                    "SELECT t.a, t.b FROM t ORDER BY CAST(2 + 0 AS INT), t.a",
                ),
                ("ORDER BY CAST(5 AS INT)", "SELECT t.a, t.b FROM t ORDER BY CAST(5 AS INT), t.a"),
                (
                    "ORDER BY CAST(2.0 AS DOUBLE)",
                    "SELECT t.a, t.b FROM t ORDER BY CAST(2.0 AS DOUBLE), t.a",
                ),
                (
                    "ORDER BY CAST(TRUE AS BOOLEAN)",
                    "SELECT t.a, t.b FROM t ORDER BY CAST(TRUE AS BOOLEAN), t.a",
                ),
                (
                    "ORDER BY nested CAST(CAST(2 AS INT) AS INT)",
                    "SELECT t.a, t.b FROM t ORDER BY CAST(CAST(2 AS INT) AS INT), t.a",
                ),
                (
                    "UNION ALL ORDER BY 2 + 0",
                    "SELECT t.a, t.b FROM t UNION ALL SELECT 4, 5 ORDER BY 2 + 0, a",
                ),
                (
                    "ARRAY_AGG ORDER BY CAST(TRUE AS BOOLEAN)",
                    "SELECT ARRAY_AGG(t.a ORDER BY CAST(TRUE AS BOOLEAN)) FROM t",
                ),
                (
                    "PERCENTILE_CONT WITHIN GROUP ORDER BY 1.0 + 1.0",
                    "SELECT PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY 1.0 + 1.0) FROM t",
                ),
                (
                    "PERCENTILE_CONT WITHIN GROUP ORDER BY CAST(1.0 AS DOUBLE)",
                    "SELECT PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY CAST(1.0 AS DOUBLE)) FROM t",
                ),
                (
                    "DISTINCT ON (2 + 0)",
                    "SELECT DISTINCT ON (2 + 0) t.a, t.b FROM t ORDER BY t.a",
                ),
                (
                    "DISTINCT ON (CASE WHEN TRUE THEN 2)",
                    "SELECT DISTINCT ON (CASE WHEN TRUE THEN 2 ELSE 1 END) t.a, t.b FROM t ORDER BY t.a",
                ),
                (
                    "DISTINCT ON (CAST(2 AS INT))",
                    "SELECT DISTINCT ON (CAST(2 AS INT)) t.a, t.b FROM t ORDER BY t.a",
                ),
                (
                    "DISTINCT ON (CAST(TRUE AS BOOLEAN))",
                    "SELECT DISTINCT ON (CAST(TRUE AS BOOLEAN)) t.a, t.b FROM t ORDER BY t.a",
                ),
                (
                    "DISTINCT ON ('a' || 'b')",
                    "SELECT DISTINCT ON ('a' || 'b') t.a, t.b FROM t ORDER BY t.a",
                ),
                (
                    "DISTINCT ON (('a' || 'b') COLLATE NOCASE)",
                    "SELECT DISTINCT ON (('a' || 'b') COLLATE NOCASE) t.a, t.b FROM t ORDER BY t.a",
                ),
                (
                    "DISTINCT ON (1.0 + 1.0)",
                    "SELECT DISTINCT ON (1.0 + 1.0) t.a, t.b FROM t ORDER BY t.a",
                ),
                (
                    "DISTINCT ON (TRUE AND TRUE)",
                    "SELECT DISTINCT ON (TRUE AND TRUE) t.a, t.b FROM t ORDER BY t.a",
                ),
                (
                    "GROUP BY CAST(1 AS INT)",
                    "SELECT COUNT(*) FROM t GROUP BY CAST(1 AS INT)",
                ),
                (
                    "GROUP BY TRY_CAST(1 AS INT)",
                    "SELECT COUNT(*) FROM t GROUP BY TRY_CAST(1 AS INT)",
                ),
                (
                    "GROUP BY t.a, CAST(2 AS INT)",
                    "SELECT t.a, COUNT(*) FROM t GROUP BY t.a, CAST(2 AS INT) ORDER BY t.a",
                ),
                (
                    "GROUP BY (t.a, CAST(2 AS INT))",
                    "SELECT t.a, COUNT(*) FROM t GROUP BY (t.a, CAST(2 AS INT)) ORDER BY t.a",
                ),
                (
                    "GROUP BY ROLLUP(CAST(1 AS INT))",
                    "SELECT COUNT(*) FROM t GROUP BY ROLLUP(CAST(1 AS INT))",
                ),
                (
                    "GROUP BY ROLLUP((t.a, CAST(2 AS INT)))",
                    "SELECT t.a, COUNT(*) FROM t GROUP BY ROLLUP((t.a, CAST(2 AS INT))) ORDER BY t.a",
                ),
                (
                    "GROUP BY CUBE(CAST(1 AS INT))",
                    "SELECT COUNT(*) FROM t GROUP BY CUBE(CAST(1 AS INT))",
                ),
                (
                    "GROUP BY GROUPING SETS ((CAST(1 AS INT)), (t.a, CAST(2 AS INT)))",
                    "SELECT t.a, COUNT(*) FROM t GROUP BY GROUPING SETS ((CAST(1 AS INT)), (t.a, CAST(2 AS INT))) ORDER BY t.a",
                ),
            ]

            for label, sql in cases:
                with self.subTest(label=label):
                    orig = con.execute(sql).fetchall()
                    simp_sql = simplify(
                        sqlglot.parse_one(sql, read="duckdb"), dialect="duckdb"
                    ).sql("duckdb")
                    self.assertEqual(con.execute(simp_sql).fetchall(), orig, f"simp: {simp_sql}")
                    opt_sql = optimize(sql, schema=schema, dialect="duckdb").sql("duckdb")
                    self.assertEqual(con.execute(opt_sql).fetchall(), orig, f"opt: {opt_sql}")

            # constant_propagation and coalesce_simplification must also never fold to positional literals
            for sql in (
                "SELECT t.a, t.b FROM t ORDER BY (t.a = 2 AND t.a = 3), t.a",
                "SELECT t.a, t.b FROM t ORDER BY COALESCE(2, t.a), t.a",
            ):
                with self.subTest(flag_sql=sql):
                    orig = con.execute(sql).fetchall()
                    simp_sql = simplify(
                        sqlglot.parse_one(sql, read="duckdb"),
                        dialect="duckdb",
                        constant_propagation=True,
                        coalesce_simplification=True,
                    ).sql("duckdb")
                    self.assertEqual(con.execute(simp_sql).fetchall(), orig, f"simp: {simp_sql}")
        finally:
            con.close()

    def test_sqlite_order_by_and_group_by_never_fold_to_ordinals(self):
        con = sqlite3.connect(":memory:")
        try:
            con.executescript(
                "CREATE TABLE t (a INT, b INT); INSERT INTO t VALUES (1, 30), (2, 20), (3, 10);"
            )
            schema = {"t": {"a": "INT", "b": "INT"}}
            cases = [
                "SELECT t.a, t.b FROM t ORDER BY 2 + 0, t.a",
                "SELECT t.a, t.b FROM t ORDER BY 1 + 1, t.a",
                "SELECT t.a, t.b FROM t ORDER BY (2 + 0), t.a",
                "SELECT t.a, t.b FROM t ORDER BY (2 + 0) COLLATE NOCASE, t.a",
                "SELECT t.a, t.b FROM t ORDER BY -(2 + 0), t.a",
                "SELECT t.a, t.b FROM t ORDER BY CASE WHEN 1 = 1 THEN 2 ELSE 1 END, t.a",
                "SELECT t.a, t.b FROM t ORDER BY CAST(2 AS INT), t.a",
                "SELECT t.a, t.b FROM t ORDER BY CAST(2 AS INT) COLLATE NOCASE, t.a",
                "SELECT t.a, t.b FROM t ORDER BY -CAST(2 AS INT), t.a",
                "SELECT t.a, t.b FROM t ORDER BY CAST(2 + 0 AS INT), t.a",
                "SELECT t.a, t.b FROM t ORDER BY 0 + 0, t.a",
                "SELECT t.a, t.b FROM t ORDER BY 5 + 0, t.a",
                "SELECT t.a, t.b FROM t ORDER BY -2 + 0, t.a",
                "SELECT t.a, t.b FROM t ORDER BY CAST(5 AS INT), t.a",
                "SELECT COUNT(*) FROM t GROUP BY CAST(1 AS INT)",
                "SELECT t.a, COUNT(*) FROM t GROUP BY t.a, CAST(2 AS INT) ORDER BY t.a",
                "SELECT t.a, COUNT(*) FROM t GROUP BY t.a, CAST(2 AS INT) COLLATE NOCASE ORDER BY t.a",
            ]
            for sql in cases:
                with self.subTest(sql=sql):
                    orig = con.execute(sql).fetchall()
                    simp_sql = simplify(
                        sqlglot.parse_one(sql, read="sqlite"), dialect="sqlite"
                    ).sql("sqlite")
                    self.assertEqual(con.execute(simp_sql).fetchall(), orig, f"simp: {simp_sql}")
                    opt_sql = optimize(sql, schema=schema, dialect="sqlite").sql("sqlite")
                    self.assertEqual(con.execute(opt_sql).fetchall(), orig, f"opt: {opt_sql}")
        finally:
            con.close()

    def test_postgres_safe_parens_neg_coalesce_and_standalone_passes(self):
        for sql in (
            "SELECT t.a, t.b FROM t ORDER BY (2), t.a",
            "SELECT t.a, t.b FROM t ORDER BY -(-2), t.a",
            "SELECT t.a, t.b FROM t ORDER BY COALESCE(2, 1), t.a",
            "SELECT DISTINCT ON ((2)) t.a, t.b FROM t ORDER BY t.a",
            "SELECT DISTINCT ON (COALESCE(2, 1)) t.a, t.b FROM t ORDER BY t.a",
        ):
            with self.subTest(sql=sql):
                out = simplify(
                    sqlglot.parse_one(sql, read="postgres"),
                    dialect="postgres",
                    coalesce_simplification=True,
                ).sql("postgres")
                self.assertNotIn("ORDER BY 2,", out)
                self.assertNotIn("DISTINCT ON (2)", out)

        # Standalone canonicalize preserves single cast on positional literals and strips outer redundant cast
        expr = annotate_types(
            sqlglot.parse_one("SELECT t.a, t.b FROM t ORDER BY CAST(CAST(2 AS INT) AS INT), t.a")
        )
        self.assertEqual(
            canonicalize(expr).sql(),
            "SELECT t.a, t.b FROM t ORDER BY CAST((2) AS INT), t.a",
        )
        expr_str = annotate_types(
            sqlglot.parse_one("SELECT t.a, t.b FROM t ORDER BY CAST('x' AS VARCHAR), t.a")
        )
        self.assertEqual(
            canonicalize(expr_str).sql(),
            "SELECT t.a, t.b FROM t ORDER BY CAST('x' AS VARCHAR), t.a",
        )

        # Direct simplify on an attached Ordered child (node is expression)
        query = sqlglot.parse_one("SELECT t.a, t.b FROM t ORDER BY 2 + 0, t.a")
        ordered = query.find(exp.Ordered)
        assert ordered is not None
        res = simplify(ordered.this)
        self.assertEqual(res.sql(), "2 + 0")
        self.assertEqual(query.sql(), "SELECT t.a, t.b FROM t ORDER BY 2 + 0, t.a")

    def test_positive_controls_still_simplify_non_ordinal_expressions(self):
        self.assertEqual(
            simplify(sqlglot.parse_one("SELECT t.a, t.b FROM t ORDER BY t.b + (1 + 1), t.a")).sql(),
            "SELECT t.a, t.b FROM t ORDER BY t.b + 2, t.a",
        )
        self.assertEqual(
            simplify(
                sqlglot.parse_one(
                    "SELECT t.a, t.b FROM t ORDER BY CASE WHEN t.a > 0 THEN 1 + 1 ELSE 3 END, t.a"
                )
            ).sql(),
            "SELECT t.a, t.b FROM t ORDER BY CASE WHEN t.a > 0 THEN 2 ELSE 3 END, t.a",
        )
        self.assertEqual(
            simplify(sqlglot.parse_one("SELECT t.a, t.b FROM t ORDER BY (t.a), t.b")).sql(),
            "SELECT t.a, t.b FROM t ORDER BY t.a, t.b",
        )
        self.assertEqual(
            simplify(
                sqlglot.parse_one("SELECT t.a, t.b FROM t ORDER BY (SELECT 1 + 1), t.a")
            ).sql(),
            "SELECT t.a, t.b FROM t ORDER BY (SELECT 2), t.a",
        )
        self.assertEqual(
            simplify(sqlglot.parse_one("SELECT t.a, t.b FROM t ORDER BY 2")).sql(),
            "SELECT t.a, t.b FROM t ORDER BY 2",
        )
        self.assertEqual(
            optimize(
                "SELECT t.a, t.b FROM t ORDER BY CAST(t.b AS INT), t.a",
                schema={"t": {"a": "INT", "b": "INT"}},
                dialect="duckdb",
            ).sql("duckdb"),
            'SELECT "t"."a" AS "a", "t"."b" AS "b" FROM "t" AS "t" ORDER BY "t"."b", "t"."a"',
        )
        self.assertEqual(
            optimize(
                "SELECT t.a, COUNT(*) FROM t GROUP BY t.a + CAST(1 AS INT)",
                schema={"t": {"a": "INT", "b": "INT"}},
                dialect="duckdb",
            ).sql("duckdb"),
            'SELECT "t"."a" AS "a", COUNT(*) AS "_col_1" FROM "t" AS "t" GROUP BY "t"."a" + (1)',
        )
        self.assertEqual(
            simplify(
                sqlglot.parse_one(
                    "SELECT t.s FROM t ORDER BY (t.s || ('a' || 'b')) COLLATE NOCASE",
                    read="duckdb",
                ),
                dialect="duckdb",
            ).sql("duckdb"),
            "SELECT t.s FROM t ORDER BY (t.s || 'ab') COLLATE NOCASE",
        )
        self.assertEqual(
            optimize(
                "SELECT t.s FROM t ORDER BY CAST(t.s AS VARCHAR) COLLATE NOCASE",
                schema={"t": {"s": "VARCHAR"}},
                dialect="postgres",
            ).sql("postgres"),
            'SELECT "t"."s" AS "s" FROM "t" AS "t" ORDER BY "t"."s" COLLATE NOCASE',
        )


if __name__ == "__main__":
    unittest.main()
