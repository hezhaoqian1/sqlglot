import math
import sqlite3
import unittest

import duckdb
import sqlglot
from sqlglot import exp


class TestMath5cCotAndCbrt(unittest.TestCase):
    """Cross-dialect TDD regressions for COT(x) and T-SQL/Oracle/Teradata CBRT(x) lowering."""

    def test_cot_live_sqlite_parity_with_duckdb(self):
        ddb = duckdb.connect()
        sq = sqlite3.connect(":memory:")

        angles = [0.25, 0.5, 1.0, 1.5, -0.25, -0.75, -1.25, 2.0, 3.0, -2.5]
        for src in ("duckdb", "postgres", "mysql", "tsql", "bigquery", "snowflake", "spark"):
            for x in angles:
                q = f"SELECT COT({x})"
                with self.subTest(src=src, x=x):
                    sqlite_sql = sqlglot.transpile(q, read=src, write="sqlite")[0]
                    duck_sql = sqlglot.transpile(q, read=src, write="duckdb")[0]
                    self.assertNotIn("COT", sqlite_sql)
                    sv = sq.execute(sqlite_sql).fetchone()[0]
                    dv = ddb.execute(duck_sql).fetchone()[0]
                    self.assertAlmostEqual(sv, dv, places=12, msg=sqlite_sql)
                    self.assertAlmostEqual(sv, 1.0 / math.tan(x), places=12, msg=sqlite_sql)

        # NULL propagation
        sqlite_null = sqlglot.transpile("SELECT COT(NULL)", read="duckdb", write="sqlite")[0]
        self.assertIsNone(sq.execute(sqlite_null).fetchone()[0])

        # Operator precedence live in SQLite 3.53.1
        c1 = 1.0 / math.tan(1.0)
        for q, expected in (
            ("SELECT 10 / COT(1.0)", 10.0 / c1),
            ("SELECT 2 * COT(1.0)", 2.0 * c1),
            ("SELECT -COT(1.0)", -c1),
            ("SELECT 1 + COT(1.0)", 1.0 + c1),
            ("SELECT COT(1.0) + 1", c1 + 1.0),
            ("SELECT POWER(COT(1.0), 2)", c1**2),
            ("SELECT COT(0.5 + 0.5)", c1),
            ("SELECT COT(1.0) = (1.0 / TAN(1.0))", 1),
        ):
            with self.subTest(prec_q=q):
                sqlite_sql = sqlglot.transpile(q, read="duckdb", write="sqlite")[0]
                actual = sq.execute(sqlite_sql).fetchone()[0]
                if isinstance(expected, float):
                    self.assertAlmostEqual(actual, expected, places=12, msg=sqlite_sql)
                else:
                    self.assertEqual(actual, expected, msg=sqlite_sql)

        # String concatenation precedence in SQLite (|| binds tighter than /)
        dpipe_sql = sqlglot.transpile("SELECT COT(1.0) || '!'", read="duckdb", write="sqlite")[0]
        self.assertEqual(dpipe_sql, "SELECT (1.0 / TAN(1.0)) || '!'")
        self.assertTrue(sq.execute(dpipe_sql).fetchone()[0].endswith("!"))

    def test_cot_and_cbrt_cross_dialect_matrix(self):
        # COT(x) cross-dialect matrix (dialects without native COT lower to 1.0 / TAN(x))
        cot_ast = sqlglot.parse_one("SELECT COT(x)", read="duckdb")
        for dialect, expected in (
            ("", "SELECT COT(x)"),
            ("sqlite", "SELECT 1.0 / TAN(x)"),
            ("oracle", "SELECT 1.0 / TAN(x)"),
            ("teradata", "SELECT 1.0 / TAN(x)"),
            ("clickhouse", "SELECT 1.0 / TAN(x)"),
            ("presto", "SELECT 1.0 / TAN(x)"),
            ("trino", "SELECT 1.0 / TAN(x)"),
            ("athena", "SELECT 1.0 / TAN(x)"),
            ("dune", "SELECT 1.0 / TAN(x)"),
            ("hive", "SELECT 1.0 / TAN(x)"),
            ("spark2", "SELECT 1.0 / TAN(x)"),
            ("duckdb", "SELECT COT(x)"),
            ("postgres", "SELECT COT(x)"),
            ("mysql", "SELECT COT(x)"),
            ("doris", "SELECT COT(x)"),
            ("starrocks", "SELECT COT(x)"),
            ("singlestore", "SELECT COT(x)"),
            ("tsql", "SELECT COT(x)"),
            ("fabric", "SELECT COT(x)"),
            ("bigquery", "SELECT COT(x)"),
            ("snowflake", "SELECT COT(x)"),
            ("spark", "SELECT COT(x)"),
            ("databricks", "SELECT COT(x)"),
            ("redshift", "SELECT COT(x)"),
        ):
            with self.subTest(cot_tgt=dialect):
                self.assertEqual(cot_ast.sql(dialect), expected)

        # Explicit parens must not produce redundant double parens
        self.assertEqual(
            sqlglot.transpile("SELECT (COT(x))", read="duckdb", write="sqlite")[0],
            "SELECT (1.0 / TAN(x))",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT 10 / COT(x)", read="duckdb", write="oracle")[0],
            "SELECT 10 / (1.0 / TAN(x))",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT 2 ** COT(x)", read="teradata", write="teradata")[0],
            "SELECT 2 ** (1.0 / TAN(x))",
        )
        for dialect in ("clickhouse", "presto", "trino", "hive", "spark2"):
            with self.subTest(cot_prec_tgt=dialect):
                self.assertEqual(
                    sqlglot.transpile("SELECT 2 * COT(x)", read="duckdb", write=dialect)[0],
                    "SELECT 2 * (1.0 / TAN(x))",
                )
                self.assertEqual(
                    sqlglot.transpile("SELECT (COT(x))", read="duckdb", write=dialect)[0],
                    "SELECT (1.0 / TAN(x))",
                )

        # CBRT(x) on T-SQL, Fabric, Oracle, Teradata
        cbrt_ast = sqlglot.parse_one("SELECT CBRT(x)", read="duckdb")
        for dialect, expected in (
            ("tsql", "SELECT SIGN(x) * POWER(ABS(CAST(x AS FLOAT)), 1E0 / 3)"),
            ("fabric", "SELECT SIGN(x) * POWER(ABS(CAST(x AS FLOAT)), 1E0 / 3)"),
            ("oracle", "SELECT SIGN(x) * POWER(ABS(x), 1E0 / 3)"),
            ("teradata", "SELECT SIGN(x) * ABS(x) ** (1E0 / 3)"),
        ):
            with self.subTest(cbrt_tgt=dialect):
                self.assertEqual(cbrt_ast.sql(dialect), expected)

        # Precedence for T-SQL, Oracle, Teradata CBRT(x)
        self.assertEqual(
            sqlglot.transpile("SELECT 10 / CBRT(x)", read="duckdb", write="tsql")[0],
            "SELECT CAST(10 AS FLOAT) / (SIGN(x) * POWER(ABS(CAST(x AS FLOAT)), 1E0 / 3))",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT CBRT(x) ** 2", read="teradata", write="teradata")[0],
            "SELECT (SIGN(x) * ABS(x) ** (1E0 / 3)) ** 2",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT (CBRT(x))", read="duckdb", write="oracle")[0],
            "SELECT (SIGN(x) * POWER(ABS(x), 1E0 / 3))",
        )

    def test_copy_false_non_mutation_and_malformed(self):
        for src, q in (
            ("duckdb", "SELECT COT(x)"),
            ("duckdb", "SELECT 10 / COT(x + 1)"),
            ("duckdb", "SELECT CBRT(x)"),
            ("duckdb", "SELECT 10 / CBRT(x + 1)"),
        ):
            for tgt in (
                "sqlite",
                "oracle",
                "teradata",
                "tsql",
                "fabric",
                "clickhouse",
                "presto",
                "trino",
                "hive",
                "spark2",
                "spark",
                "duckdb",
                "",
            ):
                with self.subTest(src=src, q=q, tgt=tgt):
                    ast = sqlglot.parse_one(q, read=src)
                    before_repr = repr(ast)
                    before_parents = [(id(n), id(n.parent)) for n in ast.walk()]
                    out1 = ast.sql(tgt, copy=False)
                    out2 = ast.sql(tgt, copy=False)
                    self.assertEqual(out1, out2)
                    self.assertEqual(repr(ast), before_repr)
                    self.assertEqual([(id(n), id(n.parent)) for n in ast.walk()], before_parents)

        # Malformed ASTs must not crash
        for malformed in (exp.Cot(), exp.Cbrt()):
            for tgt in (
                "sqlite",
                "oracle",
                "teradata",
                "tsql",
                "fabric",
                "clickhouse",
                "presto",
                "trino",
                "hive",
                "spark2",
                "spark",
                "duckdb",
                "",
            ):
                with self.subTest(malformed=repr(malformed), tgt=tgt):
                    self.assertIsInstance(malformed.sql(tgt), str)


if __name__ == "__main__":
    unittest.main()
