import math
import sqlite3
import unittest

import duckdb

import sqlglot
from sqlglot import exp


class TestRegressionsMath8InverseHyperbolic(unittest.TestCase):
    def test_native_dialects_preserve_inverse_hyperbolic(self):
        native_dialects = (
            "",
            "bigquery",
            "duckdb",
            "sqlite",
            "postgres",
            "materialize",
            "risingwave",
            "snowflake",
            "doris",
            "teradata",
            "clickhouse",
            "spark",
            "databricks",
        )
        for target in native_dialects:
            with self.subTest(target=target):
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT ASINH(x), ACOSH(y), ATANH(z)", read="snowflake", write=target
                    )[0],
                    "SELECT ASINH(x), ACOSH(y), ATANH(z)",
                )

    def test_non_native_ln_dialects_lower_inverse_hyperbolic(self):
        expected = (
            "SELECT SIGN(x) * LN(ABS(x) + SQRT(1E0 * x * x + 1.0)), "
            "LN(y + SQRT(1E0 * y * y - 1.0)), "
            "0.5 * LN((1E0 + z) / (1E0 - z))"
        )
        targets = (
            "mysql",
            "starrocks",
            "singlestore",
            "oracle",
            "presto",
            "trino",
            "athena",
            "dune",
            "hive",
            "spark2",
        )
        for source in ("snowflake", "bigquery", "duckdb", "postgres", "spark"):
            for target in targets:
                with self.subTest(source=source, target=target):
                    self.assertEqual(
                        sqlglot.transpile(
                            "SELECT ASINH(x), ACOSH(y), ATANH(z)", read=source, write=target
                        )[0],
                        expected,
                    )

    def test_tsql_fabric_lower_with_log(self):
        expected = (
            "SELECT SIGN(x) * LOG(ABS(x) + SQRT(1E0 * x * x + 1.0)), "
            "LOG(y + SQRT(1E0 * y * y - 1.0)), "
            "0.5 * LOG((1E0 + z) / (1E0 - z))"
        )
        for source in ("snowflake", "bigquery", "duckdb", "postgres", "spark"):
            for target in ("tsql", "fabric"):
                with self.subTest(source=source, target=target):
                    self.assertEqual(
                        sqlglot.transpile(
                            "SELECT ASINH(x), ACOSH(y), ATANH(z)", read=source, write=target
                        )[0],
                        expected,
                    )

    def test_argument_and_outer_precedence_wrapping(self):
        cases = [
            (
                "SELECT ASINH(a + b)",
                "SELECT SIGN(a + b) * LN(ABS(a + b) + SQRT(1E0 * (a + b) * (a + b) + 1.0))",
            ),
            (
                "SELECT ACOSH(a + b)",
                "SELECT LN((a + b) + SQRT(1E0 * (a + b) * (a + b) - 1.0))",
            ),
            (
                "SELECT ATANH(a - b)",
                "SELECT 0.5 * LN((1E0 + (a - b)) / (1E0 - (a - b)))",
            ),
            (
                "SELECT ATANH(-x)",
                "SELECT 0.5 * LN((1E0 + (-x)) / (1E0 - (-x)))",
            ),
            (
                "SELECT 2 * ASINH(x)",
                "SELECT 2 * (SIGN(x) * LN(ABS(x) + SQRT(1E0 * x * x + 1.0)))",
            ),
            (
                "SELECT 10 / ATANH(x)",
                "SELECT 10 / (0.5 * LN((1E0 + x) / (1E0 - x)))",
            ),
            (
                "SELECT -ASINH(x)",
                "SELECT -(SIGN(x) * LN(ABS(x) + SQRT(1E0 * x * x + 1.0)))",
            ),
            (
                "SELECT (ATANH(x))",
                "SELECT (0.5 * LN((1E0 + x) / (1E0 - x)))",
            ),
            (
                "SELECT 2 * ACOSH(x)",
                "SELECT 2 * LN(x + SQRT(1E0 * x * x - 1.0))",
            ),
            (
                "SELECT ASINH(x) + 1",
                "SELECT SIGN(x) * LN(ABS(x) + SQRT(1E0 * x * x + 1.0)) + 1",
            ),
        ]
        for sql, expected in cases:
            with self.subTest(sql=sql):
                self.assertEqual(
                    sqlglot.transpile(sql, read="mysql", write="mysql")[0],
                    expected,
                )
                self.assertEqual(
                    sqlglot.transpile(sql, read="oracle", write="oracle")[0],
                    expected,
                )
                self.assertEqual(
                    sqlglot.transpile(sql, read="trino", write="trino")[0],
                    expected,
                )
                self.assertEqual(
                    sqlglot.transpile(sql, read="hive", write="hive")[0],
                    expected,
                )

    def test_non_mutation_under_copy_false(self):
        expr = sqlglot.parse_one("SELECT ASINH(x) + ACOSH(y) + ATANH(z)", read="snowflake")
        self.assertEqual(
            expr.sql("mysql", copy=False),
            "SELECT SIGN(x) * LN(ABS(x) + SQRT(1E0 * x * x + 1.0)) + "
            "LN(y + SQRT(1E0 * y * y - 1.0)) + "
            "0.5 * LN((1E0 + z) / (1E0 - z))",
        )
        self.assertEqual(
            expr.sql("tsql", copy=False),
            "SELECT SIGN(x) * LOG(ABS(x) + SQRT(1E0 * x * x + 1.0)) + "
            "LOG(y + SQRT(1E0 * y * y - 1.0)) + "
            "0.5 * LOG((1E0 + z) / (1E0 - z))",
        )
        self.assertEqual(expr.sql("doris", copy=False), "SELECT ASINH(x) + ACOSH(y) + ATANH(z)")
        self.assertEqual(expr.sql("spark", copy=False), "SELECT ASINH(x) + ACOSH(y) + ATANH(z)")
        self.assertEqual(
            expr.sql("databricks", copy=False), "SELECT ASINH(x) + ACOSH(y) + ATANH(z)"
        )
        self.assertEqual(
            expr.sql("trino", copy=False),
            "SELECT SIGN(x) * LN(ABS(x) + SQRT(1E0 * x * x + 1.0)) + "
            "LN(y + SQRT(1E0 * y * y - 1.0)) + "
            "0.5 * LN((1E0 + z) / (1E0 - z))",
        )
        self.assertEqual(
            expr.sql("spark2", copy=False),
            "SELECT SIGN(x) * LN(ABS(x) + SQRT(1E0 * x * x + 1.0)) + "
            "LN(y + SQRT(1E0 * y * y - 1.0)) + "
            "0.5 * LN((1E0 + z) / (1E0 - z))",
        )
        self.assertEqual(expr.sql("snowflake", copy=False), "SELECT ASINH(x) + ACOSH(y) + ATANH(z)")
        self.assertEqual(expr.sql("", copy=False), "SELECT ASINH(x) + ACOSH(y) + ATANH(z)")

    def test_malformed_zero_arg_ast_fallback(self):
        self.assertEqual(exp.Asinh().sql("mysql"), "ASINH()")
        self.assertEqual(exp.Acosh().sql("tsql"), "ACOSH()")
        self.assertEqual(exp.Atanh().sql("oracle"), "ATANH()")

    def test_live_duckdb_and_sqlite_numerical_parity(self):
        duck_con = duckdb.connect()
        sqlite_con = sqlite3.connect(":memory:")
        try:
            # ASINH including large negative values (-1000, -1e8) where naive LN(x+SQRT(x*x+1)) cancels
            asinh_vals = [0.0, 0.5, -0.5, 2.3, -1000.0, -1e8, 50000]
            for val in asinh_vals:
                lowered = sqlglot.transpile(
                    f"SELECT ASINH({val})", read="snowflake", write="mysql"
                )[0]
                self.assertNotIn("ASINH", lowered)
                expected = math.asinh(val)
                for engine, con in (("duckdb", duck_con), ("sqlite", sqlite_con)):
                    got = con.execute(lowered).fetchone()[0]
                    with self.subTest(func="asinh", engine=engine, val=val):
                        self.assertTrue(
                            math.isclose(got, expected, rel_tol=1e-12, abs_tol=1e-12),
                            f"{got!r} != {expected!r}",
                        )

            # ACOSH over domain [1, +inf) including boundary 1.0 and large integer 50000
            acosh_vals = [1.0, 1.5, 2.5, 1000.0, 50000]
            for val in acosh_vals:
                lowered = sqlglot.transpile(
                    f"SELECT ACOSH({val})", read="snowflake", write="mysql"
                )[0]
                self.assertNotIn("ACOSH", lowered)
                expected = math.acosh(val)
                for engine, con in (("duckdb", duck_con), ("sqlite", sqlite_con)):
                    got = con.execute(lowered).fetchone()[0]
                    with self.subTest(func="acosh", engine=engine, val=val):
                        self.assertTrue(
                            math.isclose(got, expected, rel_tol=1e-12, abs_tol=1e-12),
                            f"{got!r} != {expected!r}",
                        )

            # ATANH over domain (-1, 1) including 0.0, 0.3, near-boundary +-0.99, tiny +-1e-7
            atanh_vals = [0.0, 0.3, -0.3, 0.99, -0.99, 1e-7, -1e-7]
            for val in atanh_vals:
                lowered = sqlglot.transpile(
                    f"SELECT ATANH({val})", read="snowflake", write="mysql"
                )[0]
                self.assertNotIn("ATANH", lowered)
                expected = math.atanh(val)
                for engine, con in (("duckdb", duck_con), ("sqlite", sqlite_con)):
                    got = con.execute(lowered).fetchone()[0]
                    with self.subTest(func="atanh", engine=engine, val=val):
                        self.assertTrue(
                            math.isclose(got, expected, rel_tol=1e-10, abs_tol=1e-12),
                            f"{got!r} != {expected!r}",
                        )

            # NULL propagation
            null_sql = sqlglot.transpile(
                "SELECT ASINH(NULL), ACOSH(NULL), ATANH(NULL)", read="snowflake", write="mysql"
            )[0]
            for engine, con in (("duckdb", duck_con), ("sqlite", sqlite_con)):
                row = con.execute(null_sql).fetchone()
                with self.subTest(func="null", engine=engine):
                    self.assertEqual(row, (None, None, None))
        finally:
            duck_con.close()
            sqlite_con.close()


if __name__ == "__main__":
    unittest.main()
