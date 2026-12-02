import math
import sqlite3
import unittest

import duckdb

import sqlglot
from sqlglot import exp


class TestRegressionsMath7eSinhCoshTanh(unittest.TestCase):
    def test_native_dialects_preserve_hyperbolic_trig(self):
        native_dialects = (
            "",
            "bigquery",
            "duckdb",
            "sqlite",
            "postgres",
            "redshift",
            "materialize",
            "risingwave",
            "snowflake",
            "doris",
            "starrocks",
            "oracle",
            "teradata",
            "clickhouse",
            "trino",
            "athena",
            "dune",
            "spark2",
            "spark",
            "databricks",
            "dremio",
            "exasol",
            "druid",
            "drill",
            "tableau",
        )
        for target in native_dialects:
            with self.subTest(target=target):
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT SINH(x), COSH(y), TANH(z)", read="duckdb", write=target
                    )[0],
                    "SELECT SINH(x), COSH(y), TANH(z)",
                )

    def test_mysql_singlestore_tsql_fabric_hive_lower_hyperbolic_trig(self):
        expected = (
            "SELECT (EXP(x) - EXP(-x)) / 2.0, "
            "(EXP(y) + EXP(-y)) / 2.0, "
            "SIGN(z) * (1.0 - EXP(-2.0 * ABS(z))) / (1.0 + EXP(-2.0 * ABS(z)))"
        )
        for source in ("duckdb", "postgres", "bigquery", "snowflake", "spark"):
            for target in ("mysql", "singlestore", "tsql", "fabric", "hive"):
                with self.subTest(source=source, target=target):
                    self.assertEqual(
                        sqlglot.transpile(
                            "SELECT SINH(x), COSH(y), TANH(z)", read=source, write=target
                        )[0],
                        expected,
                    )

    def test_composition_with_sech_csch_coth(self):
        for target in ("mysql", "singlestore", "tsql", "fabric", "hive"):
            with self.subTest(target=target):
                self.assertEqual(
                    sqlglot.transpile("SELECT SECH(x)", read="bigquery", write=target)[0],
                    "SELECT 1.0 / ((EXP(x) + EXP(-x)) / 2.0)",
                )
                self.assertEqual(
                    sqlglot.transpile("SELECT CSCH(x)", read="bigquery", write=target)[0],
                    "SELECT 1.0 / ((EXP(x) - EXP(-x)) / 2.0)",
                )
                self.assertEqual(
                    sqlglot.transpile("SELECT COTH(x)", read="bigquery", write=target)[0],
                    "SELECT 1.0 / (SIGN(x) * (1.0 - EXP(-2.0 * ABS(x))) / (1.0 + EXP(-2.0 * ABS(x))))",
                )

    def test_presto_lowers_only_sinh_while_trino_family_preserves_all(self):
        for source in ("duckdb", "bigquery", "trino", "presto"):
            with self.subTest(source=source):
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT SINH(x), COSH(y), TANH(z)", read=source, write="presto"
                    )[0],
                    "SELECT (EXP(x) - EXP(-x)) / 2.0, COSH(y), TANH(z)",
                )
        self.assertEqual(
            sqlglot.transpile("SELECT SECH(x), CSCH(y), COTH(z)", read="bigquery", write="presto")[
                0
            ],
            "SELECT 1.0 / COSH(x), 1.0 / ((EXP(y) - EXP(-y)) / 2.0), 1.0 / TANH(z)",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT SINH(a + b), 2 * SINH(-x)", read="trino", write="presto")[0],
            "SELECT (EXP(a + b) - EXP(-(a + b))) / 2.0, 2 * ((EXP(-x) - EXP(-(-x))) / 2.0)",
        )
        for target in ("trino", "athena", "dune"):
            with self.subTest(target=target):
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT SINH(x), COSH(y), TANH(z)", read="bigquery", write=target
                    )[0],
                    "SELECT SINH(x), COSH(y), TANH(z)",
                )

    def test_argument_and_outer_precedence_wrapping(self):
        cases = [
            (
                "SELECT SINH(a + b)",
                "SELECT (EXP(a + b) - EXP(-(a + b))) / 2.0",
            ),
            (
                "SELECT COSH(-x)",
                "SELECT (EXP(-x) + EXP(-(-x))) / 2.0",
            ),
            (
                "SELECT 2 * SINH(x)",
                "SELECT 2 * ((EXP(x) - EXP(-x)) / 2.0)",
            ),
            (
                "SELECT 10 / COSH(x)",
                "SELECT 10 / ((EXP(x) + EXP(-x)) / 2.0)",
            ),
            (
                "SELECT SINH(x) + 1",
                "SELECT (EXP(x) - EXP(-x)) / 2.0 + 1",
            ),
            (
                "SELECT -TANH(x)",
                "SELECT -(SIGN(x) * (1.0 - EXP(-2.0 * ABS(x))) / (1.0 + EXP(-2.0 * ABS(x))))",
            ),
            (
                "SELECT (COSH(x))",
                "SELECT ((EXP(x) + EXP(-x)) / 2.0)",
            ),
            (
                "SELECT 1 + TANH(a + b)",
                "SELECT 1 + SIGN(a + b) * (1.0 - EXP(-2.0 * ABS(a + b))) / (1.0 + EXP(-2.0 * ABS(a + b)))",
            ),
        ]
        for sql, expected in cases:
            with self.subTest(sql=sql):
                self.assertEqual(
                    sqlglot.transpile(sql, read="mysql", write="mysql")[0],
                    expected,
                )
                self.assertEqual(
                    sqlglot.transpile(sql, read="tsql", write="tsql")[0],
                    expected,
                )
                self.assertEqual(
                    sqlglot.transpile(sql, read="hive", write="hive")[0],
                    expected,
                )

    def test_non_mutation_under_copy_false(self):
        expr = sqlglot.parse_one("SELECT SINH(x) + COSH(y) + TANH(z)", read="duckdb")
        self.assertEqual(
            expr.sql("mysql", copy=False),
            "SELECT (EXP(x) - EXP(-x)) / 2.0 + (EXP(y) + EXP(-y)) / 2.0 + "
            "SIGN(z) * (1.0 - EXP(-2.0 * ABS(z))) / (1.0 + EXP(-2.0 * ABS(z)))",
        )
        self.assertEqual(expr.sql("doris", copy=False), "SELECT SINH(x) + COSH(y) + TANH(z)")
        self.assertEqual(expr.sql("spark2", copy=False), "SELECT SINH(x) + COSH(y) + TANH(z)")
        self.assertEqual(expr.sql("spark", copy=False), "SELECT SINH(x) + COSH(y) + TANH(z)")
        self.assertEqual(
            expr.sql("hive", copy=False),
            "SELECT (EXP(x) - EXP(-x)) / 2.0 + (EXP(y) + EXP(-y)) / 2.0 + "
            "SIGN(z) * (1.0 - EXP(-2.0 * ABS(z))) / (1.0 + EXP(-2.0 * ABS(z)))",
        )
        self.assertEqual(expr.sql("duckdb", copy=False), "SELECT SINH(x) + COSH(y) + TANH(z)")
        self.assertEqual(expr.sql("", copy=False), "SELECT SINH(x) + COSH(y) + TANH(z)")

    def test_malformed_zero_arg_ast_fallback(self):
        self.assertEqual(exp.Sinh().sql("mysql"), "SINH()")
        self.assertEqual(exp.Cosh().sql("tsql"), "COSH()")
        self.assertEqual(exp.Tanh().sql("mysql"), "TANH()")

    def test_live_duckdb_and_sqlite_numerical_parity(self):
        duck_con = duckdb.connect()
        sqlite_con = sqlite3.connect(":memory:")
        try:
            values = [0.5, -1.2, 2.3, 1e-6, -1e-6]
            for val in values:
                query = (
                    f"SELECT SINH({val}), COSH({val}), TANH({val}), "
                    f"SECH({val}), CSCH({val}), COTH({val})"
                )
                # Generate MySQL-lowered EXP expressions and execute them directly in DuckDB & SQLite
                lowered = sqlglot.transpile(query, read="bigquery", write="mysql")[0]
                for forbidden in ("SINH", "COSH", "TANH", "SECH", "CSCH", "COTH"):
                    self.assertNotIn(forbidden, lowered)
                expected = (
                    math.sinh(val),
                    math.cosh(val),
                    math.tanh(val),
                    1.0 / math.cosh(val),
                    1.0 / math.sinh(val),
                    1.0 / math.tanh(val),
                )
                for engine, con in (("duckdb", duck_con), ("sqlite", sqlite_con)):
                    actual = con.execute(lowered).fetchone()
                    self.assertIsNotNone(actual)
                    for idx, (got, exp_val) in enumerate(zip(actual, expected)):
                        with self.subTest(engine=engine, val=val, idx=idx):
                            self.assertTrue(
                                math.isclose(got, exp_val, rel_tol=1e-9, abs_tol=1e-12),
                                f"{got!r} != {exp_val!r}",
                            )

            # Zero, large |x| overflow-free TANH/COTH, and NULL propagation
            edge_sql = sqlglot.transpile(
                "SELECT SINH(0.0), COSH(0.0), TANH(0.0), TANH(500.0), TANH(-500.0), "
                "COTH(500.0), COTH(-500.0), SINH(NULL), COSH(NULL), TANH(NULL)",
                read="bigquery",
                write="mysql",
            )[0]
            for engine, con in (("duckdb", duck_con), ("sqlite", sqlite_con)):
                row = con.execute(edge_sql).fetchone()
                with self.subTest(engine=engine):
                    self.assertAlmostEqual(row[0], 0.0, places=12)
                    self.assertAlmostEqual(row[1], 1.0, places=12)
                    self.assertAlmostEqual(row[2], 0.0, places=12)
                    self.assertAlmostEqual(row[3], 1.0, places=12)
                    self.assertAlmostEqual(row[4], -1.0, places=12)
                    self.assertAlmostEqual(row[5], 1.0, places=12)
                    self.assertAlmostEqual(row[6], -1.0, places=12)
                    self.assertIsNone(row[7])
                    self.assertIsNone(row[8])
                    self.assertIsNone(row[9])
        finally:
            duck_con.close()
            sqlite_con.close()


if __name__ == "__main__":
    unittest.main()
