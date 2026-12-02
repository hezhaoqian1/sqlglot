import math
import sqlite3
import unittest

import duckdb

import sqlglot
from sqlglot import exp


class TestRegressionsMath7dSechCschCoth(unittest.TestCase):
    def test_native_dialects_preserve_hyperbolic_reciprocals(self):
        for dialect in ("", "bigquery"):
            with self.subTest(dialect=dialect):
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT SECH(x), CSCH(y), COTH(z)", read="bigquery", write=dialect
                    )[0],
                    "SELECT SECH(x), CSCH(y), COTH(z)",
                )

        # DAX and RisingWave natively support COTH(x), while lowering SECH(x) and CSCH(x)
        for dialect in ("dax", "risingwave"):
            with self.subTest(dialect=dialect):
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT SECH(x), CSCH(y), COTH(z)", read="bigquery", write=dialect
                    )[0],
                    "SELECT 1.0 / COSH(x), 1.0 / SINH(y), COTH(z)",
                )
        self.assertEqual(
            sqlglot.transpile("SELECT COTH(z)", read="risingwave", write="risingwave")[0],
            "SELECT COTH(z)",
        )
        self.assertEqual(
            sqlglot.transpile("EVALUATE FILTER(t, COTH(t[z]) > 0)", read="dax", write="duckdb")[0],
            'SELECT * FROM t WHERE 1.0 / TANH(t."z") > 0',
        )

    def test_non_native_dialects_lower_sech_csch_coth(self):
        dialects = (
            "duckdb",
            "sqlite",
            "postgres",
            "materialize",
            "snowflake",
            "spark",
            "spark2",
            "databricks",
            "doris",
            "starrocks",
            "oracle",
            "teradata",
            "clickhouse",
            "trino",
            "athena",
            "dune",
            "dremio",
            "exasol",
            "druid",
            "drill",
            "tableau",
        )
        for target in dialects:
            with self.subTest(target=target):
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT SECH(x), CSCH(y), COTH(z)", read="bigquery", write=target
                    )[0],
                    "SELECT 1.0 / COSH(x), 1.0 / SINH(y), 1.0 / TANH(z)",
                )

        # PrestoDB supports COSH/TANH natively but lacks SINH, so CSCH composes via EXP
        self.assertEqual(
            sqlglot.transpile("SELECT SECH(x), CSCH(y), COTH(z)", read="bigquery", write="presto")[
                0
            ],
            "SELECT 1.0 / COSH(x), 1.0 / ((EXP(y) - EXP(-y)) / 2.0), 1.0 / TANH(z)",
        )

        # Round-tripping COTH from RisingWave into non-native dialects lowers to 1.0 / TANH(z)
        for target in ("duckdb", "sqlite", "postgres", "snowflake", "spark"):
            with self.subTest(source="risingwave", target=target):
                self.assertEqual(
                    sqlglot.transpile("SELECT COTH(z)", read="risingwave", write=target)[0],
                    "SELECT 1.0 / TANH(z)",
                )

    def test_precedence_and_parenthesization(self):
        cases = [
            ("SELECT 2 * SECH(x)", "SELECT 2 * (1.0 / COSH(x))"),
            ("SELECT 10 / CSCH(x)", "SELECT 10 / (1.0 / SINH(x))"),
            ("SELECT COTH(x) / 2", "SELECT (1.0 / TANH(x)) / 2"),
            ("SELECT SECH(x) + 1", "SELECT 1.0 / COSH(x) + 1"),
            ("SELECT 1 - COTH(x)", "SELECT 1 - 1.0 / TANH(x)"),
            ("SELECT -CSCH(x)", "SELECT -(1.0 / SINH(x))"),
            ("SELECT (SECH(x))", "SELECT (1.0 / COSH(x))"),
            ("SELECT COTH(a + b)", "SELECT 1.0 / TANH(a + b)"),
            ("SELECT SECH(x) % 2", "SELECT (1.0 / COSH(x)) % 2"),
            ("SELECT POWER(COTH(x), 2)", "SELECT POWER((1.0 / TANH(x)), 2)"),
        ]
        for sql, expected in cases:
            with self.subTest(sql=sql):
                self.assertEqual(
                    sqlglot.transpile(sql, read="bigquery", write="duckdb")[0],
                    expected,
                )
                self.assertEqual(
                    sqlglot.transpile(sql, read="sqlite", write="sqlite")[0],
                    expected,
                )

        self.assertEqual(
            sqlglot.transpile("SELECT POWER(SECH(x), 2)", read="bigquery", write="teradata")[0],
            "SELECT (1.0 / COSH(x)) ** 2",
        )

    def test_non_mutation_under_copy_false(self):
        expr = sqlglot.parse_one("SELECT SECH(x) + CSCH(y) + COTH(z)", read="bigquery")
        self.assertEqual(
            expr.sql("duckdb", copy=False),
            "SELECT 1.0 / COSH(x) + 1.0 / SINH(y) + 1.0 / TANH(z)",
        )
        self.assertEqual(
            expr.sql("risingwave", copy=False),
            "SELECT 1.0 / COSH(x) + 1.0 / SINH(y) + COTH(z)",
        )
        self.assertEqual(
            expr.sql("bigquery", copy=False),
            "SELECT SECH(x) + CSCH(y) + COTH(z)",
        )
        self.assertEqual(
            expr.sql("", copy=False),
            "SELECT SECH(x) + CSCH(y) + COTH(z)",
        )

    def test_malformed_zero_arg_ast_fallback(self):
        self.assertEqual(exp.Sech().sql("duckdb"), "SECH()")
        self.assertEqual(exp.Csch().sql("sqlite"), "CSCH()")
        self.assertEqual(exp.Coth().sql("postgres"), "COTH()")

    def test_live_duckdb_and_sqlite_parity(self):
        duck_con = duckdb.connect()
        sqlite_con = sqlite3.connect(":memory:")
        try:
            values = [0.5, -1.2, 2.3, 0.001, -0.75]
            for val in values:
                query = (
                    f"SELECT SECH({val}), CSCH({val}), COTH({val}), "
                    f"2 * SECH({val}), 10 / CSCH({val}), 1 - COTH({val}), -SECH({val})"
                )
                expected = (
                    1.0 / math.cosh(val),
                    1.0 / math.sinh(val),
                    1.0 / math.tanh(val),
                    2.0 * (1.0 / math.cosh(val)),
                    10.0 / (1.0 / math.sinh(val)),
                    1.0 - (1.0 / math.tanh(val)),
                    -(1.0 / math.cosh(val)),
                )
                for engine, dialect, con in (
                    ("duckdb", "duckdb", duck_con),
                    ("sqlite", "sqlite", sqlite_con),
                ):
                    sql = sqlglot.transpile(query, read="bigquery", write=dialect)[0]
                    actual = con.execute(sql).fetchone()
                    self.assertIsNotNone(actual)
                    for idx, (got, exp_val) in enumerate(zip(actual, expected)):
                        with self.subTest(engine=engine, val=val, idx=idx):
                            self.assertAlmostEqual(got, exp_val, places=12)

            # Large |x| COTH(+-500.0) stays finite (+-1.0, unlike COSH/SINH -> NaN),
            # SECH(0.0) = 1.0, and NULL propagates cleanly
            for engine, dialect, con in (
                ("duckdb", "duckdb", duck_con),
                ("sqlite", "sqlite", sqlite_con),
            ):
                sql = sqlglot.transpile(
                    "SELECT SECH(0.0), COTH(500.0), COTH(-500.0), SECH(NULL), CSCH(NULL), COTH(NULL)",
                    read="bigquery",
                    write=dialect,
                )[0]
                sech0, coth_pos, coth_neg, sech_n, csch_n, coth_n = con.execute(sql).fetchone()
                with self.subTest(engine=engine):
                    self.assertAlmostEqual(sech0, 1.0, places=12)
                    self.assertAlmostEqual(coth_pos, 1.0, places=12)
                    self.assertAlmostEqual(coth_neg, -1.0, places=12)
                    self.assertIsNone(sech_n)
                    self.assertIsNone(csch_n)
                    self.assertIsNone(coth_n)
        finally:
            duck_con.close()
            sqlite_con.close()


if __name__ == "__main__":
    unittest.main()
