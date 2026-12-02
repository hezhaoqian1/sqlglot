import math
import sqlite3
import unittest

import duckdb

import sqlglot
from sqlglot import exp


class TestRegressionsMath7cSecCsc(unittest.TestCase):
    def test_native_dialects_preserve_sec_and_csc(self):
        for dialect in ("", "bigquery", "spark", "databricks", "doris"):
            with self.subTest(dialect=dialect):
                self.assertEqual(
                    sqlglot.transpile("SELECT SEC(x), CSC(y)", read="bigquery", write=dialect)[0],
                    "SELECT SEC(x), CSC(y)",
                )
                self.assertEqual(
                    sqlglot.transpile("SELECT SEC(x), CSC(y)", read="spark", write=dialect)[0],
                    "SELECT SEC(x), CSC(y)",
                )
                self.assertEqual(
                    sqlglot.transpile("SELECT SEC(x), CSC(y)", read="doris", write=dialect)[0],
                    "SELECT SEC(x), CSC(y)",
                )

    def test_non_native_dialects_lower_sec_and_csc(self):
        dialects = (
            "duckdb",
            "sqlite",
            "postgres",
            "redshift",
            "materialize",
            "risingwave",
            "snowflake",
            "tsql",
            "fabric",
            "mysql",
            "starrocks",
            "singlestore",
            "oracle",
            "teradata",
            "clickhouse",
            "presto",
            "trino",
            "athena",
            "dune",
            "hive",
            "spark2",
            "dremio",
            "exasol",
            "druid",
            "drill",
            "dax",
            "tableau",
        )
        for source in ("bigquery", "spark", "databricks", "doris"):
            for target in dialects:
                with self.subTest(source=source, target=target):
                    self.assertEqual(
                        sqlglot.transpile("SELECT SEC(x), CSC(y)", read=source, write=target)[0],
                        "SELECT 1.0 / COS(x), 1.0 / SIN(y)",
                    )

    def test_precedence_and_parenthesization(self):
        cases = [
            ("SELECT 2 * SEC(x)", "SELECT 2 * (1.0 / COS(x))"),
            ("SELECT 10 / SEC(x)", "SELECT 10 / (1.0 / COS(x))"),
            ("SELECT SEC(x) / 2", "SELECT (1.0 / COS(x)) / 2"),
            ("SELECT SEC(x) + 1", "SELECT 1.0 / COS(x) + 1"),
            ("SELECT 1 - CSC(x)", "SELECT 1 - 1.0 / SIN(x)"),
            ("SELECT -SEC(x)", "SELECT -(1.0 / COS(x))"),
            ("SELECT (SEC(x))", "SELECT (1.0 / COS(x))"),
            ("SELECT SEC(a + b)", "SELECT 1.0 / COS(a + b)"),
            ("SELECT CSC(x) % 2", "SELECT (1.0 / SIN(x)) % 2"),
            ("SELECT POWER(SEC(x), 2)", "SELECT POWER((1.0 / COS(x)), 2)"),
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
            sqlglot.transpile("SELECT 10 / SEC(x)", read="spark", write="sqlite")[0],
            "SELECT CAST(10 AS REAL) / (1.0 / COS(x))",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT SEC(x) / 2", read="spark", write="sqlite")[0],
            "SELECT CAST(1.0 / COS(x) AS REAL) / 2",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT POWER(SEC(x), 2)", read="bigquery", write="teradata")[0],
            "SELECT (1.0 / COS(x)) ** 2",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT 10 / CSC(x)", read="spark", write="tsql")[0],
            "SELECT CAST(10 AS FLOAT) / NULLIF(1.0 / SIN(x), 0)",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT 10 / CSC(x)", read="tsql", write="tsql")[0],
            "SELECT 10 / (1.0 / SIN(x))",
        )

    def test_non_mutation_under_copy_false(self):
        expr = sqlglot.parse_one("SELECT SEC(x) + CSC(y)", read="bigquery")
        self.assertEqual(expr.sql("duckdb", copy=False), "SELECT 1.0 / COS(x) + 1.0 / SIN(y)")
        self.assertEqual(expr.sql("sqlite", copy=False), "SELECT 1.0 / COS(x) + 1.0 / SIN(y)")
        self.assertEqual(expr.sql("postgres", copy=False), "SELECT 1.0 / COS(x) + 1.0 / SIN(y)")
        self.assertEqual(expr.sql("bigquery", copy=False), "SELECT SEC(x) + CSC(y)")
        self.assertEqual(expr.sql("spark", copy=False), "SELECT SEC(x) + CSC(y)")
        self.assertEqual(expr.sql("", copy=False), "SELECT SEC(x) + CSC(y)")

    def test_malformed_zero_arg_ast_fallback(self):
        self.assertEqual(exp.Sec().sql("duckdb"), "SEC()")
        self.assertEqual(exp.Csc().sql("sqlite"), "CSC()")

    def test_live_duckdb_and_sqlite_parity(self):
        duck_con = duckdb.connect()
        sqlite_con = sqlite3.connect(":memory:")
        try:
            values = [0.5, -1.2, 2.3, 0.001, -0.75]
            for val in values:
                query = (
                    f"SELECT SEC({val}), CSC({val}), "
                    f"2 * SEC({val}), 10 / SEC({val}), 1 - CSC({val}), -SEC({val})"
                )
                expected = (
                    1.0 / math.cos(val),
                    1.0 / math.sin(val),
                    2.0 * (1.0 / math.cos(val)),
                    10.0 / (1.0 / math.cos(val)),
                    1.0 - (1.0 / math.sin(val)),
                    -(1.0 / math.cos(val)),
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

            # SEC(0.0) = 1.0 and NULL propagation
            for engine, dialect, con in (
                ("duckdb", "duckdb", duck_con),
                ("sqlite", "sqlite", sqlite_con),
            ):
                sql = sqlglot.transpile(
                    "SELECT SEC(0.0), SEC(NULL), CSC(NULL)", read="bigquery", write=dialect
                )[0]
                sec_zero, sec_null, csc_null = con.execute(sql).fetchone()
                with self.subTest(engine=engine):
                    self.assertAlmostEqual(sec_zero, 1.0, places=12)
                    self.assertIsNone(sec_null)
                    self.assertIsNone(csc_null)
        finally:
            duck_con.close()
            sqlite_con.close()


if __name__ == "__main__":
    unittest.main()
