import sqlite3
import unittest

import duckdb

import sqlglot
from sqlglot import exp


class TestMath10aIsNanIsInf(unittest.TestCase):
    def test_snowflake_isnan_isinf_and_nanvl(self):
        self.assertEqual(
            sqlglot.transpile("SELECT IS_NAN(x)", read="bigquery", write="snowflake")[0],
            "SELECT CAST(x AS DOUBLE) = CAST('NaN' AS DOUBLE)",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT IS_INF(x)", read="bigquery", write="snowflake")[0],
            "SELECT CAST(x AS DOUBLE) IN (CAST('inf' AS DOUBLE), CAST('-inf' AS DOUBLE))",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT NOT IS_NAN(x)", read="bigquery", write="snowflake")[0],
            "SELECT NOT (CAST(x AS DOUBLE) = CAST('NaN' AS DOUBLE))",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT NOT IS_INF(x)", read="bigquery", write="snowflake")[0],
            "SELECT NOT (CAST(x AS DOUBLE) IN (CAST('inf' AS DOUBLE), CAST('-inf' AS DOUBLE)))",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT * FROM t WHERE IS_NAN(x) OR IS_INF(x)", read="bigquery", write="snowflake"
            )[0],
            "SELECT * FROM t WHERE CAST(x AS DOUBLE) = CAST('NaN' AS DOUBLE)"
            " OR CAST(x AS DOUBLE) IN (CAST('inf' AS DOUBLE), CAST('-inf' AS DOUBLE))",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT NANVL(x, 0)", read="oracle", write="snowflake")[0],
            "SELECT CASE WHEN CAST(x AS DOUBLE) = CAST('NaN' AS DOUBLE) THEN 0 ELSE x END",
        )

    def test_hive_spark_databricks_isinf(self):
        expected = (
            "SELECT CAST(x AS DOUBLE) IN (CAST('Infinity' AS DOUBLE), CAST('-Infinity' AS DOUBLE))"
        )
        expected_not = (
            "SELECT NOT (CAST(x AS DOUBLE)"
            " IN (CAST('Infinity' AS DOUBLE), CAST('-Infinity' AS DOUBLE)))"
        )
        for dialect in ("hive", "spark2", "spark", "databricks"):
            with self.subTest(dialect=dialect):
                self.assertEqual(
                    sqlglot.transpile("SELECT IS_INF(x)", read="bigquery", write=dialect)[0],
                    expected,
                )
                self.assertEqual(
                    sqlglot.transpile("SELECT IS_INFINITE(x)", read="presto", write=dialect)[0],
                    expected,
                )
                self.assertEqual(
                    sqlglot.transpile("SELECT NOT IS_INF(x)", read="bigquery", write=dialect)[0],
                    expected_not,
                )
                # Existing ISNAN and NANVL remain native.
                self.assertEqual(
                    sqlglot.transpile("SELECT IS_NAN(x)", read="bigquery", write=dialect)[0],
                    "SELECT ISNAN(x)",
                )
                self.assertEqual(
                    sqlglot.transpile("SELECT NANVL(x, 0)", read="oracle", write=dialect)[0],
                    "SELECT NANVL(x, 0)",
                )

    def test_oracle_is_nan_and_is_infinite(self):
        self.assertEqual(
            sqlglot.transpile("SELECT * FROM t WHERE IS_NAN(x)", read="bigquery", write="oracle")[
                0
            ],
            "SELECT * FROM t WHERE x IS NAN",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT * FROM t WHERE IS_INF(x)", read="bigquery", write="oracle")[
                0
            ],
            "SELECT * FROM t WHERE x IS INFINITE",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT * FROM t WHERE NOT IS_NAN(x) AND NOT IS_INF(x)",
                read="bigquery",
                write="oracle",
            )[0],
            "SELECT * FROM t WHERE NOT (x IS NAN) AND NOT (x IS INFINITE)",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT * FROM t WHERE IS_NAN(a + b)", read="bigquery", write="oracle"
            )[0],
            "SELECT * FROM t WHERE a + b IS NAN",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT NANVL(x, 0)", read="spark", write="oracle")[0],
            "SELECT NANVL(x, 0)",
        )

    def test_sqlite_isnan_isinf_and_nanvl(self):
        self.assertEqual(
            sqlglot.transpile("SELECT IS_NAN(x)", read="bigquery", write="sqlite")[0],
            "SELECT CASE WHEN x IS NULL THEN NULL ELSE FALSE END",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT IS_INF(x)", read="bigquery", write="sqlite")[0],
            "SELECT CAST(x AS REAL) IN (1E999, -1E999)",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT NOT IS_INF(x)", read="bigquery", write="sqlite")[0],
            "SELECT NOT (CAST(x AS REAL) IN (1E999, -1E999))",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT NANVL(x, 0)", read="oracle", write="sqlite")[0],
            "SELECT CASE WHEN FALSE THEN 0 ELSE x END",
        )

    def test_malformed_empty_ast_and_copy_false_immutability(self):
        for dialect in ("snowflake", "spark", "oracle", "sqlite"):
            with self.subTest(empty_dialect=dialect):
                self.assertEqual(exp.IsInf().sql(dialect), "IS_INF()")
        for dialect in ("snowflake", "oracle", "sqlite"):
            with self.subTest(empty_nan_dialect=dialect):
                self.assertEqual(exp.IsNan().sql(dialect), "IS_NAN()")
        self.assertEqual(exp.Nanvl().sql("sqlite"), "NANVL()")

        exprs = (
            sqlglot.parse_one("SELECT NOT IS_NAN(a + b)", read="bigquery"),
            sqlglot.parse_one("SELECT NOT IS_INF(a + b)", read="bigquery"),
            sqlglot.parse_one("SELECT NANVL(x, 0)", read="oracle"),
        )
        for expr in exprs:
            before = repr(expr)
            for dialect in ("snowflake", "spark", "oracle", "sqlite"):
                expr.sql(dialect=dialect, copy=False)
                self.assertEqual(repr(expr), before)

    def test_live_sqlite_and_duckdb_parity(self):
        sq_con = sqlite3.connect(":memory:")
        duck_con = duckdb.connect()
        try:
            # Live SQLite 3.53.1 verification: +Inf, -Inf, finite, INT64_MIN (no ABS overflow!), NULL.
            inf_cases = (
                ("1E999", 1),
                ("-1E999", 1),
                ("1E308 * 10", 1),
                ("-1E308 * 10", 1),
                ("1E308", 0),
                ("0.0", 0),
                ("-9223372036854775808", 0),
                ("NULL", None),
            )
            for val_sql, expected in inf_cases:
                with self.subTest(sqlite_isinf=val_sql):
                    sq_sql = sqlglot.transpile(
                        f"SELECT IS_INF({val_sql})", read="bigquery", write="sqlite"
                    )[0]
                    self.assertEqual(sq_con.execute(sq_sql).fetchone()[0], expected)

            # NOT IS_INF(x) precedence in live SQLite.
            self.assertEqual(
                sq_con.execute(
                    sqlglot.transpile("SELECT NOT IS_INF(1E999)", read="bigquery", write="sqlite")[
                        0
                    ]
                ).fetchone()[0],
                0,
            )
            self.assertEqual(
                sq_con.execute(
                    sqlglot.transpile("SELECT NOT IS_INF(42)", read="bigquery", write="sqlite")[0]
                ).fetchone()[0],
                1,
            )
            self.assertIsNone(
                sq_con.execute(
                    sqlglot.transpile("SELECT NOT IS_INF(NULL)", read="bigquery", write="sqlite")[0]
                ).fetchone()[0]
            )

            # Live SQLite IS_NAN and NANVL.
            for val_sql, expected_nan, expected_nanvl in (
                ("42.5", 0, 42.5),
                ("1E999", 0, float("inf")),
                ("NULL", None, None),
            ):
                with self.subTest(sqlite_nan=val_sql):
                    nan_sql = sqlglot.transpile(
                        f"SELECT IS_NAN({val_sql})", read="bigquery", write="sqlite"
                    )[0]
                    nanvl_sql = sqlglot.transpile(
                        f"SELECT NANVL({val_sql}, 0)", read="oracle", write="sqlite"
                    )[0]
                    self.assertEqual(sq_con.execute(nan_sql).fetchone()[0], expected_nan)
                    self.assertEqual(sq_con.execute(nanvl_sql).fetchone()[0], expected_nanvl)

            # Live DuckDB 2.0.1 execution of the Spark/Hive IS_INF lowering formula.
            for val_sql, expected in (
                ("CAST('Infinity' AS DOUBLE)", True),
                ("CAST('-Infinity' AS DOUBLE)", True),
                ("CAST('NaN' AS DOUBLE)", False),
                ("42.0", False),
                ("NULL", None),
            ):
                with self.subTest(spark_isinf_in_duckdb=val_sql):
                    spark_sql = sqlglot.transpile(
                        f"SELECT IS_INF({val_sql})", read="bigquery", write="spark"
                    )[0]
                    self.assertEqual(duck_con.execute(spark_sql).fetchone()[0], expected)
        finally:
            sq_con.close()
            duck_con.close()
