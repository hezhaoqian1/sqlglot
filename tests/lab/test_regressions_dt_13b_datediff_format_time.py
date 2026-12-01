from __future__ import annotations

import sqlite3
import unittest

import duckdb

import sqlglot
from sqlglot import exp
from sqlglot.dialects.dialect import Dialect
from sqlglot.errors import ErrorLevel
from sqlglot.optimizer.annotate_types import annotate_types


class TestRegressionsDT13bDatediffFormatTime(unittest.TestCase):
    def setUp(self) -> None:
        self.duck = duckdb.connect()
        self.sqlite = sqlite3.connect(":memory:")

    def tearDown(self) -> None:
        self.duck.close()
        self.sqlite.close()

    def test_1_spark_3arg_subday_datediff_preserves_time_live_duckdb(self) -> None:
        # Spark 3-arg sub-day DATEDIFF must NOT truncate operands with TsOrDsToDate (which returned 0!)
        cases = (
            ("SELECT DATEDIFF(HOUR, '2024-01-01 00:00:00', '2024-01-01 05:00:00')", 5),
            ("SELECT DATEDIFF(HOURS, '2024-01-01 00:00:00', '2024-01-01 05:30:00')", 5),
            (
                "SELECT DATEDIFF(MINUTE, TIMESTAMP '2024-01-01 00:00:00', TIMESTAMP '2024-01-01 00:45:00')",
                45,
            ),
            ("SELECT DATEDIFF(MIN, '2024-01-01 00:00:00', '2024-01-01 01:15:00')", 75),
            ("SELECT DATEDIFF(SECOND, '2024-01-01 00:00:00', '2024-01-01 00:02:30')", 150),
            (
                "SELECT DATEDIFF(MILLISECOND, TIMESTAMP '2024-01-01 00:00:00.000', TIMESTAMP '2024-01-01 00:00:00.250')",
                250,
            ),
            (
                "SELECT DATEDIFF(MICROSECOND, TIMESTAMP '2024-01-01 00:00:00.000000', TIMESTAMP '2024-01-01 00:00:00.000500')",
                500,
            ),
            ("SELECT DATE_DIFF(HOUR, '2024-01-01 05:00:00', '2024-01-01 00:00:00')", -5),
        )
        for spark_sql, expected in cases:
            with self.subTest(spark_sql=spark_sql):
                tree = sqlglot.parse_one(spark_sql, read="spark")
                diff = tree.expressions[0]
                self.assertIsInstance(diff, exp.DateDiff)
                self.assertNotIsInstance(diff.this, exp.TsOrDsToDate)
                self.assertNotIsInstance(diff.expression, exp.TsOrDsToDate)
                self.assertIs(diff.args.get("date_part_boundary"), False)

                duck_sql = tree.sql("duckdb")
                self.assertEqual(self.duck.execute(duck_sql).fetchone()[0], expected, duck_sql)

        # Postgres transpilation also preserves time without CAST(... AS DATE)
        pg_sql = sqlglot.transpile(
            "SELECT DATEDIFF(HOUR, '2024-01-01 00:00:00', '2024-01-01 05:00:00')",
            read="spark",
            write="postgres",
        )[0]
        self.assertNotIn("AS DATE", pg_sql)
        self.assertIn("3600", pg_sql)

        # Day/month/week/2-arg DATEDIFF retain existing TsOrDsToDate behavior
        for date_sql in (
            "SELECT DATEDIFF('2024-01-05', '2024-01-01')",
            "SELECT DATEDIFF(DAY, '2024-01-01', '2024-01-05')",
            "SELECT DATEDIFF(MONTH, '2020-01-01', '2020-03-05')",
            "SELECT DATEDIFF(WEEK, '2020-01-01', '2020-12-31')",
        ):
            diff = sqlglot.parse_one(date_sql, read="spark").expressions[0]
            self.assertIsInstance(diff.this, exp.TsOrDsToDate)
            self.assertIsInstance(diff.expression, exp.TsOrDsToDate)

    def test_2_dialect_format_time_empty_string_returns_empty_literal(self) -> None:
        # format_time('') must emit '' rather than literal 'None' across dialects
        for name in ("", "postgres", "duckdb", "bigquery", "snowflake", "mysql", "spark", "sqlite"):
            dialect = Dialect.get_or_raise(name)
            with self.subTest(dialect=name or "base"):
                self.assertEqual(dialect.format_time("''"), exp.Literal.string(""))
                self.assertEqual(dialect.format_time(""), exp.Literal.string(""))
                self.assertEqual(
                    dialect.format_time(exp.Literal.string("")), exp.Literal.string("")
                )

        for target in ("postgres", "duckdb", "bigquery", "sqlite", "snowflake"):
            with self.subTest(target=target):
                out = sqlglot.transpile("SELECT TO_CHAR(x, '')", read="postgres", write=target)[0]
                self.assertNotIn("'None'", out)
                self.assertIn("''", out)

        # DuckDB emits empty format '' (never 'None'); SQLite executes and returns ''
        duck_out = sqlglot.transpile(
            "SELECT TO_CHAR(DATE '2024-01-15', '')", read="postgres", write="duckdb"
        )[0]
        self.assertEqual(duck_out, "SELECT STRFTIME(CAST('2024-01-15' AS DATE), '')")
        sqlite_out = sqlglot.transpile(
            "SELECT TO_CHAR('2024-01-15', '')", read="postgres", write="sqlite"
        )[0]
        self.assertEqual(self.sqlite.execute(sqlite_out).fetchone()[0], "")

    def test_3_sqlite_elapsed_quarter_exact_calendar_months_live_parity(self) -> None:
        # Compare SQLite 3.46+ elapsed QUARTER against DuckDB DATE_SUB('QUARTER', ...)
        # Previously SQLite used JULIANDAY / 90.0 which returned 1 instead of 0 on 2024-01-01 -> 2024-03-31!
        pairs = (
            ("2024-01-01", "2024-03-31", 0),
            ("2024-01-01", "2024-04-01", 1),
            ("2024-03-31", "2024-01-01", 0),
            ("2024-04-01", "2024-01-01", -1),
            ("2023-01-31", "2023-04-30", 1),
            ("2023-01-31", "2023-04-29", 0),
            ("2023-04-30", "2023-01-31", -1),
            ("2023-11-30", "2024-02-28", 0),
            ("2023-11-30", "2024-02-29", 1),
            ("2024-02-29", "2023-11-30", -1),
            ("2022-11-30", "2023-02-28", 1),
            ("2023-02-28", "2022-11-30", -1),
            ("2020-02-29", "2021-02-28", 4),
            ("2021-02-28", "2020-02-29", -4),
            ("2024-01-01 12:00:00", "2024-04-01 11:59:59", 0),
            ("2024-01-01 12:00:00", "2024-04-01 12:00:00", 1),
            ("2024-04-01 12:00:00", "2024-01-01 12:00:01", 0),
            ("2024-04-01 12:00:00", "2024-01-01 12:00:00", -1),
            ("2024-01-01 00:00:00.500", "2024-04-01 00:00:00.499", 0),
            ("2024-01-01 00:00:00.500", "2024-04-01 00:00:00.500", 1),
            ("2024-01-01", "2024-01-01", 0),
        )
        for start, end, expected in pairs:
            with self.subTest(start=start, end=end):
                src = f"SELECT DATE_DIFF('quarter', TIMESTAMP '{start}', TIMESTAMP '{end}')"
                tree = sqlglot.parse_one(src, read="presto")
                duck_val = self.duck.execute(tree.sql("duckdb")).fetchone()[0]
                sqlite_sql = tree.sql("sqlite", unsupported_level=ErrorLevel.RAISE)
                sqlite_val = self.sqlite.execute(sqlite_sql).fetchone()[0]
                self.assertEqual(duck_val, expected)
                self.assertEqual(sqlite_val, expected, sqlite_sql)

        # Operator precedence, NULL propagation, and copy=False AST non-mutation
        mul_sql = sqlglot.parse_one(
            "SELECT 2 * DATE_DIFF('quarter', '2024-01-01', '2024-07-01')", read="presto"
        ).sql("sqlite")
        self.assertEqual(self.sqlite.execute(mul_sql).fetchone()[0], 4, mul_sql)

        null_sql = sqlglot.parse_one(
            "SELECT DATE_DIFF('quarter', NULL, '2024-07-01')", read="presto"
        ).sql("sqlite")
        self.assertIsNone(self.sqlite.execute(null_sql).fetchone()[0], null_sql)

        tree_copy = sqlglot.parse_one(
            "SELECT DATE_DIFF('quarter', '2024-01-01', '2024-03-31')", read="presto"
        )
        before = repr(tree_copy)
        out1 = tree_copy.sql("sqlite", copy=False)
        out2 = tree_copy.sql("sqlite", copy=False)
        self.assertEqual(repr(tree_copy), before)
        self.assertEqual(out1, out2)

        # SQLite < 3.46 falls back to JULIANDAY / 90.0 (no 'floor' modifier)
        legacy = sqlglot.parse_one(
            "SELECT DATE_DIFF('quarter', '2024-01-01', '2024-03-31')", read="presto"
        ).sql("sqlite,version=3.45")
        self.assertIn("JULIANDAY", legacy)
        self.assertNotIn("'floor'", legacy)

    def test_4_postgres_time_mapping_am_pm_fmhh(self) -> None:
        pg = Dialect.get_or_raise("postgres")
        # Inverse mappings stay canonical (AM for %p, FMHH12 for %-I)
        self.assertEqual(pg.INVERSE_TIME_MAPPING["%p"], "AM")
        self.assertEqual(pg.INVERSE_TIME_MAPPING["%-I"], "FMHH12")

        # Lowercase am/pm and FMHH map properly to DuckDB/BigQuery strftime
        self.assertEqual(
            sqlglot.transpile("SELECT TO_CHAR(ts, 'FMHH:MI am')", read="postgres", write="duckdb")[
                0
            ],
            "SELECT STRFTIME(ts, '%-I:%M %p')",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT TO_CHAR(ts, 'HH:MI pm')", read="postgres", write="duckdb")[0],
            "SELECT STRFTIME(ts, '%I:%M %p')",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT TO_CHAR(ts, 'FMHH:MI am')", read="postgres", write="bigquery"
            )[0],
            "SELECT FORMAT_DATE('%-I:%M %p', ts)",
        )
        # Live DuckDB execution verifies %-I and %p
        duck_sql = sqlglot.transpile(
            "SELECT TO_CHAR(TIMESTAMP '2024-01-15 09:05:00', 'FMHH:MI am')",
            read="postgres",
            write="duckdb",
        )[0]
        self.assertEqual(self.duck.execute(duck_sql).fetchone()[0], "9:05 AM")

        # Uppercase PM remains unmapped in Postgres so test_postgres.py:645 round-trips verbatim
        self.assertEqual(
            sqlglot.transpile(
                "SELECT TO_TIMESTAMP('05 Dec 2000 10:00 PM', 'DD Mon YYYY HH:MI PM')",
                read="postgres",
                write="postgres",
            )[0],
            "SELECT TO_TIMESTAMP('05 Dec 2000 10:00 PM', 'DD Mon YYYY HH:MI PM')",
        )

    def test_5_bigquery_timetostr_uses_existing_type_without_forcing_annotate(self) -> None:
        # Explicit temporal casts / parenthesized casts dispatch to the matching FORMAT_* function
        cases = (
            (
                "postgres",
                "SELECT TO_CHAR(TIMESTAMP '2024-01-15 10:20:30', 'YYYY-MM-DD HH24:MI:SS')",
                "SELECT FORMAT_DATETIME('%F %T', CAST('2024-01-15 10:20:30' AS DATETIME))",
            ),
            (
                "postgres",
                "SELECT TO_CHAR((TIMESTAMP '2024-01-15 10:20:30'), 'YYYY-MM-DD HH24:MI:SS')",
                "SELECT FORMAT_DATETIME('%F %T', (CAST('2024-01-15 10:20:30' AS DATETIME)))",
            ),
            (
                "postgres",
                "SELECT TO_CHAR(CAST('2024-01-15 10:20:30+00:00' AS TIMESTAMPTZ), 'YYYY-MM-DD HH24:MI:SS')",
                "SELECT FORMAT_TIMESTAMP('%F %T', CAST('2024-01-15 10:20:30+00:00' AS TIMESTAMP))",
            ),
            (
                "postgres",
                "SELECT TO_CHAR(TIME '10:20:30', 'HH24:MI:SS')",
                "SELECT FORMAT_TIME('%T', CAST('10:20:30' AS TIME))",
            ),
            (
                "postgres",
                "SELECT TO_CHAR(DATE '2024-01-15', 'YYYY-MM-DD')",
                "SELECT FORMAT_DATE('%F', CAST('2024-01-15' AS DATE))",
            ),
        )
        for src, sql, expected in cases:
            with self.subTest(sql=sql):
                self.assertEqual(sqlglot.transpile(sql, read=src, write="bigquery")[0], expected)

        # Annotated typed columns dispatch accurately via existing this.type
        for col_type, expected_fn in (
            ("DATETIME", "FORMAT_DATETIME"),
            ("TIMESTAMP", "FORMAT_DATETIME"),
            ("TIMESTAMPNTZ", "FORMAT_DATETIME"),
            ("TIMESTAMPTZ", "FORMAT_TIMESTAMP"),
            ("TIMESTAMPLTZ", "FORMAT_TIMESTAMP"),
            ("TIME", "FORMAT_TIME"),
            ("DATE", "FORMAT_DATE"),
        ):
            with self.subTest(col_type=col_type):
                tree = sqlglot.parse_one(
                    "SELECT TO_CHAR(t.c, 'YYYY-MM-DD HH24:MI:SS') FROM t", read="postgres"
                )
                annotated = annotate_types(tree, schema={"t": {"c": col_type}}, dialect="postgres")
                self.assertEqual(
                    annotated.sql("bigquery"),
                    f"SELECT {expected_fn}('%F %T', t.c) FROM t",
                )

        # Untyped expressions (e.g. Hive DATE_FORMAT / Trino AT TIME ZONE) stay FORMAT_DATE
        # without forcing annotate_types (preserving test_hive.py:503 & test_trino.py:263)
        self.assertEqual(
            sqlglot.transpile(
                "DATE_FORMAT('2020-01-01', 'yyyy-MM-dd HH:mm:ss')", read="hive", write="bigquery"
            )[0],
            "FORMAT_DATE('%Y-%m-%d %H:%M:%S', CAST('2020-01-01' AS DATETIME))",
        )


if __name__ == "__main__":
    unittest.main()
