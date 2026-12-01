from __future__ import annotations

import datetime
import unittest

import duckdb

import sqlglot
from sqlglot import exp


class TestRegressionsDT74DuckDBStringDateCasts(unittest.TestCase):
    def setUp(self) -> None:
        self.duck = duckdb.connect()

    def tearDown(self) -> None:
        self.duck.close()

    def _run_duck(self, sql: str):
        return self.duck.execute(sql).fetchone()[0]

    def test_duckdb_string_literal_date_functions_execute_live(self) -> None:
        # Trigger SQLs: string-literal date/timestamp inputs across dialects previously
        # crashed DuckDB 2.0.1 with Binder Error: No function matches ...(STRING_LITERAL).
        cases: list[tuple[str, str, object]] = [
            ("snowflake", "SELECT YEAR('2024-04-15')", 2024),
            ("snowflake", "SELECT DAY('2024-04-15')", 15),
            ("spark", "SELECT HOUR('2024-04-15 10:20:30')", 10),
            ("spark", "SELECT MINUTE('2024-04-15 10:20:30')", 20),
            ("spark", "SELECT SECOND('2024-04-15 10:20:30')", 30),
            ("snowflake", "SELECT HOUR('10:20:30')", 10),
            ("snowflake", "SELECT HOUR('10:20:30+02:00')", 10),
            ("snowflake", "SELECT MINUTE('10:20:30-05:00')", 20),
            ("snowflake", "SELECT SECOND('10:20:30Z')", 30),
            ("snowflake", "SELECT EXTRACT(HOUR FROM '10:20:30+02:00')", 10),
            ("snowflake", "SELECT EXTRACT(NANOSECOND FROM '10:20:30')", 30000000000),
            ("snowflake", "SELECT EXTRACT(NANOSECOND FROM '10:20:30.123456')", 30123456000),
            ("snowflake", "SELECT EXTRACT(NANOSECOND FROM '10:20:30.123456+02:00')", 30123456000),
            (
                "snowflake",
                "SELECT EXTRACT(NANOSECOND FROM '2024-04-15 10:20:30.123456789')",
                123456789,
            ),
            (
                "snowflake",
                "SELECT EXTRACT(NANOSECOND FROM '2024-04-15 10:20:30.123456789+00:00')",
                123456789,
            ),
            (
                "snowflake",
                "SELECT EXTRACT(NANOSECOND FROM '2024-04-15 10:20:30.123456789Z')",
                123456789,
            ),
            ("mysql", "SELECT QUARTER('2024-04-15')", 2),
            ("spark", "SELECT QUARTER('2024-04-15')", 2),
            ("snowflake", "SELECT QUARTER('2024-04-15')", 2),
            ("snowflake", "SELECT DAYOFMONTH('2024-04-15')", 15),
            ("snowflake", "SELECT DAYOFWEEKISO('2024-04-15')", 1),
            ("presto", "SELECT DAY_OF_WEEK('2024-04-15')", 1),
            ("snowflake", "SELECT DAYOFWEEK('2024-04-15')", 1),
            ("snowflake", "SELECT DAYOFYEAR('2024-04-15')", 106),
            ("snowflake", "SELECT WEEKOFYEAR('2024-04-15')", 16),
            ("snowflake", "SELECT WEEK('2024-04-15')", 16),
            ("snowflake", "SELECT DAYNAME('2024-04-15')", "Mon"),
            ("snowflake", "SELECT MONTHNAME('2024-04-15')", "Apr"),
            ("duckdb", "SELECT DAYNAME('2024-04-15')", "Monday"),
            ("duckdb", "SELECT MONTHNAME('2024-04-15')", "April"),
            ("snowflake", "SELECT YEAROFWEEK('2024-04-15')", 2024),
            ("snowflake", "SELECT YEAROFWEEKISO('2024-04-15')", 2024),
            ("snowflake", "SELECT EXTRACT(YEAR FROM '2024-04-15')", 2024),
            ("snowflake", "SELECT EXTRACT(HOUR FROM '2024-04-15 10:20:30')", 10),
            ("snowflake", "SELECT EXTRACT(HOUR FROM '10:20:30')", 10),
            ("snowflake", "SELECT EXTRACT(WEEKISO FROM '2024-04-15')", 16),
            ("snowflake", "SELECT EXTRACT(EPOCH_SECOND FROM '2024-01-01 00:00:00')", 1704067200),
            (
                "snowflake",
                "SELECT DATE_TRUNC('MONTH', '2024-04-15')",
                datetime.date(2024, 4, 1),
            ),
            (
                "postgres",
                "SELECT DATE_TRUNC('MONTH', '2024-04-15 10:20:30')",
                datetime.datetime(2024, 4, 1, 0, 0, 0),
            ),
            (
                "snowflake",
                "SELECT DATE_TRUNC('WEEK', '2024-04-17')",
                datetime.date(2024, 4, 15),
            ),
            (
                "bigquery",
                "SELECT TIMESTAMP_TRUNC('2024-04-15 10:20:30', MONTH)",
                datetime.datetime(2024, 4, 1, 0, 0, 0),
            ),
            # Parenthesized string literal also casts cleanly
            ("mysql", "SELECT QUARTER(('2024-04-15'))", 2),
            ("snowflake", "SELECT EXTRACT(YEAR FROM ('2024-04-15'))", 2024),
        ]

        for src, sql, expected in cases:
            with self.subTest(src=src, sql=sql):
                duck_sql = sqlglot.transpile(sql, read=src, write="duckdb")[0]
                actual = self._run_duck(duck_sql)
                if type(expected) is datetime.date and isinstance(actual, datetime.datetime):
                    actual = actual.date()
                self.assertEqual(actual, expected, f"{src}: {sql} -> {duck_sql}")

    def test_timestamp_literal_preserves_time_component(self) -> None:
        # Timestamp string literal casts to TIMESTAMP (not DATE) so sub-day trunc/extract works
        trunc_hr = sqlglot.transpile(
            "SELECT DATE_TRUNC('HOUR', '2024-04-15 10:20:30')", read="postgres", write="duckdb"
        )[0]
        self.assertEqual(
            trunc_hr, "SELECT DATE_TRUNC('HOUR', CAST('2024-04-15 10:20:30' AS TIMESTAMP))"
        )
        self.assertEqual(self._run_duck(trunc_hr), datetime.datetime(2024, 4, 15, 10, 0, 0))

        ext_min = sqlglot.transpile(
            "SELECT EXTRACT(MINUTE FROM '2024-04-15 10:20:30')", read="snowflake", write="duckdb"
        )[0]
        self.assertEqual(
            ext_min, "SELECT EXTRACT(MINUTE FROM CAST('2024-04-15 10:20:30' AS TIMESTAMP))"
        )
        self.assertEqual(self._run_duck(ext_min), 20)

        # Z and UTC suffixes cast to TIMESTAMPTZ so TIMESTAMP_TRUNC(..., zone) matches +00:00
        utc_ref = self._run_duck(
            sqlglot.transpile(
                "SELECT TIMESTAMP_TRUNC('2024-04-15 10:20:30+00:00', DAY, 'America/New_York')",
                read="bigquery",
                write="duckdb",
            )[0]
        )
        for sql in (
            "SELECT TIMESTAMP_TRUNC('2024-04-15 10:20:30 UTC', DAY, 'America/New_York')",
            "SELECT TIMESTAMP_TRUNC('2024-04-15 10:20:30Z', DAY, 'America/New_York')",
        ):
            with self.subTest(sql=sql):
                duck_sql = sqlglot.transpile(sql, read="bigquery", write="duckdb")[0]
                self.assertIn("AS TIMESTAMPTZ)", duck_sql)
                self.assertEqual(self._run_duck(duck_sql), utc_ref)

    def test_columns_not_cast_and_null_and_malformed_and_immutability(self) -> None:
        # Column references must NOT be wrapped in CAST(...)
        self.assertEqual(
            sqlglot.transpile("SELECT QUARTER(d)", read="mysql", write="duckdb")[0],
            "SELECT QUARTER(d)",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT DAYOFWEEK(d)", read="snowflake", write="duckdb")[0],
            "SELECT DAYOFWEEK(d)",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT DATE_TRUNC('MONTH', d)", read="snowflake", write="duckdb")[0],
            "SELECT DATE_TRUNC('MONTH', d)",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT EXTRACT(YEAR FROM d)", read="snowflake", write="duckdb")[0],
            "SELECT EXTRACT(YEAR FROM d)",
        )

        # Conservative pin preserved: MONTH('2021-03-01') unchanged
        self.assertEqual(
            sqlglot.transpile("MONTH('2021-03-01')", read="duckdb", write="duckdb")[0],
            "MONTH('2021-03-01')",
        )

        # Nullable DATE column returns NULL cleanly in live DuckDB
        for sql in (
            "SELECT QUARTER(d) FROM (SELECT CAST(NULL AS DATE) AS d) AS t",
            "SELECT DAYNAME(d) FROM (SELECT CAST(NULL AS DATE) AS d) AS t",
            "SELECT DATE_TRUNC('MONTH', d) FROM (SELECT CAST(NULL AS DATE) AS d) AS t",
            "SELECT EXTRACT(YEAR FROM d) FROM (SELECT CAST(NULL AS DATE) AS d) AS t",
        ):
            self.assertIsNone(
                self._run_duck(sqlglot.transpile(sql, read="snowflake", write="duckdb")[0])
            )

        # Malformed AST nodes do not crash DuckDBGenerator
        for node in (
            exp.Year(),
            exp.Day(),
            exp.Hour(),
            exp.Minute(),
            exp.Second(),
            exp.Quarter(),
            exp.DayOfMonth(),
            exp.DayOfWeekIso(),
            exp.DayOfYear(),
            exp.WeekOfYear(),
            exp.Week(),
            exp.DayOfWeek(),
            exp.Dayname(),
            exp.Monthname(),
            exp.YearOfWeek(),
            exp.YearOfWeekIso(),
            exp.DateTrunc(),
            exp.TimestampTrunc(),
            exp.Extract(this=exp.var("YEAR")),
        ):
            self.assertIsInstance(node.sql("duckdb"), str)

        # copy=False AST & parent-pointer immutability
        for src, sql in (
            ("mysql", "SELECT QUARTER('2024-04-15')"),
            ("snowflake", "SELECT DAYOFWEEK('2024-04-15')"),
            ("snowflake", "SELECT DAYOFWEEKISO('2024-04-15')"),
            ("snowflake", "SELECT DAYNAME('2024-04-15')"),
            ("snowflake", "SELECT MONTHNAME('2024-04-15')"),
            ("snowflake", "SELECT YEAROFWEEK('2024-04-15')"),
            ("snowflake", "SELECT EXTRACT(YEAR FROM '2024-04-15')"),
            ("snowflake", "SELECT DATE_TRUNC('MONTH', '2024-04-15')"),
            ("postgres", "SELECT DATE_TRUNC('MONTH', '2024-04-15 10:20:30')"),
        ):
            tree = sqlglot.parse_one(sql, read=src)
            node = tree.expressions[0]
            before = repr(tree)
            tree.sql("duckdb", copy=False)
            self.assertEqual(repr(tree), before, f"AST mutated for {src}: {sql}")
            for key, child in node.args.items():
                if isinstance(child, exp.Expr):
                    self.assertIs(
                        child.parent,
                        node,
                        f"Parent pointer corrupted on {key} for {src}: {sql}",
                    )


if __name__ == "__main__":
    unittest.main()
