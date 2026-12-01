from __future__ import annotations

import datetime
import unittest

import duckdb

import sqlglot
from sqlglot import exp
from sqlglot.optimizer import optimize


class TestRegressionsDT13aTzPrecedenceLastday(unittest.TestCase):
    def setUp(self) -> None:
        self.duck = duckdb.connect()

    def tearDown(self) -> None:
        self.duck.close()

    def _eval_duck(self, sql: str) -> object:
        return self.duck.execute(sql).fetchone()[0]

    def test_1_duckdb_unwrap_naive_timestamptz_paren_and_zone(self) -> None:
        # 1a. Parenthesized naive TIMESTAMPTZ literal (outer or inner parens) in BigQuery
        # DATE(ts, tz) must unwrap cleanly and stay invariant across all session timezones.
        queries = (
            "SELECT DATE(TIMESTAMP '2024-01-01 02:00:00', 'America/New_York')",
            "SELECT DATE((TIMESTAMP '2024-01-01 02:00:00'), 'America/New_York')",
            "SELECT DATE(CAST(('2024-01-01 02:00:00') AS TIMESTAMP), 'America/New_York')",
            "SELECT DATE(('2024-01-01 02:00:00'), 'America/New_York')",
        )
        # 1b. TIMESTAMP('2024-01-01 23:00:00', 'America/New_York') already has a zone (= 2024-01-02
        # 04:00 UTC) -> must NOT be mistaken for a naive UTC literal!
        zoned_ts = exp.Date(
            this=exp.Timestamp(
                this=exp.Literal.string("2024-01-01 23:00:00"),
                zone=exp.Literal.string("America/New_York"),
                with_tz=True,
            ),
            zone=exp.Literal.string("UTC"),
        )
        zoned_sql = zoned_ts.sql("duckdb")
        self.assertNotIn("CAST('2024-01-01 23:00:00' AS TIMESTAMP) AT TIME ZONE 'UTC'", zoned_sql)

        for tz in ("UTC", "Asia/Shanghai", "America/New_York", "Pacific/Auckland"):
            self.duck.execute(f"SET TimeZone = '{tz}'")
            for q in queries:
                with self.subTest(tz=tz, q=q):
                    duck_sql = sqlglot.transpile(q, read="bigquery", write="duckdb")[0]
                    self.assertEqual(
                        self._eval_duck(duck_sql), datetime.date(2023, 12, 31), duck_sql
                    )
            with self.subTest(tz=tz, zoned=True):
                self.assertEqual(
                    self._eval_duck(f"SELECT {zoned_sql}"), datetime.date(2024, 1, 2), zoned_sql
                )

    def test_2_duckdb_project_to_wall_time_preserves_string_column_offset_under_optimize(
        self,
    ) -> None:
        # An annotated STRING column holding '2024-01-01 23:30:00-05:00' (= 2024-01-02 04:30 UTC)
        # must preserve its explicit -05:00 offset under optimize() instead of casting to naive TIMESTAMP!
        tree = optimize(
            sqlglot.parse_one("SELECT DATE(s, 'UTC') FROM t", read="bigquery"),
            schema={"t": {"s": "STRING"}},
            dialect="bigquery",
        )
        duck_sql = tree.sql("duckdb")
        self.assertIn("AS TIMESTAMPTZ)", duck_sql)
        self.assertNotIn("AS TIMESTAMP) AT TIME ZONE 'UTC'", duck_sql)
        self.duck.execute(
            "CREATE TEMP TABLE t (s VARCHAR); INSERT INTO t VALUES ('2024-01-01 23:30:00-05:00')"
        )
        self.assertEqual(self._eval_duck(duck_sql), datetime.date(2024, 1, 2))

    def test_3_duckdb_is_explicit_timestamptz_through_conditionals(self) -> None:
        # COALESCE / IF / CASE / NULLIF wrapping TIMESTAMPTZ must be recognized as TIMESTAMPTZ
        # when transpiling BigQuery 1-arg DATE(expr) to DuckDB (converting to UTC wall date!),
        # including when an untyped column branch is present.
        self.duck.execute("SET TimeZone = 'Asia/Shanghai'")
        self.duck.execute(
            "CREATE TEMP TABLE tz_tbl (col TIMESTAMPTZ); INSERT INTO tz_tbl VALUES (NULL)"
        )
        for sql in (
            "SELECT DATE(COALESCE(CAST(NULL AS TIMESTAMP), TIMESTAMP '2024-01-01 20:00:00+00:00'))",
            "SELECT DATE(IF(TRUE, TIMESTAMP '2024-01-01 20:00:00+00:00', TIMESTAMP '2024-01-02 20:00:00+00:00'))",
            "SELECT DATE(CASE WHEN TRUE THEN TIMESTAMP '2024-01-01 20:00:00+00:00' END)",
            "SELECT DATE(NULLIF(TIMESTAMP '2024-01-01 20:00:00+00:00', TIMESTAMP '2020-01-01 00:00:00+00:00'))",
            "SELECT DATE(COALESCE(col, TIMESTAMP '2024-01-01 20:00:00+00:00')) FROM tz_tbl",
            "SELECT DATE(IF(col IS NOT NULL, col, TIMESTAMP '2024-01-01 20:00:00+00:00')) FROM tz_tbl",
            "SELECT DATE(CASE WHEN col IS NOT NULL THEN col ELSE TIMESTAMP '2024-01-01 20:00:00+00:00' END) FROM tz_tbl",
            "SELECT DATE(NULLIF(TIMESTAMP '2024-01-01 20:00:00+00:00', col)) FROM tz_tbl",
        ):
            with self.subTest(sql=sql):
                duck_sql = sqlglot.transpile(sql, read="bigquery", write="duckdb")[0]
                self.assertIn("AT TIME ZONE 'UTC'", duck_sql)
                # In UTC it's 2024-01-01 (in Asia/Shanghai +08:00 it would wrongly be 2024-01-02!)
                self.assertEqual(self._eval_duck(duck_sql), datetime.date(2024, 1, 1), duck_sql)

    def test_4_weekstart_trunc_contextual_parens_and_binary_zone_duckdb_and_postgres(self) -> None:
        # 4a. Unshifted DateAdd/DateSub from WeekStart must be parenthesized inside Binary/AtTimeZone
        # so `TIMESTAMP_TRUNC(ts, WEEK(SUNDAY)) AT TIME ZONE 'UTC'` doesn't bind AT TIME ZONE only
        # to `INTERVAL '1' DAY`!
        # Build explicit AtTimeZone(TimestampTrunc(..., WeekStart(SUNDAY)), 'UTC')
        expr_at_tz = exp.AtTimeZone(
            this=exp.TimestampTrunc(
                this=exp.cast(exp.Literal.string("2024-04-17 10:00:00"), exp.DType.TIMESTAMP),
                unit=exp.WeekStart(this=exp.var("SUNDAY")),
            ),
            zone=exp.Literal.string("UTC"),
        )
        for dialect in ("duckdb", "postgres"):
            with self.subTest(at_tz_dialect=dialect):
                out = expr_at_tz.sql(dialect)
                self.assertIn(") AT TIME ZONE 'UTC'", out)
        # Live DuckDB execution succeeds and evaluates Sunday 2024-04-14 00:00:00 UTC!
        res = self._eval_duck(f"SELECT {expr_at_tz.sql('duckdb')}")
        self.assertIsNotNone(res)

        # Binary parent (e.g., `... - TIMESTAMP_TRUNC(ts, WEEK(TUESDAY))` — subtraction precedence!)
        expr_sub = exp.Sub(
            this=exp.cast(exp.Literal.string("2024-04-17 00:00:00"), exp.DType.TIMESTAMP),
            expression=exp.TimestampTrunc(
                this=exp.cast(exp.Literal.string("2024-04-17 00:00:00"), exp.DType.TIMESTAMP),
                unit=exp.WeekStart(this=exp.var("TUESDAY")),
            ),
        )
        # 2024-04-17 (Wed) truncated to WEEK(TUESDAY) is 2024-04-16 (Tue), diff = 1 day!
        # Without parens: `ts - DATE_TRUNC('WEEK', ...) + INTERVAL 1 DAY` would wrongly add 1 day (2 days)!
        duck_sub = f"SELECT {expr_sub.sql('duckdb')}"
        self.assertEqual(self._eval_duck(duck_sub), datetime.timedelta(days=1), duck_sub)
        pg_sub = expr_sub.sql("postgres")
        self.assertIn("- (DATE_TRUNC(", pg_sub)

        # DatetimeTrunc contextual parens in DuckDB (Sub and AtTimeZone)
        expr_dt_sub = exp.Sub(
            this=exp.cast(exp.Literal.string("2024-04-17 00:00:00"), exp.DType.DATETIME),
            expression=exp.DatetimeTrunc(
                this=exp.cast(exp.Literal.string("2024-04-17 00:00:00"), exp.DType.DATETIME),
                unit=exp.WeekStart(this=exp.var("TUESDAY")),
            ),
        )
        duck_dt_sub = f"SELECT {expr_dt_sub.sql('duckdb')}"
        self.assertIn("- (DATE_TRUNC(", duck_dt_sub)
        self.assertEqual(self._eval_duck(duck_dt_sub), datetime.timedelta(days=1), duck_dt_sub)

        expr_dt_at_tz = exp.AtTimeZone(
            this=exp.DatetimeTrunc(
                this=exp.cast(exp.Literal.string("2024-04-17 10:00:00"), exp.DType.DATETIME),
                unit=exp.WeekStart(this=exp.var("SUNDAY")),
            ),
            zone=exp.Literal.string("UTC"),
        )
        duck_dt_at_tz = expr_dt_at_tz.sql("duckdb")
        self.assertIn(") AT TIME ZONE 'UTC'", duck_dt_at_tz)
        self.assertIsNotNone(self._eval_duck(f"SELECT {duck_dt_at_tz}"))

        # 4b. Binary `zone` expression (e.g. `'America/' || 'New_York'`) parenthesized before AT TIME ZONE
        expr_bin_zone = exp.TimestampTrunc(
            this=exp.cast(exp.Literal.string("2024-04-17 10:00:00+00:00"), exp.DType.TIMESTAMPTZ),
            unit=exp.WeekStart(this=exp.var("SUNDAY")),
            zone=exp.DPipe(
                this=exp.Literal.string("America/"), expression=exp.Literal.string("New_York")
            ),
        )
        for dialect in ("duckdb", "postgres"):
            with self.subTest(bin_zone_dialect=dialect):
                out = expr_bin_zone.sql(dialect)
                self.assertIn("AT TIME ZONE ('America/' || 'New_York')", out)
        self.assertIsNotNone(self._eval_duck(f"SELECT {expr_bin_zone.sql('duckdb')}"))

    def test_5_last_day_null_duckdb_tsql_and_exasol_timestamp_trunc(self) -> None:
        # 5a. DuckDB LAST_DAY on NULL, typed NULL, and constant-folding NULL expressions must return NULL live
        for src, null_expr, units in (
            ("snowflake", "NULL", ("MONTH", "YEAR", "QUARTER", "WEEK")),
            ("snowflake", "(NULL)", ("MONTH", "YEAR", "QUARTER", "WEEK")),
            ("snowflake", "CAST(NULL AS DATE)", ("MONTH", "YEAR", "QUARTER", "WEEK")),
            ("snowflake", "CAST(NULL AS TIMESTAMP)", ("MONTH", "YEAR", "QUARTER", "WEEK")),
            ("snowflake", "TRY_CAST(NULL AS DATE)", ("MONTH", "YEAR", "QUARTER", "WEEK")),
            ("snowflake", "TRY_CAST('not-a-date' AS DATE)", ("YEAR", "QUARTER", "WEEK")),
            ("snowflake", "(CAST(NULL AS DATE))", ("YEAR", "QUARTER")),
            ("snowflake", "CAST(CAST(NULL AS TIMESTAMP) AS DATE)", ("YEAR", "QUARTER")),
            ("snowflake", "COALESCE(NULL, CAST(NULL AS DATE))", ("YEAR", "QUARTER")),
            ("snowflake", "NULLIF(DATE '2024-04-15', DATE '2024-04-15')", ("YEAR", "QUARTER")),
            ("snowflake", "CASE WHEN FALSE THEN DATE '2024-04-15' END", ("YEAR", "QUARTER")),
            ("bigquery", "IF(FALSE, DATE '2024-04-15', NULL)", ("YEAR", "QUARTER", "WEEK(SUNDAY)")),
            ("snowflake", "CAST(NULL AS DATE) + INTERVAL '1' DAY", ("YEAR", "QUARTER")),
            ("snowflake", "DATE_TRUNC('MONTH', CAST(NULL AS DATE))", ("YEAR", "QUARTER")),
            ("bigquery", "NULL", ("WEEK(SUNDAY)",)),
            ("bigquery", "CAST(NULL AS DATE)", ("WEEK(SUNDAY)",)),
        ):
            for unit in units:
                with self.subTest(duck_lastday_src=src, null_expr=null_expr, unit=unit):
                    duck_sql = sqlglot.transpile(
                        f"SELECT LAST_DAY({null_expr}, {unit})", read=src, write="duckdb"
                    )[0]
                    self.assertIsNone(self._eval_duck(duck_sql), duck_sql)

        # 5b. T-SQL LAST_DAY(NULL / '2024-04-15', YEAR/QUARTER/WEEK) casts NULL and string literals to DATE
        for arg in ("NULL", "'2024-04-15'"):
            for unit in ("YEAR", "QUARTER", "WEEK"):
                with self.subTest(tsql_lastday_arg=arg, unit=unit):
                    tsql_sql = sqlglot.transpile(
                        f"SELECT LAST_DAY({arg}, {unit})", read="snowflake", write="tsql"
                    )[0]
                    self.assertIn(f"CAST({arg} AS DATE)", tsql_sql)

        # 5c. Exasol exp.DateTrunc on TIMESTAMP cast or timestamp string must emit TIMESTAMP '...',
        # while plain DATE inputs stay DATE '...'.
        for src, sql, expected in (
            (
                "bigquery",
                "SELECT DATE_TRUNC(TIMESTAMP '2024-04-15 10:20:30', DAY)",
                "SELECT DATE_TRUNC('DAY', TIMESTAMP '2024-04-15 10:20:30')",
            ),
            (
                "bigquery",
                "SELECT DATE_TRUNC('2024-04-15 10:20:30', DAY)",
                "SELECT DATE_TRUNC('DAY', TIMESTAMP '2024-04-15 10:20:30')",
            ),
            (
                "exasol",
                "SELECT TRUNC(TIMESTAMP '2024-04-15 10:20:30', 'MONTH')",
                "SELECT DATE_TRUNC('MONTH', TIMESTAMP '2024-04-15 10:20:30')",
            ),
            (
                "bigquery",
                "SELECT DATE_TRUNC(DATE '2024-04-15', MONTH)",
                "SELECT DATE_TRUNC('MONTH', DATE '2024-04-15')",
            ),
            (
                "bigquery",
                "SELECT DATE_TRUNC('2024-04-15', MONTH)",
                "SELECT DATE_TRUNC('MONTH', DATE '2024-04-15')",
            ),
        ):
            with self.subTest(exasol_src=src, sql=sql):
                tree = sqlglot.parse_one(sql, read=src)
                self.assertIsInstance(tree.expressions[0], exp.DateTrunc)
                self.assertEqual(tree.sql("exasol"), expected)


if __name__ == "__main__":
    unittest.main()
