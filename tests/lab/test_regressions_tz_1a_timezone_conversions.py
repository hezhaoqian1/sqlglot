from __future__ import annotations

from datetime import datetime
import unittest

import duckdb

import sqlglot
from sqlglot import exp
from sqlglot.optimizer.annotate_types import annotate_types


class TestTz1aTimezoneConversions(unittest.TestCase):
    def setUp(self) -> None:
        self.duck = duckdb.connect()

    def tearDown(self) -> None:
        self.duck.close()

    def _eval_duck_in_tz(self, sql: str, session_tz: str):
        self.duck.execute(f"SET TimeZone = '{session_tz}'")
        row = self.duck.execute(sql).fetchone()
        assert row is not None
        return row[0]

    def test_spark_to_utc_timestamp_live_duckdb_all_session_tzs(self) -> None:
        # 2024-01-15 12:00:00 in America/New_York (EST = UTC-5) -> 2024-01-15 17:00:00 UTC.
        # Previously, TIMESTAMPTZ inputs emitted `CAST(... AS TIMESTAMPTZ) AT TIME ZONE 'America/New_York' AT TIME ZONE 'UTC'`,
        # which flipped the sign and returned 07:00:00 (off by 10 hours!).
        expected = datetime(2024, 1, 15, 17, 0, 0)
        queries = [
            "SELECT TO_UTC_TIMESTAMP('2024-01-15 12:00:00', 'America/New_York')",
            "SELECT TO_UTC_TIMESTAMP(TIMESTAMP '2024-01-15 12:00:00', 'America/New_York')",
            "SELECT TO_UTC_TIMESTAMP(CAST('2024-01-15 12:00:00' AS TIMESTAMP), 'America/New_York')",
            "SELECT TO_UTC_TIMESTAMP((TIMESTAMP '2024-01-15 12:00:00'), 'America/New_York')",
            "SELECT TO_UTC_TIMESTAMP(CAST('2024-01-15 12:00:00' AS TIMESTAMP_NTZ), 'America/New_York')",
        ]
        for sql in queries:
            tree = sqlglot.parse_one(sql, read="spark")
            duck_sql = tree.sql("duckdb")
            for session_tz in ("UTC", "Asia/Shanghai", "America/Los_Angeles"):
                with self.subTest(sql=sql, session_tz=session_tz):
                    val = self._eval_duck_in_tz(duck_sql, session_tz)
                    self.assertEqual(val.replace(tzinfo=None), expected, f"duckdb={duck_sql}")

        # Binary timestamp arithmetic inside FromTimeZone must be parenthesized before AT TIME ZONE.
        expr = exp.FromTimeZone(
            this=exp.Add(
                this=exp.cast(exp.Literal.string("2024-01-15 12:00:00"), exp.DType.TIMESTAMP),
                expression=exp.Interval(this=exp.Literal.number(1), unit=exp.var("HOUR")),
            ),
            zone=exp.Literal.string("America/New_York"),
        )
        duck_bin_sql = f"SELECT {expr.sql('duckdb')}"
        self.assertEqual(
            self._eval_duck_in_tz(duck_bin_sql, "UTC").replace(tzinfo=None),
            datetime(2024, 1, 15, 18, 0, 0),
        )
        self.assertEqual(
            expr.sql("postgres"),
            "(CAST('2024-01-15 12:00:00' AS TIMESTAMP) + INTERVAL '1 HOUR') AT TIME ZONE 'America/New_York' AT TIME ZONE 'UTC'",
        )

        # Annotated TIMESTAMPTZ column casts to naive TIMESTAMP in Postgres & DuckDB.
        col_tree = annotate_types(
            sqlglot.parse_one(
                "SELECT TO_UTC_TIMESTAMP(t.ts, 'America/New_York') FROM t", read="spark"
            ),
            schema={"t": {"ts": "TIMESTAMP"}},
            dialect="spark",
        )
        self.assertIn(
            "AS TIMESTAMP) AT TIME ZONE 'America/New_York' AT TIME ZONE 'UTC'",
            col_tree.sql("duckdb"),
        )
        self.assertIn(
            "AS TIMESTAMP) AT TIME ZONE 'America/New_York' AT TIME ZONE 'UTC'",
            col_tree.sql("postgres"),
        )

        # Postgres also casts TIMESTAMPTZ literal input to TIMESTAMP before AT TIME ZONE.
        self.assertEqual(
            sqlglot.transpile(
                "SELECT TO_UTC_TIMESTAMP(TIMESTAMP '2024-01-15 12:00:00', 'America/New_York')",
                read="spark",
                write="postgres",
            )[0],
            "SELECT CAST(CAST('2024-01-15 12:00:00' AS TIMESTAMPTZ) AS TIMESTAMP) AT TIME ZONE 'America/New_York' AT TIME ZONE 'UTC'",
        )

        # CURRENT_TIMESTAMP (TIMESTAMPTZ in DuckDB/Postgres/BigQuery) also casts to naive TIMESTAMP/DATETIME.
        ct_from = exp.FromTimeZone(
            this=exp.CurrentTimestamp(),
            zone=exp.Literal.string("America/New_York"),
        )
        self.assertEqual(
            ct_from.sql("duckdb"),
            "CAST(CURRENT_TIMESTAMP AS TIMESTAMP) AT TIME ZONE 'America/New_York' AT TIME ZONE 'UTC'",
        )
        self.assertEqual(
            ct_from.sql("postgres"),
            "CAST(CURRENT_TIMESTAMP AS TIMESTAMP) AT TIME ZONE 'America/New_York' AT TIME ZONE 'UTC'",
        )
        self.assertEqual(
            ct_from.sql("bigquery"),
            "DATETIME(TIMESTAMP(CAST(CURRENT_TIMESTAMP() AS DATETIME), 'America/New_York'), 'UTC')",
        )

        # TIMESTAMPLTZ behaves like TIMESTAMPTZ in DuckDB/Postgres/BigQuery.
        ltz_from = exp.FromTimeZone(
            this=exp.cast(exp.Literal.string("2024-01-15 12:00:00"), exp.DType.TIMESTAMPLTZ),
            zone=exp.Literal.string("America/New_York"),
        )
        self.assertEqual(
            self._eval_duck_in_tz(f"SELECT {ltz_from.sql('duckdb')}", "UTC").replace(tzinfo=None),
            expected,
        )
        self.assertEqual(
            ltz_from.sql("postgres"),
            "CAST(CAST('2024-01-15 12:00:00' AS TIMESTAMPLTZ) AS TIMESTAMP) AT TIME ZONE 'America/New_York' AT TIME ZONE 'UTC'",
        )
        self.assertEqual(
            ltz_from.sql("bigquery"),
            "DATETIME(TIMESTAMP(CAST(CAST('2024-01-15 12:00:00' AS TIMESTAMP) AS DATETIME), 'America/New_York'), 'UTC')",
        )

        # Binary zone expressions must be parenthesized before AT TIME ZONE in DuckDB & Postgres.
        concat_zone = exp.DPipe(
            this=exp.Literal.string("America/"), expression=exp.Literal.string("New_York")
        )
        ts_naive = exp.cast(exp.Literal.string("2024-01-15 12:00:00"), exp.DType.TIMESTAMP)
        for node, expected_dt in (
            (exp.FromTimeZone(this=ts_naive.copy(), zone=concat_zone.copy()), expected),
            (
                exp.AtTimeZone(this=ts_naive.copy(), zone=concat_zone.copy(), session_zone=True),
                datetime(2024, 1, 15, 7, 0, 0),
            ),
            (exp.AtTimeZone(this=ts_naive.copy(), zone=concat_zone.copy()), expected),
        ):
            with self.subTest(binary_zone=repr(node)):
                duck_q = f"SELECT {node.sql('duckdb')}"
                self.assertEqual(
                    self._eval_duck_in_tz(duck_q, "UTC").replace(tzinfo=None),
                    expected_dt,
                    f"duckdb={duck_q}",
                )
                self.assertIn("('America/' || 'New_York')", node.sql("postgres"))

        # NULL propagation.
        self.assertIsNone(
            self._eval_duck_in_tz(
                sqlglot.transpile(
                    "SELECT TO_UTC_TIMESTAMP(NULL, 'America/New_York')",
                    read="spark",
                    write="duckdb",
                )[0],
                "UTC",
            )
        )

    def test_spark_from_utc_timestamp_and_presto_session_zone_live_duckdb(self) -> None:
        # 2024-01-15 12:00:00 UTC -> 2024-01-15 07:00:00 America/New_York (EST = UTC-5).
        # Previously, naive TIMESTAMP emitted `CAST(... AS TIMESTAMP) AT TIME ZONE 'America/New_York'`,
        # which flipped the sign and returned 17:00:00 UTC (off by 10 hours!).
        expected = datetime(2024, 1, 15, 7, 0, 0)
        cases = [
            ("spark", "SELECT FROM_UTC_TIMESTAMP('2024-01-15 12:00:00', 'America/New_York')"),
            (
                "spark",
                "SELECT FROM_UTC_TIMESTAMP(CAST('2024-01-15 12:00:00' AS TIMESTAMP_NTZ), 'America/New_York')",
            ),
            ("presto", "SELECT TIMESTAMP '2024-01-15 12:00:00' AT TIME ZONE 'America/New_York'"),
            ("trino", "SELECT TIMESTAMP '2024-01-15 12:00:00' AT TIME ZONE 'America/New_York'"),
        ]
        for src, sql in cases:
            tree = sqlglot.parse_one(sql, read=src)
            duck_sql = tree.sql("duckdb")
            pg_sql = tree.sql("postgres")
            self.assertIn("AT TIME ZONE 'UTC' AT TIME ZONE 'America/New_York'", pg_sql)
            for session_tz in ("UTC", "Asia/Shanghai", "America/Los_Angeles"):
                with self.subTest(src=src, sql=sql, session_tz=session_tz):
                    val = self._eval_duck_in_tz(duck_sql, session_tz)
                    self.assertEqual(val.replace(tzinfo=None), expected, f"duckdb={duck_sql}")

        # Native Postgres/DuckDB naive `TIMESTAMP AT TIME ZONE` (session_zone=False) MUST keep its +5h semantics.
        pg_naive = sqlglot.parse_one(
            "SELECT TIMESTAMP '2024-01-15 12:00:00' AT TIME ZONE 'America/New_York'",
            read="postgres",
        )
        self.assertEqual(
            pg_naive.sql("duckdb"),
            "SELECT CAST('2024-01-15 12:00:00' AS TIMESTAMP) AT TIME ZONE 'America/New_York'",
        )
        self.assertEqual(
            self._eval_duck_in_tz(pg_naive.sql("duckdb"), "UTC").replace(tzinfo=None),
            datetime(2024, 1, 15, 17, 0, 0),
        )

    def test_mysql_from_timezone_and_convert_timezone(self) -> None:
        # FromTimeZone (Spark TO_UTC_TIMESTAMP) previously emitted invalid `AT TIME ZONE` in MySQL.
        self.assertEqual(
            sqlglot.transpile(
                "SELECT TO_UTC_TIMESTAMP('2024-01-15 12:00:00', 'America/New_York')",
                read="spark",
                write="mysql",
            )[0],
            "SELECT CONVERT_TZ(CAST('2024-01-15 12:00:00' AS DATETIME), 'America/New_York', 'UTC')",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT TO_UTC_TIMESTAMP(TIMESTAMP '2024-01-15 12:00:00', 'America/New_York')",
                read="spark",
                write="mysql",
            )[0],
            "SELECT CONVERT_TZ(TIMESTAMP('2024-01-15 12:00:00'), 'America/New_York', 'UTC')",
        )
        # 2-arg Snowflake CONVERT_TIMEZONE previously emitted invalid 2-arg CONVERT_TZ in MySQL.
        self.assertEqual(
            sqlglot.transpile(
                "SELECT CONVERT_TIMEZONE('America/New_York', TIMESTAMP_NTZ '2024-01-15 12:00:00')",
                read="snowflake",
                write="mysql",
            )[0],
            "SELECT CONVERT_TZ(CAST('2024-01-15 12:00:00' AS DATETIME), @@session.time_zone, 'America/New_York')",
        )
        # 3-arg CONVERT_TIMEZONE stays 3-arg CONVERT_TZ unchanged.
        self.assertEqual(
            sqlglot.transpile(
                "SELECT CONVERT_TIMEZONE('UTC', 'America/New_York', TIMESTAMP_NTZ '2024-01-15 12:00:00')",
                read="snowflake",
                write="mysql",
            )[0],
            "SELECT CONVERT_TZ(CAST('2024-01-15 12:00:00' AS DATETIME), 'UTC', 'America/New_York')",
        )

    def test_bigquery_timezone_conversions_valid_signatures(self) -> None:
        # 1. Spark TO_UTC_TIMESTAMP with TIMESTAMPTZ must cast to DATETIME before TIMESTAMP(..., zone).
        self.assertEqual(
            sqlglot.transpile(
                "SELECT TO_UTC_TIMESTAMP(TIMESTAMP '2024-01-15 12:00:00', 'America/New_York')",
                read="spark",
                write="bigquery",
            )[0],
            "SELECT DATETIME(TIMESTAMP(CAST(CAST('2024-01-15 12:00:00' AS TIMESTAMP) AS DATETIME), 'America/New_York'), 'UTC')",
        )
        # String input keeps existing single DATETIME cast.
        self.assertEqual(
            sqlglot.transpile(
                "SELECT TO_UTC_TIMESTAMP('2024-01-15 12:00:00', 'America/New_York')",
                read="spark",
                write="bigquery",
            )[0],
            "SELECT DATETIME(TIMESTAMP(CAST('2024-01-15 12:00:00' AS DATETIME), 'America/New_York'), 'UTC')",
        )
        # 2. 3-arg ConvertTimezone (Snowflake, Redshift, MySQL) emits valid DATETIME(TIMESTAMP(dt, src), tgt).
        self.assertEqual(
            sqlglot.transpile(
                "SELECT CONVERT_TIMEZONE('UTC', 'America/New_York', TIMESTAMP_NTZ '2024-01-15 12:00:00')",
                read="snowflake",
                write="bigquery",
            )[0],
            "SELECT DATETIME(TIMESTAMP(CAST('2024-01-15 12:00:00' AS DATETIME), 'UTC'), 'America/New_York')",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT CONVERT_TZ('2024-01-15 12:00:00', 'UTC', 'America/New_York')",
                read="mysql",
                write="bigquery",
            )[0],
            "SELECT DATETIME(TIMESTAMP('2024-01-15 12:00:00', 'UTC'), 'America/New_York')",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT CONVERT_TIMEZONE('America/New_York', TIMESTAMP '2024-01-15 12:00:00')",
                read="redshift",
                write="bigquery",
            )[0],
            "SELECT DATETIME(TIMESTAMP(CAST('2024-01-15 12:00:00' AS DATETIME), 'UTC'), 'America/New_York')",
        )
        # 2-arg ConvertTimezone (Snowflake) emits valid DATETIME(ts, tgt).
        self.assertEqual(
            sqlglot.transpile(
                "SELECT CONVERT_TIMEZONE('America/New_York', TIMESTAMP_NTZ '2024-01-15 12:00:00')",
                read="snowflake",
                write="bigquery",
            )[0],
            "SELECT DATETIME(CAST(CAST('2024-01-15 12:00:00' AS DATETIME) AS TIMESTAMP), 'America/New_York')",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT CONVERT_TIMEZONE('America/New_York', TIMESTAMP_TZ '2024-01-15 12:00:00+00')",
                read="snowflake",
                write="bigquery",
            )[0],
            "SELECT DATETIME(CAST('2024-01-15 12:00:00+00' AS TIMESTAMP), 'America/New_York')",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT CONVERT_TIMEZONE('America/New_York', '2024-08-06 09:10:00.000')",
                read="snowflake",
                write="bigquery",
            )[0],
            "SELECT DATETIME(CAST('2024-08-06 09:10:00.000' AS TIMESTAMP), 'America/New_York')",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT CONVERT_TIMEZONE('UTC', 'America/New_York', TIMESTAMP_LTZ '2024-01-15 12:00:00')",
                read="snowflake",
                write="bigquery",
            )[0],
            "SELECT DATETIME(TIMESTAMP(CAST(CAST('2024-01-15 12:00:00' AS TIMESTAMP) AS DATETIME), 'UTC'), 'America/New_York')",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT CONVERT_TIMEZONE('America/New_York', CURRENT_DATE())",
                read="snowflake",
                write="bigquery",
            )[0],
            "SELECT DATETIME(CAST(CURRENT_DATE AS TIMESTAMP), 'America/New_York')",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT CONVERT_TIMEZONE('America/New_York', CAST('2024-01-15 12:00:00' AS VARCHAR))",
                read="snowflake",
                write="bigquery",
            )[0],
            "SELECT DATETIME(CAST(CAST('2024-01-15 12:00:00' AS STRING) AS TIMESTAMP), 'America/New_York')",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT DATE '2024-01-15' AT TIME ZONE 'America/New_York'",
                read="postgres",
                write="bigquery",
            )[0],
            "SELECT TIMESTAMP(CAST('2024-01-15' AS DATE), 'America/New_York')",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT CURRENT_DATE AT TIME ZONE 'America/New_York'",
                read="postgres",
                write="bigquery",
            )[0],
            "SELECT TIMESTAMP(CURRENT_DATE, 'America/New_York')",
        )
        # 3. Naive Postgres/DuckDB `TIMESTAMP AT TIME ZONE tz` -> TIMESTAMP(dt, tz) (NOT DATETIME(DATETIME, tz)!).
        self.assertEqual(
            sqlglot.transpile(
                "SELECT TIMESTAMP '2024-01-15 12:00:00' AT TIME ZONE 'America/New_York'",
                read="postgres",
                write="bigquery",
            )[0],
            "SELECT TIMESTAMP(CAST('2024-01-15 12:00:00' AS DATETIME), 'America/New_York')",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT TIMESTAMP '2024-01-15 12:00:00' AT TIME ZONE 'America/New_York'",
                read="duckdb",
                write="bigquery",
            )[0],
            "SELECT TIMESTAMP(CAST('2024-01-15 12:00:00' AS DATETIME), 'America/New_York')",
        )
        # Spark FROM_UTC_TIMESTAMP('2024-01-15 12:00:00', tz) has session_zone=True -> casts DATETIME to TIMESTAMP first.
        self.assertEqual(
            sqlglot.transpile(
                "SELECT FROM_UTC_TIMESTAMP('2024-01-15 12:00:00', 'America/New_York')",
                read="spark",
                write="bigquery",
            )[0],
            "SELECT TIMESTAMP(DATETIME(CAST(CAST('2024-01-15 12:00:00' AS DATETIME) AS TIMESTAMP), 'America/New_York'))",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT FROM_UTC_TIMESTAMP(TIMESTAMP '2024-01-15 12:00:00', 'America/New_York')",
                read="spark",
                write="bigquery",
            )[0],
            "SELECT TIMESTAMP(DATETIME(CAST('2024-01-15 12:00:00' AS TIMESTAMP), 'America/New_York'))",
        )

    def test_spark_over_arity_and_copy_false_non_mutation(self) -> None:
        # Over-arity Spark FROM_UTC_TIMESTAMP / TO_UTC_TIMESTAMP fall back to Anonymous without dropping args.
        self.assertEqual(
            sqlglot.transpile("SELECT TO_UTC_TIMESTAMP(a, b, c)", read="spark", write="spark")[0],
            "SELECT TO_UTC_TIMESTAMP(a, b, c)",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT FROM_UTC_TIMESTAMP(a, b, c)", read="spark", write="spark")[0],
            "SELECT FROM_UTC_TIMESTAMP(a, b, c)",
        )

        # copy=False must never mutate AST or parent pointers across targets.
        for src, sql in [
            (
                "spark",
                "SELECT TO_UTC_TIMESTAMP(TIMESTAMP '2024-01-15 12:00:00', 'America/New_York')",
            ),
            ("spark", "SELECT FROM_UTC_TIMESTAMP('2024-01-15 12:00:00', 'America/New_York')"),
            (
                "snowflake",
                "SELECT CONVERT_TIMEZONE('UTC', 'America/New_York', TIMESTAMP_NTZ '2024-01-15 12:00:00')",
            ),
            (
                "snowflake",
                "SELECT CONVERT_TIMEZONE('America/New_York', TIMESTAMP_NTZ '2024-01-15 12:00:00')",
            ),
            ("postgres", "SELECT TIMESTAMP '2024-01-15 12:00:00' AT TIME ZONE 'America/New_York'"),
        ]:
            tree = sqlglot.parse_one(sql, read=src)
            before = repr(tree)
            for tgt in ("duckdb", "postgres", "bigquery", "mysql", "snowflake", "spark"):
                with self.subTest(src=src, tgt=tgt, sql=sql):
                    first = tree.sql(dialect=tgt, copy=False)
                    second = tree.sql(dialect=tgt, copy=False)
                    self.assertEqual(first, second)
                    self.assertEqual(repr(tree), before)
                    for child in tree.walk():
                        if child is not tree:
                            self.assertIsNotNone(child.parent)

        # Malformed AST nodes must not crash.
        for node in (
            exp.FromTimeZone(this=None, zone=None),
            exp.AtTimeZone(this=None, zone=None, session_zone=True),
            exp.ConvertTimezone(source_tz=None, target_tz=None, timestamp=None),
        ):
            for tgt in ("duckdb", "postgres", "bigquery", "mysql"):
                with self.subTest(node=repr(node), tgt=tgt):
                    self.assertIsInstance(node.sql(dialect=tgt), str)


if __name__ == "__main__":
    unittest.main()
