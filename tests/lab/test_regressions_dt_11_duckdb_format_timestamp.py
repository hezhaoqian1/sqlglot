import datetime
import unittest

import duckdb

from sqlglot import ErrorLevel, exp, parse_one
from sqlglot.optimizer.annotate_types import annotate_types


class TestDT11DuckDBFormatTimestamp(unittest.TestCase):
    def test_bigquery_format_timestamp_session_tz_invariance_live_duckdb(self):
        cases = [
            (
                'SELECT FORMAT_TIMESTAMP("%b-%d-%Y", TIMESTAMP "2050-12-25 15:30:55+00")',
                "Dec-25-2050",
            ),
            (
                'SELECT FORMAT_TIMESTAMP("%b-%d-%Y %H:%M:%S", TIMESTAMP "2050-12-25 15:30:55+00")',
                "Dec-25-2050 15:30:55",
            ),
            (
                'SELECT FORMAT_TIMESTAMP("%b-%d-%Y", TIMESTAMP "2050-12-25 20:30:55+00")',
                "Dec-25-2050",
            ),
            (
                "SELECT FORMAT_TIMESTAMP('%Y-%m-%d %H:%M:%S', TIMESTAMP '2024-03-05 14:09:07 UTC', 'America/New_York')",
                "2024-03-05 09:09:07",
            ),
            (
                "SELECT FORMAT_TIMESTAMP('%Y-%m-%d %H:%M:%S', TIMESTAMP '2024-03-05 14:09:07', 'America/New_York')",
                "2024-03-05 09:09:07",
            ),
            (
                "SELECT FORMAT_TIMESTAMP('%Y-%m-%d %H:%M:%S', TIMESTAMP '2024-03-05 14:09:07')",
                "2024-03-05 14:09:07",
            ),
            (
                "SELECT FORMAT_TIMESTAMP('%Y-%m-%d %H:%M:%S', TIMESTAMP_SECONDS(1704074400))",
                "2024-01-01 02:00:00",
            ),
            (
                "SELECT FORMAT_TIMESTAMP('%Y-%m-%d %H:%M:%S', TIMESTAMP_SECONDS(1704074400), 'America/New_York')",
                "2023-12-31 21:00:00",
            ),
            (
                "SELECT FORMAT_TIMESTAMP('%Y-%m-%d %H:%M:%S', TIMESTAMP_MILLIS(1704074400000))",
                "2024-01-01 02:00:00",
            ),
            (
                "SELECT FORMAT_TIMESTAMP('%Y-%m-%d %H:%M:%S', TIMESTAMP_MILLIS(1704074400000), 'America/New_York')",
                "2023-12-31 21:00:00",
            ),
            (
                "SELECT FORMAT_TIMESTAMP('%Y-%m-%d %H:%M:%S', TIMESTAMP_MICROS(1704074400000000))",
                "2024-01-01 02:00:00",
            ),
            (
                "SELECT FORMAT_TIMESTAMP('%Y-%m-%d %H:%M:%S', TIMESTAMP_MICROS(1704074400000000), 'America/New_York')",
                "2023-12-31 21:00:00",
            ),
            (
                "SELECT FORMAT_TIMESTAMP('%Y-%m-%d %H:%M:%S', TIMESTAMP_TRUNC(TIMESTAMP '2024-03-05 14:09:07 UTC', HOUR))",
                "2024-03-05 14:00:00",
            ),
            (
                "SELECT FORMAT_TIMESTAMP('%Y-%m-%d %H:%M:%S', TIMESTAMP_TRUNC(TIMESTAMP '2024-03-05 14:09:07 UTC', DAY, 'America/New_York'))",
                "2024-03-05 05:00:00",
            ),
            (
                "SELECT FORMAT_TIMESTAMP('%Y-%m-%d %H:%M:%S', TIMESTAMP_TRUNC(TIMESTAMP '2024-03-05 14:09:07 UTC', WEEK(SUNDAY), 'UTC'))",
                "2024-03-03 00:00:00",
            ),
            (
                "SELECT FORMAT_TIMESTAMP('%Y-%m-%d %H:%M:%S', TIMESTAMP_TRUNC(TIMESTAMP '2024-03-05 14:09:07 UTC', WEEK(SUNDAY), 'UTC'), 'America/New_York')",
                "2024-03-02 19:00:00",
            ),
            (
                "SELECT DATE(TIMESTAMP_TRUNC(TIMESTAMP '2024-03-05 14:09:07 UTC', WEEK(SUNDAY), 'UTC'))",
                datetime.date(2024, 3, 3),
            ),
            (
                "SELECT FORMAT_TIMESTAMP('%Y-%m-%d %H:%M:%S', TIMESTAMP_ADD(TIMESTAMP '2024-03-05 13:09:07 UTC', INTERVAL 1 HOUR))",
                "2024-03-05 14:09:07",
            ),
            (
                "SELECT FORMAT_TIMESTAMP('%Y-%m-%d %H:%M:%S', TIMESTAMP_ADD(TIMESTAMP '2024-03-05 13:09:07 UTC', INTERVAL 1 HOUR), 'America/New_York')",
                "2024-03-05 09:09:07",
            ),
            (
                "SELECT FORMAT_TIMESTAMP('%Y-%m-%d %H:%M:%S', TIMESTAMP '2024-03-05 13:09:07 UTC' + INTERVAL 1 HOUR)",
                "2024-03-05 14:09:07",
            ),
            (
                "SELECT FORMAT_TIMESTAMP('%Y-%m-%d %H:%M:%S', TIMESTAMP '2024-03-05 14:09:07 UTC', 'America/' || 'New_York')",
                "2024-03-05 09:09:07",
            ),
            (
                "SELECT FORMAT_TIMESTAMP('%Y-%m-%d %H:%M:%S', SAFE_CAST('2024-99-99' AS TIMESTAMP))",
                None,
            ),
            (
                "SELECT FORMAT_TIMESTAMP('%Y-%m-%d %H:%M:%S', SAFE_CAST('2024-99-99' AS TIMESTAMP), 'America/New_York')",
                None,
            ),
            (
                "SELECT FORMAT_TIMESTAMP('%Y-%m-%d %H:%M:%S', ts, 'America/New_York') FROM (SELECT TIMESTAMP '2024-03-05 14:09:07 UTC' AS ts) AS t",
                "2024-03-05 09:09:07",
            ),
        ]

        dcon = duckdb.connect()
        try:
            for bq_sql, expected in cases:
                duck_sql = parse_one(bq_sql, read="bigquery").sql(
                    "duckdb", unsupported_level=ErrorLevel.RAISE
                )
                for tz in ("UTC", "Asia/Shanghai", "America/New_York"):
                    with self.subTest(bq_sql=bq_sql, tz=tz):
                        dcon.execute(f"SET TimeZone = '{tz}'")
                        self.assertEqual(
                            dcon.execute(duck_sql).fetchone(),
                            (expected,),
                            msg=f"tz={tz} duck_sql={duck_sql}",
                        )

            # Unzoned TIMESTAMP_TRUNC(..., WEEK(SUNDAY)) emits trailing + INTERVAL '-1' DAY;
            # wrapping in AT TIME ZONE must parenthesize to avoid Binder Error (no timezone(VARCHAR, INTERVAL))
            dcon.execute("SET TimeZone = 'UTC'")
            for bq_sql, expected in (
                (
                    "SELECT FORMAT_TIMESTAMP('%Y-%m-%d %H:%M:%S', TIMESTAMP_TRUNC(TIMESTAMP '2024-03-05 14:09:07 UTC', WEEK(SUNDAY)))",
                    "2024-03-03 00:00:00",
                ),
                (
                    "SELECT FORMAT_TIMESTAMP('%Y-%m-%d %H:%M:%S', TIMESTAMP_TRUNC(TIMESTAMP '2024-03-05 14:09:07 UTC', WEEK(SUNDAY)), 'America/New_York')",
                    "2024-03-02 19:00:00",
                ),
                (
                    "SELECT DATE(TIMESTAMP_TRUNC(TIMESTAMP '2024-03-05 14:09:07 UTC', WEEK(SUNDAY)))",
                    datetime.date(2024, 3, 3),
                ),
            ):
                duck_sql = parse_one(bq_sql, read="bigquery").sql(
                    "duckdb", unsupported_level=ErrorLevel.RAISE
                )
                self.assertEqual(dcon.execute(duck_sql).fetchone(), (expected,), msg=duck_sql)

            # Annotated TIMESTAMPTZ column works for both 2-arg (UTC) and 3-arg (explicit tz)
            dcon.execute(
                "CREATE TABLE t_fmt AS SELECT TIMESTAMPTZ '2024-03-05 14:09:07+00' AS ts_tz"
            )
            for bq_sql, expected in (
                (
                    "SELECT FORMAT_TIMESTAMP('%Y-%m-%d %H:%M:%S', t_fmt.ts_tz) FROM t_fmt",
                    "2024-03-05 14:09:07",
                ),
                (
                    "SELECT FORMAT_TIMESTAMP('%Y-%m-%d %H:%M:%S', t_fmt.ts_tz, 'America/New_York') FROM t_fmt",
                    "2024-03-05 09:09:07",
                ),
            ):
                tree = parse_one(bq_sql, read="bigquery")
                annotated = annotate_types(
                    tree, schema={"t_fmt": {"ts_tz": "TIMESTAMPTZ"}}, dialect="duckdb"
                )
                duck_sql = annotated.sql("duckdb", unsupported_level=ErrorLevel.RAISE)
                for tz in ("UTC", "Asia/Shanghai", "America/New_York"):
                    with self.subTest(annotated_sql=bq_sql, tz=tz):
                        dcon.execute(f"SET TimeZone = '{tz}'")
                        self.assertEqual(
                            dcon.execute(duck_sql).fetchone(),
                            (expected,),
                            msg=f"tz={tz} duck_sql={duck_sql}",
                        )
        finally:
            dcon.close()

        # Malformed 0-arg and copy=False AST immutability
        self.assertIsInstance(exp.select(exp.TimeToStr()).sql("duckdb"), str)
        for sql in (
            'SELECT FORMAT_TIMESTAMP("%b-%d-%Y", TIMESTAMP "2050-12-25 15:30:55+00")',
            "SELECT FORMAT_TIMESTAMP('%Y-%m-%d %H:%M:%S', TIMESTAMP '2024-03-05 14:09:07 UTC', 'America/New_York')",
        ):
            t = parse_one(sql, read="bigquery")
            before = repr(t)
            first = t.sql("duckdb", copy=False)
            second = t.sql("duckdb", copy=False)
            self.assertEqual(first, second)
            self.assertEqual(repr(t), before)


if __name__ == "__main__":
    unittest.main()
