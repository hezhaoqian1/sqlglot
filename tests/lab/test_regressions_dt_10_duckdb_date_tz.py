import datetime
import unittest

import duckdb

from sqlglot import ErrorLevel, exp, parse_one
from sqlglot.optimizer.annotate_types import annotate_types


class TestDT10DuckDBDateTimezone(unittest.TestCase):
    def test_bigquery_date_session_tz_invariance_live_duckdb(self):
        cases = [
            (
                "SELECT DATE(TIMESTAMP '2016-12-25', 'America/Los_Angeles')",
                datetime.date(2016, 12, 24),
            ),
            (
                "SELECT DATE(TIMESTAMP '2016-12-25', 'Europe/London')",
                datetime.date(2016, 12, 25),
            ),
            (
                "SELECT DATE(TIMESTAMP '2016-12-25 04:00:00', 'America/Los_Angeles')",
                datetime.date(2016, 12, 24),
            ),
            (
                "SELECT DATE(TIMESTAMP '2016-12-25 00:00:00 UTC', 'America/Los_Angeles')",
                datetime.date(2016, 12, 24),
            ),
            (
                "SELECT DATE(TIMESTAMP '2024-01-01 02:00:00 UTC', 'America/New_York')",
                datetime.date(2023, 12, 31),
            ),
            (
                "SELECT DATE(TIMESTAMP '2024-01-01 02:00:00 UTC')",
                datetime.date(2024, 1, 1),
            ),
            (
                "SELECT DATE(TIMESTAMP '2024-01-01 20:00:00 UTC')",
                datetime.date(2024, 1, 1),
            ),
            (
                "SELECT DATE(TIMESTAMP '2016-12-25')",
                datetime.date(2016, 12, 25),
            ),
            (
                "SELECT DATE(ts, 'America/New_York') FROM (SELECT TIMESTAMP '2024-01-01 02:00:00 UTC' AS ts) AS t",
                datetime.date(2023, 12, 31),
            ),
            (
                "SELECT DATE(TIMESTAMP_SECONDS(1704074400), 'America/New_York')",
                datetime.date(2023, 12, 31),
            ),
            (
                "SELECT DATE(TIMESTAMP '2024-01-01 01:00:00 UTC' + INTERVAL 1 HOUR, 'America/New_York')",
                datetime.date(2023, 12, 31),
            ),
            (
                "SELECT DATE(TIMESTAMP_ADD(TIMESTAMP '2024-01-01 01:00:00 UTC', INTERVAL 1 HOUR), 'America/New_York')",
                datetime.date(2023, 12, 31),
            ),
            (
                "SELECT DATE(TIMESTAMP_SUB(TIMESTAMP '2024-01-01 03:00:00 UTC', INTERVAL 1 HOUR), 'America/New_York')",
                datetime.date(2023, 12, 31),
            ),
            (
                "SELECT DATE(TIMESTAMP_ADD(TIMESTAMP '2024-01-01 01:00:00 UTC', INTERVAL 1 HOUR))",
                datetime.date(2024, 1, 1),
            ),
            (
                "SELECT DATE(SAFE_CAST('2016-12-25' AS TIMESTAMP), 'America/Los_Angeles')",
                datetime.date(2016, 12, 24),
            ),
            (
                "SELECT DATE(SAFE_CAST('2016-99-99' AS TIMESTAMP), 'America/Los_Angeles')",
                None,
            ),
            (
                "SELECT DATE(SAFE_CAST('2016-99-99' AS TIMESTAMP))",
                None,
            ),
            (
                "SELECT DATE(TIMESTAMP '2024-01-01 02:00:00 UTC', 'America/' || 'New_York')",
                datetime.date(2023, 12, 31),
            ),
            (
                "SELECT DATE(CAST(NULL AS TIMESTAMP), 'America/New_York')",
                None,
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

            # Annotated TIMESTAMPTZ vs naive TIMESTAMP columns both stay session-TZ-invariant
            dcon.execute(
                "CREATE TABLE t_tz AS SELECT TIMESTAMPTZ '2024-01-01 02:00:00+00' AS ts_tz, TIMESTAMP '2024-01-01 02:00:00' AS ts_naive"
            )
            for col, col_type in (("ts_tz", "TIMESTAMPTZ"), ("ts_naive", "TIMESTAMP")):
                tree = parse_one(
                    f"SELECT DATE(t_tz.{col}, 'America/New_York') FROM t_tz", read="bigquery"
                )
                annotated = annotate_types(tree, schema={"t_tz": {col: col_type}}, dialect="duckdb")
                duck_sql = annotated.sql("duckdb", unsupported_level=ErrorLevel.RAISE)
                for tz in ("UTC", "Asia/Shanghai", "America/New_York"):
                    with self.subTest(col=col, col_type=col_type, tz=tz):
                        dcon.execute(f"SET TimeZone = '{tz}'")
                        self.assertEqual(
                            dcon.execute(duck_sql).fetchone(),
                            (datetime.date(2023, 12, 31),),
                            msg=f"tz={tz} duck_sql={duck_sql}",
                        )

            # BigQuery -> DuckDB -> BigQuery -> DuckDB semantic round-trip across all 3 session TZs
            rt_src = "SELECT DATE(TIMESTAMP '2024-01-01 02:00:00 UTC', 'America/New_York')"
            s1 = parse_one(rt_src, read="bigquery").sql(
                "duckdb", unsupported_level=ErrorLevel.RAISE
            )
            s2_bq = parse_one(s1, read="duckdb").sql("bigquery", unsupported_level=ErrorLevel.RAISE)
            s3 = parse_one(s2_bq, read="bigquery").sql("duckdb", unsupported_level=ErrorLevel.RAISE)
            for tz in ("UTC", "Asia/Shanghai", "America/New_York"):
                dcon.execute(f"SET TimeZone = '{tz}'")
                self.assertEqual(
                    dcon.execute(s3).fetchone(),
                    (datetime.date(2023, 12, 31),),
                    msg=f"tz={tz} s1={s1} s2_bq={s2_bq} s3={s3}",
                )
        finally:
            dcon.close()

        # Malformed 0-arg and copy=False AST immutability
        self.assertIsInstance(exp.select(exp.Date()).sql("duckdb"), str)
        for sql in (
            "SELECT DATE(TIMESTAMP '2024-01-01 02:00:00 UTC', 'America/New_York')",
            "SELECT DATE(TIMESTAMP '2016-12-25', 'America/Los_Angeles')",
            "SELECT DATE(TIMESTAMP '2024-01-01 02:00:00 UTC')",
        ):
            t = parse_one(sql, read="bigquery")
            before = repr(t)
            first = t.sql("duckdb", copy=False)
            second = t.sql("duckdb", copy=False)
            self.assertEqual(first, second)
            self.assertEqual(repr(t), before)


if __name__ == "__main__":
    unittest.main()
