import unittest

import duckdb

from sqlglot import exp, parse_one, transpile
from sqlglot.optimizer.annotate_types import annotate_types


class TestBqDatetimeTimestampAndSessionZoneTZ1c(unittest.TestCase):
    """Cross-dialect tests for BigQuery DATETIME/TIMESTAMP(x, tz) and CurrentTimestamp session_zone."""

    def test_bigquery_timestamp_with_tz_across_dialects(self):
        cases = [
            (
                "SELECT TIMESTAMP('2024-01-15 12:00:00', 'America/New_York')",
                "postgres",
                "SELECT CAST('2024-01-15 12:00:00' AS TIMESTAMP) AT TIME ZONE 'America/New_York'",
            ),
            (
                "SELECT TIMESTAMP(DATETIME '2024-01-15 12:00:00', 'America/New_York')",
                "postgres",
                "SELECT CAST('2024-01-15 12:00:00' AS TIMESTAMP) AT TIME ZONE 'America/New_York'",
            ),
            (
                "SELECT TIMESTAMP('2024-01-15 12:00:00', 'America/New_York')",
                "spark",
                "SELECT TO_UTC_TIMESTAMP(CAST('2024-01-15 12:00:00' AS TIMESTAMP), 'America/New_York')",
            ),
            (
                "SELECT TIMESTAMP('2024-01-15 12:00:00', 'America/New_York')",
                "databricks",
                "SELECT TO_UTC_TIMESTAMP(CAST('2024-01-15 12:00:00' AS TIMESTAMP), 'America/New_York')",
            ),
            (
                "SELECT TIMESTAMP('2024-01-15 12:00:00', 'America/New_York')",
                "mysql",
                "SELECT CONVERT_TZ('2024-01-15 12:00:00', 'America/New_York', 'UTC')",
            ),
            (
                "SELECT TIMESTAMP(DATE '2024-01-15', 'America/New_York')",
                "mysql",
                "SELECT CONVERT_TZ(CAST('2024-01-15' AS DATE), 'America/New_York', 'UTC')",
            ),
            (
                "SELECT TIMESTAMP('2024-01-15 12:00:00', 'America/New_York')",
                "doris",
                "SELECT CONVERT_TZ('2024-01-15 12:00:00', 'America/New_York', 'UTC')",
            ),
            (
                "SELECT TIMESTAMP('2024-01-15 12:00:00', 'America/New_York')",
                "starrocks",
                "SELECT CONVERT_TZ('2024-01-15 12:00:00', 'America/New_York', 'UTC')",
            ),
            # 1-arg TIMESTAMP(x) -> Postgres/Spark CAST, MySQL keeps TIMESTAMP(x)
            (
                "SELECT TIMESTAMP('2024-01-15 12:00:00')",
                "postgres",
                "SELECT CAST('2024-01-15 12:00:00' AS TIMESTAMPTZ)",
            ),
            (
                "SELECT TIMESTAMP('2024-01-15 12:00:00')",
                "spark",
                "SELECT CAST('2024-01-15 12:00:00' AS TIMESTAMP)",
            ),
            (
                "SELECT TIMESTAMP('2024-01-15 12:00:00')",
                "mysql",
                "SELECT TIMESTAMP('2024-01-15 12:00:00')",
            ),
            # Dynamic timezone column (with_tz=True from BigQuery)
            (
                "SELECT TIMESTAMP(dt, tz)",
                "duckdb",
                "SELECT CAST(dt AS TIMESTAMP) AT TIME ZONE tz",
            ),
            (
                "SELECT TIMESTAMP(dt, tz)",
                "postgres",
                "SELECT CAST(dt AS TIMESTAMP) AT TIME ZONE tz",
            ),
            (
                "SELECT TIMESTAMP(dt, tz)",
                "spark",
                "SELECT TO_UTC_TIMESTAMP(CAST(dt AS TIMESTAMP), tz)",
            ),
            (
                "SELECT TIMESTAMP(dt, tz)",
                "mysql",
                "SELECT CONVERT_TZ(dt, tz, 'UTC')",
            ),
        ]
        for sql, tgt, expected in cases:
            with self.subTest(sql=sql, tgt=tgt):
                self.assertEqual(transpile(sql, read="bigquery", write=tgt)[0], expected)

        # MySQL native 2-arg TIMESTAMP(date, time) must remain untouched
        self.assertEqual(
            transpile("SELECT TIMESTAMP('2024-01-15', '12:00:00')", read="mysql", write="mysql")[0],
            "SELECT TIMESTAMP('2024-01-15', '12:00:00')",
        )
        # Non-string column named `utc` in MySQL TIMESTAMP(date, utc) is not a timezone literal
        self.assertEqual(
            transpile("SELECT TIMESTAMP(d, utc)", read="mysql", write="mysql")[0],
            "SELECT TIMESTAMP(d, utc)",
        )
        self.assertEqual(
            transpile("SELECT TIMESTAMP(d, utc)", read="mysql", write="duckdb")[0],
            "SELECT TIMESTAMP(d, utc)",
        )

    def test_bigquery_datetime_across_dialects(self):
        cases = [
            (
                "SELECT DATETIME(TIMESTAMP '2024-01-15 12:00:00 UTC', 'America/New_York')",
                "postgres",
                "SELECT CAST(CAST('2024-01-15 12:00:00 UTC' AS TIMESTAMPTZ) AT TIME ZONE 'America/New_York' AS TIMESTAMP)",
            ),
            (
                "SELECT DATETIME('2024-01-15 12:00:00', 'America/New_York')",
                "postgres",
                "SELECT CAST(CAST('2024-01-15 12:00:00' AS TIMESTAMPTZ) AT TIME ZONE 'America/New_York' AS TIMESTAMP)",
            ),
            (
                "SELECT DATETIME(DATE '2024-01-15', TIME '12:30:00')",
                "postgres",
                "SELECT CAST(CAST('2024-01-15' AS DATE) + CAST('12:30:00' AS TIME) AS TIMESTAMP)",
            ),
            (
                "SELECT DATETIME(TIMESTAMP '2024-01-15 12:00:00 UTC', 'America/New_York')",
                "mysql",
                "SELECT CONVERT_TZ(TIMESTAMP('2024-01-15 12:00:00 UTC'), 'UTC', 'America/New_York')",
            ),
            (
                "SELECT DATETIME(CURRENT_TIMESTAMP(), 'America/New_York')",
                "mysql",
                "SELECT CONVERT_TZ(CURRENT_TIMESTAMP(), @@session.time_zone, 'America/New_York')",
            ),
            (
                "SELECT DATETIME(DATE '2024-01-15', TIME '12:30:00')",
                "mysql",
                "SELECT TIMESTAMP(CAST('2024-01-15' AS DATE), CAST('12:30:00' AS TIME))",
            ),
            (
                "SELECT DATETIME(TIMESTAMP '2024-01-15 12:00:00 UTC', 'America/New_York')",
                "spark",
                "SELECT FROM_UTC_TIMESTAMP(CAST('2024-01-15 12:00:00 UTC' AS TIMESTAMP), 'America/New_York')",
            ),
            (
                "SELECT DATETIME('2024-01-15 12:00:00', 'America/New_York')",
                "databricks",
                "SELECT FROM_UTC_TIMESTAMP(CAST('2024-01-15 12:00:00' AS TIMESTAMP), 'America/New_York')",
            ),
            # Dynamic tz column when 1st arg is known TIMESTAMPTZ / CURRENT_TIMESTAMP
            (
                "SELECT DATETIME(TIMESTAMP '2024-01-15 12:00:00 UTC', tz)",
                "duckdb",
                "SELECT CAST(CAST('2024-01-15 12:00:00 UTC' AS TIMESTAMPTZ) AT TIME ZONE tz AS TIMESTAMP)",
            ),
            (
                "SELECT DATETIME(CURRENT_TIMESTAMP(), tz)",
                "postgres",
                "SELECT CAST(CAST(CURRENT_TIMESTAMP AS TIMESTAMPTZ) AT TIME ZONE tz AS TIMESTAMP)",
            ),
            (
                "SELECT DATETIME(CURRENT_TIMESTAMP(), tz)",
                "spark",
                "SELECT FROM_UTC_TIMESTAMP(CURRENT_TIMESTAMP(), tz)",
            ),
            (
                "SELECT DATETIME(CURRENT_TIMESTAMP(), tz)",
                "mysql",
                "SELECT CONVERT_TZ(CURRENT_TIMESTAMP(), @@session.time_zone, tz)",
            ),
        ]
        for sql, tgt, expected in cases:
            with self.subTest(sql=sql, tgt=tgt):
                self.assertEqual(transpile(sql, read="bigquery", write=tgt)[0], expected)

        # Live DuckDB 2.0.1 check for dynamic tz in BigQuery DATETIME & TIMESTAMP
        con = duckdb.connect(":memory:")
        try:
            con.execute("SET TimeZone='UTC'")
            ts_sql = transpile(
                "SELECT TIMESTAMP(dt, tz) FROM (SELECT '2024-01-15 12:00:00' AS dt, 'America/New_York' AS tz) AS t",
                read="bigquery",
                write="duckdb",
            )[0]
            dt_sql = transpile(
                "SELECT DATETIME(TIMESTAMP '2024-01-15 12:00:00+00', tz) FROM (SELECT 'America/New_York' AS tz) AS t",
                read="bigquery",
                write="duckdb",
            )[0]
            self.assertEqual(
                con.execute(ts_sql).fetchone()[0].strftime("%Y-%m-%d %H:%M:%S"),
                "2024-01-15 17:00:00",
            )
            self.assertEqual(
                con.execute(dt_sql).fetchone()[0].strftime("%Y-%m-%d %H:%M:%S"),
                "2024-01-15 07:00:00",
            )
        finally:
            con.close()

    def test_presto_annotated_current_timestamp_session_zone_live_duckdb(self):
        annotated = annotate_types(
            parse_one("SELECT CURRENT_TIMESTAMP AT TIME ZONE 'America/New_York'", read="presto"),
            dialect="presto",
        )
        self.assertEqual(
            annotated.sql("duckdb"),
            "SELECT CURRENT_TIMESTAMP AT TIME ZONE 'America/New_York'",
        )
        self.assertEqual(
            annotated.sql("postgres"),
            "SELECT CURRENT_TIMESTAMP AT TIME ZONE 'America/New_York'",
        )

        # Live DuckDB 2.0.1 check across non-UTC session timezones (no 10h double-shift!)
        con = duckdb.connect(":memory:")
        try:
            for tz in ("UTC", "Asia/Shanghai", "America/Los_Angeles"):
                con.execute(f"SET TimeZone='{tz}'")
                got = con.execute(annotated.sql("duckdb")).fetchone()[0]
                ref = con.execute(
                    "SELECT CURRENT_TIMESTAMP AT TIME ZONE 'America/New_York'"
                ).fetchone()[0]
                self.assertLess(abs((got - ref).total_seconds()), 2.0)
        finally:
            con.close()

    def test_copy_false_non_mutation_and_malformed(self):
        for sql in (
            "SELECT TIMESTAMP('2024-01-15 12:00:00')",
            "SELECT TIMESTAMP('2024-01-15 12:00:00', 'America/New_York')",
            "SELECT DATETIME(TIMESTAMP '2024-01-15 12:00:00 UTC', 'America/New_York')",
            "SELECT DATETIME(DATE '2024-01-15', TIME '12:30:00')",
        ):
            for tgt in ("duckdb", "postgres", "mysql", "spark"):
                expr = parse_one(sql, read="bigquery")
                before_repr = repr(expr)
                before_parents = [(id(n), id(n.parent)) for n in expr.walk()]
                out1 = expr.sql(dialect=tgt, copy=False)
                out2 = expr.sql(dialect=tgt, copy=False)
                self.assertEqual(out1, out2)
                self.assertEqual(repr(expr), before_repr)
                self.assertEqual([(id(n), id(n.parent)) for n in expr.walk()], before_parents)

        # Malformed / 1-arg programmatic Datetime & Timestamp must not crash
        for tgt in ("duckdb", "postgres", "mysql", "spark"):
            self.assertEqual(exp.Datetime().sql(tgt), "DATETIME()")
            self.assertEqual(exp.Timestamp().sql(tgt), "TIMESTAMP()")
            self.assertIn(
                "CAST('2024-01-15' AS ",
                exp.Datetime(this=exp.Literal.string("2024-01-15")).sql(tgt),
            )


if __name__ == "__main__":
    unittest.main()
