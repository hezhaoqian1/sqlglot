import datetime
import unittest

import duckdb

from sqlglot import Dialect, ErrorLevel, UnsupportedError, exp, parse_one


def _expected_week_start(d: datetime.date, start_wd: int) -> datetime.date:
    # start_wd: Python weekday (Mon=0..Sun=6)
    return d - datetime.timedelta(days=(d.weekday() - start_wd) % 7)


class TestDT6DateTruncSemantics(unittest.TestCase):
    def test_bigquery_duckdb_roundtrip_week_diff_and_trunc(self):
        dcon = duckdb.connect()
        try:
            # Exact motivating query: previously flipped 1 -> 0 on BigQuery -> DuckDB -> BigQuery
            src = "SELECT DATE_DIFF(DATE '2024-01-07', DATE '2024-01-06', WEEK)"
            duck_1 = parse_one(src, read="bigquery").sql(
                "duckdb", unsupported_level=ErrorLevel.RAISE
            )
            bq_rt = parse_one(duck_1, read="duckdb").sql(
                "bigquery", unsupported_level=ErrorLevel.RAISE
            )
            duck_2 = parse_one(bq_rt, read="bigquery").sql(
                "duckdb", unsupported_level=ErrorLevel.RAISE
            )
            self.assertEqual(dcon.execute(duck_1).fetchone(), (1,), msg=duck_1)
            self.assertEqual(
                dcon.execute(duck_2).fetchone(), (1,), msg=f"bq_rt={bq_rt} duck_2={duck_2}"
            )

            # Exhaustive 7x7 date pairs x 4 week units = 196 live round-trips
            dates = [f"2024-01-0{i}" for i in range(1, 8)]
            for unit in ("WEEK", "WEEK(MONDAY)", "WEEK(SATURDAY)", "ISOWEEK"):
                for d1 in dates:
                    for d2 in dates:
                        q = f"SELECT DATE_DIFF(DATE '{d2}', DATE '{d1}', {unit})"
                        s1 = parse_one(q, read="bigquery").sql(
                            "duckdb", unsupported_level=ErrorLevel.RAISE
                        )
                        rt_bq = parse_one(s1, read="duckdb").sql(
                            "bigquery", unsupported_level=ErrorLevel.RAISE
                        )
                        s2 = parse_one(rt_bq, read="bigquery").sql(
                            "duckdb", unsupported_level=ErrorLevel.RAISE
                        )
                        v1 = dcon.execute(s1).fetchone()
                        v2 = dcon.execute(s2).fetchone()
                        self.assertEqual(
                            v1, v2, msg=f"unit={unit} d1={d1} d2={d2} rt_bq={rt_bq} s1={s1} s2={s2}"
                        )

            # Monday-default dialects -> BigQuery must emit WEEK(MONDAY) and dispatch DATE/DATETIME
            pg_date = parse_one("SELECT DATE_TRUNC('WEEK', DATE '2024-01-07')", read="postgres")
            bq_from_pg = pg_date.copy().sql("bigquery", unsupported_level=ErrorLevel.RAISE)
            self.assertEqual(
                bq_from_pg, "SELECT DATE_TRUNC(CAST('2024-01-07' AS DATE), WEEK(MONDAY))"
            )
            rt_duck = parse_one(bq_from_pg, read="bigquery").sql(
                "duckdb", unsupported_level=ErrorLevel.RAISE
            )
            rt_val = dcon.execute(rt_duck).fetchone()[0]
            if isinstance(rt_val, datetime.datetime):
                rt_val = rt_val.date()
            self.assertEqual(rt_val, datetime.date(2024, 1, 1))

            pg_ts = parse_one(
                "SELECT DATE_TRUNC('WEEK', TIMESTAMP '2024-01-07 12:34:56')", read="postgres"
            )
            self.assertEqual(
                pg_ts.copy().sql("bigquery", unsupported_level=ErrorLevel.RAISE),
                "SELECT DATETIME_TRUNC(CAST('2024-01-07 12:34:56' AS DATETIME), WEEK(MONDAY))",
            )
        finally:
            dcon.close()

    def test_tsql_datetrunc_week_and_isoweek_live_roundtrip(self):
        dcon = duckdb.connect()
        try:
            for i in range(1, 8):
                ds = f"2024-01-0{i}"
                d_obj = datetime.date.fromisoformat(ds)

                # T-SQL WEEK is Sunday-start
                tsql_wk = f"SELECT CAST(DATETRUNC(WEEK, '{ds}') AS DATE)"
                duck_wk = parse_one(tsql_wk, read="tsql").sql(
                    "duckdb", unsupported_level=ErrorLevel.RAISE
                )
                self.assertEqual(
                    dcon.execute(duck_wk).fetchone(),
                    (_expected_week_start(d_obj, 6),),
                    msg=f"ds={ds} duck_wk={duck_wk}",
                )

                # T-SQL ISO_WEEK is Monday-start (previously emitted invalid 'ISO_WEEK' in DuckDB)
                tsql_iso = f"SELECT CAST(DATETRUNC(ISO_WEEK, '{ds}') AS DATE)"
                duck_iso = parse_one(tsql_iso, read="tsql").sql(
                    "duckdb", unsupported_level=ErrorLevel.RAISE
                )
                self.assertEqual(
                    dcon.execute(duck_iso).fetchone(),
                    (_expected_week_start(d_obj, 0),),
                    msg=f"ds={ds} duck_iso={duck_iso}",
                )

                # Round-trip T-SQL -> DuckDB -> T-SQL -> DuckDB for both WEEK and ISO_WEEK
                for src_sql, expected_dt in (
                    (tsql_wk, _expected_week_start(d_obj, 6)),
                    (tsql_iso, _expected_week_start(d_obj, 0)),
                ):
                    d1 = parse_one(src_sql, read="tsql").sql(
                        "duckdb", unsupported_level=ErrorLevel.RAISE
                    )
                    rt_t = parse_one(d1, read="duckdb").sql(
                        "tsql", unsupported_level=ErrorLevel.RAISE
                    )
                    d2 = parse_one(rt_t, read="tsql").sql(
                        "duckdb", unsupported_level=ErrorLevel.RAISE
                    )
                    self.assertEqual(
                        dcon.execute(d2).fetchone(),
                        (expected_dt,),
                        msg=f"src={src_sql} rt_t={rt_t} d2={d2}",
                    )
        finally:
            dcon.close()

        # Bare Monday WEEK from Postgres/DuckDB -> T-SQL emits ISO_WEEK; BigQuery Sunday WEEK -> WEEK
        self.assertEqual(
            parse_one("SELECT DATE_TRUNC('WEEK', d)", read="postgres").sql(
                "tsql", unsupported_level=ErrorLevel.RAISE
            ),
            "SELECT DATETRUNC(ISO_WEEK, d)",
        )
        self.assertEqual(
            parse_one("SELECT DATE_TRUNC(d, WEEK)", read="bigquery").sql(
                "tsql", unsupported_level=ErrorLevel.RAISE
            ),
            "SELECT DATETRUNC(WEEK, d)",
        )

    def test_postgres_and_presto_weekstart_emulation_live_49_pairs(self):
        dcon = duckdb.connect()
        dcon.execute("SET TimeZone = 'UTC'")
        try:
            week_starts = [
                ("MONDAY", 0),
                ("TUESDAY", 1),
                ("WEDNESDAY", 2),
                ("THURSDAY", 3),
                ("FRIDAY", 4),
                ("SATURDAY", 5),
                ("SUNDAY", 6),
            ]
            for i in range(1, 8):
                ds = f"2024-01-0{i}"
                d_obj = datetime.date.fromisoformat(ds)
                for day_name, wd in week_starts:
                    expected = _expected_week_start(d_obj, wd)
                    src = parse_one(
                        f"SELECT DATE_TRUNC(DATE '{ds}', WEEK({day_name}))", read="bigquery"
                    )
                    for mid in ("postgres", "presto"):
                        with self.subTest(mid=mid, ds=ds, day=day_name):
                            mid_sql = src.copy().sql(mid, unsupported_level=ErrorLevel.RAISE)
                            rt_duck = parse_one(mid_sql, read=mid).sql(
                                "duckdb", unsupported_level=ErrorLevel.RAISE
                            )
                            got = dcon.execute(rt_duck).fetchone()[0]
                            if isinstance(got, datetime.datetime):
                                got = got.date()
                            self.assertEqual(
                                got, expected, msg=f"mid={mid} mid_sql={mid_sql} rt_duck={rt_duck}"
                            )

            # BigQuery TIMESTAMP_TRUNC with WEEK(SUNDAY) + timezone -> Postgres preserves AT TIME ZONE
            ts_src = parse_one(
                "SELECT TIMESTAMP_TRUNC(TIMESTAMP '2024-01-07 02:00:00 UTC', WEEK(SUNDAY), 'America/New_York')",
                read="bigquery",
            )
            pg_ts = ts_src.copy().sql("postgres", unsupported_level=ErrorLevel.RAISE)
            self.assertIn("AT TIME ZONE 'America/New_York'", pg_ts)
            self.assertIn("INTERVAL '1 DAY'", pg_ts)

            # Binary arithmetic inside TIMESTAMP_TRUNC(..., WEEK(SUNDAY), tz) must parenthesize before AT TIME ZONE
            bin_src = parse_one(
                "SELECT TIMESTAMP_TRUNC(TIMESTAMP '2024-01-07 01:00:00 UTC' + INTERVAL 1 HOUR, WEEK(SUNDAY), 'America/New_York')",
                read="bigquery",
            )
            duck_bin = bin_src.copy().sql("duckdb", unsupported_level=ErrorLevel.RAISE)
            pg_bin = bin_src.copy().sql("postgres", unsupported_level=ErrorLevel.RAISE)
            rt_pg_bin = parse_one(pg_bin, read="postgres").sql(
                "duckdb", unsupported_level=ErrorLevel.RAISE
            )
            d_res = dcon.execute(duck_bin).fetchone()
            p_res = dcon.execute(rt_pg_bin).fetchone()
            self.assertEqual(d_res, p_res, msg=f"duck={duck_bin} pg={pg_bin}")
            self.assertEqual(
                d_res[0].astimezone(datetime.timezone.utc),
                datetime.datetime(2023, 12, 31, 5, 0, tzinfo=datetime.timezone.utc),
            )
        finally:
            dcon.close()

    def test_isoweek_normalization_and_zone_warnings(self):
        # ISOWEEK normalizes to WEEK in Monday-default dialects (and MySQL does not drop to DATE())
        bq_dt = parse_one("SELECT DATE_TRUNC(DATE '2024-01-07', ISOWEEK)", read="bigquery")
        bq_ts = parse_one("SELECT TIMESTAMP_TRUNC(ts, ISOWEEK)", read="bigquery")

        for target in (
            "postgres",
            "snowflake",
            "presto",
            "trino",
            "clickhouse",
            "spark",
            "redshift",
        ):
            with self.subTest(isoweek_dt=target):
                s = bq_dt.copy().sql(target, unsupported_level=ErrorLevel.RAISE)
                self.assertNotIn("ISOWEEK", s.upper(), msg=s)
                self.assertIn("WEEK", s.upper(), msg=s)

        for target in (
            "postgres",
            "snowflake",
            "presto",
            "trino",
            "clickhouse",
            "spark",
            "redshift",
        ):
            with self.subTest(isoweek_ts=target):
                s = bq_ts.copy().sql(target, unsupported_level=ErrorLevel.RAISE)
                self.assertNotIn("ISOWEEK", s.upper(), msg=s)
                self.assertIn("WEEK", s.upper(), msg=s)

        mysql_dt = bq_dt.copy().sql("mysql", unsupported_level=ErrorLevel.RAISE)
        self.assertIn("WEEK(", mysql_dt)
        mysql_ts = bq_ts.copy().sql("mysql", unsupported_level=ErrorLevel.RAISE)
        self.assertNotIn("ISOWEEK", mysql_ts.upper())
        self.assertIn("WEEK", mysql_ts.upper())

        tsql_ts = bq_ts.copy().sql("tsql", unsupported_level=ErrorLevel.RAISE)
        self.assertEqual(tsql_ts, "SELECT DATETRUNC(ISO_WEEK, ts)")

        # Dropped zone must warn / raise under RAISE instead of silently dropping or emitting 3-arg DATE_TRUNC
        dt_z = parse_one("SELECT DATE_TRUNC(d, DAY, 'UTC')", read="bigquery")
        ts_z = parse_one("SELECT TIMESTAMP_TRUNC(ts, DAY, 'UTC')", read="bigquery")

        for target in (
            "duckdb",
            "tsql",
            "snowflake",
            "presto",
            "trino",
            "redshift",
            "spark",
            "mysql",
            "exasol",
        ):
            with self.subTest(dt_zone=target):
                with self.assertRaises(UnsupportedError):
                    dt_z.copy().sql(target, unsupported_level=ErrorLevel.RAISE)
                ignored = dt_z.copy().sql(target, unsupported_level=ErrorLevel.IGNORE)
                self.assertNotIn("'UTC'", ignored, msg=f"target={target} sql={ignored}")

        for target in (
            "tsql",
            "snowflake",
            "presto",
            "trino",
            "redshift",
            "spark",
            "databricks",
            "mysql",
            "exasol",
        ):
            with self.subTest(ts_zone=target):
                with self.assertRaises(UnsupportedError):
                    ts_z.copy().sql(target, unsupported_level=ErrorLevel.RAISE)
                ignored = ts_z.copy().sql(target, unsupported_level=ErrorLevel.IGNORE)
                self.assertNotIn("'UTC'", ignored, msg=f"target={target} sql={ignored}")

        # Exasol must emit exactly ONE unsupported warning for zone (no duplicate warnings)
        for unit in ("DAY", "CENTURY"):
            gen = Dialect.get_or_raise("exasol").generator(unsupported_level=ErrorLevel.IGNORE)
            gen.generate(parse_one(f"SELECT DATE_TRUNC(d, {unit}, 'UTC')", read="bigquery"))
            self.assertEqual(len(gen.unsupported_messages), 1, msg=gen.unsupported_messages)

        # T-SQL DATETRUNC preserves unit comments on round-trip
        self.assertEqual(
            parse_one("SELECT DATETRUNC(WEEK /* c1 */, d)", read="tsql").sql("tsql"),
            "SELECT DATETRUNC(WEEK /* c1 */, d)",
        )

        # Malformed empty trunc ASTs and copy=False immutability
        for empty in (exp.select(exp.DateTrunc()), exp.select(exp.TimestampTrunc())):
            for target in ("bigquery", "postgres", "redshift", "presto", "tsql", "duckdb", "mysql"):
                with self.subTest(empty=repr(empty), target=target):
                    self.assertIsInstance(empty.copy().sql(target), str)

        for target in ("bigquery", "postgres", "redshift", "presto", "tsql", "duckdb", "mysql"):
            for sql in (
                "SELECT DATE_TRUNC(DATE '2024-01-07', WEEK(SUNDAY))",
                "SELECT TIMESTAMP_TRUNC(ts, ISOWEEK)",
            ):
                with self.subTest(copy_false=target, sql=sql):
                    t = parse_one(sql, read="bigquery")
                    node = t.expressions[0]
                    orig_parent = node.this.parent
                    before = repr(t)
                    first = t.sql(target, copy=False)
                    second = t.sql(target, copy=False)
                    self.assertEqual(first, second)
                    self.assertEqual(repr(t), before)
                    self.assertIs(node.this.parent, orig_parent)


if __name__ == "__main__":
    unittest.main()
