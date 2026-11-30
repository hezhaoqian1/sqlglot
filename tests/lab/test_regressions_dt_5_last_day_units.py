import datetime
import sqlite3
import unittest

import duckdb

from sqlglot import ErrorLevel, exp, parse_one


def _expected_last_day(d: datetime.date, unit: str) -> datetime.date:
    if unit == "MONTH":
        nxt = datetime.date(d.year + (d.month == 12), (d.month % 12) + 1, 1)
        return nxt - datetime.timedelta(days=1)
    if unit == "YEAR":
        return datetime.date(d.year, 12, 31)
    if unit == "QUARTER":
        end_month = ((d.month - 1) // 3 + 1) * 3
        nxt = datetime.date(d.year + (end_month == 12), (end_month % 12) + 1, 1)
        return nxt - datetime.timedelta(days=1)
    start_dow_map = {
        "MONDAY": 0,
        "TUESDAY": 1,
        "WEDNESDAY": 2,
        "THURSDAY": 3,
        "FRIDAY": 4,
        "SATURDAY": 5,
        "SUNDAY": 6,
    }
    start_wd = start_dow_map[unit]
    offset_from_start = (d.weekday() - start_wd) % 7
    return d + datetime.timedelta(days=6 - offset_from_start)


class TestDT5LastDayUnits(unittest.TestCase):
    def test_duckdb_and_sqlite_live_parity_all_units_and_nulls(self):
        dates = [
            "2023-02-15",
            "2024-01-01",
            "2024-01-06",
            "2024-01-07",
            "2024-02-29",
            "2024-03-31",
            "2024-04-01",
            "2024-06-15",
            "2024-09-30",
            "2024-10-15",
            "2024-12-31",
        ]
        bq_units = [
            ("", "MONTH"),
            ("MONTH", "MONTH"),
            ("YEAR", "YEAR"),
            ("QUARTER", "QUARTER"),
            ("WEEK", "SUNDAY"),
            ("ISOWEEK", "MONDAY"),
            ("WEEK(MONDAY)", "MONDAY"),
            ("WEEK(TUESDAY)", "TUESDAY"),
            ("WEEK(WEDNESDAY)", "WEDNESDAY"),
            ("WEEK(THURSDAY)", "THURSDAY"),
            ("WEEK(FRIDAY)", "FRIDAY"),
            ("WEEK(SATURDAY)", "SATURDAY"),
            ("WEEK(SUNDAY)", "SUNDAY"),
        ]

        dcon = duckdb.connect()
        scon = sqlite3.connect(":memory:")
        try:
            for ds in dates:
                d_obj = datetime.date.fromisoformat(ds)
                for sql_unit, ground_unit in bq_units:
                    expected = _expected_last_day(d_obj, ground_unit)
                    bq_sql = (
                        f"SELECT LAST_DAY(DATE '{ds}', {sql_unit})"
                        if sql_unit
                        else f"SELECT LAST_DAY(DATE '{ds}')"
                    )
                    tree = parse_one(bq_sql, read="bigquery")
                    with self.subTest(bq_sql=bq_sql):
                        duck_sql = tree.copy().sql("duckdb", unsupported_level=ErrorLevel.RAISE)
                        sqlite_sql = tree.copy().sql("sqlite", unsupported_level=ErrorLevel.RAISE)
                        d_val = dcon.execute(duck_sql).fetchone()[0]
                        s_val = scon.execute(sqlite_sql).fetchone()[0]
                        self.assertEqual(d_val, expected, msg=duck_sql)
                        self.assertEqual(s_val, expected.isoformat(), msg=sqlite_sql)

            # Snowflake raw string literal LAST_DAY('2024-06-15', unit) must not crash DuckDB Binder
            for unit, ground_unit in (
                ("MONTH", "MONTH"),
                ("YEAR", "YEAR"),
                ("QUARTER", "QUARTER"),
                ("WEEK", "MONDAY"),
            ):
                sf_sql = f"SELECT LAST_DAY('2024-06-15', {unit})"
                tree = parse_one(sf_sql, read="snowflake")
                expected = _expected_last_day(datetime.date(2024, 6, 15), ground_unit)
                with self.subTest(sf_sql=sf_sql):
                    duck_sql = tree.copy().sql("duckdb", unsupported_level=ErrorLevel.RAISE)
                    sqlite_sql = tree.copy().sql("sqlite", unsupported_level=ErrorLevel.RAISE)
                    self.assertEqual(dcon.execute(duck_sql).fetchone()[0], expected, msg=duck_sql)
                    self.assertEqual(
                        scon.execute(sqlite_sql).fetchone()[0], expected.isoformat(), msg=sqlite_sql
                    )

            # NULL column input returns NULL in both DuckDB and SQLite
            for unit in ("MONTH", "YEAR", "QUARTER", "WEEK", "ISOWEEK"):
                tree = parse_one(
                    f"SELECT LAST_DAY(d, {unit}) FROM (SELECT CAST(NULL AS DATE) AS d) AS t",
                    read="bigquery",
                )
                duck_sql = tree.copy().sql("duckdb", unsupported_level=ErrorLevel.RAISE)
                sqlite_sql = tree.copy().sql("sqlite", unsupported_level=ErrorLevel.RAISE)
                self.assertEqual(dcon.execute(duck_sql).fetchone(), (None,), msg=duck_sql)
                self.assertEqual(scon.execute(sqlite_sql).fetchone(), (None,), msg=sqlite_sql)
        finally:
            dcon.close()
            scon.close()

    def test_postgres_presto_tsql_exasol_sql_and_roundtrips(self):
        # Postgres / Presto / T-SQL / Exasol preserve YEAR, QUARTER, WEEK, ISOWEEK, WeekStart
        dcon = duckdb.connect()
        try:
            cases = [
                ("2024-01-07", "MONTH", datetime.date(2024, 1, 31)),
                ("2024-06-15", "YEAR", datetime.date(2024, 12, 31)),
                ("2024-04-15", "QUARTER", datetime.date(2024, 6, 30)),
                ("2024-01-07", "WEEK", datetime.date(2024, 1, 13)),  # BQ Sunday-start week
                ("2024-01-06", "WEEK", datetime.date(2024, 1, 6)),
                ("2024-01-07", "ISOWEEK", datetime.date(2024, 1, 7)),  # Monday-start week
                ("2024-01-01", "ISOWEEK", datetime.date(2024, 1, 7)),
                ("2024-01-02", "WEEK(TUESDAY)", datetime.date(2024, 1, 8)),
                ("2024-01-01", "WEEK(TUESDAY)", datetime.date(2024, 1, 1)),
            ]
            # Round-trip BigQuery -> Postgres -> DuckDB & BigQuery -> Presto -> DuckDB live!
            for ds, unit, expected in cases:
                src = parse_one(f"SELECT LAST_DAY(DATE '{ds}', {unit})", read="bigquery")
                for mid in ("postgres", "presto"):
                    with self.subTest(mid=mid, ds=ds, unit=unit):
                        mid_sql = src.copy().sql(mid, unsupported_level=ErrorLevel.RAISE)
                        rt_duck = parse_one(mid_sql, read=mid).sql(
                            "duckdb", unsupported_level=ErrorLevel.RAISE
                        )
                        self.assertEqual(
                            dcon.execute(rt_duck).fetchone()[0],
                            expected,
                            msg=f"mid={mid} mid_sql={mid_sql} rt_duck={rt_duck}",
                        )

            # BigQuery -> T-SQL -> DuckDB round-trip for MONTH, YEAR, QUARTER + exact T-SQL week SQL
            for ds, unit, expected in cases[:3]:
                src = parse_one(f"SELECT LAST_DAY(DATE '{ds}', {unit})", read="bigquery")
                tsql_sql = src.copy().sql("tsql", unsupported_level=ErrorLevel.RAISE)
                rt_duck = parse_one(tsql_sql, read="tsql").sql(
                    "duckdb", unsupported_level=ErrorLevel.RAISE
                )
                self.assertEqual(
                    dcon.execute(rt_duck).fetchone()[0],
                    expected,
                    msg=f"tsql={tsql_sql} rt_duck={rt_duck}",
                )
        finally:
            dcon.close()

        # Verify Postgres does not emit invalid INTERVAL '1 QUARTER'
        pg_q = parse_one("SELECT LAST_DAY(DATE '2024-06-15', QUARTER)", read="bigquery").sql(
            "postgres", unsupported_level=ErrorLevel.RAISE
        )
        self.assertIn("INTERVAL '3 MONTH'", pg_q)
        self.assertNotIn("INTERVAL '1 QUARTER'", pg_q)

        # Verify T-SQL uses DATEFIRST-independent DATETRUNC(ISO_WEEK, ...) for week units
        tsql_sun = parse_one("SELECT LAST_DAY(DATE '2024-01-07', WEEK)", read="bigquery").sql(
            "tsql", unsupported_level=ErrorLevel.RAISE
        )
        tsql_iso = parse_one("SELECT LAST_DAY(DATE '2024-01-07', ISOWEEK)", read="bigquery").sql(
            "tsql", unsupported_level=ErrorLevel.RAISE
        )
        self.assertIn("DATETRUNC(ISO_WEEK", tsql_sun)
        self.assertIn("DATETRUNC(ISO_WEEK", tsql_iso)
        self.assertNotEqual(tsql_sun, tsql_iso)

        # Verify Exasol inherits expanded no_last_day_sql
        exa_y = parse_one("SELECT LAST_DAY(DATE '2024-06-15', YEAR)", read="bigquery").sql(
            "exasol", unsupported_level=ErrorLevel.RAISE
        )
        self.assertIn("DATE_TRUNC('YEAR'", exa_y)

    def test_unknown_unit_malformed_and_copy_false_immutability(self):
        # Unsupported unit warns / raises under RAISE instead of silently returning MONTH
        bad_unit = parse_one("SELECT LAST_DAY(d, DAY)", read="bigquery")
        for target in ("postgres", "exasol", "sqlite", "duckdb", "presto", "tsql"):
            with self.subTest(bad_unit=target):
                with self.assertRaises(Exception):
                    bad_unit.copy().sql(target, unsupported_level=ErrorLevel.RAISE)

        # Malformed 0-arg LAST_DAY() does not crash any target
        empty_ld = exp.select(exp.LastDay())
        for target in ("postgres", "exasol", "sqlite", "duckdb", "presto", "tsql"):
            with self.subTest(empty=target):
                self.assertIsInstance(empty_ld.copy().sql(target), str)

        # copy=False AST immutability across all units & targets
        for unit in ("MONTH", "YEAR", "QUARTER", "WEEK", "ISOWEEK", "WEEK(WEDNESDAY)"):
            for target in ("postgres", "exasol", "sqlite", "duckdb", "presto", "tsql"):
                with self.subTest(copy_false=target, unit=unit):
                    tree = parse_one(f"SELECT LAST_DAY(DATE '2024-06-15', {unit})", read="bigquery")
                    before = repr(tree)
                    first = tree.sql(target, copy=False)
                    second = tree.sql(target, copy=False)
                    self.assertEqual(first, second)
                    self.assertEqual(repr(tree), before)


if __name__ == "__main__":
    unittest.main()
