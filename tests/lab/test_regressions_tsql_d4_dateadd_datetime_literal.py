from contextlib import closing
import datetime
import sqlite3
import unittest

import duckdb

from sqlglot import ErrorLevel, parse_one


class TestTSQLD4DateAddDateTimeLiteral(unittest.TestCase):
    def setUp(self) -> None:
        self.con = duckdb.connect()

    def tearDown(self) -> None:
        self.con.close()

    def test_tsql_dateadd_datetime_literals_duckdb_live(self):
        cases = [
            (
                "SELECT DATEADD(hour, 2, '2024-01-15 10:20:30')",
                datetime.datetime(2024, 1, 15, 12, 20, 30),
            ),
            (
                "SELECT DATEADD(mi, 30, '2024-01-15 10:20:30')",
                datetime.datetime(2024, 1, 15, 10, 50, 30),
            ),
            (
                "SELECT DATEADD(ss, 15, '2024-01-15 10:20:30')",
                datetime.datetime(2024, 1, 15, 10, 20, 45),
            ),
            (
                "SELECT DATEADD(ms, 500, '2024-01-15 10:20:30')",
                datetime.datetime(2024, 1, 15, 10, 20, 30, 500000),
            ),
            (
                "SELECT DATEADD(mcs, 250, '2024-01-15 10:20:30')",
                datetime.datetime(2024, 1, 15, 10, 20, 30, 250),
            ),
            (
                "SELECT DATEADD(day, 1, '2024-01-15 10:20:30')",
                datetime.datetime(2024, 1, 16, 10, 20, 30),
            ),
            (
                "SELECT DATEADD(week, 1, '2024-01-15 10:20:30')",
                datetime.datetime(2024, 1, 22, 10, 20, 30),
            ),
            (
                "SELECT DATEADD(month, 1, '2024-01-15 10:20:30')",
                datetime.datetime(2024, 2, 15, 10, 20, 30),
            ),
            (
                "SELECT DATEADD(year, 1, '2024-01-15 10:20:30')",
                datetime.datetime(2025, 1, 15, 10, 20, 30),
            ),
            # ISO-8601 'T' separator, HH:MM without seconds, fractional seconds, slash date
            (
                "SELECT DATEADD(day, 1, '2024-01-15T10:20:30')",
                datetime.datetime(2024, 1, 16, 10, 20, 30),
            ),
            (
                "SELECT DATEADD(minute, 10, '2024-01-15 10:20')",
                datetime.datetime(2024, 1, 15, 10, 30, 0),
            ),
            (
                "SELECT DATEADD(day, 1, '2024-01-15 10:20:30.123')",
                datetime.datetime(2024, 1, 16, 10, 20, 30, 123000),
            ),
            (
                "SELECT DATEADD(hour, 1, '2024/01/15 10:20:30')",
                datetime.datetime(2024, 1, 15, 11, 20, 30),
            ),
        ]
        for tsql, expected in cases:
            with self.subTest(tsql=tsql):
                duck_sql = parse_one(tsql, read="tsql").sql(
                    "duckdb", unsupported_level=ErrorLevel.RAISE
                )
                row = self.con.execute(duck_sql).fetchone()
                assert row is not None
                self.assertEqual(row[0], expected, msg=f"duckdb sql: {duck_sql}")

    def test_cross_dialect_date_add_sub_time_add_duckdb_live(self):
        cases = [
            (
                "snowflake",
                "SELECT DATEADD(HOUR, 2, '2024-01-15 10:20:30')",
                datetime.datetime(2024, 1, 15, 12, 20, 30),
            ),
            (
                "mysql",
                "SELECT DATE_ADD('2024-01-15 10:20:30', INTERVAL 1 DAY)",
                datetime.datetime(2024, 1, 16, 10, 20, 30),
            ),
            (
                "mysql",
                "SELECT DATE_SUB('2024-01-15 10:20:30', INTERVAL 2 HOUR)",
                datetime.datetime(2024, 1, 15, 8, 20, 30),
            ),
            (
                "bigquery",
                "SELECT TIME_ADD('08:00:00', INTERVAL 2 HOUR)",
                datetime.time(10, 0, 0),
            ),
            (
                "bigquery",
                "SELECT TIME_SUB('08:30:00', INTERVAL 15 MINUTE)",
                datetime.time(8, 15, 0),
            ),
        ]
        for dialect, sql, expected in cases:
            with self.subTest(dialect=dialect, sql=sql):
                duck_sql = parse_one(sql, read=dialect).sql(
                    "duckdb", unsupported_level=ErrorLevel.RAISE
                )
                row = self.con.execute(duck_sql).fetchone()
                assert row is not None
                self.assertEqual(row[0], expected, msg=f"duckdb sql: {duck_sql}")

        # Positive controls: pure date strings and Hive TsOrDsAdd keep CAST(... AS DATE)
        self.assertEqual(
            parse_one("SELECT DATEADD(day, 1, '2024-01-15')", read="tsql").sql("duckdb"),
            "SELECT CAST('2024-01-15' AS DATE) + INTERVAL 1 DAY",
        )
        self.assertEqual(
            parse_one("SELECT DATE_ADD('2018-01-01 00:00:00', 3)", read="hive").sql("duckdb"),
            "SELECT CAST('2018-01-01 00:00:00' AS DATE) + INTERVAL 3 DAY",
        )

    def test_dateadd_datetime_literals_sqlite_live(self):
        cases = [
            ("tsql", "SELECT DATEADD(day, 1, '2024-01-15 10:20:30')", "2024-01-16 10:20:30"),
            ("tsql", "SELECT DATEADD(day, 1, '2024-01-15T10:20:30')", "2024-01-16 10:20:30"),
            ("tsql", "SELECT DATEADD(week, 1, '2024-01-15 10:20:30')", "2024-01-22 10:20:30"),
            ("tsql", "SELECT DATEADD(month, 1, '2024-01-31 10:20:30')", "2024-02-29 10:20:30"),
            ("tsql", "SELECT DATEADD(year, 1, '2024-01-15 10:20:30')", "2025-01-15 10:20:30"),
            ("tsql", "SELECT DATEADD(hour, 2, '2024-01-15 10:20:30')", "2024-01-15 12:20:30"),
            (
                "mysql",
                "SELECT DATE_ADD('2024-01-15 10:20:30', INTERVAL 1 DAY)",
                "2024-01-16 10:20:30",
            ),
            (
                "mysql",
                "SELECT DATE_SUB('2024-01-15 10:20:30', INTERVAL 1 DAY)",
                "2024-01-14 10:20:30",
            ),
            (
                "duckdb",
                "SELECT '2024-01-15 10:20:30' + INTERVAL 1 DAY",
                "2024-01-16 10:20:30",
            ),
        ]
        with closing(sqlite3.connect(":memory:")) as conn:
            for dialect, sql, expected in cases:
                with self.subTest(dialect=dialect, sql=sql):
                    sq = parse_one(sql, read=dialect).sql(
                        "sqlite", unsupported_level=ErrorLevel.RAISE
                    )
                    self.assertEqual(conn.execute(sq).fetchone()[0], expected, msg=sq)

        # Positive control: pure date string still uses DATE()
        self.assertEqual(
            parse_one("SELECT DATEADD(day, 1, '2024-01-15')", read="tsql").sql("sqlite"),
            "SELECT DATE('2024-01-15', '1 DAY')",
        )
