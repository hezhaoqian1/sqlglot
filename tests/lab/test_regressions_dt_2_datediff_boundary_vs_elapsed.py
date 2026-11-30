import sqlite3
import unittest

import duckdb

from sqlglot import ErrorLevel, parse_one


class TestDT2DateDiffBoundaryVsElapsed(unittest.TestCase):
    def test_elapsed_datediff_to_duckdb_live(self):
        dcon = duckdb.connect()
        try:
            cases = [
                # Presto / Trino / Athena elapsed DATE_DIFF -> DuckDB DATE_SUB
                ("presto", "SELECT DATE_DIFF('month', DATE '2024-01-31', DATE '2024-02-01')", 0),
                ("presto", "SELECT DATE_DIFF('month', DATE '2024-01-31', DATE '2024-02-29')", 1),
                ("presto", "SELECT DATE_DIFF('month', DATE '2024-02-01', DATE '2024-01-31')", 0),
                ("presto", "SELECT DATE_DIFF('year', DATE '2024-12-31', DATE '2025-01-01')", 0),
                ("presto", "SELECT DATE_DIFF('year', DATE '2024-01-01', DATE '2025-01-01')", 1),
                ("presto", "SELECT DATE_DIFF('quarter', DATE '2024-03-31', DATE '2024-04-01')", 0),
                ("presto", "SELECT DATE_DIFF('quarter', DATE '2024-01-01', DATE '2024-04-01')", 1),
                (
                    "presto",
                    "SELECT DATE_DIFF('hour', TIMESTAMP '2024-01-01 00:59:59', TIMESTAMP '2024-01-01 01:00:01')",
                    0,
                ),
                (
                    "presto",
                    "SELECT DATE_DIFF('minute', TIMESTAMP '2024-01-01 00:00:59', TIMESTAMP '2024-01-01 00:01:01')",
                    0,
                ),
                (
                    "presto",
                    "SELECT DATE_DIFF('week', TIMESTAMP '2024-12-13 10:00:00', TIMESTAMP '2024-12-20 09:00:00')",
                    0,
                ),
                ("trino", "SELECT DATE_DIFF('month', DATE '2024-01-31', DATE '2024-02-01')", 0),
                # StarRocks 3-arg DATE_DIFF(unit, end, start) -> DuckDB DATE_SUB
                ("starrocks", "SELECT DATE_DIFF('month', '2024-02-01', '2024-01-31')", 0),
                ("starrocks", "SELECT DATE_DIFF('year', '2025-01-01', '2024-12-31')", 0),
                # Spark 3-arg DATEDIFF(unit, start, end) -> DuckDB DATE_SUB (elapsed)
                ("spark", "SELECT DATEDIFF(MONTH, '2024-01-31', '2024-02-01')", 0),
                ("spark", "SELECT DATEDIFF(YEAR, '2024-12-31', '2025-01-01')", 0),
                ("spark", "SELECT DATEDIFF(QUARTER, '2024-03-31', '2024-04-01')", 0),
                # Databricks 3-arg DATEDIFF(unit, start, end) -> DuckDB DATE_SUB
                ("databricks", "SELECT DATEDIFF(MONTH, '2024-01-31', '2024-02-01')", 0),
                ("databricks", "SELECT DATEDIFF(YEAR, '2024-12-31', '2025-01-01')", 0),
                (
                    "databricks",
                    "SELECT DATEDIFF(HOUR, '2024-01-01 00:59:59', '2024-01-01 01:00:01')",
                    0,
                ),
            ]
            for read_dialect, sql, expected in cases:
                with self.subTest(read=read_dialect, sql=sql):
                    duck_sql = parse_one(sql, read=read_dialect).sql(
                        "duckdb", unsupported_level=ErrorLevel.RAISE
                    )
                    self.assertEqual(dcon.execute(duck_sql).fetchone(), (expected,), msg=duck_sql)
        finally:
            dcon.close()

    def test_boundary_datediff_sqlite_matches_duckdb_live(self):
        dcon = duckdb.connect()
        scon = sqlite3.connect(":memory:")
        try:
            cases = [
                # YEAR boundary
                ("snowflake", "SELECT DATEDIFF(YEAR, '2024-12-31', '2025-01-01')", 1),
                ("snowflake", "SELECT DATEDIFF(YEAR, '2025-01-01', '2024-12-31')", -1),
                ("snowflake", "SELECT DATEDIFF(YEAR, '2024-01-01', '2024-12-31')", 0),
                # QUARTER boundary (previously returned 91 days in SQLite!)
                ("snowflake", "SELECT DATEDIFF(QUARTER, '2024-01-01', '2024-04-01')", 1),
                ("snowflake", "SELECT DATEDIFF(QUARTER, '2024-03-31', '2024-04-01')", 1),
                ("snowflake", "SELECT DATEDIFF(QUARTER, '2024-04-01', '2024-03-31')", -1),
                ("snowflake", "SELECT DATEDIFF(QUARTER, '2024-12-31', '2025-01-01')", 1),
                ("tsql", "SELECT DATEDIFF(QUARTER, '2024-01-01', '2024-04-01')", 1),
                ("bigquery", "SELECT DATE_DIFF(DATE '2024-04-01', DATE '2024-03-31', QUARTER)", 1),
                # MONTH boundary
                ("snowflake", "SELECT DATEDIFF(MONTH, '2024-01-31', '2024-02-01')", 1),
                ("snowflake", "SELECT DATEDIFF(MONTH, '2024-02-01', '2024-01-31')", -1),
                ("snowflake", "SELECT DATEDIFF(MONTH, '2024-12-31', '2025-01-01')", 1),
                ("tsql", "SELECT DATEDIFF(MONTH, '2024-01-31', '2024-02-01')", 1),
                # WEEK boundary: Snowflake Monday-start vs T-SQL/BigQuery Sunday-start
                ("snowflake", "SELECT DATEDIFF(WEEK, '2024-01-07', '2024-01-08')", 1),
                ("snowflake", "SELECT DATEDIFF(WEEK, '2024-01-08', '2024-01-14')", 0),
                ("snowflake", "SELECT DATEDIFF(WEEK, '2024-01-08', '2024-01-07')", -1),
                ("tsql", "SELECT DATEDIFF(WEEK, '2024-01-06', '2024-01-07')", 1),
                ("tsql", "SELECT DATEDIFF(WEEK, '2024-01-07', '2024-01-08')", 0),
                ("bigquery", "SELECT DATE_DIFF(DATE '2024-01-07', DATE '2024-01-06', WEEK)", 1),
                ("bigquery", "SELECT DATE_DIFF(DATE '2024-01-08', DATE '2024-01-07', ISOWEEK)", 1),
                # HOUR / MINUTE / SECOND boundary (exact integer STRFTIME('%s'), no float drift)
                (
                    "snowflake",
                    "SELECT DATEDIFF(HOUR, '2024-01-01 00:59:59', '2024-01-01 01:00:01')",
                    1,
                ),
                (
                    "snowflake",
                    "SELECT DATEDIFF(HOUR, '2024-01-01 01:00:01', '2024-01-01 00:59:59')",
                    -1,
                ),
                (
                    "snowflake",
                    "SELECT DATEDIFF(HOUR, '2024-01-01 00:00:01', '2024-01-01 00:59:59')",
                    0,
                ),
                (
                    "snowflake",
                    "SELECT DATEDIFF(MINUTE, '2024-01-01 00:00:59', '2024-01-01 00:01:01')",
                    1,
                ),
                (
                    "snowflake",
                    "SELECT DATEDIFF(MINUTE, '2024-01-01 00:01:01', '2024-01-01 00:00:59')",
                    -1,
                ),
                (
                    "snowflake",
                    "SELECT DATEDIFF(SECOND, '2024-01-01 00:00:00.900', '2024-01-01 00:00:01.100')",
                    1,
                ),
                (
                    "snowflake",
                    "SELECT DATEDIFF(SECOND, '1969-12-31 23:59:59.500', '1970-01-01 00:00:00.100')",
                    1,
                ),
                # Arithmetic precedence: outer parens protect subtraction from *
                ("snowflake", "SELECT 2 * DATEDIFF(YEAR, '2020-01-01', '2024-01-01')", 8),
                ("snowflake", "SELECT 2 * DATEDIFF(QUARTER, '2024-01-01', '2024-07-01')", 4),
                ("snowflake", "SELECT 2 * DATEDIFF(MONTH, '2024-01-31', '2024-03-01')", 4),
                (
                    "snowflake",
                    "SELECT 2 * DATEDIFF(HOUR, '2024-01-01 00:59:59', '2024-01-01 01:00:01')",
                    2,
                ),
                # NULL propagation
                ("snowflake", "SELECT DATEDIFF(QUARTER, NULL, '2024-04-01')", None),
            ]
            for read_dialect, sql, expected in cases:
                with self.subTest(read=read_dialect, sql=sql):
                    duck_sql = parse_one(sql, read=read_dialect).sql(
                        "duckdb", unsupported_level=ErrorLevel.RAISE
                    )
                    sqlite_sql = parse_one(sql, read=read_dialect).sql(
                        "sqlite", unsupported_level=ErrorLevel.RAISE
                    )
                    self.assertEqual(dcon.execute(duck_sql).fetchone(), (expected,), msg=duck_sql)
                    sqlite_got = scon.execute(sqlite_sql).fetchone()
                    self.assertEqual(sqlite_got, (expected,), msg=sqlite_sql)
                    if expected is not None:
                        self.assertIs(type(sqlite_got[0]), int, msg=sqlite_sql)

            # Sweep all 24 hourly boundaries in a day in SQLite (guards against IEEE-754 float drift)
            for h in range(23):
                sql = (
                    f"SELECT DATEDIFF(HOUR, '2024-01-01 {h:02d}:59:59', "
                    f"'2024-01-01 {h + 1:02d}:00:01')"
                )
                sqlite_sql = parse_one(sql, read="snowflake").sql(
                    "sqlite", unsupported_level=ErrorLevel.RAISE
                )
                self.assertEqual(scon.execute(sqlite_sql).fetchone(), (1,), msg=sqlite_sql)

            # Non-boundary elapsed QUARTER in SQLite (no longer silently falls back to DAYS=91)
            elapsed_q = parse_one(
                "SELECT DATE_DIFF('quarter', '2024-01-01', '2024-04-01')", read="presto"
            ).sql("sqlite", unsupported_level=ErrorLevel.RAISE)
            self.assertEqual(scon.execute(elapsed_q).fetchone(), (1,), msg=elapsed_q)
        finally:
            dcon.close()
            scon.close()

    def test_postgres_snowflake_week_boundary_and_guards(self):
        # Snowflake WEEK boundary -> Postgres truncates both operands to Monday week start
        sf_week = parse_one("SELECT DATEDIFF(WEEK, '2024-12-15', '2024-12-16')", read="snowflake")
        self.assertEqual(
            sf_week.copy().sql("postgres"),
            "SELECT CAST(EXTRACT(days FROM (DATE_TRUNC('WEEK', CAST('2024-12-16' AS TIMESTAMP)) - DATE_TRUNC('WEEK', CAST('2024-12-15' AS TIMESTAMP)))) / 7 AS BIGINT)",
        )

        # Non-boundary Presto/DuckDB WEEK -> Postgres stays elapsed (no DATE_TRUNC)
        presto_week = parse_one(
            "SELECT DATE_DIFF('week', DATE '2024-12-15', DATE '2024-12-16')", read="presto"
        )
        self.assertNotIn("DATE_TRUNC", presto_week.copy().sql("postgres"))

        # Malformed 0/1-arg DATEDIFF and copy=False idempotency
        for bad_sql in ("SELECT DATEDIFF()", "SELECT DATEDIFF(YEAR, '2024-01-01')"):
            bad = parse_one(bad_sql, read="snowflake", error_level=ErrorLevel.IGNORE)
            for target in ("duckdb", "sqlite", "postgres"):
                with self.subTest(bad_sql=bad_sql, target=target):
                    self.assertIsInstance(bad.copy().sql(target), str)

        for read_dialect, sql in (
            ("presto", "SELECT DATE_DIFF('month', DATE '2024-01-31', DATE '2024-02-01')"),
            ("snowflake", "SELECT DATEDIFF(QUARTER, '2024-01-01', '2024-04-01')"),
            ("snowflake", "SELECT DATEDIFF(WEEK, '2024-12-15', '2024-12-16')"),
        ):
            for target in ("duckdb", "sqlite", "postgres"):
                with self.subTest(read=read_dialect, target=target, sql=sql):
                    tree = parse_one(sql, read=read_dialect)
                    before = repr(tree)
                    first = tree.sql(target, copy=False)
                    second = tree.sql(target, copy=False)
                    self.assertEqual(first, second)
                    self.assertEqual(repr(tree), before)


if __name__ == "__main__":
    unittest.main()
