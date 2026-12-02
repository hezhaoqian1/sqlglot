import sqlite3
import unittest

import duckdb
import sqlglot
from sqlglot import ErrorLevel, exp


class TestDT1dTimestampDiffAndDatetimeDiff(unittest.TestCase):
    """Cross-dialect TDD regressions for TimestampDiff & DatetimeDiff in SQLite, Postgres, and MySQL/Doris."""

    def test_mysql_timestampdiff_to_sqlite_exact_live(self):
        ddb = duckdb.connect()
        sq = sqlite3.connect(":memory:")

        # Calendar MONTH / QUARTER / YEAR and sub-day WEEK / DAY / HOUR / MINUTE / SECOND
        # Verified live against DuckDB 2.0.1 DATE_SUB(unit, start, end) (exact elapsed units).
        cases = [
            ("YEAR", "2023-12-31", "2024-01-01", 0),
            ("YEAR", "2024-01-01", "2024-12-31", 0),
            ("YEAR", "2024-01-01", "2025-01-01", 1),
            ("YEAR", "2024-02-29", "2025-02-28", 1),
            ("YEAR", "2025-01-01", "2024-01-01", -1),
            ("QUARTER", "2024-01-31", "2024-04-29", 0),
            ("QUARTER", "2024-01-31", "2024-04-30", 1),
            ("QUARTER", "2024-04-30", "2024-01-31", -1),
            ("MONTH", "2024-01-01", "2024-01-31", 0),
            ("MONTH", "2024-01-15", "2024-02-14", 0),
            ("MONTH", "2024-01-15", "2024-02-15", 1),
            ("MONTH", "2024-01-31", "2024-02-28", 0),
            ("MONTH", "2024-01-31", "2024-02-29", 1),
            ("MONTH", "2024-02-01", "2024-03-01", 1),
            ("MONTH", "2024-03-01", "2024-02-01", -1),
            ("WEEK", "2024-01-01", "2024-01-07", 0),
            ("WEEK", "2024-01-01", "2024-01-08", 1),
            ("DAY", "2024-01-01 23:00:00", "2024-01-02 01:00:00", 0),
            ("DAY", "2024-01-01 01:00:00", "2024-01-02 01:00:00", 1),
            ("DAY", "2004-01-10 00:00:00.100", "2004-01-11 00:00:00.100", 1),
            ("HOUR", "2024-01-01 00:00:00", "2024-01-01 01:00:00", 1),
            ("HOUR", "2024-01-01 02:00:00", "2024-01-01 03:00:00", 1),
            ("HOUR", "2024-01-01 00:15:00", "2024-01-01 01:00:00", 0),
            ("HOUR", "2024-01-01 01:00:00", "2024-01-01 00:15:00", 0),
            ("MINUTE", "2024-01-01 00:00:00", "2024-01-01 00:01:00", 1),
            ("MINUTE", "2024-01-01 00:00:15", "2024-01-01 00:01:00", 0),
            ("SECOND", "2024-01-01 00:00:00", "2024-01-01 00:00:01", 1),
            ("SECOND", "2024-01-01 00:00:00", "2024-01-01 00:00:10", 10),
            ("SECOND", "2024-01-01 00:00:00.9", "2024-01-01 00:00:01.1", 0),
            ("SECOND", "2024-01-01 00:00:00.1", "2024-01-01 00:00:01.1", 1),
        ]
        for unit, start, end, expected in cases:
            with self.subTest(unit=unit, start=start, end=end):
                mysql_q = f"SELECT TIMESTAMPDIFF({unit}, '{start}', '{end}')"
                sqlite_sql = sqlglot.transpile(
                    mysql_q,
                    read="mysql",
                    write="sqlite",
                    unsupported_level=ErrorLevel.RAISE,
                )[0]
                self.assertNotIn("TIMESTAMPDIFF", sqlite_sql)
                sq_val = sq.execute(sqlite_sql).fetchone()[0]
                ddb_val = ddb.execute(
                    f"SELECT DATE_SUB('{unit.lower()}', TIMESTAMP '{start}', TIMESTAMP '{end}')"
                ).fetchone()[0]
                self.assertEqual(sq_val, expected, sqlite_sql)
                self.assertEqual(ddb_val, expected)

    def test_bigquery_timestamp_diff_and_datetime_diff_to_sqlite_live(self):
        ddb = duckdb.connect()
        sq = sqlite3.connect(":memory:")

        # BigQuery TIMESTAMP_DIFF counts elapsed whole units
        ts_cases = [
            (
                "SELECT TIMESTAMP_DIFF(TIMESTAMP '2024-01-02 01:00:00', TIMESTAMP '2024-01-01 23:00:00', DAY)",
                0,
            ),
            (
                "SELECT TIMESTAMP_DIFF(TIMESTAMP '2024-01-01 01:00:00', TIMESTAMP '2024-01-01 00:15:00', HOUR)",
                0,
            ),
            (
                "SELECT TIMESTAMP_DIFF(TIMESTAMP '2024-01-01 01:00:00', TIMESTAMP '2024-01-01 00:00:00', HOUR)",
                1,
            ),
            (
                "SELECT TIMESTAMP_DIFF(TIMESTAMP '2024-01-01 00:00:01.1', TIMESTAMP '2024-01-01 00:00:00.9', SECOND)",
                0,
            ),
            (
                "SELECT TIMESTAMP_DIFF(TIMESTAMP '2024-01-01 00:00:00.3', TIMESTAMP '2024-01-01 00:00:00.0', MILLISECOND)",
                300,
            ),
            (
                "SELECT TIMESTAMP_DIFF(TIMESTAMP '2024-01-01 00:00:00.001', TIMESTAMP '2024-01-01 00:00:00.000', MILLISECOND)",
                1,
            ),
            (
                "SELECT TIMESTAMP_DIFF(TIMESTAMP '2024-01-01 00:00:00.0', TIMESTAMP '2024-01-01 00:00:00.3', MILLISECOND)",
                -300,
            ),
            (
                "SELECT TIMESTAMP_DIFF(TIMESTAMP '2024-01-01 00:00:00.3', TIMESTAMP '2024-01-01 00:00:00.0', MICROSECOND)",
                300000,
            ),
            (
                "SELECT TIMESTAMP_DIFF(TIMESTAMP '2024-01-01 00:00:00.3', TIMESTAMP '2024-01-01 00:00:00.0', NANOSECOND)",
                300000000,
            ),
        ]
        for q, expected in ts_cases:
            with self.subTest(kind="TIMESTAMP_DIFF", q=q):
                sqlite_sql = sqlglot.transpile(q, read="bigquery", write="sqlite")[0]
                self.assertEqual(sq.execute(sqlite_sql).fetchone()[0], expected, sqlite_sql)

        # BigQuery DATETIME_DIFF counts calendar boundary crossings (date_part_boundary=True)
        dt_cases = [
            (
                "SELECT DATETIME_DIFF(DATETIME '2024-01-01 00:00:00', DATETIME '2023-12-31 23:59:59', YEAR)",
                1,
            ),
            (
                "SELECT DATETIME_DIFF(DATETIME '2024-04-01 00:00:00', DATETIME '2024-03-31 23:59:59', QUARTER)",
                1,
            ),
            (
                "SELECT DATETIME_DIFF(DATETIME '2024-02-01 00:00:00', DATETIME '2024-01-31 23:59:59', MONTH)",
                1,
            ),
            (
                "SELECT DATETIME_DIFF(DATETIME '2024-01-08 00:00:00', DATETIME '2024-01-07 23:59:59', ISOWEEK)",
                1,
            ),
            (
                "SELECT DATETIME_DIFF(DATETIME '2024-01-07 00:00:00', DATETIME '2024-01-06 23:59:59', WEEK(SUNDAY))",
                1,
            ),
            (
                "SELECT DATETIME_DIFF(DATETIME '2024-01-02 00:00:01', DATETIME '2024-01-01 23:59:59', DAY)",
                1,
            ),
            (
                "SELECT DATETIME_DIFF(DATETIME '2024-01-01 01:00:00', DATETIME '2024-01-01 00:59:59', HOUR)",
                1,
            ),
            (
                "SELECT DATETIME_DIFF(DATETIME '2024-01-01 00:01:00', DATETIME '2024-01-01 00:00:59', MINUTE)",
                1,
            ),
            (
                "SELECT DATETIME_DIFF(DATETIME '2024-01-01 00:00:01.000', DATETIME '2024-01-01 00:00:00.500', MILLISECOND)",
                500,
            ),
            (
                "SELECT DATETIME_DIFF(DATETIME '2024-01-01 00:00:01.000', DATETIME '2024-01-01 00:00:00.500', MICROSECOND)",
                500000,
            ),
        ]
        for q, expected in dt_cases:
            with self.subTest(kind="DATETIME_DIFF", q=q):
                sqlite_sql = sqlglot.transpile(q, read="bigquery", write="sqlite")[0]
                self.assertNotIn("DATETIME_DIFF", sqlite_sql)
                self.assertEqual(sq.execute(sqlite_sql).fetchone()[0], expected, sqlite_sql)
                # Compare with DuckDB boundary DATE_DIFF where supported
                if "WEEK" not in q:
                    duck_sql = sqlglot.transpile(q, read="bigquery", write="duckdb")[0]
                    self.assertEqual(ddb.execute(duck_sql).fetchone()[0], expected)

    def test_timestampdiff_and_datetimediff_to_postgres_and_mysql(self):
        # Postgres: TimestampDiff uses TRUNC() before CAST AS BIGINT (no half-away-from-zero rounding)
        pg_cases = [
            (
                "mysql",
                "SELECT TIMESTAMPDIFF(HOUR, '2024-01-01 00:15:00', '2024-01-01 01:00:00')",
                "SELECT CAST(TRUNC(EXTRACT(epoch FROM CAST('2024-01-01 01:00:00' AS TIMESTAMP) - CAST('2024-01-01 00:15:00' AS TIMESTAMP)) / 3600) AS BIGINT)",
            ),
            (
                "mysql",
                "SELECT TIMESTAMPDIFF(DAY, '2024-01-01 23:00:00', '2024-01-02 01:00:00')",
                "SELECT CAST(TRUNC(EXTRACT(epoch FROM CAST('2024-01-02 01:00:00' AS TIMESTAMP) - CAST('2024-01-01 23:00:00' AS TIMESTAMP)) / 86400) AS BIGINT)",
            ),
            (
                "mysql",
                "SELECT TIMESTAMPDIFF(WEEK, '2024-01-01', '2024-01-06')",
                "SELECT CAST(TRUNC(EXTRACT(days FROM (CAST('2024-01-06' AS TIMESTAMP) - CAST('2024-01-01' AS TIMESTAMP))) / 7) AS BIGINT)",
            ),
            (
                "mysql",
                "SELECT TIMESTAMPDIFF(QUARTER, '2024-01-01', '2024-03-01')",
                "SELECT CAST(EXTRACT(year FROM AGE(CAST('2024-03-01' AS TIMESTAMP), CAST('2024-01-01' AS TIMESTAMP))) * 4 + TRUNC(EXTRACT(month FROM AGE(CAST('2024-03-01' AS TIMESTAMP), CAST('2024-01-01' AS TIMESTAMP))) / 3) AS BIGINT)",
            ),
            (
                "mysql",
                "SELECT TIMESTAMPDIFF(MONTH, '2024-01-15', '2024-02-14')",
                "SELECT CAST(EXTRACT(year FROM AGE(CAST('2024-02-14' AS TIMESTAMP), CAST('2024-01-15' AS TIMESTAMP))) * 12 + EXTRACT(month FROM AGE(CAST('2024-02-14' AS TIMESTAMP), CAST('2024-01-15' AS TIMESTAMP))) AS BIGINT)",
            ),
            (
                "mysql",
                "SELECT TIMESTAMPDIFF(YEAR, '2023-12-31', '2024-01-01')",
                "SELECT CAST(EXTRACT(year FROM AGE(CAST('2024-01-01' AS TIMESTAMP), CAST('2023-12-31' AS TIMESTAMP))) AS BIGINT)",
            ),
            (
                "bigquery",
                "SELECT TIMESTAMP_DIFF(b, a, NANOSECOND)",
                "SELECT CAST(TRUNC(EXTRACT(epoch FROM CAST(b AS TIMESTAMP) - CAST(a AS TIMESTAMP)) * 1000000000) AS BIGINT)",
            ),
            (
                "bigquery",
                "SELECT DATETIME_DIFF(DATETIME '2024-02-01 00:00:00', DATETIME '2024-01-31 23:59:59', MONTH)",
                "SELECT CAST(EXTRACT(year FROM AGE(DATE_TRUNC('MONTH', CAST(CAST('2024-02-01 00:00:00' AS TIMESTAMP) AS TIMESTAMP)), DATE_TRUNC('MONTH', CAST(CAST('2024-01-31 23:59:59' AS TIMESTAMP) AS TIMESTAMP)))) * 12 + EXTRACT(month FROM AGE(DATE_TRUNC('MONTH', CAST(CAST('2024-02-01 00:00:00' AS TIMESTAMP) AS TIMESTAMP)), DATE_TRUNC('MONTH', CAST(CAST('2024-01-31 23:59:59' AS TIMESTAMP) AS TIMESTAMP)))) AS BIGINT)",
            ),
        ]
        for src, q, expected in pg_cases:
            with self.subTest(target="postgres", src=src, q=q):
                out = sqlglot.transpile(q, read=src, write="postgres")[0]
                self.assertEqual(out, expected)

        # MySQL & Doris: BigQuery DATETIME_DIFF lowers to exact boundary-counting SQL (never DATETIME_DIFF)
        bq_dt = "SELECT DATETIME_DIFF(DATETIME '2024-02-01 00:00:00', DATETIME '2024-01-31 23:59:59', MONTH)"
        expected_mysql = "SELECT (((YEAR(CAST('2024-02-01 00:00:00' AS DATETIME)) * 12) + MONTH(CAST('2024-02-01 00:00:00' AS DATETIME))) - ((YEAR(CAST('2024-01-31 23:59:59' AS DATETIME)) * 12) + MONTH(CAST('2024-01-31 23:59:59' AS DATETIME))))"
        for tgt in ("mysql", "doris"):
            with self.subTest(target=tgt):
                self.assertEqual(
                    sqlglot.transpile(bq_dt, read="bigquery", write=tgt)[0], expected_mysql
                )

    def test_copy_false_non_mutation_and_malformed(self):
        for src, q in (
            ("mysql", "SELECT TIMESTAMPDIFF(MONTH, a, b)"),
            ("mysql", "SELECT TIMESTAMPDIFF(HOUR, a, b)"),
            ("bigquery", "SELECT DATETIME_DIFF(a, b, MONTH)"),
            ("bigquery", "SELECT DATETIME_DIFF(a, b, WEEK(SUNDAY))"),
        ):
            for tgt in ("sqlite", "postgres", "mysql"):
                with self.subTest(src=src, tgt=tgt, q=q):
                    ast = sqlglot.parse_one(q, read=src)
                    before_repr = repr(ast)
                    before_parents = [(id(n), id(n.parent)) for n in ast.walk()]
                    out1 = ast.sql(tgt, copy=False)
                    out2 = ast.sql(tgt, copy=False)
                    self.assertEqual(out1, out2)
                    self.assertEqual(repr(ast), before_repr)
                    self.assertEqual([(id(n), id(n.parent)) for n in ast.walk()], before_parents)

        # Malformed TimestampDiff / DatetimeDiff with missing operands must not crash
        for cls in (exp.TimestampDiff, exp.DatetimeDiff):
            for tgt in ("sqlite", "postgres", "mysql"):
                self.assertIsInstance(cls(unit=exp.var("MONTH")).sql(tgt), str)


if __name__ == "__main__":
    unittest.main()
