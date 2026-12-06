from contextlib import closing
import sqlite3
import unittest

import duckdb

from sqlglot import ErrorLevel, exp, parse_one


class TestTSQLD2DateDiffBoundaryWeek(unittest.TestCase):
    def setUp(self) -> None:
        self.con = duckdb.connect()

    def tearDown(self) -> None:
        self.con.close()

    def test_tsql_datediff_ast_boundary_and_sunday_week(self):
        for dialect, ts_type in (("tsql", "DATETIME2"), ("fabric", "DATETIME2(6)")):
            for fn in ("DATEDIFF", "DATEDIFF_BIG"):
                for unit in ("week", "WEEK", "wk", "ww"):
                    tree = parse_one(f"SELECT {fn}({unit}, a, b)", read=dialect)
                    diff = tree.find(exp.DateDiff)
                    self.assertIsNotNone(diff)
                    assert diff is not None
                    self.assertTrue(diff.args.get("date_part_boundary"))
                    self.assertIsInstance(diff.args.get("unit"), exp.WeekStart)
                    self.assertEqual(diff.args["unit"].name.upper(), "SUNDAY")
                    self.assertEqual(
                        tree.sql(dialect, unsupported_level=ErrorLevel.RAISE),
                        f"SELECT {fn}(WEEK, CAST(a AS {ts_type}), CAST(b AS {ts_type}))",
                    )

        # Non-week units and unconverted numeric operands also mark date_part_boundary=True
        for sql in (
            "SELECT DATEDIFF(DAY, a, b)",
            "SELECT DATEDIFF_BIG(HOUR, 1.5, '2021-01-01')",
            "SELECT DATEDIFF(WEEK, 1.5, '2021-01-01')",
        ):
            diff = parse_one(sql, read="tsql").find(exp.DateDiff)
            assert diff is not None
            self.assertTrue(diff.args.get("date_part_boundary"))

        # Comment attached to the unit is preserved
        commented = parse_one("SELECT DATEDIFF(wk /* wk */, a, b)", read="tsql")
        diff = commented.find(exp.DateDiff)
        assert diff is not None
        self.assertEqual(diff.args["unit"].comments, [" wk "])

    def test_tsql_datediff_duckdb_live_semantics(self):
        cases = [
            # Saturday 23:59:59 -> Sunday 00:00:01 crosses 1 Sunday week boundary
            ("SELECT DATEDIFF(WEEK, '2024-01-06 23:59:59', '2024-01-07 00:00:01')", 1),
            ("SELECT DATEDIFF(wk, '2024-01-06', '2024-01-07')", 1),
            # Sunday -> Monday stays inside the same Sunday..Saturday week
            ("SELECT DATEDIFF(ww, '2024-01-07', '2024-01-08')", 0),
            ("SELECT DATEDIFF(WEEK, '2024-01-07', '2024-01-13')", 0),
            # Reverse Sunday -> Saturday crosses -1 boundary
            ("SELECT DATEDIFF(WEEK, '2024-01-07', '2024-01-06')", -1),
            # Saturday -> Sunday of the following week crosses 2 boundaries
            ("SELECT DATEDIFF_BIG(WEEK, '2024-01-06', '2024-01-14')", 2),
            # T-SQL integer anchor 0 = Monday 1900-01-01 -> Sunday 1900-01-07 = 1 week
            ("SELECT DATEDIFF(WEEK, 0, '1900-01-07')", 1),
            # Non-week boundary crossings
            ("SELECT DATEDIFF(DAY, '2024-01-01 23:59:59', '2024-01-02 00:00:01')", 1),
            ("SELECT DATEDIFF(MONTH, '2024-01-31 23:59:59', '2024-02-01 00:00:01')", 1),
            ("SELECT DATEDIFF(YEAR, '2023-12-31 23:59:59', '2024-01-01 00:00:01')", 1),
            # NULL propagation
            ("SELECT DATEDIFF(WEEK, NULL, '2024-01-07')", None),
        ]
        for tsql, expected in cases:
            with self.subTest(tsql=tsql):
                duck_sql = parse_one(tsql, read="tsql").sql(
                    "duckdb", unsupported_level=ErrorLevel.RAISE
                )
                row = self.con.execute(duck_sql).fetchone()
                self.assertIsNotNone(row)
                assert row is not None
                self.assertEqual(row[0], expected, msg=f"duckdb sql: {duck_sql}")

    def test_tsql_and_bigquery_datediff_sqlite_live_semantics(self):
        tsql_cases = [
            ("SELECT DATEDIFF(DAY, '2024-01-01 23:59:59', '2024-01-02 00:00:01')", 1),
            ("SELECT DATEDIFF(DAY, '2024-01-02 00:00:01', '2024-01-01 23:59:59')", -1),
            ("SELECT DATEDIFF(WEEK, '2024-01-06 23:59:59', '2024-01-07 00:00:01')", 1),
            ("SELECT DATEDIFF(wk, '2024-01-07', '2024-01-08')", 0),
            ("SELECT DATEDIFF(ww, '2024-01-07', '2024-01-13')", 0),
            ("SELECT DATEDIFF(WEEK, '2024-01-07', '2024-01-06')", -1),
            ("SELECT DATEDIFF_BIG(WEEK, '2024-01-06', '2024-01-14')", 2),
            ("SELECT DATEDIFF(WEEK, '2024-01-01', '2024-01-15')", 2),
            ("SELECT DATEDIFF(WEEK, 0, '1900-01-07')", 1),
            ("SELECT DATEDIFF(WEEK, NULL, '2024-01-07')", None),
        ]
        bq_cases = [
            ("SELECT DATE_DIFF(DATE '2024-01-07', DATE '2024-01-06', WEEK)", 1),
            ("SELECT DATE_DIFF(DATE '2024-01-07', DATE '2024-01-06', WEEK(MONDAY))", 0),
            ("SELECT DATE_DIFF(DATE '2024-01-07', DATE '2024-01-06', ISOWEEK)", 0),
            ("SELECT DATE_DIFF(DATE '2024-01-08', DATE '2024-01-07', ISOWEEK)", 1),
            # 2024-01-10 is Wed, 2024-01-11 is Thu -> crosses Thursday week start
            ("SELECT DATE_DIFF(DATE '2024-01-11', DATE '2024-01-10', WEEK(THURSDAY))", 1),
            ("SELECT DATE_DIFF(DATE '2024-01-10', DATE '2024-01-04', WEEK(THURSDAY))", 0),
        ]
        with closing(sqlite3.connect(":memory:")) as conn:
            for tsql, expected in tsql_cases:
                with self.subTest(tsql=tsql):
                    sq = parse_one(tsql, read="tsql").sql(
                        "sqlite", unsupported_level=ErrorLevel.RAISE
                    )
                    self.assertEqual(conn.execute(sq).fetchone()[0], expected, msg=sq)
            for bq, expected in bq_cases:
                with self.subTest(bq=bq):
                    sq = parse_one(bq, read="bigquery").sql(
                        "sqlite", unsupported_level=ErrorLevel.RAISE
                    )
                    self.assertEqual(conn.execute(sq).fetchone()[0], expected, msg=sq)

            # Non-boundary complete-week diff in SQLite divides elapsed days by 7.0
            non_boundary = parse_one("SELECT DATEDIFF('2024-01-15', '2024-01-01', 'week')").sql(
                "sqlite", unsupported_level=ErrorLevel.RAISE
            )
            self.assertEqual(conn.execute(non_boundary).fetchone()[0], 2, msg=non_boundary)
            non_boundary_partial = parse_one(
                "SELECT DATEDIFF('2024-01-14', '2024-01-01', 'week')"
            ).sql("sqlite", unsupported_level=ErrorLevel.RAISE)
            self.assertEqual(
                conn.execute(non_boundary_partial).fetchone()[0], 1, msg=non_boundary_partial
            )

    def test_postgres_presto_boundary_and_weekstart_transpilation(self):
        # T-SQL -> Postgres: DAY uses DATE subtraction; HOUR/MONTH/YEAR truncate to boundary
        self.assertEqual(
            parse_one(
                "SELECT DATEDIFF(DAY, '2024-01-01 23:59:59', '2024-01-02 00:00:01')", read="tsql"
            ).sql("postgres"),
            "SELECT (CAST(CAST('2024-01-02 00:00:01' AS TIMESTAMP) AS DATE) - CAST(CAST('2024-01-01 23:59:59' AS TIMESTAMP) AS DATE))",
        )
        self.assertIn(
            "DATE_TRUNC('HOUR'",
            parse_one(
                "SELECT DATEDIFF(HOUR, '2024-01-01 10:59:59', '2024-01-01 11:00:01')", read="tsql"
            ).sql("postgres"),
        )
        self.assertIn(
            "DATE_TRUNC('MONTH'",
            parse_one("SELECT DATEDIFF(MONTH, '2024-01-31', '2024-02-01')", read="tsql").sql(
                "postgres"
            ),
        )

        # T-SQL & BigQuery WEEK/ISOWEEK -> Postgres emit shifted DATE_TRUNC('WEEK', ...) / 7
        # Execute generated Postgres SQL in DuckDB (compatible syntax/semantics) to verify values
        pg_live_cases = [
            ("tsql", "SELECT DATEDIFF(WEEK, '2024-01-06 23:59:59', '2024-01-07 00:00:01')", 1),
            ("tsql", "SELECT DATEDIFF(wk, '2024-01-07', '2024-01-08')", 0),
            ("tsql", "SELECT DATEDIFF(WEEK, '2024-01-07', '2024-01-06')", -1),
            ("tsql", "SELECT DATEDIFF_BIG(WEEK, '2024-01-06', '2024-01-14')", 2),
            ("tsql", "SELECT DATEDIFF(WEEK, '2024-01-08', '2026-01-15')", 105),
            ("bigquery", "SELECT DATE_DIFF(DATE '2024-01-07', DATE '2024-01-06', WEEK)", 1),
            ("bigquery", "SELECT DATE_DIFF(DATE '2024-01-07', DATE '2024-01-06', WEEK(MONDAY))", 0),
            ("bigquery", "SELECT DATE_DIFF(DATE '2024-01-08', DATE '2024-01-07', ISOWEEK)", 1),
            (
                "bigquery",
                "SELECT DATE_DIFF(DATE '2024-01-11', DATE '2024-01-10', WEEK(THURSDAY))",
                1,
            ),
        ]
        for dialect, sql, expected in pg_live_cases:
            with self.subTest(dialect=dialect, sql=sql):
                pg_sql = parse_one(sql, read=dialect).sql(
                    "postgres", unsupported_level=ErrorLevel.RAISE
                )
                self.assertIn("DATE_TRUNC('WEEK'", pg_sql)
                self.assertIn("/ 7 AS BIGINT", pg_sql)
                row = self.con.execute(pg_sql).fetchone()
                assert row is not None
                self.assertEqual(row[0], expected, msg=f"postgres sql: {pg_sql}")

        # Presto/Trino truncate operands and shift Sunday weeks
        for target in ("presto", "trino"):
            self.assertEqual(
                parse_one(
                    "SELECT DATEDIFF(DAY, '2024-01-01 23:59:59', '2024-01-02 00:00:01')",
                    read="tsql",
                ).sql(target),
                "SELECT DATE_DIFF('DAY', DATE_TRUNC('DAY', CAST('2024-01-01 23:59:59' AS TIMESTAMP)), DATE_TRUNC('DAY', CAST('2024-01-02 00:00:01' AS TIMESTAMP)))",
            )
            self.assertEqual(
                parse_one("SELECT DATEDIFF(WEEK, '2024-01-06', '2024-01-07')", read="tsql").sql(
                    target
                ),
                "SELECT DATE_DIFF('WEEK', DATE_TRUNC('WEEK', CAST('2024-01-06' AS TIMESTAMP) + INTERVAL '1' DAY), DATE_TRUNC('WEEK', CAST('2024-01-07' AS TIMESTAMP) + INTERVAL '1' DAY))",
            )

        # Positive control: non-boundary WEEK diff into Postgres stays un-truncated
        self.assertEqual(
            parse_one("SELECT DATE_DIFF('WEEK', '2024-01-01', '2024-01-15')", read="duckdb").sql(
                "postgres"
            ),
            "SELECT CAST(EXTRACT(days FROM (CAST('2024-01-15' AS TIMESTAMP) - CAST('2024-01-01' AS TIMESTAMP))) / 7 AS BIGINT)",
        )

    def test_cross_dialect_weekstart_non_regression(self):
        # Hive/Spark2 keep / 7, Exasol keeps WEEKS_BETWEEN, Redshift keeps DATEDIFF
        q = parse_one("SELECT DATEDIFF(WEEK, '2024-01-01', '2024-01-15')", read="tsql")
        self.assertEqual(
            q.copy().sql("hive"),
            "SELECT CAST(DATEDIFF(CAST('2024-01-15' AS TIMESTAMP), CAST('2024-01-01' AS TIMESTAMP)) / 7 AS INT)",
        )
        self.assertEqual(
            q.copy().sql("spark2"),
            "SELECT CAST(DATEDIFF(CAST('2024-01-15' AS TIMESTAMP), CAST('2024-01-01' AS TIMESTAMP)) / 7 AS INT)",
        )
        self.assertEqual(
            q.copy().sql("exasol"),
            "SELECT WEEKS_BETWEEN(CAST('2024-01-15' AS TIMESTAMP), CAST('2024-01-01' AS TIMESTAMP))",
        )
        self.assertEqual(
            q.copy().sql("redshift"),
            "SELECT DATEDIFF(WEEK, CAST('2024-01-01' AS TIMESTAMP), CAST('2024-01-15' AS TIMESTAMP))",
        )
