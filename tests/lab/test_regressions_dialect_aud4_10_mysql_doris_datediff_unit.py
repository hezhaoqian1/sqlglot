import unittest

import sqlglot
from sqlglot import ErrorLevel, UnsupportedError, exp


class TestAUD410MySQLDorisDateDiffUnit(unittest.TestCase):
    def test_non_day_units_use_timestampdiff_in_mysql_and_doris(self):
        cases = [
            (
                "bigquery",
                "SELECT DATE_DIFF(DATE '2024-04-01', DATE '2024-01-01', MONTH)",
                "SELECT (((YEAR(CAST('2024-04-01' AS DATE)) * 12) + MONTH(CAST('2024-04-01' AS DATE))) - ((YEAR(CAST('2024-01-01' AS DATE)) * 12) + MONTH(CAST('2024-01-01' AS DATE))))",
            ),
            (
                "duckdb",
                "SELECT DATE_DIFF('YEAR', DATE '2020-01-01', DATE '2024-01-01')",
                "SELECT (YEAR(CAST('2024-01-01' AS DATE)) - YEAR(CAST('2020-01-01' AS DATE)))",
            ),
            (
                "duckdb",
                "SELECT DATE_DIFF('months', a, b)",
                "SELECT (((YEAR(b) * 12) + MONTH(b)) - ((YEAR(a) * 12) + MONTH(a)))",
            ),
            (
                "snowflake",
                "SELECT DATEDIFF(HOUR, a, b)",
                "SELECT TIMESTAMPDIFF(HOUR, DATE_FORMAT(a, '%Y-%m-%d %H:00:00'), DATE_FORMAT(b, '%Y-%m-%d %H:00:00'))",
            ),
            (
                "presto",
                "SELECT DATE_DIFF('MINUTE', a, b)",
                "SELECT TIMESTAMPDIFF(MINUTE, a, b)",
            ),
            (
                "presto",
                "SELECT DATE_DIFF('SECOND', a, b)",
                "SELECT TIMESTAMPDIFF(SECOND, a, b)",
            ),
            (
                "bigquery",
                "SELECT DATE_DIFF(a, b, QUARTER)",
                "SELECT (((YEAR(a) * 4) + QUARTER(a)) - ((YEAR(b) * 4) + QUARTER(b)))",
            ),
            (
                "bigquery",
                "SELECT DATE_DIFF(a, b, WEEK(MONDAY))",
                "SELECT TIMESTAMPDIFF(WEEK, DATE_SUB(DATE(b), INTERVAL (WEEKDAY(b)) DAY), DATE_SUB(DATE(a), INTERVAL (WEEKDAY(a)) DAY))",
            ),
            (
                "tsql",
                "SELECT DATEDIFF(MONTH, '2024-01-01', '2024-04-01')",
                "SELECT (((YEAR(CAST('2024-04-01' AS DATETIME)) * 12) + MONTH(CAST('2024-04-01' AS DATETIME))) - ((YEAR(CAST('2024-01-01' AS DATETIME)) * 12) + MONTH(CAST('2024-01-01' AS DATETIME))))",
            ),
            (
                "",
                "SELECT TS_OR_DS_DIFF(a, b, 'MONTH')",
                "SELECT TIMESTAMPDIFF(MONTH, b, a)",
            ),
        ]

        for target in ("mysql", "doris"):
            for source, sql, expected in cases:
                with self.subTest(target=target, source=source, sql=sql):
                    gen = sqlglot.Dialect.get_or_raise(target).generator(
                        unsupported_level=ErrorLevel.RAISE
                    )
                    out = gen.generate(sqlglot.parse_one(sql, read=source))
                    self.assertEqual(out, expected)
                    self.assertEqual(gen.unsupported_messages, [])

        # MySQL supports MICROSECOND in TIMESTAMPDIFF; Apache Doris does not.
        self.assertEqual(
            sqlglot.transpile(
                "SELECT DATE_DIFF('MICROSECOND', a, b)",
                read="duckdb",
                write="mysql",
                unsupported_level=ErrorLevel.RAISE,
            )[0],
            "SELECT TIMESTAMPDIFF(MICROSECOND, a, b)",
        )
        with self.assertRaises(UnsupportedError):
            sqlglot.transpile(
                "SELECT DATE_DIFF('MICROSECOND', a, b)",
                read="duckdb",
                write="doris",
                unsupported_level=ErrorLevel.RAISE,
            )

    def test_day_and_default_units_stay_datediff(self):
        cases = [
            (
                "bigquery",
                "SELECT DATE_DIFF(DATE '2024-04-01', DATE '2024-01-01', DAY)",
                "SELECT DATEDIFF(CAST('2024-04-01' AS DATE), CAST('2024-01-01' AS DATE))",
            ),
            ("duckdb", "SELECT DATE_DIFF('days', a, b)", "SELECT DATEDIFF(b, a)"),
            ("presto", "SELECT DATE_DIFF('DAY', a, b)", "SELECT DATEDIFF(b, a)"),
            ("mysql", "SELECT DATEDIFF(a, b)", "SELECT DATEDIFF(a, b)"),
            ("hive", "SELECT DATEDIFF(a, b)", "SELECT DATEDIFF(a, b)"),
            ("", "SELECT TS_OR_DS_DIFF(a, b)", "SELECT DATEDIFF(a, b)"),
            ("", "SELECT TS_OR_DS_DIFF(a, b, 'DAY')", "SELECT DATEDIFF(a, b)"),
        ]

        for target in ("mysql", "doris"):
            for source, sql, expected in cases:
                with self.subTest(target=target, source=source, sql=sql):
                    out = sqlglot.transpile(
                        sql,
                        read=source,
                        write=target,
                        unsupported_level=ErrorLevel.RAISE,
                    )[0]
                    self.assertEqual(out, expected)

    def test_unsupported_units_warn_instead_of_silently_returning_days(self):
        for target in ("mysql", "doris"):
            for source, sql in (
                ("bigquery", "SELECT DATE_DIFF(a, b, MILLISECOND)"),
                ("tsql", "SELECT DATEDIFF(NANOSECOND, a, b)"),
                ("bigquery", "SELECT DATE_DIFF(a, b, ISOYEAR)"),
                ("clickhouse", "SELECT dateDiff('month', a, b, 'UTC')"),
                ("clickhouse", "SELECT dateDiff('day', a, b, 'UTC')"),
            ):
                with self.subTest(target=target, source=source, sql=sql):
                    with self.assertRaises(UnsupportedError):
                        sqlglot.transpile(
                            sql,
                            read=source,
                            write=target,
                            unsupported_level=ErrorLevel.RAISE,
                        )

    def test_copy_false_does_not_mutate_ts_or_ds_to_date_args(self):
        ast = exp.DateDiff(
            this=exp.TsOrDsToDate(this=exp.column("a")),
            expression=exp.TsOrDsToDate(this=exp.column("b")),
            unit=exp.var("MONTH"),
        )
        for target in ("mysql", "doris"):
            with self.subTest(target=target):
                gen = sqlglot.Dialect.get_or_raise(target).generator()
                out = gen.generate(ast, copy=False)
                self.assertEqual(out, "TIMESTAMPDIFF(MONTH, b, a)")
                self.assertIsInstance(ast.this, exp.TsOrDsToDate)
                self.assertIsInstance(ast.expression, exp.TsOrDsToDate)

    def test_starrocks_and_singlestore_subclasses_preserved(self):
        self.assertEqual(
            sqlglot.transpile("SELECT DATE_DIFF(a, b, MONTH)", read="bigquery", write="starrocks")[
                0
            ],
            "SELECT DATE_DIFF('MONTH', a, b)",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT DATEDIFF(quarter, a, b)",
                read="redshift",
                write="starrocks",
                unsupported_level=ErrorLevel.RAISE,
            )[0],
            "SELECT DATE_DIFF('QUARTER', b, a)",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT DATEDIFF(millisecond, a, b)",
                read="redshift",
                write="starrocks",
                unsupported_level=ErrorLevel.RAISE,
            )[0],
            "SELECT DATE_DIFF('MILLISECOND', b, a)",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT TS_OR_DS_DIFF(a, b)", write="starrocks")[0],
            "SELECT DATEDIFF(a, b)",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT DATE_DIFF(a, b, MONTH)", read="bigquery", write="singlestore"
            )[0],
            "SELECT TIMESTAMPDIFF(MONTH, b, a)",
        )
