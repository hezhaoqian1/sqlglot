import unittest

from sqlglot import ErrorLevel, exp, parse_one, transpile
from sqlglot.optimizer.annotate_types import annotate_types


class TestMySQLDateDiffBoundaryDT1c(unittest.TestCase):
    """Cross-dialect tests for date_part_boundary DATEDIFF lowering in MySQL & Doris."""

    def test_boundary_datediff_to_mysql_and_doris(self):
        cases = [
            # YEAR boundary crossing ('2023-12-31' -> '2024-01-01' = 1, not TIMESTAMPDIFF 0)
            (
                "snowflake",
                "SELECT DATEDIFF(YEAR, DATE '2023-12-31', DATE '2024-01-01')",
                "mysql",
                "SELECT (YEAR(CAST('2024-01-01' AS DATE)) - YEAR(CAST('2023-12-31' AS DATE)))",
            ),
            (
                "duckdb",
                "SELECT DATE_DIFF('year', DATE '2023-12-31', DATE '2024-01-01')",
                "mysql",
                "SELECT (YEAR(CAST('2024-01-01' AS DATE)) - YEAR(CAST('2023-12-31' AS DATE)))",
            ),
            (
                "bigquery",
                "SELECT DATE_DIFF(DATE '2024-01-01', DATE '2023-12-31', YEAR)",
                "doris",
                "SELECT (YEAR(CAST('2024-01-01' AS DATE)) - YEAR(CAST('2023-12-31' AS DATE)))",
            ),
            # QUARTER boundary crossing ('2024-03-31' -> '2024-04-01' = 1)
            (
                "snowflake",
                "SELECT DATEDIFF(QUARTER, DATE '2024-03-31', DATE '2024-04-01')",
                "mysql",
                "SELECT (((YEAR(CAST('2024-04-01' AS DATE)) * 4) + QUARTER(CAST('2024-04-01' AS DATE))) - ((YEAR(CAST('2024-03-31' AS DATE)) * 4) + QUARTER(CAST('2024-03-31' AS DATE))))",
            ),
            # MONTH boundary crossing ('2024-01-31' -> '2024-02-01' = 1)
            (
                "snowflake",
                "SELECT DATEDIFF(MONTH, DATE '2024-01-31', DATE '2024-02-01')",
                "mysql",
                "SELECT (((YEAR(CAST('2024-02-01' AS DATE)) * 12) + MONTH(CAST('2024-02-01' AS DATE))) - ((YEAR(CAST('2024-01-31' AS DATE)) * 12) + MONTH(CAST('2024-01-31' AS DATE))))",
            ),
            (
                "tsql",
                "SELECT DATEDIFF(MONTH, CAST('2024-01-31' AS DATE), CAST('2024-02-01' AS DATE))",
                "mysql",
                "SELECT (((YEAR(CAST(CAST('2024-02-01' AS DATE) AS DATETIME)) * 12) + MONTH(CAST(CAST('2024-02-01' AS DATE) AS DATETIME))) - ((YEAR(CAST(CAST('2024-01-31' AS DATE) AS DATETIME)) * 12) + MONTH(CAST(CAST('2024-01-31' AS DATE) AS DATETIME))))",
            ),
            # WEEK / ISOWEEK / WEEK(SUNDAY) boundary crossings
            (
                "snowflake",
                "SELECT DATEDIFF(WEEK, DATE '2024-01-07', DATE '2024-01-08')",
                "mysql",
                "SELECT TIMESTAMPDIFF(WEEK, DATE_SUB(DATE(CAST('2024-01-07' AS DATE)), INTERVAL (WEEKDAY(CAST('2024-01-07' AS DATE))) DAY), DATE_SUB(DATE(CAST('2024-01-08' AS DATE)), INTERVAL (WEEKDAY(CAST('2024-01-08' AS DATE))) DAY))",
            ),
            (
                "bigquery",
                "SELECT DATE_DIFF(DATE '2024-01-08', DATE '2024-01-07', ISOWEEK)",
                "mysql",
                "SELECT TIMESTAMPDIFF(WEEK, DATE_SUB(DATE(CAST('2024-01-07' AS DATE)), INTERVAL (WEEKDAY(CAST('2024-01-07' AS DATE))) DAY), DATE_SUB(DATE(CAST('2024-01-08' AS DATE)), INTERVAL (WEEKDAY(CAST('2024-01-08' AS DATE))) DAY))",
            ),
            (
                "bigquery",
                "SELECT DATE_DIFF(DATE '2024-01-07', DATE '2024-01-06', WEEK(SUNDAY))",
                "mysql",
                "SELECT TIMESTAMPDIFF(WEEK, DATE_SUB(DATE(CAST('2024-01-06' AS DATE)), INTERVAL ((WEEKDAY(CAST('2024-01-06' AS DATE)) + 1) % 7) DAY), DATE_SUB(DATE(CAST('2024-01-07' AS DATE)), INTERVAL ((WEEKDAY(CAST('2024-01-07' AS DATE)) + 1) % 7) DAY))",
            ),
            (
                "tsql",
                "SELECT DATEDIFF(WEEK, a, b)",
                "mysql",
                "SELECT TIMESTAMPDIFF(WEEK, DATE_SUB(DATE(CAST(a AS DATETIME)), INTERVAL ((WEEKDAY(CAST(a AS DATETIME)) + 1) % 7) DAY), DATE_SUB(DATE(CAST(b AS DATETIME)), INTERVAL ((WEEKDAY(CAST(b AS DATETIME)) + 1) % 7) DAY))",
            ),
            # DAY stays native MySQL DATEDIFF (counts midnight boundaries)
            (
                "snowflake",
                "SELECT DATEDIFF(DAY, TIMESTAMP '2024-01-01 23:59:59', TIMESTAMP '2024-01-02 00:00:01')",
                "mysql",
                "SELECT DATEDIFF(CAST('2024-01-02 00:00:01' AS DATETIME), CAST('2024-01-01 23:59:59' AS DATETIME))",
            ),
            # HOUR / MINUTE / SECOND boundary crossings truncate to unit before TIMESTAMPDIFF
            (
                "snowflake",
                "SELECT DATEDIFF(HOUR, TIMESTAMP '2024-01-01 00:59:59', TIMESTAMP '2024-01-01 01:00:00')",
                "mysql",
                "SELECT TIMESTAMPDIFF(HOUR, DATE_FORMAT(CAST('2024-01-01 00:59:59' AS DATETIME), '%Y-%m-%d %H:00:00'), DATE_FORMAT(CAST('2024-01-01 01:00:00' AS DATETIME), '%Y-%m-%d %H:00:00'))",
            ),
            (
                "snowflake",
                "SELECT DATEDIFF(MINUTE, TIMESTAMP '2024-01-01 00:00:59', TIMESTAMP '2024-01-01 00:01:00')",
                "mysql",
                "SELECT TIMESTAMPDIFF(MINUTE, DATE_FORMAT(CAST('2024-01-01 00:00:59' AS DATETIME), '%Y-%m-%d %H:%i:00'), DATE_FORMAT(CAST('2024-01-01 00:01:00' AS DATETIME), '%Y-%m-%d %H:%i:00'))",
            ),
            (
                "snowflake",
                "SELECT DATEDIFF(SECOND, TIMESTAMP '2024-01-01 00:00:00.9', TIMESTAMP '2024-01-01 00:00:01.1')",
                "mysql",
                "SELECT TIMESTAMPDIFF(SECOND, DATE_FORMAT(CAST('2024-01-01 00:00:00.9' AS DATETIME), '%Y-%m-%d %H:%i:%s'), DATE_FORMAT(CAST('2024-01-01 00:00:01.1' AS DATETIME), '%Y-%m-%d %H:%i:%s'))",
            ),
            # Precedence safety inside multiplication and negation
            (
                "snowflake",
                "SELECT DATEDIFF(YEAR, a, b) * 2, -DATEDIFF(MONTH, a, b)",
                "mysql",
                "SELECT (YEAR(b) - YEAR(a)) * 2, -(((YEAR(b) * 12) + MONTH(b)) - ((YEAR(a) * 12) + MONTH(a)))",
            ),
        ]
        for src, sql, tgt, expected in cases:
            with self.subTest(src=src, sql=sql, tgt=tgt):
                out = parse_one(sql, read=src).sql(tgt, unsupported_level=ErrorLevel.RAISE)
                self.assertEqual(out, expected)

    def test_elapsed_unit_diffs_stay_timestampdiff(self):
        # Non-boundary TIMESTAMPDIFF / DuckDB DATE_DIFF('week') / Presto DATE_DIFF must stay elapsed
        cases = [
            (
                "mysql",
                "SELECT TIMESTAMPDIFF(YEAR, '2023-12-31', '2024-01-01')",
                "SELECT TIMESTAMPDIFF(YEAR, '2023-12-31', '2024-01-01')",
            ),
            (
                "bigquery",
                "SELECT TIMESTAMP_DIFF(a, b, MONTH)",
                "SELECT TIMESTAMPDIFF(MONTH, b, a)",
            ),
            (
                "duckdb",
                "SELECT DATE_DIFF('week', DATE '2024-01-07', DATE '2024-01-08')",
                "SELECT TIMESTAMPDIFF(WEEK, CAST('2024-01-07' AS DATE), CAST('2024-01-08' AS DATE))",
            ),
            (
                "presto",
                "SELECT DATE_DIFF('MONTH', DATE '2024-01-31', DATE '2024-02-01')",
                "SELECT TIMESTAMPDIFF(MONTH, CAST('2024-01-31' AS DATE), CAST('2024-02-01' AS DATE))",
            ),
            # AUDIT-5: Presto DATE_DIFF('day', ...) counts 24-hour elapsed periods on timestamps
            (
                "presto",
                "SELECT DATE_DIFF('day', TIMESTAMP '2024-01-01 23:00:00', TIMESTAMP '2024-01-02 01:00:00')",
                "SELECT TIMESTAMPDIFF(DAY, CAST('2024-01-01 23:00:00' AS DATETIME), CAST('2024-01-02 01:00:00' AS DATETIME))",
            ),
            # DATE-only Presto DATE_DIFF('day', ...) keeps native DATEDIFF
            (
                "presto",
                "SELECT DATE_DIFF('day', DATE '2024-01-01', DATE '2024-01-02')",
                "SELECT DATEDIFF(CAST('2024-01-02' AS DATE), CAST('2024-01-01' AS DATE))",
            ),
        ]
        for src, sql, expected in cases:
            with self.subTest(src=src, sql=sql):
                self.assertEqual(transpile(sql, read=src, write="mysql")[0], expected)

        # Annotated TIMESTAMP columns under Presto DATE_DIFF('day', ...) also emit TIMESTAMPDIFF
        annotated = annotate_types(
            parse_one("SELECT DATE_DIFF('day', t.a, t.b) FROM t", read="presto"),
            schema={"t": {"a": "TIMESTAMP", "b": "TIMESTAMP"}},
            dialect="presto",
        )
        self.assertEqual(annotated.sql("mysql"), "SELECT TIMESTAMPDIFF(DAY, t.a, t.b) FROM t")

    def test_copy_false_non_mutation_and_malformed(self):
        for sql in (
            "SELECT DATEDIFF(YEAR, a, b)",
            "SELECT DATEDIFF(QUARTER, a, b)",
            "SELECT DATEDIFF(MONTH, a, b)",
            "SELECT DATEDIFF(WEEK, a, b)",
            "SELECT DATEDIFF(HOUR, a, b)",
        ):
            expr = parse_one(sql, read="snowflake")
            before_repr = repr(expr)
            before_parents = [(id(n), id(n.parent)) for n in expr.walk()]
            out1 = expr.sql(dialect="mysql", copy=False)
            out2 = expr.sql(dialect="mysql", copy=False)
            self.assertEqual(out1, out2)
            self.assertEqual(repr(expr), before_repr)
            self.assertEqual([(id(n), id(n.parent)) for n in expr.walk()], before_parents)

        # Malformed DateDiff with missing operands or empty Paren must not crash
        self.assertEqual(
            exp.DateDiff(unit=exp.var("YEAR"), date_part_boundary=True).sql("mysql"),
            "TIMESTAMPDIFF(YEAR)",
        )
        self.assertEqual(
            exp.DateDiff(
                this=exp.Paren(this=None),
                expression=exp.column("a"),
                unit=exp.var("DAY"),
                date_part_boundary=False,
            ).sql("mysql"),
            "DATEDIFF((), a)",
        )


if __name__ == "__main__":
    unittest.main()
