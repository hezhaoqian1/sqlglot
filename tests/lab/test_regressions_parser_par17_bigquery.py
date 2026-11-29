import unittest

from sqlglot import ErrorLevel, exp, parse_one
from sqlglot.errors import ParseError


class TestParserPar17BigQuery(unittest.TestCase):
    def test_week_empty_args_no_value_error_or_generator_crash(self) -> None:
        for sql in ("SELECT WEEK()", "SELECT DATE_TRUNC(x, WEEK())"):
            with self.subTest(sql=sql):
                with self.assertRaises(ParseError):
                    parse_one(sql, read="bigquery", error_level=ErrorLevel.RAISE)

                ignored = parse_one(sql, read="bigquery", error_level=ErrorLevel.IGNORE)
                self.assertEqual(ignored.sql("bigquery"), sql)
                # Cross-dialect generation via Generator.weekstart_name must not crash
                with self.assertLogs("sqlglot", level="WARNING"):
                    self.assertTrue(ignored.sql("duckdb"))
                    self.assertTrue(ignored.sql("mysql"))

        # Valid WEEK(MONDAY) and WEEK(SUNDAY) normalization remain unchanged
        self.assertEqual(
            parse_one("SELECT DATE_TRUNC(x, WEEK(MONDAY))", read="bigquery").sql("bigquery"),
            "SELECT DATE_TRUNC(x, WEEK(MONDAY))",
        )
        self.assertEqual(
            parse_one("SELECT DATE_TRUNC(x, WEEK(SUNDAY))", read="bigquery").sql("bigquery"),
            "SELECT DATE_TRUNC(x, WEEK)",
        )

    def test_features_at_time_and_vector_search_non_kwarg_no_attribute_error(self) -> None:
        bad_queries = (
            "SELECT * FROM ML.FEATURES_AT_TIME(TABLE t, 1)",
            "SELECT * FROM ML.FEATURES_AT_TIME(TABLE t, NULL)",
            "SELECT * FROM VECTOR_SEARCH(TABLE t, 'emb', TABLE q, 1)",
            "SELECT * FROM VECTOR_SEARCH(TABLE t, 'emb', TABLE q, NULL)",
        )
        for sql in bad_queries:
            with self.subTest(sql=sql):
                with self.assertRaises(ParseError) as ctx:
                    parse_one(sql, read="bigquery", error_level=ErrorLevel.RAISE)
                self.assertIn(
                    "Expected key => value syntax", ctx.exception.errors[0]["description"]
                )

                ignored = parse_one(sql, read="bigquery", error_level=ErrorLevel.IGNORE)
                self.assertIsInstance(ignored, exp.Select)
                self.assertTrue(ignored.sql("bigquery"))

        # Valid kwarg and positional string calls remain unchanged
        self.assertEqual(
            parse_one(
                "SELECT * FROM ML.FEATURES_AT_TIME(TABLE t, num_rows => 1)", read="bigquery"
            ).sql("bigquery"),
            "SELECT * FROM ML.FEATURES_AT_TIME(TABLE t, num_rows => 1)",
        )
        self.assertEqual(
            parse_one(
                "SELECT * FROM VECTOR_SEARCH(TABLE t, 'emb', TABLE q, 'q_emb', top_k => 2)",
                read="bigquery",
            ).sql("bigquery"),
            "SELECT * FROM VECTOR_SEARCH(TABLE t, 'emb', TABLE q, 'q_emb', top_k => 2)",
        )

    def test_contains_substr_and_format_time_missing_args_do_not_bypass_raise(self) -> None:
        for sql in (
            "SELECT CONTAINS_SUBSTR()",
            "SELECT CONTAINS_SUBSTR(a)",
            "SELECT FORMAT_DATE()",
            "SELECT FORMAT_DATE('%Y')",
            "SELECT FORMAT_DATETIME('%Y')",
            "SELECT FORMAT_TIMESTAMP('%Y')",
            "SELECT FORMAT_TIME('%H')",
        ):
            with self.subTest(sql=sql):
                with self.assertRaises(ParseError):
                    parse_one(sql, read="bigquery", error_level=ErrorLevel.RAISE)
                ignored = parse_one(sql, read="bigquery", error_level=ErrorLevel.IGNORE)
                self.assertTrue(ignored.sql("bigquery"))

        # Valid calls preserve exact ASTs & SQL
        self.assertEqual(
            parse_one("SELECT CONTAINS_SUBSTR(a, b)", read="bigquery").sql("bigquery"),
            "SELECT CONTAINS_SUBSTR(a, b)",
        )
        self.assertEqual(
            parse_one("SELECT FORMAT_DATE('%Y', x)", read="bigquery").sql("bigquery"),
            "SELECT FORMAT_DATE('%Y', x)",
        )

    def test_bigquery_and_base_generator_malformed_ast_safety(self) -> None:
        # DATE_TRUNC() / FROM_BASE() / APPROX_QUANTILE() / CAST(... AT TIME ZONE ... AS ) / ESCAPE under IGNORE
        self.assertEqual(
            parse_one("SELECT DATE_TRUNC()", read="bigquery", error_level=ErrorLevel.IGNORE).sql(
                "bigquery"
            ),
            "SELECT DATE_TRUNC()",
        )
        self.assertEqual(exp.DateTrunc().sql(), "DATE_TRUNC()")

        for read_dialect, sql in (
            ("bigquery", "SELECT FROM_BASE()"),
            ("presto", "SELECT FROM_BASE()"),
        ):
            with self.subTest(read_dialect=read_dialect, sql=sql):
                ignored = parse_one(sql, read=read_dialect, error_level=ErrorLevel.IGNORE)
                self.assertEqual(ignored.sql("bigquery"), "SELECT FROM_BASE()")

        for read_dialect, sql in (
            ("bigquery", "SELECT APPROX_QUANTILE()"),
            ("duckdb", "SELECT APPROX_QUANTILE()"),
        ):
            with self.subTest(read_dialect=read_dialect, sql=sql):
                ignored = parse_one(sql, read=read_dialect, error_level=ErrorLevel.IGNORE)
                with self.assertLogs("sqlglot", level="WARNING"):
                    self.assertTrue(ignored.sql("bigquery"))

        for sql in (
            "SELECT CAST(x AT TIME ZONE 'UTC' AS )",
            "SELECT x LIKE '' ESCAPE",
        ):
            with self.subTest(sql=sql):
                ignored = parse_one(sql, read="bigquery", error_level=ErrorLevel.IGNORE)
                self.assertTrue(ignored.sql("bigquery"))

        # Programmatic malformed ASTs must not crash BigQueryGenerator
        self.assertEqual(
            exp.DateAdd(this=None, expression=exp.Literal.number(1), unit=exp.var("YEAR")).sql(
                "bigquery"
            ),
            "DATE_ADD(, INTERVAL 1 YEAR)",
        )
        self.assertEqual(
            exp.Escape(
                this=exp.Like(this=exp.column("x"), expression=None),
                expression=exp.Literal.string("^"),
            ).sql("bigquery"),
            "x LIKE  ESCAPE '^'",
        )
        self.assertEqual(
            exp.Cast(
                this=exp.column("x"),
                to=exp.DataType(this=exp.DType.DECIMAL, expressions=[exp.DataTypeParam(this=None)]),
            ).sql("bigquery"),
            "CAST(x AS NUMERIC)",
        )
        # _widen_decimal handles bare Literal params and preserves sign on negative scale
        self.assertEqual(
            exp.Cast(
                this=exp.column("x"),
                to=exp.DataType(this=exp.DType.DECIMAL, expressions=[exp.Literal.number(38)]),
            ).sql("bigquery"),
            "CAST(x AS BIGNUMERIC(38))",
        )
        self.assertEqual(
            exp.Cast(
                this=exp.column("x"),
                to=exp.DataType(
                    this=exp.DType.DECIMAL,
                    expressions=[
                        exp.DataTypeParam(this=exp.Literal.number(30)),
                        exp.DataTypeParam(this=exp.Literal.number(-2)),
                    ],
                ),
            ).sql("bigquery"),
            "CAST(x AS BIGNUMERIC)",
        )
        self.assertEqual(
            exp.FromBase(this=None, expression=exp.Literal.number(16)).sql("bigquery"),
            "FROM_BASE(16)",
        )
        self.assertEqual(
            exp.AtTimeZone(this=None, zone=exp.Literal.string("UTC"), session_zone=True).sql(
                "bigquery"
            ),
            "TIMESTAMP(DATETIME('UTC'))",
        )
        empty_window_order = exp.Window(
            this=exp.FirstValue(this=exp.column("a")),
            order=exp.Order(expressions=[exp.Ordered(this=None, nulls_first=False, desc=False)]),
        )
        self.assertTrue(empty_window_order.sql("bigquery"))


if __name__ == "__main__":
    unittest.main()
