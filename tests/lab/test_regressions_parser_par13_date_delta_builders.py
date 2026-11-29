import unittest
from unittest import mock

from sqlglot import ErrorLevel, exp, parse_one
from sqlglot.dialects.dialect import Dialect, build_date_delta_with_interval
from sqlglot.errors import ParseError
from sqlglot.parser import Parser
from sqlglot.parsers.starrocks import _build_time_slice


class TestParserPar13DateDeltaBuilders(unittest.TestCase):
    def test_bigquery_and_mysql_date_delta_respects_error_levels_and_diagnostics(self) -> None:
        cases = (
            ("bigquery", "DATE_ADD"),
            ("bigquery", "DATE_SUB"),
            ("bigquery", "DATETIME_ADD"),
            ("bigquery", "DATETIME_SUB"),
            ("bigquery", "TIME_ADD"),
            ("bigquery", "TIME_SUB"),
            ("bigquery", "TIMESTAMP_ADD"),
            ("bigquery", "TIMESTAMP_SUB"),
            ("mysql", "DATE_ADD"),
            ("mysql", "DATE_SUB"),
        )
        for dialect, fn in cases:
            sql = f"SELECT {fn}(x, 1)"
            with self.subTest(dialect=dialect, fn=fn):
                # IGNORE must not raise, leaves parser.errors empty, and roundtrips cleanly as Anonymous
                parser_ignore = Dialect.get_or_raise(dialect).parser(error_level=ErrorLevel.IGNORE)
                ignored = parser_ignore.parse(Dialect.get_or_raise(dialect).tokenize(sql), sql)[0]
                self.assertEqual(parser_ignore.errors, [])
                self.assertIsNotNone(ignored)
                assert ignored is not None
                self.assertIsInstance(ignored.expressions[0], exp.Anonymous)
                self.assertEqual(ignored.sql(dialect), sql)

                # WARN must not raise, logs structured diagnostic, and returns the Anonymous fallback
                with self.assertLogs("sqlglot", level="ERROR") as log_ctx:
                    warned = parse_one(sql, read=dialect, error_level=ErrorLevel.WARN)
                self.assertTrue(
                    any(
                        "INTERVAL expression expected" in msg and "Line 1, Col:" in msg
                        for msg in log_ctx.output
                    )
                )
                self.assertIsInstance(warned.expressions[0], exp.Anonymous)
                self.assertEqual(warned.sql(dialect), sql)

                # RAISE and IMMEDIATE must raise ParseError with line/col & structured error metadata
                for level in (ErrorLevel.RAISE, ErrorLevel.IMMEDIATE):
                    with self.assertRaises(ParseError) as ctx:
                        parse_one(sql, read=dialect, error_level=level)
                    self.assertEqual(len(ctx.exception.errors), 1)
                    err = ctx.exception.errors[0]
                    self.assertEqual(err["line"], 1)
                    self.assertGreater(err["col"], 1)
                    self.assertIn("INTERVAL expression expected", err["description"])

    def test_multi_error_collection_unclosed_paren_and_comments(self) -> None:
        # RAISE collects multiple builder ParseErrors in one query
        with self.assertRaises(ParseError) as ctx:
            parse_one(
                "SELECT DATE_ADD(x, 1), DATE_SUB(y, 2)",
                read="bigquery",
                error_level=ErrorLevel.RAISE,
            )
        self.assertEqual(len(ctx.exception.errors), 2)
        self.assertIn("INTERVAL expression expected", ctx.exception.errors[0]["description"])
        self.assertIn("INTERVAL expression expected", ctx.exception.errors[1]["description"])

        # Unclosed paren collects both INTERVAL error and Expecting )
        with self.assertRaises(ParseError) as ctx:
            parse_one("SELECT DATE_ADD(x, 1", read="bigquery", error_level=ErrorLevel.RAISE)
        descriptions = [e["description"] for e in ctx.exception.errors]
        self.assertTrue(any("INTERVAL expression expected" in d for d in descriptions))
        self.assertTrue(any("Expecting )" in d for d in descriptions))

        # Comments and /* sqlglot.anonymous */ work cleanly
        commented = parse_one(
            "SELECT /* c1 */ DATE_ADD(x, 1) /* c2 */",
            read="bigquery",
            error_level=ErrorLevel.IGNORE,
        )
        out = commented.sql("bigquery")
        self.assertIn("/* c1 */", out)
        self.assertIn("/* c2 */", out)

        anon = parse_one(
            "SELECT DATE_ADD(x, 1) /* sqlglot.anonymous */",
            read="bigquery",
            error_level=ErrorLevel.RAISE,
        )
        self.assertIsInstance(anon.expressions[0], exp.Anonymous)

    def test_starrocks_time_slice_missing_or_empty_interval_no_attribute_error(self) -> None:
        for sql in (
            "SELECT TIME_SLICE()",
            "SELECT TIME_SLICE(x)",
            "SELECT TIME_SLICE(x, INTERVAL)",
        ):
            with self.subTest(sql=sql):
                with self.assertRaises(ParseError) as ctx:
                    parse_one(sql, read="starrocks", error_level=ErrorLevel.RAISE)
                self.assertTrue(ctx.exception.errors)

                ignored = parse_one(sql, read="starrocks", error_level=ErrorLevel.IGNORE)
                self.assertIsInstance(ignored.expressions[0], exp.TimeSlice)
                self.assertTrue(ignored.sql("starrocks"))

    def test_controls_doris_starrocks_valid_intervals_and_direct_builder(self) -> None:
        # Doris & StarRocks default_unit="DAY" remain unchanged
        for dialect in ("doris", "starrocks"):
            for fn in ("DATE_ADD", "DATE_SUB", "ADDDATE", "SUBDATE"):
                parsed = parse_one(f"SELECT {fn}(x, 1)", read=dialect, error_level=ErrorLevel.RAISE)
                self.assertIsInstance(parsed.expressions[0], (exp.DateAdd, exp.DateSub))

        # Valid INTERVAL calls remain DateAdd/DateSub
        bq = parse_one(
            "SELECT DATE_ADD(x, INTERVAL 1 DAY)", read="bigquery", error_level=ErrorLevel.RAISE
        )
        self.assertIsInstance(bq.expressions[0], exp.DateAdd)
        my = parse_one(
            "SELECT DATE_SUB(x, INTERVAL 2 HOUR)", read="mysql", error_level=ErrorLevel.RAISE
        )
        self.assertIsInstance(my.expressions[0], exp.DateSub)

        # Direct Python caller of build_date_delta_with_interval keeps backward-compatible ParseError
        with self.assertRaises(ParseError):
            build_date_delta_with_interval(exp.DateAdd)([exp.column("x"), exp.Literal.number(1)])

    def test_parse_into_quoted_func_none_builder_and_empty_interval_ast(self) -> None:
        # parse_into expects structured ParseError.errors[0]; bare ParseError previously caused IndexError
        with self.assertRaises(ParseError) as ctx:
            parse_one("DATE_ADD(x, 1)", read="bigquery", into=exp.Expr)
        self.assertEqual(len(ctx.exception.errors), 1)
        self.assertEqual(ctx.exception.errors[0]["into_expression"], exp.Expr)
        self.assertIn("INTERVAL expression expected", ctx.exception.errors[0]["description"])

        # Quoted known function preserves quoting on Anonymous fallback and still validates under RAISE
        quoted = parse_one(
            "SELECT `DATE_ADD`(x, 1)", read="bigquery", error_level=ErrorLevel.IGNORE
        )
        self.assertIsInstance(quoted.expressions[0], exp.Anonymous)
        self.assertEqual(quoted.sql("bigquery"), "SELECT `DATE_ADD`(x, 1)")
        with self.assertRaises(ParseError) as quoted_ctx:
            parse_one("SELECT `DATE_ADD`(x, 1)", read="bigquery", error_level=ErrorLevel.RAISE)
        self.assertIn("INTERVAL expression expected", quoted_ctx.exception.errors[0]["description"])

        # Any FUNCTIONS builder returning None degrades cleanly to exp.Anonymous without AttributeError
        with mock.patch.dict(Parser.FUNCTIONS, {"RETURN_NONE_FN": lambda _args: None}):
            parsed = parse_one("SELECT RETURN_NONE_FN(1)", error_level=ErrorLevel.RAISE)
        self.assertIsInstance(parsed.expressions[0], exp.Anonymous)
        self.assertEqual(parsed.sql(), "SELECT RETURN_NONE_FN(1)")

        # StarRocks _build_time_slice handles an Interval with this=None safely
        empty_interval_slice = _build_time_slice(
            [exp.column("x"), exp.Interval(unit=exp.var("MINUTE"))]
        )
        self.assertIsInstance(empty_interval_slice, exp.TimeSlice)
        self.assertIsNone(empty_interval_slice.expression)


if __name__ == "__main__":
    unittest.main()
