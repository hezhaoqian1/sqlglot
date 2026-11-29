import unittest

from sqlglot import ErrorLevel, exp, parse_one
from sqlglot.errors import ParseError, UnsupportedError
from sqlglot.optimizer.annotate_types import annotate_types


class TestParserPar14Tsql(unittest.TestCase):
    def test_hashbytes_wrong_arity_no_unpack_value_error(self) -> None:
        for dialect in ("tsql", "fabric"):
            for sql in (
                "SELECT HASHBYTES()",
                "SELECT HASHBYTES('MD5')",
                "SELECT HASHBYTES('MD5', x, y)",
                "SELECT HASHBYTES('SHA1', x, y)",
                "SELECT HASHBYTES('SHA2_256', x, y)",
            ):
                with self.subTest(dialect=dialect, sql=sql):
                    for level in (ErrorLevel.IGNORE, ErrorLevel.RAISE):
                        parsed = parse_one(sql, read=dialect, error_level=level)
                        self.assertIsInstance(parsed.expressions[0], exp.Anonymous)
                        self.assertEqual(parsed.sql(dialect), sql)

        # Valid 2-arg HASHBYTES mappings remain unchanged
        self.assertIsInstance(
            parse_one("SELECT HASHBYTES('MD5', x)", read="tsql").expressions[0], exp.MD5
        )
        self.assertIsInstance(
            parse_one("SELECT HASHBYTES('SHA1', x)", read="tsql").expressions[0], exp.SHA1Digest
        )
        self.assertIsInstance(
            parse_one("SELECT HASHBYTES('SHA2_256', x)", read="tsql").expressions[0], exp.SHA2Digest
        )
        self.assertIsInstance(
            parse_one("SELECT HASHBYTES('SHA2_512', x)", read="tsql").expressions[0], exp.SHA2Digest
        )

    def test_datediff_and_dateadd_empty_unit_overflow_and_missing_args(self) -> None:
        for dialect in ("tsql", "fabric"):
            # Empty-string unit must not raise ValueError("Cannot convert empty name into var.")
            for sql in (
                "SELECT DATEDIFF('', x, y)",
                "SELECT DATEDIFF_BIG('', x, y)",
                "SELECT DATEADD('', 1, x)",
            ):
                with self.subTest(dialect=dialect, sql=sql):
                    parsed = parse_one(sql, read=dialect, error_level=ErrorLevel.IGNORE)
                    self.assertTrue(parsed.sql(dialect))

            # Out-of-range integer start_date must not raise OverflowError
            for sql in (
                "SELECT DATEDIFF(day, 9999999, x)",
                "SELECT DATEDIFF(day, -9999999, x)",
                "SELECT DATEDIFF(day, 999999999999, x)",
                "SELECT DATEDIFF_BIG(day, 999999999999, x)",
            ):
                with self.subTest(dialect=dialect, sql=sql):
                    parsed = parse_one(sql, read=dialect, error_level=ErrorLevel.RAISE)
                    self.assertIsInstance(parsed.expressions[0], exp.DateDiff)
                    self.assertEqual(parsed.sql(dialect), sql.replace("day", "DAY"))

            # Missing args must raise ParseError under RAISE and render cleanly under IGNORE
            for sql in (
                "SELECT DATEDIFF()",
                "SELECT DATEDIFF(day)",
                "SELECT DATEDIFF(day, x)",
                "SELECT DATEDIFF(day, 100)",
                "SELECT DATEDIFF_BIG()",
            ):
                with self.subTest(dialect=dialect, sql=sql):
                    with self.assertRaises(ParseError):
                        parse_one(sql, read=dialect, error_level=ErrorLevel.RAISE)
                    ignored = parse_one(sql, read=dialect, error_level=ErrorLevel.IGNORE)
                    self.assertIsInstance(ignored.expressions[0], exp.DateDiff)
                    self.assertTrue(ignored.sql(dialect))

        # Valid integer start_date conversion remains intact
        parsed = parse_one("SELECT DATEDIFF(day, 0, x)", read="tsql")
        self.assertEqual(
            parsed.sql("tsql"),
            "SELECT DATEDIFF(DAY, CAST('1900-01-01' AS DATETIME2), CAST(x AS DATETIME2))",
        )
        parsed_neg = parse_one("SELECT DATEDIFF(day, -1, x)", read="tsql")
        self.assertEqual(
            parsed_neg.sql("tsql"),
            "SELECT DATEDIFF(DAY, CAST('1899-12-31' AS DATETIME2), CAST(x AS DATETIME2))",
        )

    def test_parsename_and_splitpart_type_and_bounds_safety(self) -> None:
        # Non-int part_index, non-string target, or out-of-range part_index must stay Anonymous
        # (no TypeError, no silent SQL deletion on round-trip, no wrong negative SPLIT_PART index)
        for dialect in ("tsql", "fabric"):
            for sql in (
                "SELECT PARSENAME('a.b', '1')",
                "SELECT PARSENAME('a.b', 'abc')",
                "SELECT PARSENAME('a.b', 1.5)",
                "SELECT PARSENAME(123, 1)",
                "SELECT PARSENAME('a.b', 3)",
                "SELECT PARSENAME('a.b', 4)",
                "SELECT PARSENAME('a.b', 5)",
                "SELECT PARSENAME('a.b', -1)",
                "SELECT PARSENAME()",
            ):
                with self.subTest(dialect=dialect, sql=sql):
                    parsed = parse_one(sql, read=dialect, error_level=ErrorLevel.RAISE)
                    self.assertIsInstance(parsed.expressions[0], exp.Anonymous)
                    self.assertEqual(parsed.sql(dialect), sql)
                    self.assertEqual(parsed.sql("spark"), sql)

        # Valid PARSENAME('1.2.3', 0..3) and 4-part 'a.b.c.d' still convert to SplitPart
        for i in range(4):
            parsed = parse_one(f"SELECT PARSENAME('1.2.3', {i})", read="tsql")
            self.assertIsInstance(parsed.expressions[0], exp.SplitPart)
            self.assertEqual(parsed.sql("tsql"), f"SELECT PARSENAME('1.2.3', {i})")
            self.assertEqual(parsed.sql("spark"), f"SELECT SPLIT_PART('1.2.3', '.', {4 - i})")

        four_part = parse_one("SELECT PARSENAME('a.b.c.d', 4)", read="tsql")
        self.assertIsInstance(four_part.expressions[0], exp.SplitPart)
        self.assertEqual(four_part.sql("tsql"), "SELECT PARSENAME('a.b.c.d', 4)")
        self.assertEqual(four_part.sql("spark"), "SELECT SPLIT_PART('a.b.c.d', '.', 1)")

        # TSQL splitpart_sql must report unsupported instead of crashing or emitting negative index
        for spark_sql in (
            "SELECT SPLIT_PART('a.b', '.', '1')",
            "SELECT SPLIT_PART('a.b', '.', 1.5)",
            "SELECT SPLIT_PART('a.b', '.', 4)",
            "SELECT SPLIT_PART('a.b', '.', 0)",
            "SELECT SPLIT_PART(123, '.', 1)",
        ):
            with self.subTest(spark_sql=spark_sql):
                expr = parse_one(spark_sql, read="spark")
                with self.assertRaises(UnsupportedError):
                    expr.sql("tsql", unsupported_level=ErrorLevel.RAISE)

        with self.assertRaises(UnsupportedError):
            exp.SplitPart().sql("tsql", unsupported_level=ErrorLevel.RAISE)

    def test_eomonth_datepart_format_datename_and_into_malformed_safety(self) -> None:
        # EOMONTH() raises ParseError under RAISE and renders cleanly under IGNORE
        with self.assertRaises(ParseError):
            parse_one("SELECT EOMONTH()", read="tsql", error_level=ErrorLevel.RAISE)
        eomonth_ignored = parse_one("SELECT EOMONTH()", read="tsql", error_level=ErrorLevel.IGNORE)
        self.assertIsInstance(eomonth_ignored.expressions[0], exp.LastDay)
        self.assertEqual(eomonth_ignored.sql("tsql"), "SELECT EOMONTH()")

        # Valid EOMONTH unchanged
        self.assertEqual(
            parse_one("SELECT EOMONTH(x, 1)", read="tsql").sql("tsql"),
            "SELECT EOMONTH(DATEADD(MONTH, 1, CAST(x AS DATE)))",
        )

        # SELECT * INTO / SELECT * INTO () must not crash with AttributeError
        for sql in ("SELECT * INTO", "SELECT * INTO ()"):
            with self.subTest(sql=sql):
                with self.assertRaises(ParseError):
                    parse_one(sql, read="tsql", error_level=ErrorLevel.RAISE)
                ignored = parse_one(sql, read="tsql", error_level=ErrorLevel.IGNORE)
                self.assertIsInstance(ignored, exp.Select)
                self.assertTrue(ignored.sql("tsql"))

        # Valid temp table INTO promotion unchanged
        temp_into = parse_one("SELECT * INTO #tmp FROM t", read="tsql")
        into_node = temp_into.args.get("into")
        self.assertIsInstance(into_node, exp.Into)
        assert isinstance(into_node, exp.Into)
        self.assertTrue(into_node.args.get("temporary"))

        # DATEPART missing args must set expression=None (not False) and render cleanly under IGNORE
        dp_missing = parse_one("SELECT DATEPART(year)", read="tsql", error_level=ErrorLevel.IGNORE)
        self.assertIsInstance(dp_missing.expressions[0], exp.Extract)
        self.assertIsNone(dp_missing.expressions[0].expression)
        self.assertEqual(dp_missing.sql("tsql"), "SELECT DATEPART(year)")

        for sql in (
            "SELECT DATEPART()",
            "SELECT DATEPART('', x)",
            "SELECT FORMAT()",
            "SELECT FORMAT(x)",
            "SELECT DATENAME()",
        ):
            with self.subTest(sql=sql):
                with self.assertRaises(ParseError):
                    parse_one(sql, read="tsql", error_level=ErrorLevel.RAISE)
                ignored = parse_one(sql, read="tsql", error_level=ErrorLevel.IGNORE)
                self.assertTrue(ignored.sql("tsql"))

        # Cross-dialect malformed EXTRACT(DOY/DOW FROM) -> T-SQL must not crash with AttributeError
        for pg_sql in ("SELECT EXTRACT(DOY FROM)", "SELECT EXTRACT(DOW FROM)"):
            with self.subTest(pg_sql=pg_sql):
                ignored = parse_one(pg_sql, read="postgres", error_level=ErrorLevel.IGNORE)
                self.assertTrue(ignored.sql("tsql"))

        # Programmatic Extract(this=None, uses_session_timezone=True) on TIMESTAMPTZ must not crash
        tz_extract = exp.Extract(
            this=None,
            expression=exp.cast(exp.column("x"), exp.DType.TIMESTAMPTZ),
            uses_session_timezone=True,
        )
        annotate_types(tz_extract, dialect="postgres")
        self.assertTrue(tz_extract.sql("tsql"))


if __name__ == "__main__":
    unittest.main()
