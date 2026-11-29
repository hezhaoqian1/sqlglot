import unittest

from sqlglot import ErrorLevel, exp, parse_one
from sqlglot.errors import ParseError


class TestParserPar15SparkDatabricks(unittest.TestCase):
    def test_connector_function_empty_args_raises_parse_error_not_value_error(self) -> None:
        for dialect in ("spark2", "spark", "databricks", "clickhouse"):
            for fn in ("AND", "OR"):
                sql = f"SELECT {fn}()"
                with self.subTest(dialect=dialect, fn=fn):
                    for level in (ErrorLevel.RAISE, ErrorLevel.IMMEDIATE):
                        with self.assertRaises(ParseError) as ctx:
                            parse_one(sql, read=dialect, error_level=level)
                        self.assertIn(
                            "Expected at least one argument", ctx.exception.errors[0]["description"]
                        )

                    with self.assertLogs("sqlglot", level="ERROR") as log_ctx:
                        warned = parse_one(sql, read=dialect, error_level=ErrorLevel.WARN)
                    self.assertTrue(
                        any("Expected at least one argument" in m for m in log_ctx.output)
                    )
                    self.assertIsInstance(warned.expressions[0], exp.Paren)
                    self.assertEqual(warned.sql(dialect), "SELECT ()")

                    ignored = parse_one(sql, read=dialect, error_level=ErrorLevel.IGNORE)
                    self.assertIsInstance(ignored.expressions[0], exp.Paren)
                    self.assertEqual(ignored.sql(dialect), "SELECT ()")

        # Valid 1-arg and multi-arg connector calls remain unchanged
        self.assertEqual(parse_one("SELECT AND(a)", read="spark").sql("spark"), "SELECT (a)")
        self.assertEqual(
            parse_one("SELECT AND(a, b)", read="spark").sql("spark"), "SELECT (a AND b)"
        )
        self.assertEqual(
            parse_one("SELECT OR(a, b)", read="databricks").sql("databricks"), "SELECT (a OR b)"
        )

    def test_date_trunc_and_dayof_missing_args_no_value_error_or_raise_bypass(self) -> None:
        for dialect in ("spark2", "spark", "databricks"):
            with self.subTest(dialect=dialect):
                with self.assertRaises(ParseError):
                    parse_one("SELECT DATE_TRUNC()", read=dialect, error_level=ErrorLevel.RAISE)
                ignored = parse_one(
                    "SELECT DATE_TRUNC()", read=dialect, error_level=ErrorLevel.IGNORE
                )
                self.assertIsInstance(ignored.expressions[0], exp.TimestampTrunc)
                self.assertTrue(ignored.sql(dialect))

                for fn, cls in (
                    ("DAYOFMONTH", exp.DayOfMonth),
                    ("DAYOFWEEK", exp.DayOfWeek),
                    ("DAYOFYEAR", exp.DayOfYear),
                    ("WEEKOFYEAR", exp.WeekOfYear),
                ):
                    with self.assertRaises(ParseError):
                        parse_one(f"SELECT {fn}()", read=dialect, error_level=ErrorLevel.RAISE)
                    empty = parse_one(f"SELECT {fn}()", read=dialect, error_level=ErrorLevel.IGNORE)
                    self.assertIsInstance(empty.expressions[0], cls)
                    self.assertIsNone(empty.expressions[0].this)
                    self.assertEqual(empty.sql(dialect), f"SELECT {fn}()")

                    valid = parse_one(f"SELECT {fn}(x)", read=dialect, error_level=ErrorLevel.RAISE)
                    self.assertIsInstance(valid.expressions[0], cls)
                    self.assertIsInstance(valid.expressions[0].this, exp.TsOrDsToDate)
                    self.assertEqual(valid.sql(dialect), f"SELECT {fn}(x)")

        # Valid DATE_TRUNC unchanged
        self.assertEqual(
            parse_one("SELECT DATE_TRUNC('DAY', x)", read="spark").sql("spark"),
            "SELECT DATE_TRUNC('DAY', x)",
        )

    def test_spark_datediff_empty_unit_and_missing_args(self) -> None:
        for fn in ("DATEDIFF", "DATE_DIFF"):
            # Empty string unit must not raise ValueError("Cannot convert empty name into var.")
            sql = f"SELECT {fn}('', x, y)"
            with self.subTest(sql=sql):
                parsed = parse_one(sql, read="spark", error_level=ErrorLevel.RAISE)
                self.assertIsInstance(parsed.expressions[0], exp.DateDiff)
                self.assertTrue(parsed.sql("spark"))

            # 0-arg and 1-arg must raise ParseError under RAISE and render safely under IGNORE
            for bad in (f"SELECT {fn}()", f"SELECT {fn}(x)"):
                with self.subTest(bad=bad):
                    with self.assertRaises(ParseError):
                        parse_one(bad, read="spark", error_level=ErrorLevel.RAISE)
                    ignored = parse_one(bad, read="spark", error_level=ErrorLevel.IGNORE)
                    self.assertIsInstance(ignored.expressions[0], exp.DateDiff)
                    self.assertTrue(ignored.sql("spark"))

        # Valid 2-arg and 3-arg DATEDIFF unchanged
        self.assertEqual(
            parse_one("SELECT DATEDIFF('2020-01-01', '2020-01-05')", read="spark").sql("spark"),
            "SELECT DATEDIFF('2020-01-01', '2020-01-05')",
        )
        self.assertEqual(
            parse_one("SELECT DATEDIFF(day, '2020-01-01', '2020-01-05')", read="spark").sql(
                "spark"
            ),
            "SELECT DATEDIFF(DAY, '2020-01-01', '2020-01-05')",
        )

    def test_spark_and_databricks_generator_malformed_ast_safety(self) -> None:
        # Missing cast target (x:: / x?::) under IGNORE must not crash cast_sql
        for dialect, sql in (
            ("spark2", "SELECT x::"),
            ("spark", "SELECT x::"),
            ("databricks", "SELECT x::"),
            ("databricks", "SELECT x?::"),
        ):
            with self.subTest(dialect=dialect, sql=sql):
                ignored = parse_one(sql, read=dialect, error_level=ErrorLevel.IGNORE)
                self.assertTrue(ignored.sql(dialect))

        # LISTAGG() / LISTAGG() WITHIN GROUP (ORDER BY a) under IGNORE must not crash or duplicate ORDER BY
        for dialect in ("spark", "spark,version=3.5", "databricks", "databricks,version=15.0"):
            for sql in ("SELECT LISTAGG()", "SELECT LISTAGG(ORDER BY a)"):
                with self.subTest(dialect=dialect, sql=sql):
                    ignored = parse_one(sql, read=dialect, error_level=ErrorLevel.IGNORE)
                    self.assertTrue(ignored.sql(dialect))

        within_group_empty = parse_one(
            "SELECT LISTAGG() WITHIN GROUP (ORDER BY a)",
            read="spark",
            error_level=ErrorLevel.IGNORE,
        )
        self.assertEqual(
            within_group_empty.sql("spark"), "SELECT LISTAGG(',') WITHIN GROUP (ORDER BY a)"
        )

        # Ordered GroupConcat with this=None or Ordered(this=None) on Spark 3.5 must not crash or duplicate ORDER BY
        empty_ordered_gc = exp.GroupConcat(
            this=exp.Order(expressions=[exp.Ordered(this=exp.column("a"))])
        )
        with self.assertLogs("sqlglot", level="WARNING"):
            self.assertEqual(
                empty_ordered_gc.sql("spark,version=3.5"),
                "LISTAGG(',') WITHIN GROUP (ORDER BY a NULLS LAST)",
            )

        empty_sort_key_gc = exp.GroupConcat(
            this=exp.Order(this=exp.column("x"), expressions=[exp.Ordered()])
        )
        with self.assertLogs("sqlglot", level="WARNING"):
            self.assertEqual(
                empty_sort_key_gc.sql("spark,version=3.5"),
                "LISTAGG(x, ',') WITHIN GROUP (ORDER BY  NULLS LAST)",
            )

        # TO_JSON(PARSE_JSON()) and TO_JSON(CAST( AS JSON)) under IGNORE must not crash _json_format_sql
        for sql in ("SELECT TO_JSON(PARSE_JSON())", "SELECT TO_JSON(CAST( AS JSON))"):
            for dialect in ("spark2", "spark", "databricks"):
                with self.subTest(dialect=dialect, sql=sql):
                    ignored = parse_one(sql, read="databricks", error_level=ErrorLevel.IGNORE)
                    self.assertTrue(ignored.sql(dialect))

        # DateSub with expression=None and sub-day unit must not crash on Spark or Spark2
        self.assertEqual(
            exp.DateSub(this=exp.column("x"), unit=exp.var("HOUR")).sql("spark"),
            "TIMESTAMPADD(HOUR, x)",
        )
        with self.assertLogs("sqlglot", level="WARNING"):
            self.assertTrue(
                exp.DateSub(this=exp.column("x"), unit=exp.var("MILLISECOND")).sql("spark2")
            )

        # IfBlock with empty Block must not crash with IndexError in SparkGenerator.ifblock_sql
        empty_if_block = exp.IfBlock(
            this=exp.not_(exp.ObjectId(this=exp.Literal.string("t")).is_(exp.null())),
            true=exp.Block(expressions=[]),
        )
        with self.assertLogs("sqlglot", level="WARNING"):
            self.assertEqual(empty_if_block.sql("spark"), "")

        # Empty UNNEST() -> databricks must not crash with IndexError in unnest_sql
        empty_unnest = parse_one(
            "SELECT * FROM UNNEST()", read="duckdb", error_level=ErrorLevel.IGNORE
        )
        self.assertEqual(empty_unnest.sql("databricks"), "SELECT * FROM EXPLODE()")

        # DataType(TIMESTAMP, [DataTypeParam(this=None)]) -> databricks must not crash datatype_sql
        empty_ts_param = exp.DataType(
            this=exp.DType.TIMESTAMP, expressions=[exp.DataTypeParam(this=None)]
        )
        self.assertEqual(empty_ts_param.sql("databricks"), "TIMESTAMP")


if __name__ == "__main__":
    unittest.main()
