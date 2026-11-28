import unittest

from sqlglot import ErrorLevel, exp, parse_one
from sqlglot.errors import ParseError
from sqlglot.optimizer import optimize
from sqlglot.optimizer.annotate_types import annotate_types


class TestParserF7BuildVarMapErrorLevel(unittest.TestCase):
    def test_odd_arg_var_map_respects_ignore_and_warn(self) -> None:
        cases: tuple[tuple[str, tuple[str, ...]], ...] = (
            ("SELECT VAR_MAP('a')", ("", "doris", "postgres", "duckdb")),
            ("SELECT VAR_MAP('a', 1, 'b')", ("", "doris", "postgres", "duckdb")),
            (
                "SELECT MAP('a')",
                ("hive", "spark", "spark2", "databricks", "clickhouse", "starrocks"),
            ),
            (
                "SELECT MAP('a', 1, 'b')",
                ("hive", "spark", "spark2", "databricks", "clickhouse", "starrocks"),
            ),
            ("SELECT OBJECT_CONSTRUCT('a')", ("snowflake",)),
            ("SELECT OBJECT_CONSTRUCT('a', 1, 'b')", ("snowflake",)),
        )

        for sql, dialects in cases:
            for dialect in dialects:
                for level in (ErrorLevel.IGNORE, ErrorLevel.WARN):
                    with self.subTest(dialect=dialect or "sqlglot", sql=sql, level=level):
                        tree = parse_one(sql, read=dialect, error_level=level)
                        self.assertIsNotNone(tree)
                        # Generating SQL in source and cross dialects must not crash on odd keys/values
                        self.assertTrue(tree.sql(dialect))
                        self.assertTrue(tree.sql("spark"))
                        self.assertTrue(tree.sql("clickhouse"))
                        self.assertTrue(tree.sql("snowflake"))

    def test_odd_arg_var_map_raise_and_immediate_include_line_col_diagnostics(self) -> None:
        cases: tuple[tuple[str, str, int], ...] = (
            ("SELECT MAP('a', 1, 'b')", "spark", 3),
            ("SELECT MAP('a')", "hive", 1),
            ("SELECT MAP('a', 1, 'b')", "databricks", 3),
            ("SELECT MAP('a', 1, 'b')", "clickhouse", 3),
            ("SELECT MAP('a', 1, 'b')", "starrocks", 3),
            ("SELECT VAR_MAP('a', 1, 'b')", "", 3),
            ("SELECT OBJECT_CONSTRUCT('a', 1, 'b')", "snowflake", 3),
            ("SELECT OBJECT_CONSTRUCT('a')", "snowflake", 1),
        )
        for sql, dialect, count in cases:
            for level in (ErrorLevel.RAISE, ErrorLevel.IMMEDIATE):
                with self.subTest(dialect=dialect or "sqlglot", sql=sql, level=level):
                    with self.assertRaises(ParseError) as ctx:
                        parse_one(sql, read=dialect, error_level=level)
                    err = ctx.exception
                    self.assertIn("even number of arguments", str(err))
                    self.assertIn(f"got {count}. Line 1, Col:", str(err))
                    self.assertNotIn("..", str(err))
                    self.assertEqual(err.errors[0]["line"], 1)
                    self.assertIsNotNone(err.errors[0]["col"])
                    self.assertGreater(err.errors[0]["col"], 0)

    def test_raise_mode_collects_multiple_odd_map_errors(self) -> None:
        sql = "SELECT MAP('a'), MAP('b', 1, 'c')"
        with self.assertRaises(ParseError) as ctx:
            parse_one(sql, read="spark", error_level=ErrorLevel.RAISE)
        self.assertEqual(len(ctx.exception.errors), 2)

        sf_sql = "SELECT OBJECT_CONSTRUCT('a'), OBJECT_CONSTRUCT('b', 1, 'c')"
        with self.assertRaises(ParseError) as ctx:
            parse_one(sf_sql, read="snowflake", error_level=ErrorLevel.RAISE)
        self.assertEqual(len(ctx.exception.errors), 2)

    def test_positive_controls_and_varmap_missing_args_safe(self) -> None:
        # Even args, 0 args, star args, and Snowflake position metadata preserved
        for sql, dialect in (
            ("SELECT MAP()", "spark"),
            ("SELECT MAP('a', 1, 'b', 2)", "spark"),
            ("SELECT MAP(*)", "spark"),
            ("SELECT OBJECT_CONSTRUCT()", "snowflake"),
            ("SELECT OBJECT_CONSTRUCT(*)", "snowflake"),
            ("SELECT OBJECT_CONSTRUCT(t.*)", "snowflake"),
            ("SELECT OBJECT_CONSTRUCT('a', 1, 'b', 2)", "snowflake"),
        ):
            with self.subTest(dialect=dialect, sql=sql):
                parsed = parse_one(sql, read=dialect, error_level=ErrorLevel.RAISE)
                self.assertEqual(parsed.sql(dialect), sql)

        sf_obj = parse_one("SELECT OBJECT_CONSTRUCT('a', 1)", read="snowflake").expressions[0]
        self.assertIsInstance(sf_obj, exp.Struct)
        self.assertEqual(sf_obj.meta.get("line"), 1)
        self.assertEqual(sf_obj.meta.get("start"), 7)

        # Programmatic empty exp.VarMap() error_messages reports missing required args without crashing
        msgs = exp.VarMap().error_messages()
        self.assertTrue(any("keys" in m for m in msgs))
        self.assertTrue(any("values" in m for m in msgs))

    def test_object_construct_unclosed_paren_and_anonymous_parity(self) -> None:
        # Unclosed OBJECT_CONSTRUCT must still report Expecting ) under RAISE and IMMEDIATE
        for level in (ErrorLevel.RAISE, ErrorLevel.IMMEDIATE):
            with self.subTest(level=level):
                with self.assertRaises(ParseError) as ctx:
                    parse_one("SELECT OBJECT_CONSTRUCT('a', 1", read="snowflake", error_level=level)
                self.assertIn("Expecting )", str(ctx.exception))

        # IGNORE allows recovery without crashing
        recovered = parse_one(
            "SELECT OBJECT_CONSTRUCT('a', 1", read="snowflake", error_level=ErrorLevel.IGNORE
        )
        self.assertEqual(recovered.sql("snowflake"), "SELECT OBJECT_CONSTRUCT('a', 1)")

        # /* sqlglot.anonymous */ forces exp.Anonymous even with odd arguments, matching MAP
        for sql, dialect in (
            ("SELECT OBJECT_CONSTRUCT('a', 1) /* sqlglot.anonymous */", "snowflake"),
            ("SELECT OBJECT_CONSTRUCT('a', 1, 'b') /* sqlglot.anonymous */", "snowflake"),
            ("SELECT MAP('a', 1, 'b') /* sqlglot.anonymous */", "spark"),
        ):
            with self.subTest(dialect=dialect, sql=sql):
                expr = parse_one(sql, read=dialect, error_level=ErrorLevel.RAISE).expressions[0]
                self.assertIsInstance(expr, exp.Anonymous)

        # Qualified call after dot stays anonymous without raising odd-arg errors
        qualified = parse_one(
            "SELECT db.OBJECT_CONSTRUCT('a', 1, 'b')",
            read="snowflake",
            error_level=ErrorLevel.RAISE,
        )
        self.assertIsInstance(qualified.find(exp.Anonymous), exp.Anonymous)

    def test_odd_arg_var_map_safe_in_annotate_types_and_optimize(self) -> None:
        for sql in (
            "SELECT MAP('a')",
            "SELECT MAP('a', 1, 'b')",
            "SELECT MAP('a', 1, 'b')['b']",
        ):
            with self.subTest(sql=sql):
                parsed = parse_one(sql, read="spark", error_level=ErrorLevel.IGNORE)
                annotated = annotate_types(parsed.copy(), dialect="spark")
                optimized = optimize(parsed.copy(), dialect="spark", validate_qualify_columns=False)
                self.assertTrue(annotated.sql("spark"))
                self.assertTrue(optimized.sql("spark"))


if __name__ == "__main__":
    unittest.main()
