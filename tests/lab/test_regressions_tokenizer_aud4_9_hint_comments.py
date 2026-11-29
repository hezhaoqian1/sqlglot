import unittest

import sqlglot
from sqlglot import Dialect, exp
from sqlglot.anonymize import anonymize, render
from sqlglot.errors import ErrorLevel
from sqlglot.tokens import TokenType


class TestAud49HintComments(unittest.TestCase):
    def test_leading_comments_before_hint_do_not_overwrite_hint(self) -> None:
        cases = [
            (
                "block_comment_on_preceding_line",
                "SELECT\n/* fetch active users */\n/*+ BROADCAST(t) */\n* FROM t",
                None,
                [" fetch active users "],
                "/* fetch active users */ SELECT /*+ BROADCAST(t) */ * FROM t",
            ),
            (
                "line_comment_on_preceding_line",
                "SELECT\n-- fetch active users\n/*+ BROADCAST(t) */\n* FROM t",
                None,
                [" fetch active users"],
                "/* fetch active users */ SELECT /*+ BROADCAST(t) */ * FROM t",
            ),
            (
                "multiple_comments_on_preceding_lines",
                "SELECT\n-- c1\n/* c2 */\n/*+ BROADCAST(t) */\n* FROM t",
                None,
                [" c1", " c2 "],
                "/* c1 */ /* c2 */ SELECT /*+ BROADCAST(t) */ * FROM t",
            ),
            (
                "before_select_and_between_select_and_hint",
                "/* c0 */\nSELECT /* c1 */\n/* c2 */\n/*+ BROADCAST(t) */\n* FROM t",
                None,
                [" c0 ", " c1 ", " c2 "],
                "/* c0 */ /* c1 */ /* c2 */ SELECT /*+ BROADCAST(t) */ * FROM t",
            ),
            (
                "comment_and_hint_on_next_line",
                "SELECT\n/* c1 */ /*+ BROADCAST(t) */\n* FROM t",
                None,
                [" c1 "],
                "/* c1 */ SELECT /*+ BROADCAST(t) */ * FROM t",
            ),
            (
                "crlf_preceding_comment_before_hint",
                "SELECT\r\n/* c1 */\r\n/*+ BROADCAST(t) */\r\n* FROM t",
                None,
                [" c1 "],
                "/* c1 */ SELECT /*+ BROADCAST(t) */ * FROM t",
            ),
            (
                "oracle_leading_comment_before_hint",
                "SELECT\n/* fetch active users */\n/*+ ORDERED */\n* FROM tbl",
                "oracle",
                [" fetch active users "],
                "/* fetch active users */ SELECT /*+ ORDERED */ * FROM tbl",
            ),
            (
                "spark_leading_comment_before_hint",
                "SELECT\n-- spark hint note\n/*+ BROADCAST(t) */\n* FROM t",
                "spark",
                [" spark hint note"],
                "/* spark hint note */ SELECT /*+ BROADCAST(t) */ * FROM t",
            ),
        ]

        for name, sql, dialect, expected_select_comments, expected_sql in cases:
            with self.subTest(case=name):
                tokens = Dialect.get_or_raise(dialect).tokenize(sql)
                self.assertEqual(tokens[0].token_type, TokenType.SELECT)
                self.assertEqual(tokens[0].comments, expected_select_comments)
                self.assertEqual(tokens[1].token_type, TokenType.HINT)
                self.assertEqual(len(tokens[1].comments), 1)

                expr = sqlglot.parse_one(sql, read=dialect, error_level=ErrorLevel.RAISE)
                self.assertIsInstance(expr.args.get("hint"), exp.Hint)
                self.assertEqual(expr.comments, expected_select_comments)
                self.assertEqual(expr.sql(dialect=dialect), expected_sql)

    def test_trailing_comments_after_hint_are_preserved(self) -> None:
        cases = [
            (
                "same_line_block_comment",
                "SELECT /*+ BROADCAST(t) */ /* c2 */ * FROM t",
                None,
                [" c2 "],
                "SELECT /*+ BROADCAST(t) */ /* c2 */ * FROM t",
            ),
            (
                "same_line_line_comment",
                "SELECT /*+ BROADCAST(t) */ -- c2\n* FROM t",
                None,
                [" c2"],
                "SELECT /*+ BROADCAST(t) */ /* c2 */ * FROM t",
            ),
            (
                "multiple_same_line_trailing_comments",
                "SELECT /*+ BROADCAST(t) */ /* c2 */ /* c3 */ * FROM t",
                None,
                [" c2 ", " c3 "],
                "SELECT /*+ BROADCAST(t) */ /* c2 */ /* c3 */ * FROM t",
            ),
            (
                "multiline_hint_with_trailing_comment_on_closing_line",
                "SELECT /*+\n  BROADCAST(t)\n*/ /* c2 */\n* FROM t",
                None,
                [" c2 "],
                "SELECT /*+ BROADCAST(t) */ /* c2 */ * FROM t",
            ),
            (
                "fallback_string_hint_with_trailing_comment",
                "SELECT /*+ UNPARSEABLE ( [ */ /* c2 */ * FROM t",
                None,
                [" c2 "],
                "SELECT /*+ UNPARSEABLE ( [ */ /* c2 */ * FROM t",
            ),
            (
                "hint_at_eof_with_trailing_comment",
                "SELECT /*+ BROADCAST(t) */ /* c2 */",
                None,
                [" c2 "],
                "SELECT /*+ BROADCAST(t) */ /* c2 */",
            ),
            (
                "oracle_trailing_comment_after_hint",
                "SELECT /*+ USE_NL(a b) */ /* c2 */ * FROM a, b",
                "oracle",
                [" c2 "],
                "SELECT /*+ USE_NL(a b) */ /* c2 */ * FROM a, b",
            ),
        ]

        for name, sql, dialect, expected_hint_comments, expected_sql in cases:
            with self.subTest(case=name):
                expr = sqlglot.parse_one(sql, read=dialect, error_level=ErrorLevel.RAISE)
                hint = expr.args.get("hint")
                self.assertIsInstance(hint, exp.Hint)
                self.assertEqual(hint.comments, expected_hint_comments)
                self.assertEqual(expr.sql(dialect=dialect), expected_sql)

    def test_combined_leading_trailing_and_next_line_comments(self) -> None:
        sql = (
            "/* c0 */\n"
            "SELECT /* c1 */\n"
            "/* c2 */\n"
            "/*+ BROADCAST(t) */ /* c3 */ -- c4\n"
            "/* c5 */\n"
            "* FROM t"
        )
        expr = sqlglot.parse_one(sql, error_level=ErrorLevel.RAISE)
        self.assertEqual(expr.comments, [" c0 ", " c1 ", " c2 "])
        hint = expr.args["hint"]
        self.assertEqual(hint.sql(comments=False), "/*+ BROADCAST(t) */")
        self.assertEqual(hint.comments, [" c3 ", " c4"])
        self.assertEqual(expr.expressions[0].comments, [" c5 "])
        self.assertEqual(
            expr.sql(),
            "/* c0 */ /* c1 */ /* c2 */ SELECT /*+ BROADCAST(t) */ /* c3 */ /* c4 */ * /* c5 */ FROM t",
        )
        self.assertEqual(expr.sql(comments=False), "SELECT /*+ BROADCAST(t) */ * FROM t")

        # Pretty-printed SQL preserves hint and comments and round-trips to the same AST
        pretty_sql = expr.sql(pretty=True)
        reparsed = sqlglot.parse_one(pretty_sql, error_level=ErrorLevel.RAISE)
        self.assertEqual(reparsed, expr)
        self.assertEqual(reparsed.comments, expr.comments)
        self.assertEqual(
            [c.strip() for c in reparsed.args["hint"].comments],
            [c.strip() for c in hint.comments],
        )

    def test_insert_update_delete_and_cte_leading_and_trailing_hint_comments(self) -> None:
        cases = [
            (
                "insert",
                "INSERT\n/* c1 */\n/*+ APPEND */ /* c2 */\nINTO t VALUES (1)",
                "oracle",
                "/* c1 */ INSERT /*+ APPEND */ /* c2 */ INTO t VALUES (1)",
            ),
            (
                "update",
                "UPDATE\n/* c1 */\n/*+ MAX_EXECUTION_TIME(1) */ /* c2 */\nt SET a = 1",
                "mysql",
                "/* c1 */ UPDATE /*+ MAX_EXECUTION_TIME(1) */ /* c2 */ t SET a = 1",
            ),
            (
                "delete",
                "DELETE\n/* c1 */\n/*+ MAX_EXECUTION_TIME(1) */ /* c2 */\nFROM t WHERE a = 1",
                "mysql",
                "/* c1 */ DELETE /*+ MAX_EXECUTION_TIME(1) */ /* c2 */ FROM t WHERE a = 1",
            ),
            (
                "cte_select",
                "WITH cte AS (SELECT\n/* c1 */\n/*+ BROADCAST(t) */ /* c2 */\n* FROM t) SELECT * FROM cte",
                "spark",
                "WITH cte AS (/* c1 */ SELECT /*+ BROADCAST(t) */ /* c2 */ * FROM t) SELECT * FROM cte",
            ),
            (
                "cte_insert",
                "WITH cte AS (SELECT 1) INSERT\n/* c1 */\n/*+ APPEND */ /* c2 */\nINTO t SELECT * FROM cte",
                "mysql",
                "/* c1 */ WITH cte AS (SELECT 1) INSERT /*+ APPEND */ /* c2 */ INTO t SELECT * FROM cte",
            ),
        ]

        for name, sql, dialect, expected_sql in cases:
            with self.subTest(case=name):
                expr = sqlglot.parse_one(sql, read=dialect, error_level=ErrorLevel.RAISE)
                self.assertEqual(expr.sql(dialect=dialect), expected_sql)

    def test_nested_comment_in_hint_and_meta_comment_on_hint(self) -> None:
        nested_sql = "SELECT\n/* c1 */\n/*+ /* inner */ BROADCAST(t) */ /* c2 */\n* FROM t"
        expr = sqlglot.parse_one(nested_sql, error_level=ErrorLevel.RAISE)
        self.assertEqual(expr.comments, [" c1 "])
        self.assertEqual(expr.args["hint"].comments, [" c2 "])
        self.assertEqual(
            expr.sql(),
            "/* c1 */ SELECT /*+ BROADCAST(t) /* inner */ */ /* c2 */ * FROM t",
        )

        meta_sql = "SELECT /*+ BROADCAST(t) */ /* sqlglot.meta flag=true */ * FROM t"
        meta_expr = sqlglot.parse_one(meta_sql, error_level=ErrorLevel.RAISE)
        self.assertTrue(meta_expr.args["hint"].meta.get("flag"))
        self.assertEqual(
            meta_expr.sql(),
            "SELECT /*+ BROADCAST(t) */ /* sqlglot.meta flag=true */ * FROM t",
        )

    def test_transpile_to_non_hint_dialects_keeps_trailing_comment(self) -> None:
        expr = sqlglot.parse_one(
            "SELECT\n/* c1 */\n/*+ BROADCAST(t) */ /* c2 */\n* FROM t",
            read="spark",
            error_level=ErrorLevel.RAISE,
        )
        for target in ("duckdb", "postgres", "bigquery", "snowflake"):
            with self.subTest(target=target):
                out = expr.sql(dialect=target, unsupported_level=ErrorLevel.IGNORE)
                self.assertEqual(out, "/* c1 */ SELECT /* c2 */ * FROM t")

    def test_anonymize_redacts_leading_comment_and_hint(self) -> None:
        sql = "SELECT\n/* secret note */\n/*+ BROADCAST(secret_tbl) */ /* tail secret */\n* FROM secret_tbl"
        tokens = anonymize(sql)
        rendered = render(sql, tokens)
        self.assertEqual(len(rendered), len(sql))
        self.assertNotIn("secret", rendered)
        self.assertNotIn("BROADCAST", rendered)
        self.assertIn("/*+ ", rendered)


if __name__ == "__main__":
    unittest.main()
