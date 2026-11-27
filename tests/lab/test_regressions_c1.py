from __future__ import annotations

import importlib.util
import unittest
from typing import Any

import sqlglot
from sqlglot import Dialect, exp
from sqlglot.errors import ErrorLevel, TokenError
from sqlglot.tokens import Tokenizer


def _has_duckdb() -> bool:
    return importlib.util.find_spec("duckdb") is not None


def _strip_comments_and_meta(expression: exp.Expr) -> exp.Expr:
    cleaned = expression.copy()
    for node in cleaned.walk():
        node.comments = None
        if node._meta:
            node._meta.clear()
    return cleaned


class TestC1NestedComments(unittest.TestCase):
    duck_conn: Any

    @classmethod
    def setUpClass(cls) -> None:
        if _has_duckdb():
            import duckdb

            cls.duck_conn = duckdb.connect(":memory:")
        else:
            cls.duck_conn = None

    @classmethod
    def tearDownClass(cls) -> None:
        if cls.duck_conn is not None:
            cls.duck_conn.close()

    def _assert_same_ast_no_comments(
        self,
        commented_sql: str,
        expected_sql: str,
        dialect: str | None = None,
    ) -> exp.Expr:
        actual = sqlglot.parse_one(commented_sql, read=dialect, error_level=ErrorLevel.RAISE)
        expected = sqlglot.parse_one(expected_sql, read=dialect, error_level=ErrorLevel.RAISE)
        self.assertEqual(
            _strip_comments_and_meta(actual),
            _strip_comments_and_meta(expected),
            msg=(
                f"Comment altered AST (dialect={dialect!r})!\n"
                f"COMMENTED: {commented_sql}\n"
                f"ACTUAL   : {actual.sql(dialect=dialect, comments=False)}\n"
                f"EXPECTED : {expected.sql(dialect=dialect, comments=False)}"
            ),
        )
        return actual

    def test_delete_where_clause_preserved_with_nested_comments(self) -> None:
        sql = "DELETE FROM users /* /* a */*/ WHERE id = 42 /*/* b */ */ /*/* c */ */"
        expected = "DELETE FROM users WHERE id = 42"
        for dialect in (None, "postgres", "duckdb", "clickhouse", "databricks", "tsql"):
            with self.subTest(dialect=dialect):
                self.assertTrue(Dialect.get_or_raise(dialect).tokenizer_class.NESTED_COMMENTS)
                parsed = self._assert_same_ast_no_comments(sql, expected, dialect=dialect)
                where = parsed.args.get("where")
                self.assertIsNotNone(
                    where,
                    msg=f"WHERE clause was silently deleted in dialect={dialect!r}: {parsed.sql(dialect)}",
                )

    def test_select_arithmetic_nested_comments_and_live_duckdb(self) -> None:
        sql = "SELECT 1 /* /* a */*/ + 999 /*/* b */ */ /*/* c */ */"
        expected = "SELECT 1 + 999"
        parsed = self._assert_same_ast_no_comments(sql, expected, dialect="duckdb")
        self._assert_same_ast_no_comments(sql, expected, dialect=None)

        if self.duck_conn is not None:
            orig_rows = self.duck_conn.execute(sql).fetchall()
            regen_sql = parsed.sql(dialect="duckdb", comments=False)
            regen_rows = self.duck_conn.execute(regen_sql).fetchall()
            self.assertEqual(orig_rows, [(1000,)])
            self.assertEqual(regen_rows, [(1000,)])

    def test_nested_block_comment_edge_shapes(self) -> None:
        cases: tuple[tuple[str, str], ...] = (
            ("SELECT 1 /* /* a */*/ + 2", "SELECT 1 + 2"),
            ("SELECT 1 /*/* a */*/ + 2", "SELECT 1 + 2"),
            ("SELECT 1 /*/*/* a */*/*/ + 2", "SELECT 1 + 2"),
            ("SELECT 1 /* a /* b */*/ + 2", "SELECT 1 + 2"),
            ("SELECT 1 /* /* a */ /* b */ */ + 2", "SELECT 1 + 2"),
            ("SELECT 1 /* */ + /* /* */*/ 2", "SELECT 1 + 2"),
            ("SELECT 1 /*/**/*/ + 2", "SELECT 1 + 2"),
            ("SELECT 1 /* line1\r\n /* inner\r\n */ line2\r\n */ + 2", "SELECT 1 + 2"),
            ("SELECT 1 /* 'unclosed quote -- fake line comment */ + 2", "SELECT 1 + 2"),
            ("SELECT 1 /* /* 'quote' */ -- dash */ + 2", "SELECT 1 + 2"),
        )
        for commented_sql, expected_sql in cases:
            for dialect in (None, "duckdb", "postgres"):
                with self.subTest(dialect=dialect, sql=commented_sql):
                    parsed = self._assert_same_ast_no_comments(
                        commented_sql, expected_sql, dialect=dialect
                    )
                    if dialect == "duckdb" and self.duck_conn is not None:
                        self.assertEqual(self.duck_conn.execute(commented_sql).fetchall(), [(3,)])
                        self.assertEqual(
                            self.duck_conn.execute(
                                parsed.sql(dialect="duckdb", comments=False)
                            ).fetchall(),
                            [(3,)],
                        )

    def test_eof_aligned_unterminated_comments_raise_clean_token_error(self) -> None:
        eof_inputs: tuple[str, ...] = (
            "/*",
            "select /*",
            "/* a",
            "/* a *",
            "/*/",
            "/*/*",
            "/*/* a */",
            "/*/*/",
            "/* /*/ */",
            "SELECT 1 /*/**/",
            "SELECT 1 /*/*/",
        )
        for bad_sql in eof_inputs:
            for dialect in (None, "duckdb", "postgres"):
                with self.subTest(dialect=dialect, sql=bad_sql):
                    with self.assertRaises(TokenError) as ctx:
                        Dialect.get_or_raise(dialect).tokenize(bad_sql)
                    self.assertFalse(
                        isinstance(ctx.exception.__cause__, IndexError),
                        msg=f"IndexError leaked inside TokenError for {bad_sql!r}: {ctx.exception!r}",
                    )

    def test_custom_1char_and_3char_comment_delimiters_and_eof_termination(self) -> None:
        class BraceTokenizer(Tokenizer):
            COMMENTS = [("{", "}")]
            NESTED_COMMENTS = True

        class HtmlTokenizer(Tokenizer):
            COMMENTS = [("<!--", "-->")]
            NESTED_COMMENTS = True

        brace_tok = BraceTokenizer()
        # Exact-EOF termination and exact extracted comment text for 1-char delimiters
        toks_eof_1 = brace_tok.tokenize("SELECT 1 {hello}")
        self.assertEqual(
            [(t.text, t.comments) for t in toks_eof_1], [("SELECT", []), ("1", ["hello"])]
        )

        toks_nested_1 = brace_tok.tokenize("SELECT 1 {{nested}}")
        self.assertEqual(
            [(t.text, t.comments) for t in toks_nested_1],
            [("SELECT", []), ("1", ["{nested}"])],
        )

        toks_mid_1 = brace_tok.tokenize("SELECT 1 {a {b} c} + 2")
        self.assertEqual(
            [(t.text, t.comments) for t in toks_mid_1],
            [("SELECT", []), ("1", ["a {b} c"]), ("+", []), ("2", [])],
        )

        for bad_brace in ("SELECT 1 {", "SELECT 1 {{a}"):
            with self.subTest(delim="1-char", sql=bad_brace):
                with self.assertRaises(TokenError) as ctx:
                    brace_tok.tokenize(bad_brace)
                self.assertFalse(isinstance(ctx.exception.__cause__, IndexError))

        html_tok = HtmlTokenizer()
        # Exact-EOF termination and exact extracted comment text for 3/4-char delimiters
        toks_eof_3 = html_tok.tokenize("SELECT 1 <!--hello-->")
        self.assertEqual(
            [(t.text, t.comments) for t in toks_eof_3], [("SELECT", []), ("1", ["hello"])]
        )

        toks_nested_3 = html_tok.tokenize("SELECT 1 <!--<!--nested-->-->")
        self.assertEqual(
            [(t.text, t.comments) for t in toks_nested_3],
            [("SELECT", []), ("1", ["<!--nested-->"])],
        )

        toks_mid_3 = html_tok.tokenize("SELECT 1 <!--a <!--b--> c--> + 2")
        self.assertEqual(
            [(t.text, t.comments) for t in toks_mid_3],
            [("SELECT", []), ("1", ["a <!--b--> c"]), ("+", []), ("2", [])],
        )

        for bad_html in ("SELECT 1 <!--", "SELECT 1 <!--a--", "SELECT 1 <!--<!--a-->"):
            with self.subTest(delim="3-char", sql=bad_html):
                with self.assertRaises(TokenError) as ctx:
                    html_tok.tokenize(bad_html)
                self.assertFalse(isinstance(ctx.exception.__cause__, IndexError))

    def test_optimizer_hint_preserved(self) -> None:
        sql = "SELECT /*+ INDEX(t) */ a FROM t"
        parsed = sqlglot.parse_one(sql, error_level=ErrorLevel.RAISE)
        self.assertIsNotNone(
            parsed.args.get("hint"),
            msg=f"Expected optimizer hint to be preserved, got: {parsed!r}",
        )
        self.assertEqual(parsed.sql(), sql)

    def test_non_nested_comment_dialects_mysql_and_sqlite(self) -> None:
        # MySQL, SQLite, and Snowflake have NESTED_COMMENTS = False: the first */ closes.
        sql = "SELECT 1 /* /* a */ + 2"
        expected = "SELECT 1 + 2"
        for dialect in ("mysql", "sqlite", "snowflake"):
            with self.subTest(dialect=dialect):
                self.assertFalse(Dialect.get_or_raise(dialect).tokenizer_class.NESTED_COMMENTS)
                self._assert_same_ast_no_comments(sql, expected, dialect=dialect)

        # Comments containing quotes, CRLF, and -- inside block comments on MySQL/SQLite/Snowflake
        tricky = "SELECT 1 /* line1\r\n 'quote' -- dash */ + 2"
        for dialect in ("mysql", "sqlite", "snowflake"):
            with self.subTest(dialect=dialect, sql=tricky):
                self._assert_same_ast_no_comments(tricky, expected, dialect=dialect)


if __name__ == "__main__":
    unittest.main()
