from __future__ import annotations

import unittest

import sqlglot
from sqlglot import Dialect, Dialects, TokenType, exp
from sqlglot.errors import ErrorLevel, TokenError
from sqlglot.tokenizer_core import TokenizerCore
from sqlglot.trie import new_trie

HINT_NESTED_SQL_DIALECTS: tuple[str, ...] = (
    "",
    "databricks",
    "spark",
    "spark2",
    "hive",
    "dremio",
    "druid",
    "exasol",
    "solr",
    "tableau",
)

CORE_HINT_NESTED_DIALECTS: tuple[str, ...] = (
    "",
    "databricks",
    "spark",
    "spark2",
    "hive",
)


def _strip_comments_and_meta(expression: exp.Expr) -> exp.Expr:
    cleaned = expression.copy()
    for node in cleaned.walk():
        node.comments = None
        if node._meta:
            node._meta.clear()
    return cleaned


class TestF1HintNestedComments(unittest.TestCase):
    def _assert_same_ast_no_comments(
        self,
        commented_sql: str,
        expected_sql: str,
        dialect: str,
    ) -> exp.Expr:
        actual = sqlglot.parse_one(commented_sql, read=dialect, error_level=ErrorLevel.RAISE)
        expected = sqlglot.parse_one(expected_sql, read=dialect, error_level=ErrorLevel.RAISE)
        self.assertEqual(
            _strip_comments_and_meta(actual),
            _strip_comments_and_meta(expected),
            msg=(
                f"Nested comment inside hint altered AST (dialect={dialect!r})!\n"
                f"COMMENTED: {commented_sql!r}\n"
                f"ACTUAL   : {actual.sql(dialect=dialect, comments=False)!r}\n"
                f"EXPECTED : {expected.sql(dialect=dialect, comments=False)!r}"
            ),
        )
        return actual

    def test_delete_where_security_bypass_blocked_across_hint_nested_dialects(self) -> None:
        sql = "DELETE FROM users WHERE id = 1 /*+ /* */ OR 1 = 1 -- */"
        expected = "DELETE FROM users WHERE id = 1"

        for dialect in HINT_NESTED_SQL_DIALECTS:
            with self.subTest(dialect=dialect or "sqlglot"):
                tokenizer_cls = Dialect.get_or_raise(dialect).tokenizer_class
                self.assertTrue(tokenizer_cls.NESTED_COMMENTS)
                self.assertEqual(tokenizer_cls.HINT_START, "/*+")
                self.assertIn(tokenizer_cls.HINT_START, tokenizer_cls.KEYWORDS)

                parsed = self._assert_same_ast_no_comments(sql, expected, dialect=dialect)
                self.assertIsNone(
                    parsed.find(exp.Or),
                    msg=f"`OR 1 = 1` escaped nested `/*+` comment in dialect={dialect!r}: {parsed!r}",
                )
                self.assertIsNotNone(parsed.args.get("where"))

        # Verify every remaining dialect with NESTED_COMMENTS=True + HINT_START in KEYWORDS
        # (including non-SQL dialects like dax/prql) never leaks `OR` out of the comment.
        for d_enum in Dialects:
            dialect = d_enum.value
            if dialect == "athena":
                # Athena DML delegates to Trino's non-nested tokenizer.
                continue
            tokenizer_cls = Dialect.get_or_raise(dialect).tokenizer_class
            if tokenizer_cls.NESTED_COMMENTS and tokenizer_cls.HINT_START in tokenizer_cls.KEYWORDS:
                with self.subTest(tokenizer_dialect=dialect or "sqlglot"):
                    tokens = Dialect.get_or_raise(dialect).tokenize(sql)
                    self.assertNotIn(
                        TokenType.OR,
                        [t.token_type for t in tokens],
                        msg=f"OR token leaked from nested `/*+` comment in {dialect!r}: {tokens!r}",
                    )

    def test_nested_hint_comment_parsing_shapes(self) -> None:
        cases: tuple[tuple[str, str], ...] = (
            ("SELECT 1 /*+ /* a */ */ + 2", "SELECT 1 + 2"),
            ("SELECT 1 /*+ /*+ a */ */ + 2", "SELECT 1 + 2"),
            ("SELECT 1 /* /*+ a */ */ + 2", "SELECT 1 + 2"),
            ("SELECT 1 /*+ /* /* b */ */ */ + 2", "SELECT 1 + 2"),
            ("SELECT 1 /*+/* a */*/ + 2", "SELECT 1 + 2"),
            ("SELECT 1 /*+/*+*/ */ + 2", "SELECT 1 + 2"),
            ("SELECT 1 /*+ a */* 2", "SELECT 1 * 2"),
            ("SELECT 1 /*+ a *//* b */ + 2", "SELECT 1 + 2"),
            ("SELECT 1 /*+ /* a */ */", "SELECT 1"),
            ("SELECT 1 /*+ /* a */*/", "SELECT 1"),
            ("/*+ /* */ OR 1 = 1 -- */ SELECT 1", "SELECT 1"),
        )
        for commented_sql, expected_sql in cases:
            for dialect in CORE_HINT_NESTED_DIALECTS:
                with self.subTest(dialect=dialect or "sqlglot", sql=commented_sql):
                    self._assert_same_ast_no_comments(commented_sql, expected_sql, dialect=dialect)

    def test_hint_position_nested_comments_and_positive_controls(self) -> None:
        for dialect in CORE_HINT_NESTED_DIALECTS:
            with self.subTest(dialect=dialect or "sqlglot", case="broadcast_hint"):
                hint_sql = "SELECT /*+ BROADCAST(t) */ * FROM t"
                parsed = sqlglot.parse_one(hint_sql, read=dialect, error_level=ErrorLevel.RAISE)
                hint = parsed.args.get("hint")
                self.assertIsInstance(hint, exp.Hint)
                self.assertEqual(parsed.sql(), hint_sql)
                if dialect != "hive":
                    self.assertEqual(parsed.sql(dialect=dialect), hint_sql)

            with self.subTest(dialect=dialect or "sqlglot", case="nested_comment_inside_hint"):
                nested_hint_sql = "SELECT /*+ /* a */ BROADCAST(t) */ * FROM t"
                parsed = sqlglot.parse_one(
                    nested_hint_sql, read=dialect, error_level=ErrorLevel.RAISE
                )
                hint = parsed.args.get("hint")
                self.assertIsInstance(hint, exp.Hint)
                self.assertIn("BROADCAST", parsed.sql())
                if dialect != "hive":
                    self.assertIn("BROADCAST", parsed.sql(dialect=dialect))

            with self.subTest(dialect=dialect or "sqlglot", case="delete_hint_position_bypass"):
                delete_hint_sql = "DELETE /*+ /* */ OR 1 = 1 -- */ FROM users WHERE id = 1"
                parsed = sqlglot.parse_one(
                    delete_hint_sql, read=dialect, error_level=ErrorLevel.RAISE
                )
                self.assertIsNone(parsed.find(exp.Or))
                self.assertIsInstance(parsed.args.get("hint"), exp.Hint)
                self.assertEqual(
                    parsed.args["where"].sql(dialect=dialect, comments=False),
                    "WHERE id = 1",
                )

            with self.subTest(dialect=dialect or "sqlglot", case="select_comment_only_hint_tokens"):
                toks = Dialect.get_or_raise(dialect).tokenize("SELECT /*+ /* a */ */ 1")
                self.assertEqual(
                    [(t.token_type, t.text, t.comments) for t in toks],
                    [
                        (TokenType.SELECT, "SELECT", []),
                        (TokenType.HINT, "/*+ /* a */ */", [" /* a */ "]),
                        (TokenType.NUMBER, "1", []),
                    ],
                )

    def test_overlap_and_eof_unclosed_hint_nested_comments_raise_clean_token_error(self) -> None:
        long_prefix = "SELECT " + "1 + " * 16 + "1 "
        bad_inputs: tuple[str, ...] = (
            "SELECT 1 /*+ /*/ + 2",
            "SELECT 1 /*+/*/ + 2",
            "SELECT 1 /*+ /*",
            "SELECT 1 /*+ /* */",
            "SELECT 1 /*+ /**/",
            "SELECT 1 /*+ /*/*/",
            "SELECT 1 /*+ /**/ /*",
            "SELECT 1 /*+",
            "/*+",
            "/*+ /*/",
            "/*+/*/",
            "SELECT 1 /*+ /*+/*/ */ + 2",
            "SELECT 1 /*+ /*+*/",
            long_prefix + "/*+ /*",
            long_prefix + "/*+ /*/ + 2",
            long_prefix + "/*+ /* */",
        )
        for bad_sql in bad_inputs:
            for dialect in CORE_HINT_NESTED_DIALECTS:
                with self.subTest(dialect=dialect or "sqlglot", sql=bad_sql):
                    with self.assertRaises(TokenError) as ctx:
                        Dialect.get_or_raise(dialect).tokenize(bad_sql)
                    err = ctx.exception
                    self.assertFalse(
                        isinstance(err.__cause__, IndexError),
                        msg=f"IndexError leaked inside TokenError for {bad_sql!r}: {err!r}",
                    )
                    self.assertIsNotNone(err.start)
                    self.assertIsNotNone(err.end)
                    assert err.start is not None and err.end is not None
                    self.assertGreaterEqual(err.start, 0)
                    self.assertLessEqual(err.start, err.end)
                    self.assertLess(err.end, len(bad_sql))

    def test_multiline_hint_nested_comment_exact_line_and_col_tracking(self) -> None:
        for newline_name, nl in (("LF", "\n"), ("CRLF", "\r\n"), ("CR", "\r")):
            hint_sql = f"SELECT 1 /*+ /*{nl} a {nl}*/ {nl}*/ + 2"
            plain_sql = f"SELECT 1 /*  /*{nl} a {nl}*/ {nl}*/ + 2"
            for dialect in CORE_HINT_NESTED_DIALECTS:
                with self.subTest(dialect=dialect or "sqlglot", newline=newline_name):
                    hint_toks = Dialect.get_or_raise(dialect).tokenize(hint_sql)
                    plain_toks = Dialect.get_or_raise(dialect).tokenize(plain_sql)

                    self.assertEqual(
                        [(t.token_type, t.text, t.line, t.col, t.start, t.end) for t in hint_toks],
                        [(t.token_type, t.text, t.line, t.col, t.start, t.end) for t in plain_toks],
                    )
                    plus_tok, two_tok = hint_toks[-2], hint_toks[-1]
                    self.assertEqual((plus_tok.text, plus_tok.line, plus_tok.col), ("+", 4, 4))
                    self.assertEqual((two_tok.text, two_tok.line, two_tok.col), ("2", 4, 6))

    def test_postgres_and_non_nested_dialects_behavior_unchanged(self) -> None:
        # Postgres has NESTED_COMMENTS=True and no HINT_START in KEYWORDS: nested comments still work.
        pg_cls = Dialect.get_or_raise("postgres").tokenizer_class
        self.assertTrue(pg_cls.NESTED_COMMENTS)
        self.assertNotIn(pg_cls.HINT_START, pg_cls.KEYWORDS)
        pg_delete = self._assert_same_ast_no_comments(
            "DELETE FROM users WHERE id = 1 /*+ /* */ OR 1 = 1 -- */",
            "DELETE FROM users WHERE id = 1",
            dialect="postgres",
        )
        self.assertIsNone(pg_delete.find(exp.Or))
        self._assert_same_ast_no_comments(
            "SELECT 1 /*+ /* a */ */ + 2",
            "SELECT 1 + 2",
            dialect="postgres",
        )

        # MySQL, Oracle, and SQLite have NESTED_COMMENTS=False: the first */ closes the comment.
        for dialect in ("mysql", "oracle", "sqlite"):
            with self.subTest(dialect=dialect):
                self.assertFalse(Dialect.get_or_raise(dialect).tokenizer_class.NESTED_COMMENTS)
                self._assert_same_ast_no_comments(
                    "SELECT 1 /*+ /* a */ + 2",
                    "SELECT 1 + 2",
                    dialect=dialect,
                )
                parsed_del = sqlglot.parse_one(
                    "DELETE FROM users WHERE id = 1 /*+ /* */ OR 1 = 1 -- */",
                    read=dialect,
                    error_level=ErrorLevel.RAISE,
                )
                self.assertIsNotNone(parsed_del.find(exp.Or))

        # MySQL and Oracle still parse real optimizer hints cleanly.
        for dialect in ("mysql", "oracle"):
            with self.subTest(dialect=dialect, case="hint"):
                parsed_hint = sqlglot.parse_one(
                    "SELECT /*+ INDEX(t) */ a FROM t",
                    read=dialect,
                    error_level=ErrorLevel.RAISE,
                )
                self.assertIsInstance(parsed_hint.args.get("hint"), exp.Hint)

    def test_general_shorter_prefix_block_comment_openers_in_tokenizer_core(self) -> None:
        base = Dialect.get_or_raise("databricks").tokenizer()._core
        custom_comments: dict[str, str | None] = {
            "--": None,
            "/*": "*/",
            "/**": "*/",
            "{#": "#}",
            "{#-": "#}",
        }
        custom_trie = new_trie(
            k.upper()
            for k in (*base.keywords, *custom_comments, *base.quotes, *base.format_strings)
            if " " in k or any(single in k for single in base.single_tokens)
        )
        core = TokenizerCore(
            single_tokens=base.single_tokens,
            keywords=base.keywords,
            quotes=base.quotes,
            format_strings=base.format_strings,
            identifiers=base.identifiers,
            comments=custom_comments,
            string_escapes=base.string_escapes,
            byte_string_escapes=base.byte_string_escapes,
            identifier_escapes=base.identifier_escapes,
            commands=base.commands,
            command_prefix_tokens=base.command_prefix_tokens,
            nested_comments=True,
            dash_comment_requires_boundary=base.dash_comment_requires_boundary,
            comments_terminate_at_newline_only=base.comments_terminate_at_newline_only,
            hint_start=base.hint_start,
            tokens_preceding_hint=base.tokens_preceding_hint,
            has_bit_strings=base.has_bit_strings,
            has_hex_strings=base.has_hex_strings,
            numeric_literals=base.numeric_literals,
            var_single_tokens=base.var_single_tokens,
            string_escapes_allowed_in_raw_strings=base.string_escapes_allowed_in_raw_strings,
            heredoc_tag_is_identifier=base.heredoc_tag_is_identifier,
            heredoc_string_alternative=base.heredoc_string_alternative,
            keyword_trie=custom_trie,
            numbers_can_be_underscore_separated=base.numbers_can_be_underscore_separated,
            numbers_can_have_decimals=base.numbers_can_have_decimals,
            identifiers_can_start_with_digit=base.identifiers_can_start_with_digit,
            unescaped_sequences=base.unescaped_sequences,
            numeric_escapes=base.numeric_escapes,
            drop_unknown_escapes=base.drop_unknown_escapes,
            numeric_escapes_are_bytes=base.numeric_escapes_are_bytes,
            byte_strings_are_bytes=base.byte_strings_are_bytes,
            lone_surrogate_replacement=base.lone_surrogate_replacement,
            unquoted_path_terminators=base.unquoted_path_terminators,
        )

        doc_toks = core.tokenize("SELECT 1 /** /* a */ */ + 2")
        self.assertEqual(
            [(t.text, t.comments) for t in doc_toks],
            [("SELECT", []), ("1", [" /* a */ "]), ("+", []), ("2", [])],
        )

        jinja_toks = core.tokenize("SELECT 1 {#- {# a #} #} + 2")
        self.assertEqual(
            [(t.text, t.comments) for t in jinja_toks],
            [("SELECT", []), ("1", [" {# a #} "]), ("+", []), ("2", [])],
        )

        with self.assertRaises(TokenError) as ctx:
            core.tokenize("SELECT 1 /** /*/ + 2")
        self.assertFalse(isinstance(ctx.exception.__cause__, IndexError))


if __name__ == "__main__":
    unittest.main()
