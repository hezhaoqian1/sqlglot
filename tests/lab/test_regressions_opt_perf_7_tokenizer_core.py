from __future__ import annotations

import sqlite3
import unittest

import duckdb

import sqlglot
from sqlglot import Dialect
from sqlglot.errors import TokenError
from sqlglot.jsonpath import JSONPathTokenizer
from sqlglot.tokenizer_core import Token, TokenizerCore, TokenType, _CoreTables
from sqlglot.tokens import Tokenizer


def _disable_fast_path(core: TokenizerCore) -> None:
    tables = core._tables
    core._tables = _CoreTables(
        comment_starts_by_char=tables.comment_starts_by_char,
        nested_comment_starts=tables.nested_comment_starts,
        var_re=tables.var_re,
        fast_enabled=False,
        fast_char={},
        word_cont=frozenset(),
        word_delim=frozenset(),
        fast_keywords={},
        trie_word_next={},
        two_word_keywords={},
        pure_two_word_heads=frozenset(),
        pure_quote_neg_look={},
        pure_ident_end={},
        safe_trie_single={},
        safe_two_char_ops={},
        has_str_backslash=tables.has_str_backslash,
        has_ident_backslash=tables.has_ident_backslash,
    )


def _token_signature(
    tokens: list[Token],
) -> list[tuple[TokenType, str, int, int, int, int, list[str]]]:
    return [
        (tok.token_type, tok.text, tok.line, tok.col, tok.start, tok.end, list(tok.comments))
        for tok in tokens
    ]


def _run_core(core: TokenizerCore, sql: str) -> tuple[str, object]:
    try:
        return ("OK", _token_signature(core.tokenize(sql)))
    except TokenError as exc:
        return ("ERR", (str(exc), exc.start, exc.end, str(exc.__cause__)))


class TestOptPerf7TokenizerCore(unittest.TestCase):
    def _assert_fast_matches_slow(
        self,
        tok_cls: type[Tokenizer],
        sql: str,
        label: str = "",
    ) -> None:
        fast_tok = tok_cls()
        slow_tok = tok_cls()
        _disable_fast_path(slow_tok._core)
        self.assertFalse(slow_tok._core._tables.fast_enabled)

        fast_res = _run_core(fast_tok._core, sql)
        slow_res = _run_core(slow_tok._core, sql)
        self.assertEqual(fast_res, slow_res, f"{label}: sql={sql!r}")

    def test_fast_matches_slow_across_all_dialects_and_jsonpath(self) -> None:
        adversarial_queries = [
            "",
            " ",
            "   \t  \n\r\n  ",
            "SELECT ",
            "SELECT 'a', ",
            "SELECT 123,",
            "SELECT a,b, c.d, f(x)",
            "SELECT 1, 2.5, 123., 123..4, 1e5, 1E-5, 1.5e+2, 100_000, 0x1f, 0b101, 0, 123L, 123a FROM t",
            "SELECT 'a', '', 'it''s', 'a\\nb', 'line1\nline2', 'cr\rline', N'hi', B'01', X'FF', R'\\n', E'\\x41' FROM t",
            'SELECT "col", "col".a, "col", "a""b", "a\\b", "multi\nline", [col], [a]]b], `col`, `a``b` FROM t',
            "SELECT a, b.c, CAST(x AS DOUBLE), CAST(x AS DOUBLE PRECISION), double precision FROM t",
            "SELECT x FROM t ORDER BY a, b GROUP BY c PARTITION BY d ORDER SIBLINGS BY e",
            "SELECT x FROM t order by a group  by b order\nby c group\tby d group byx order byx",
            "SELECT @foo, @select, @order by, @b'hi', @1.2, $1, $1.2, :foo, :select, :1, :1.2 FROM t",
            "SELECT a >= b, a <= b, a <=> b, a <> b, a != b, a == b, a => b, a && b, a := b, a || b, a :: int, a -> b, a ->> c FROM t",
            "SELECT a - 1, a -b, a / 2, a /* c1 */ + b /* c2 /* nested */ */ -- line\nFROM t -- trailing\r\nWHERE 1=1",
            "SELECT /*+ HINT(a) */ 1 FROM t; -- semi comment\nSELECT 2",
            "SELECT a--comment\n, b/*c*/, c<=/*c*/d, d<>--c\ne, f->g, h->>i, j::k FROM t",
            "SELECT 1\rFROM t\r\nWHERE a = 2\n\rAND b = 3\f\v",
            "SELECT foo\u00e9, bar_1, _1, __, Select, SeLeCt, SELECT, select, Order, GROUP FROM t",
            "SELECT a$b, $foo, #bar, @stage/path/to/file FROM t",
            "SELECT U&'d\\0061t\\+000061', U&\"d!0061t!+000061\" UESCAPE '!' FROM t",
            "SELECT $$hello world$$, $tag$hello$tag$, '''triple''' FROM t",
            "SET x = 1; SHOW TABLES; SELECT 1",
            "SELECT 'unterminated",
            "SELECT 1\n'unterminated",
            "SELECT /* unterminated",
            'SELECT "unterminated',
            "SELECT a\x00b, a\x01b, a\x7fb, 1\x002, 'a\x00b', \"a\x00b\" FROM t",
            "SELECT 1 /* c */ ORDER BY a; SELECT 2 -- c\nGROUP BY b",
            "SELECT 'a' -- trailing\n, 'b'",
            "SELECT -1, --1, ---1, +-1, 1+-2, 1<=2, 1>=2, 1<>2, 1!=2, 1<=>2, 1::int, a->b->>c",
            "SELECT a#b, a##b, a#!b, {# jinja #} 1",
            "SELECT b'abc', B'abc', x'1f', X'1f', n'abc', N'abc', r'abc', R'abc', e'abc', E'abc', rb'abc', br'abc'",
        ]

        for dialect_cls in Dialect.classes.values():
            fast_tok = dialect_cls.tokenizer_class()
            slow_tok = dialect_cls.tokenizer_class()
            _disable_fast_path(slow_tok._core)
            for sql in adversarial_queries:
                fast_res = _run_core(fast_tok._core, sql)
                slow_res = _run_core(slow_tok._core, sql)
                self.assertEqual(
                    fast_res,
                    slow_res,
                    f"dialect={dialect_cls.__name__} sql={sql!r}",
                )

        jp_fast = JSONPathTokenizer()
        jp_slow = JSONPathTokenizer()
        _disable_fast_path(jp_slow._core)
        for path in (
            "$.a.b[0].c",
            "$['a']['b''c'][1:2]",
            "$..book[?(@.price < 10 && @.x >= 1)]",
            "$[0,1]",
        ):
            self.assertEqual(
                _run_core(jp_fast._core, path),
                _run_core(jp_slow._core, path),
                f"JSONPath: {path!r}",
            )

    def test_exact_positions_comments_and_multiline_tracking(self) -> None:
        sql = (
            "SELECT\n"
            "  a.b,\r\n"
            "  CAST(x AS DOUBLE PRECISION) AS y,\n"
            "  'hello', 42.5, \"quoted\" -- trailing\n"
            "/* leading */\n"
            "FROM t\n"
            "WHERE a >= 10 AND b <> 'z'\n"
            "GROUP BY a.b\n"
            "ORDER BY y DESC"
        )
        self._assert_fast_matches_slow(Tokenizer, sql, "multiline")

        tokens = Tokenizer().tokenize(sql)
        # Verify exact 1-based line/col and 0-based start/end on representative tokens
        by_text = {(tok.text, tok.token_type): tok for tok in tokens}
        self.assertEqual(by_text[("DOUBLE PRECISION", TokenType.DOUBLE)].line, 3)
        self.assertEqual(by_text[("quoted", TokenType.IDENTIFIER)].comments, [" trailing"])
        self.assertEqual(by_text[("FROM", TokenType.FROM)].line, 6)
        self.assertEqual(by_text[("FROM", TokenType.FROM)].comments, [" leading "])
        self.assertEqual(by_text[(">=", TokenType.GTE)].line, 7)
        self.assertEqual(by_text[("<>", TokenType.NEQ)].line, 7)
        self.assertEqual(by_text[("GROUP BY", TokenType.GROUP_BY)].line, 8)
        self.assertEqual(by_text[("ORDER BY", TokenType.ORDER_BY)].line, 9)

    def test_parameter_followed_by_format_string_matches_slow_path(self) -> None:
        # In dialects where @ is PARAMETER and b'...' is BIT_STRING / BYTE_STRING,
        # fast path and slow path must agree regardless of preceding comments.
        for dialect in ("mysql", "bigquery", "doris", "singlestore", "starrocks"):
            d_cls = Dialect.get_or_raise(dialect)
            self._assert_fast_matches_slow(
                d_cls.tokenizer_class, "SELECT @b'hi'", f"{dialect}:@b'hi'"
            )
            self._assert_fast_matches_slow(
                d_cls.tokenizer_class, "SELECT /* c */ @b'hi'", f"{dialect}:comment+@b'hi'"
            )
            self._assert_fast_matches_slow(
                d_cls.tokenizer_class, "SELECT @b'01'", f"{dialect}:@b'01'"
            )

    def test_fresh_comments_list_per_token_no_shared_mutable_state(self) -> None:
        tok = Tokenizer()
        tokens = tok.tokenize("SELECT a, 1, 'x', \"y\", a >= b FROM t ORDER BY a")
        self.assertGreater(len(tokens), 8)
        for token in tokens:
            self.assertEqual(token.comments, [])
        tokens[0].comments.append("mutated")
        for token in tokens[1:]:
            self.assertEqual(token.comments, [])

        tokens2 = tok.tokenize("SELECT a, 1, 'x', \"y\", a >= b FROM t ORDER BY a")
        self.assertEqual(tokens2[0].comments, [])

    def test_inplace_table_mutation_invalidates_core_tables_cache(self) -> None:
        class MutableTokenizer(Tokenizer):
            KEYWORDS = dict(Tokenizer.KEYWORDS)
            SINGLE_TOKENS = dict(Tokenizer.SINGLE_TOKENS)
            COMMANDS = set(Tokenizer.COMMANDS)
            IDENTIFIER_ESCAPES = set(Tokenizer.IDENTIFIER_ESCAPES)

        t1 = MutableTokenizer()
        toks1 = t1.tokenize("SELECT foobar FROM t")
        self.assertEqual(toks1[1].token_type, TokenType.VAR)

        # Mutate KEYWORDS in-place (same dict object id!)
        MutableTokenizer.KEYWORDS["FOOBAR"] = TokenType.SELECT
        t2 = MutableTokenizer()
        toks2 = t2.tokenize("SELECT foobar FROM t")
        self.assertEqual(toks2[1].token_type, TokenType.SELECT)

        # Mutate SINGLE_TOKENS in-place (same dict object id!)
        MutableTokenizer.SINGLE_TOKENS["!"] = TokenType.PLUS
        t3 = MutableTokenizer()
        toks3 = t3.tokenize("SELECT 1 ! 2")
        self.assertEqual(toks3[2].token_type, TokenType.PLUS)

        # Mutate COMMANDS in-place so SELECT becomes a command
        MutableTokenizer.COMMANDS.add(TokenType.SELECT)
        t4 = MutableTokenizer()
        toks4 = t4.tokenize("SELECT a + b")
        self.assertEqual(
            [(tok.token_type, tok.text) for tok in toks4],
            [(TokenType.SELECT, "SELECT"), (TokenType.STRING, "a + b")],
        )

    def test_custom_tokenizer_subclasses_and_direct_core_init(self) -> None:
        class VarCommandTokenizer(Tokenizer):
            COMMANDS = {*Tokenizer.COMMANDS, TokenType.VAR}

        self._assert_fast_matches_slow(VarCommandTokenizer, "foo bar baz; SELECT 1", "var_cmd")

        class NumberCommandTokenizer(Tokenizer):
            COMMANDS = {*Tokenizer.COMMANDS, TokenType.NUMBER}

        self._assert_fast_matches_slow(NumberCommandTokenizer, "123 abc def; SELECT 1", "num_cmd")

        class SpaceCommentTokenizer(Tokenizer):
            COMMENTS = [*Tokenizer.COMMENTS, " "]

        t_space = SpaceCommentTokenizer()
        self.assertFalse(t_space._core._tables.fast_enabled)
        self._assert_fast_matches_slow(SpaceCommentTokenizer, "SELECT 1", "space_comment")

        class CustomTwoWordTokenizer(Tokenizer):
            KEYWORDS = {
                **Tokenizer.KEYWORDS,
                "CUSTOM PAIR": TokenType.ORDER_BY,
                "@@": TokenType.DARROW,
            }

        self._assert_fast_matches_slow(
            CustomTwoWordTokenizer,
            "SELECT a @@ b FROM t CUSTOM PAIR a CUSTOM OTHER b",
            "custom_two_word",
        )

        # Direct TokenizerCore(...) construction preserves backward-compatible signature.
        base = Tokenizer()._core
        direct = TokenizerCore(
            base.single_tokens,
            base.keywords,
            base.quotes,
            base.format_strings,
            base.identifiers,
            base.comments,
            base.string_escapes,
            base.byte_string_escapes,
            base.identifier_escapes,
            base.commands,
            base.command_prefix_tokens,
            base.nested_comments,
            base.dash_comment_requires_boundary,
            base.comments_terminate_at_newline_only,
            base.hint_start,
            base.tokens_preceding_hint,
            base.has_bit_strings,
            base.has_hex_strings,
            base.numeric_literals,
            base.var_single_tokens,
            base.string_escapes_allowed_in_raw_strings,
            base.heredoc_tag_is_identifier,
            base.heredoc_string_alternative,
            base.keyword_trie,
            base.numbers_can_be_underscore_separated,
            base.numbers_can_have_decimals,
            base.identifiers_can_start_with_digit,
            base.unescaped_sequences,
            base.numeric_escapes,
            base.drop_unknown_escapes,
            base.numeric_escapes_are_bytes,
            base.byte_strings_are_bytes,
            base.lone_surrogate_replacement,
            base.unquoted_path_terminators,
        )
        self.assertEqual(
            _token_signature(direct.tokenize("SELECT 1, 'a', \"b\" FROM t ORDER BY 1")),
            _token_signature(base.tokenize("SELECT 1, 'a', \"b\" FROM t ORDER BY 1")),
        )

    def test_duckdb_and_sqlite_live_execution_roundtrip(self) -> None:
        duck_sql = (
            "WITH data AS (\n"
            "  SELECT 1 AS id, 'alpha' AS label, CAST(10.5 AS DOUBLE PRECISION) AS amt\n"
            "  UNION ALL\n"
            "  SELECT 2, 'beta', CAST(20.25 AS DOUBLE PRECISION)\n"
            "  UNION ALL\n"
            "  SELECT 3, 'gamma', CAST(5.0 AS DOUBLE PRECISION)\n"
            ")\n"
            "SELECT\n"
            '  "id",\n'
            "  label || '_v1' AS tag,\n"
            "  SUM(amt) OVER (PARTITION BY CASE WHEN amt >= 10 THEN 1 ELSE 0 END ORDER BY id) AS running_amt\n"
            "FROM data\n"
            "WHERE id <> 99 AND amt <= 25.0\n"
            'ORDER BY "id" ASC'
        )
        duck_rt = sqlglot.parse_one(duck_sql, read="duckdb").sql(dialect="duckdb")
        con = duckdb.connect()
        try:
            expected_duck = con.execute(duck_sql).fetchall()
            actual_duck = con.execute(duck_rt).fetchall()
        finally:
            con.close()
        self.assertEqual(actual_duck, expected_duck)
        self.assertEqual(
            actual_duck,
            [(1, "alpha_v1", 10.5), (2, "beta_v1", 30.75), (3, "gamma_v1", 5.0)],
        )

        sqlite_sql = (
            "WITH data(id, label, amt) AS (\n"
            "  VALUES (1, 'a', 10), (2, 'b', 20), (3, 'c', 5)\n"
            ")\n"
            "SELECT \"id\", label || '!' AS tag, amt\n"
            "FROM data\n"
            "WHERE id != 2 AND amt >= 5 AND amt <= 10\n"
            'GROUP BY "id", label, amt\n'
            'ORDER BY "id" DESC'
        )
        sqlite_rt = sqlglot.parse_one(sqlite_sql, read="sqlite").sql(dialect="sqlite")
        scon = sqlite3.connect(":memory:")
        try:
            expected_sqlite = scon.execute(sqlite_sql).fetchall()
            actual_sqlite = scon.execute(sqlite_rt).fetchall()
        finally:
            scon.close()
        self.assertEqual(actual_sqlite, expected_sqlite)
        self.assertEqual(actual_sqlite, [(3, "c!", 5), (1, "a!", 10)])


if __name__ == "__main__":
    unittest.main()
