from __future__ import annotations

import importlib.util
import unittest

import sqlglot
from sqlglot import Dialect, TokenType, exp
from sqlglot.errors import ErrorLevel, TokenError

DOLLAR_ID_TAG_DIALECTS: tuple[str, ...] = (
    "duckdb",
    "postgres",
    "redshift",
    "materialize",
    "risingwave",
)
ALL_HEREDOC_DIALECTS: tuple[str, ...] = DOLLAR_ID_TAG_DIALECTS + ("clickhouse",)

_HAS_DUCKDB = importlib.util.find_spec("duckdb") is not None


class TestWS2DollarQuotesAndParams(unittest.TestCase):
    """Regressions for WS-2: dollar-quoted heredoc tags vs unspaced $param expressions."""

    def test_unspaced_named_params_do_not_destroy_from_and_where(self) -> None:
        # Before WS-2, `SELECT $a+$b FROM t WHERE x = $a+$b` silently parsed as
        # `SELECT 'b FROM t WHERE x = ' AS b` with zero errors!
        sql = "SELECT $a+$b FROM t WHERE x = $a+$b"
        spaced_sql = "SELECT $a + $b FROM t WHERE x = $a + $b"

        for dialect in DOLLAR_ID_TAG_DIALECTS:
            with self.subTest(dialect=dialect):
                tree = sqlglot.parse_one(sql, read=dialect, error_level=ErrorLevel.RAISE)
                expected = sqlglot.parse_one(spaced_sql, read=dialect, error_level=ErrorLevel.RAISE)

                self.assertEqual(tree, expected)
                self.assertIsNotNone(tree.find(exp.From))
                self.assertIsNotNone(tree.find(exp.Where))
                self.assertEqual(list(tree.find_all(exp.RawString, exp.Literal)), [])
                self.assertEqual(len(list(tree.find_all(exp.Parameter, exp.Placeholder))), 4)
                self.assertEqual(len(list(tree.find_all(exp.Add))), 2)

        if _HAS_DUCKDB:
            import duckdb

            con = duckdb.connect(":memory:")
            try:
                con.execute("CREATE TABLE t (x INT); INSERT INTO t VALUES (7), (99);")
                orig_rows = con.execute(sql, {"a": 3, "b": 4}).fetchall()
                regen_sql = sqlglot.parse_one(sql, read="duckdb", error_level=ErrorLevel.RAISE).sql(
                    "duckdb"
                )
                regen_rows = con.execute(regen_sql, {"a": 3, "b": 4}).fetchall()
                self.assertEqual(orig_rows, [(7,)])
                self.assertEqual(regen_rows, orig_rows)
            finally:
                con.close()

    def test_unspaced_positional_and_named_params_across_dialects(self) -> None:
        pairs: tuple[tuple[str, str], ...] = (
            ("SELECT $1+$2", "SELECT $1 + $2"),
            ("SELECT $1,$2", "SELECT $1, $2"),
            ("SELECT $1=$2", "SELECT $1 = $2"),
            ("SELECT ($1+$2)+($1+$2)", "SELECT ($1 + $2) + ($1 + $2)"),
            ("SELECT $1/*c*/+/*c*/$2", "SELECT $1 + $2"),
            ("SELECT $1::INT+$2::INT", "SELECT $1::INT + $2::INT"),
            ("SELECT $a+$b", "SELECT $a + $b"),
            ("SELECT $a,$b", "SELECT $a, $b"),
            ("SELECT $a/*c*/+$b", "SELECT $a + $b"),
            ("SELECT $a1+$b2", "SELECT $a1 + $b2"),
        )

        for dialect in DOLLAR_ID_TAG_DIALECTS:
            for tight_sql, spaced_sql in pairs:
                with self.subTest(dialect=dialect, sql=tight_sql):
                    tight_ast = sqlglot.parse_one(
                        tight_sql, read=dialect, error_level=ErrorLevel.RAISE
                    )
                    spaced_ast = sqlglot.parse_one(
                        spaced_sql, read=dialect, error_level=ErrorLevel.RAISE
                    )
                    for node in tight_ast.walk():
                        node.comments = None
                    self.assertEqual(tight_ast, spaced_ast)
                    self.assertEqual(list(tight_ast.find_all(exp.RawString)), [])
                    self.assertEqual(
                        [lit for lit in tight_ast.find_all(exp.Literal) if lit.is_string],
                        [],
                    )

        # Exact token positions for `$a\n$` and Unicode NBSP `$\u00a0$` (must NOT form a heredoc tag)
        for dialect in DOLLAR_ID_TAG_DIALECTS:
            with self.subTest(dialect=dialect, case="newline_and_nbsp"):
                nl_tokens = Dialect.get_or_raise(dialect).tokenize("SELECT $a\n$")
                self.assertEqual(
                    [(t.token_type, t.text, t.line, t.col) for t in nl_tokens],
                    [
                        (TokenType.SELECT, "SELECT", 1, 6),
                        (TokenType.PARAMETER, "$", 1, 8),
                        (TokenType.VAR, "a", 1, 9),
                        (TokenType.PARAMETER, "$", 2, 1),
                    ],
                )

                nbsp_tokens = Dialect.get_or_raise(dialect).tokenize("SELECT $\u00a0$")
                self.assertEqual(
                    [(t.token_type, t.text, t.line, t.col) for t in nbsp_tokens],
                    [
                        (TokenType.SELECT, "SELECT", 1, 6),
                        (TokenType.PARAMETER, "$", 1, 8),
                        (TokenType.PARAMETER, "$", 1, 10),
                    ],
                )

        if _HAS_DUCKDB:
            import duckdb

            con = duckdb.connect(":memory:")
            try:
                live_cases: tuple[tuple[str, list[int], list[tuple[object, ...]]], ...] = (
                    ("SELECT $1+$2", [10, 20], [(30,)]),
                    ("SELECT $1,$2", [1, 2], [(1, 2)]),
                    ("SELECT $1=$2", [5, 5], [(True,)]),
                    ("SELECT ($1+$2)+($1+$2)", [3, 4], [(14,)]),
                )
                for sql, params, expected_rows in live_cases:
                    with self.subTest(duckdb_live_param=sql):
                        orig_rows = con.execute(sql, params).fetchall()
                        regen_sql = sqlglot.parse_one(
                            sql, read="duckdb", error_level=ErrorLevel.RAISE
                        ).sql("duckdb")
                        regen_rows = con.execute(regen_sql, params).fetchall()
                        self.assertEqual(orig_rows, expected_rows)
                        self.assertEqual(regen_rows, expected_rows)
            finally:
                con.close()

    def test_valid_dollar_quoted_strings_preserved(self) -> None:
        # Valid dollar-quoted strings including empty tags, Unicode/emoji tags, concat, and newlines.
        literal_cases: tuple[tuple[str, str], ...] = (
            ("SELECT $$hello$$", "hello"),
            ("SELECT $tag$hello$tag$", "hello"),
            ("SELECT $a_1$hello$a_1$", "hello"),
            ("SELECT $_$hello$_$", "hello"),
            ("SELECT $é$hello$é$", "hello"),
            ("SELECT $🦆$foo$🦆$", "foo"),
            ("SELECT $tag$hello $1+$2 world$tag$", "hello $1+$2 world"),
            ("SELECT $$$$", ""),
            ("SELECT $$\nfoo\n$$", "\nfoo\n"),
        )

        for dialect in DOLLAR_ID_TAG_DIALECTS:
            for sql, expected_val in literal_cases:
                with self.subTest(dialect=dialect, sql=sql):
                    tree = sqlglot.parse_one(sql, read=dialect, error_level=ErrorLevel.RAISE)
                    raw_strings = list(tree.find_all(exp.RawString))
                    self.assertEqual(len(raw_strings), 1)
                    self.assertEqual(raw_strings[0].this, expected_val)

            # Concatenation of adjacent dollar-quoted literals
            concat_sql = "SELECT $a$hello$a$||$b$world$b$"
            with self.subTest(dialect=dialect, sql=concat_sql):
                tree = sqlglot.parse_one(concat_sql, read=dialect, error_level=ErrorLevel.RAISE)
                self.assertIsInstance(tree.expressions[0], exp.DPipe)
                raw_vals = [node.this for node in tree.find_all(exp.RawString)]
                self.assertEqual(raw_vals, ["hello", "world"])

            # Exact line/col tracking after multiline dollar-quoted string
            with self.subTest(dialect=dialect, case="multiline_line_col"):
                tokens = Dialect.get_or_raise(dialect).tokenize("SELECT $$\nfoo\n$$, 1")
                self.assertEqual(
                    [(t.token_type, t.text, t.line, t.col) for t in tokens],
                    [
                        (TokenType.SELECT, "SELECT", 1, 6),
                        (TokenType.HEREDOC_STRING, "\nfoo\n", 3, 2),
                        (TokenType.COMMA, ",", 3, 3),
                        (TokenType.NUMBER, "1", 3, 5),
                    ],
                )

        if _HAS_DUCKDB:
            import duckdb

            con = duckdb.connect(":memory:")
            try:
                for sql, expected_val in literal_cases:
                    with self.subTest(duckdb_live_heredoc=sql):
                        orig_rows = con.execute(sql).fetchall()
                        regen_sql = sqlglot.parse_one(
                            sql, read="duckdb", error_level=ErrorLevel.RAISE
                        ).sql("duckdb")
                        regen_rows = con.execute(regen_sql).fetchall()
                        self.assertEqual(orig_rows, [(expected_val,)])
                        self.assertEqual(regen_rows, orig_rows)

                concat_sql = "SELECT $a$hello$a$||$b$world$b$"
                orig_concat = con.execute(concat_sql).fetchall()
                regen_concat = con.execute(
                    sqlglot.parse_one(concat_sql, read="duckdb", error_level=ErrorLevel.RAISE).sql(
                        "duckdb"
                    )
                ).fetchall()
                self.assertEqual(orig_concat, [("helloworld",)])
                self.assertEqual(regen_concat, orig_concat)
            finally:
                con.close()

    def test_clickhouse_non_identifier_heredoc_and_eof_guards(self) -> None:
        # ClickHouse keeps HEREDOC_TAG_IS_IDENTIFIER = False so `$1$foo$1$` is a valid heredoc string.
        ch_tokens = Dialect.get_or_raise("clickhouse").tokenize("SELECT $1$foo$1$")
        self.assertEqual(
            [(t.token_type, t.text) for t in ch_tokens],
            [(TokenType.SELECT, "SELECT"), (TokenType.HEREDOC_STRING, "foo")],
        )
        ch_tree = sqlglot.parse_one(
            "SELECT $1$foo$1$", read="clickhouse", error_level=ErrorLevel.RAISE
        )
        self.assertEqual(ch_tree.sql("clickhouse"), "SELECT 'foo'")

        # In Postgres/DuckDB-family dialects, digit-start `$1$` is NOT a valid dollar-quote tag.
        for dialect in DOLLAR_ID_TAG_DIALECTS:
            with self.subTest(dialect=dialect, case="digit_tag_rejected"):
                with self.assertRaises(TokenError):
                    Dialect.get_or_raise(dialect).tokenize("SELECT $1$foo$1$")

        # `SELECT $` -> PARAMETER('$') in identifier-tag dialects vs clean TokenError in ClickHouse.
        for dialect in DOLLAR_ID_TAG_DIALECTS:
            with self.subTest(dialect=dialect, case="bare_dollar_eof"):
                tokens = Dialect.get_or_raise(dialect).tokenize("SELECT $")
                self.assertEqual(
                    [(t.token_type, t.text) for t in tokens],
                    [(TokenType.SELECT, "SELECT"), (TokenType.PARAMETER, "$")],
                )

        with self.assertRaises(TokenError):
            Dialect.get_or_raise("clickhouse").tokenize("SELECT $")

        # Unterminated dollar-quoted strings at/near EOF must raise TokenError (never IndexError!).
        unterminated_cases: tuple[str, ...] = (
            "SELECT $$",
            "SELECT $tag$",
            "SELECT $$a",
            "SELECT $tag$unterminated",
        )
        for dialect in ALL_HEREDOC_DIALECTS:
            for sql in unterminated_cases:
                with self.subTest(dialect=dialect, sql=sql):
                    with self.assertRaises(TokenError):
                        Dialect.get_or_raise(dialect).tokenize(sql)


if __name__ == "__main__":
    unittest.main()
