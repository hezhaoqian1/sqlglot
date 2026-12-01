from __future__ import annotations

import sqlite3
import unittest

import duckdb

import sqlglot
from sqlglot import Dialect, TokenType
from sqlglot.errors import TokenError


class TestRegressionsC3TokenizerCommentsOps(unittest.TestCase):
    def test_c3_1_clickhouse_heredoc_does_not_swallow_operators_or_clauses(self) -> None:
        ch = Dialect.get_or_raise("clickhouse")
        # Trigger SQLs: previously silently swallowed `+ $b, $a +` / `FROM t WHERE x =`
        # into HEREDOC_STRING literals (`SELECT 'b, ' AS c`)!
        for sql in (
            "SELECT $a + $b, $a + $c",
            "SELECT $1 + $2 FROM t WHERE x = $1 + $3",
            "SELECT $a+$b FROM t WHERE x = $a+$b",
            "SELECT $1",
            "SELECT $",
            "SELECT $$",
            "SELECT $tag$unclosed",
        ):
            with self.subTest(sql=sql):
                with self.assertRaises(TokenError):
                    ch.tokenize(sql)

        # Valid ClickHouse dollar-quoted heredoc strings (empty, digit tags, unicode tags) still work
        for sql, expected in (
            ("SELECT $$$$", "SELECT ''"),
            ("SELECT $$hello$$", "SELECT 'hello'"),
            ("SELECT $1$foo$1$", "SELECT 'foo'"),
            ("SELECT $tag_1$a + b FROM t$tag_1$", "SELECT 'a + b FROM t'"),
            ("SELECT $α$hello$α$", "SELECT 'hello'"),
            (r"SELECT $$a\$b$$", r"SELECT 'a\\$b'"),
        ):
            with self.subTest(valid_sql=sql):
                self.assertEqual(
                    sqlglot.parse_one(sql, read="clickhouse").sql("clickhouse"), expected
                )

    def test_c3_3_command_mode_does_not_duplicate_comments(self) -> None:
        q1 = "EXPLAIN\n/* c */; SELECT 2"
        toks1 = sqlglot.tokenize(q1, read="postgres")
        self.assertEqual(
            [(t.token_type, t.text, t.comments) for t in toks1[:3]],
            [
                (TokenType.COMMAND, "EXPLAIN", []),
                (TokenType.STRING, "/* c */", []),
                (TokenType.SEMICOLON, ";", []),
            ],
        )
        stmts1 = [e.sql("postgres") for e in sqlglot.parse(q1, read="postgres") if e]
        self.assertEqual(stmts1, ["EXPLAIN /* c */", "SELECT 2"])

        q2 = "EXPLAIN SELECT 1\n-- c\n; SELECT 2"
        toks2 = sqlglot.tokenize(q2, read="postgres")
        self.assertEqual(toks2[0].comments, [])
        self.assertEqual(toks2[1].comments, [])

        # Leading comment BEFORE COMMAND is preserved while body comment is not duplicated
        q3 = "/* before */ EXPLAIN /* body */; SELECT 2"
        toks3 = sqlglot.tokenize(q3, read="postgres")
        self.assertEqual(toks3[0].comments, [" before "])
        self.assertEqual(toks3[1].comments, [])

        # Command without semicolon (terminated by EOF) does not duplicate comment either
        q4 = "EXPLAIN\n/* c */"
        toks4 = sqlglot.tokenize(q4, read="postgres")
        self.assertEqual(toks4[0].comments, [])
        self.assertEqual(toks4[1].comments, [])

        # Trailing comment on regular SQL is still preserved
        q5 = "SELECT 1 -- trailing"
        toks5 = sqlglot.tokenize(q5, read="postgres")
        self.assertEqual(toks5[-1].comments, [" trailing"])

    def test_c3_4_parameter_not_merged_into_multiword_keyword(self) -> None:
        for dialect in ("duckdb", "postgres"):
            for sql in (
                "SELECT $group BY FROM t",
                "SELECT $group /* c */ BY FROM t",
                "/* lead */ SELECT $group BY FROM t",
                "SELECT $ /* c1 */ group /* c2 */ BY FROM t",
                "SELECT $order BY FROM t",
            ):
                with self.subTest(dialect=dialect, sql=sql):
                    toks = sqlglot.tokenize(sql, read=dialect)
                    types = [t.token_type for t in toks]
                    self.assertNotIn(TokenType.GROUP_BY, types, toks)
                    self.assertNotIn(TokenType.ORDER_BY, types, toks)
                    self.assertIn(TokenType.PARAMETER, types, toks)
                    tree = sqlglot.parse_one(sql, read=dialect)
                    self.assertEqual(tree.expressions[0].alias, "BY")

        # BigQuery `@` parameter also avoids merging into GROUP_BY
        for sql in (
            "SELECT @group BY FROM t",
            "SELECT @group /* c */ BY FROM t",
        ):
            with self.subTest(dialect="bigquery", sql=sql):
                toks = sqlglot.tokenize(sql, read="bigquery")
                self.assertNotIn(TokenType.GROUP_BY, [t.token_type for t in toks], toks)
                tree = sqlglot.parse_one(sql, read="bigquery")
                self.assertEqual(tree.expressions[0].alias, "BY")

        # Multi-char operators & comments after PARAMETER are still tokenized normally
        self.assertEqual(
            sqlglot.parse_one("SELECT $a >= 1 AND $b != 2", read="duckdb").sql("duckdb"),
            "SELECT $a >= 1 AND $b <> 2",
        )
        for dialect, sql in (
            ("postgres", "SELECT $ /* c */ a FROM t"),
            ("bigquery", "SELECT @ /* c */ a FROM t"),
        ):
            with self.subTest(dialect=dialect, sql=sql):
                toks = sqlglot.tokenize(sql, read=dialect)
                self.assertEqual(
                    [(t.token_type, t.text, t.comments) for t in toks[:3]],
                    [
                        (TokenType.SELECT, "SELECT", []),
                        (TokenType.PARAMETER, "$" if dialect == "postgres" else "@", [" c "]),
                        (TokenType.VAR, "a", []),
                    ],
                )

    def test_c3_5_tsql_not_less_and_not_greater_operators(self) -> None:
        sql = "SELECT id FROM t WHERE a !< b AND c !> d ORDER BY id"
        self.assertEqual(
            sqlglot.parse_one(sql, read="tsql").sql("tsql"),
            "SELECT id FROM t WHERE a >= b AND c <= d ORDER BY id",
        )

        # Live DuckDB & SQLite verification including boundary equality and NULLs
        setup = (
            "CREATE TABLE t (id INT, a INT, b INT, c INT, d INT); "
            "INSERT INTO t VALUES (1, 1, 2, 1, 2), (2, 2, 2, 2, 2), "
            "(3, 3, 2, 1, 2), (4, 3, 2, 3, 2), (5, NULL, 2, 1, 2), (6, 3, 2, 1, NULL);"
        )
        duck_sql = sqlglot.transpile(sql, read="tsql", write="duckdb")[0]
        sqlite_sql = sqlglot.transpile(sql, read="tsql", write="sqlite")[0]

        dcon = duckdb.connect()
        try:
            dcon.execute(setup)
            duck_rows = dcon.execute(duck_sql).fetchall()
        finally:
            dcon.close()

        scon = sqlite3.connect(":memory:")
        try:
            scon.executescript(setup)
            sqlite_rows = scon.execute(sqlite_sql).fetchall()
        finally:
            scon.close()

        # Matches rows where a >= b AND c <= d: id=2 (2>=2 & 2<=2), id=3 (3>=2 & 1<=2)
        self.assertEqual(duck_rows, [(2,), (3,)])
        self.assertEqual(sqlite_rows, [(2,), (3,)])

    def test_c3_6_extract_string_fast_path_tracks_bare_cr(self) -> None:
        for sql_fast, sql_slow in (
            ("SELECT 'a\rb' -- c", "SELECT 'a''\rb' -- c"),
            ("SELECT 'a\rb', 1", "SELECT 'a''\rb', 1"),
            ("SELECT 'a\r\nb', 1", "SELECT 'a''\r\nb', 1"),
        ):
            with self.subTest(sql=sql_fast):
                fast = sqlglot.tokenize(sql_fast, read="postgres")
                slow = sqlglot.tokenize(sql_slow, read="postgres")
                self.assertEqual(
                    [(t.line, t.col) for t in fast[1:]],
                    [(t.line, t.col) for t in slow[1:]],
                )
        fast_cr = sqlglot.tokenize("SELECT 'a\rb' -- c", read="postgres")
        self.assertEqual((fast_cr[1].line, fast_cr[1].col), (2, 2))


if __name__ == "__main__":
    unittest.main()
