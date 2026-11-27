from __future__ import annotations

import importlib.util
import unittest
from typing import Any

import sqlglot
from sqlglot import Dialect, TokenType, exp
from sqlglot.errors import ErrorLevel, TokenError


def _has_duckdb() -> bool:
    return importlib.util.find_spec("duckdb") is not None


def _strip_comments_and_meta(expression: exp.Expr) -> exp.Expr:
    cleaned = expression.copy()
    for node in cleaned.walk():
        node.comments = None
        if node._meta:
            node._meta.clear()
    return cleaned


class TestC1bOperatorCommentStealing(unittest.TestCase):
    duck_conn: Any

    @classmethod
    def setUpClass(cls) -> None:
        if _has_duckdb():
            import duckdb

            cls.duck_conn = duckdb.connect(":memory:")
            cls.duck_conn.execute("CREATE TABLE t (x INT); INSERT INTO t VALUES (1);")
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
        dialect: str,
    ) -> exp.Expr:
        actual = sqlglot.parse_one(commented_sql, read=dialect, error_level=ErrorLevel.RAISE)
        expected = sqlglot.parse_one(expected_sql, read=dialect, error_level=ErrorLevel.RAISE)
        self.assertEqual(
            _strip_comments_and_meta(actual),
            _strip_comments_and_meta(expected),
            msg=(
                f"Operator stole comment delimiter in dialect={dialect!r}!\n"
                f"COMMENTED: {commented_sql!r}\n"
                f"ACTUAL   : {actual.sql(dialect=dialect, comments=False)!r}\n"
                f"EXPECTED : {expected.sql(dialect=dialect, comments=False)!r}"
            ),
        )
        return actual

    def test_postgres_family_hash_dash_comment_injection(self) -> None:
        # `#-` (HASH_DASH) must NEVER steal `-` from an immediately adjacent `--` comment!
        delete_sql = "DELETE FROM users WHERE (id #-- 1) = 42 OR 1 = 1 OR (0 +\n2) = 42"
        expected_delete = "DELETE FROM users WHERE (id # 2) = 42"
        for dialect in ("postgres", "materialize", "risingwave"):
            with self.subTest(dialect=dialect, case="delete_or_1_eq_1"):
                parsed = self._assert_same_ast_no_comments(
                    delete_sql, expected_delete, dialect=dialect
                )
                self.assertIsNone(
                    parsed.find(exp.Or),
                    msg=f"`OR 1 = 1` inside `--` comment leaked into AST ({dialect}): {parsed!r}",
                )

            with self.subTest(dialect=dialect, case="simple_xor_comment"):
                self._assert_same_ast_no_comments("SELECT 1 #-- c\n 2", "SELECT 1 # 2", dialect)

        # Redshift doesn't map `#` in SINGLE_TOKENS, but `#-` still must not steal `-` from `--`
        rs_toks = Dialect.get_or_raise("redshift").tokenize("SELECT 1 #-- c\n 2")
        self.assertNotIn(
            TokenType.HASH_DASH,
            [t.token_type for t in rs_toks],
            msg=f"Redshift HASH_DASH stole `-` from `--` comment: {rs_toks!r}",
        )
        self.assertEqual(
            [(t.token_type, t.text, t.comments) for t in rs_toks],
            [
                (TokenType.SELECT, "SELECT", []),
                (TokenType.NUMBER, "1", []),
                (TokenType.VAR, "#", [" c"]),
                (TokenType.NUMBER, "2", []),
            ],
        )

    def test_duckdb_div_operator_vs_block_comment(self) -> None:
        # 2 slashes + `*`: `/` followed by `/* c */` -> float division (5.0 in live DuckDB)
        sql_div = "SELECT 10//* c */2"
        parsed_div = self._assert_same_ast_no_comments(sql_div, "SELECT 10 / 2", "duckdb")
        if self.duck_conn is not None:
            self.assertEqual(self.duck_conn.execute(sql_div).fetchall(), [(5.0,)])
            self.assertEqual(
                self.duck_conn.execute(parsed_div.sql("duckdb", comments=False)).fetchall(),
                [(5.0,)],
            )

        # 3 slashes + `*`: `//` (integer division) followed by `/* c */` -> 5 in live DuckDB
        sql_intdiv = "SELECT 10///* c */2"
        parsed_intdiv = self._assert_same_ast_no_comments(sql_intdiv, "SELECT 10 // 2", "duckdb")
        if self.duck_conn is not None:
            self.assertEqual(self.duck_conn.execute(sql_intdiv).fetchall(), [(5,)])
            self.assertEqual(
                self.duck_conn.execute(parsed_intdiv.sql("duckdb", comments=False)).fetchall(),
                [(5,)],
            )

        # Silent query truncation regression: `//* /* 'quote' */ -- dash */2, 1 | 2 FROM t`
        sql_trunc = "SELECT 10 //* /* 'quote' */ -- dash */2, 1 | 2 FROM t"
        parsed_trunc = self._assert_same_ast_no_comments(
            sql_trunc, "SELECT 10 / 2, 1 | 2 FROM t", "duckdb"
        )
        if self.duck_conn is not None:
            self.assertEqual(
                self.duck_conn.execute(sql_trunc).fetchall(),
                self.duck_conn.execute(parsed_trunc.sql("duckdb", comments=False)).fetchall(),
            )

    def test_postgres_family_pipe_and_dpipe_block_comment_stealing(self) -> None:
        for dialect in ("postgres", "redshift", "materialize", "risingwave"):
            with self.subTest(dialect=dialect, case="dpipe_block"):
                self._assert_same_ast_no_comments(
                    "SELECT 'a' ||/* c */'b'", "SELECT 'a' || 'b'", dialect
                )
            with self.subTest(dialect=dialect, case="pipe_block"):
                self._assert_same_ast_no_comments("SELECT 1 |/* c */2", "SELECT 1 | 2", dialect)
            with self.subTest(dialect=dialect, case="dpipe_hint_shaped_comment"):
                self._assert_same_ast_no_comments(
                    "SELECT 'a' ||/*+ hint */'b'", "SELECT 'a' || 'b'", dialect
                )
            with self.subTest(dialect=dialect, case="dpipe_slash_preserved_before_comment"):
                toks = Dialect.get_or_raise(dialect).tokenize("SELECT 1 ||//* c */8")
                self.assertEqual(
                    [(t.token_type, t.text, t.comments) for t in toks],
                    [
                        (TokenType.SELECT, "SELECT", []),
                        (TokenType.NUMBER, "1", []),
                        (TokenType.DPIPE_SLASH, "||/", [" c "]),
                        (TokenType.NUMBER, "8", []),
                    ],
                )
            with self.subTest(dialect=dialect, case="unterminated_after_dpipe"):
                with self.assertRaises(TokenError):
                    Dialect.get_or_raise(dialect).tokenize("SELECT 'a' ||/*")

    def test_adjacent_operator_and_mysql_dash_boundary(self) -> None:
        # Postgres: `-|-- c\n` must NOT emit ADJACENT (`-|-`); `--` starts a comment
        pg_toks = Dialect.get_or_raise("postgres").tokenize("SELECT 1 -|-- c\n 2")
        self.assertNotIn(TokenType.ADJACENT, [t.token_type for t in pg_toks])
        self.assertEqual(
            [(t.token_type, t.text, t.comments) for t in pg_toks],
            [
                (TokenType.SELECT, "SELECT", []),
                (TokenType.NUMBER, "1", []),
                (TokenType.DASH, "-", []),
                (TokenType.PIPE, "|", [" c"]),
                (TokenType.NUMBER, "2", []),
            ],
        )

        # MySQL DASH_COMMENT_REQUIRES_BOUNDARY = True:
        mysql = Dialect.get_or_raise("mysql")
        # 1. `--x` has no whitespace/EOF boundary -> NOT a comment -> `-|-` stays unsplit
        m_unsplit = mysql.tokenize("SELECT 1 -|--x")
        self.assertEqual(
            [(t.token_type, t.text, t.comments) for t in m_unsplit],
            [
                (TokenType.SELECT, "SELECT", []),
                (TokenType.NUMBER, "1", []),
                (TokenType.ADJACENT, "-|-", []),
                (TokenType.DASH, "-", []),
                (TokenType.VAR, "x", []),
            ],
        )
        # 2. `-- x` has whitespace boundary -> IS a comment -> split into `-`, `|`, comment
        m_space = mysql.tokenize("SELECT 1 -|-- x")
        self.assertEqual(
            [(t.token_type, t.text, t.comments) for t in m_space],
            [
                (TokenType.SELECT, "SELECT", []),
                (TokenType.NUMBER, "1", []),
                (TokenType.DASH, "-", []),
                (TokenType.PIPE, "|", [" x"]),
            ],
        )
        # 3. `--` at EOF -> IS a comment -> split into `-`, `|`, empty comment
        m_eof = mysql.tokenize("SELECT 1 -|--")
        self.assertEqual(
            [(t.token_type, t.text, t.comments) for t in m_eof],
            [
                (TokenType.SELECT, "SELECT", []),
                (TokenType.NUMBER, "1", []),
                (TokenType.DASH, "-", []),
                (TokenType.PIPE, "|", [""]),
            ],
        )

    def test_positive_controls_legitimate_operators_and_comments_preserved(self) -> None:
        # Snowflake: `//` is a line comment, so `///* c\n` remains a single `//` comment
        sf_parsed = self._assert_same_ast_no_comments(
            "SELECT 1 ///* c\n + 2", "SELECT 1 + 2", "snowflake"
        )
        self.assertEqual(sf_parsed.sql("snowflake", comments=False), "SELECT 1 + 2")

        # Snowflake PUT with file:/// URI path remains intact
        put_toks = Dialect.get_or_raise("snowflake").tokenize("PUT file:///tmp/a.csv @stage")
        self.assertIn(TokenType.URI_START, [t.token_type for t in put_toks])
        self.assertIn(TokenType.STAGE_PATH, [t.token_type for t in put_toks])

        # Oracle q-string with `-` delimiter and optimizer hint `/*+ ... */` remain intact
        q_str = sqlglot.parse_one(
            "SELECT q'-hello-' FROM dual", read="oracle", error_level=ErrorLevel.RAISE
        )
        self.assertEqual(q_str.sql("oracle"), "SELECT 'hello' FROM dual")
        hint_ast = sqlglot.parse_one(
            "SELECT /*+ INDEX(t) */ a FROM t", read="oracle", error_level=ErrorLevel.RAISE
        )
        self.assertIsNotNone(hint_ast.args.get("hint"))
        self.assertEqual(hint_ast.sql("oracle"), "SELECT /*+ INDEX(t) */ a FROM t")

        # Jinja trim block `{{- x -}}` remains intact
        jinja_toks = Dialect.get_or_raise(None).tokenize("SELECT {{- x -}} FROM t")
        self.assertIn(TokenType.BLOCK_START, [t.token_type for t in jinja_toks])
        self.assertEqual(jinja_toks[1].text, "{{-")

        # Legitimate Postgres `#-`, `|/`, and `||/` operators remain intact
        pg = Dialect.get_or_raise("postgres")
        hd_toks = pg.tokenize("SELECT '{\"a\":1}'::jsonb #- '{a}'")
        self.assertIn(TokenType.HASH_DASH, [t.token_type for t in hd_toks])
        self.assertEqual(
            sqlglot.parse_one("SELECT |/ 4", read="postgres", error_level=ErrorLevel.RAISE).sql(
                "postgres"
            ),
            "SELECT SQRT(4)",
        )
        self.assertEqual(
            sqlglot.parse_one("SELECT ||/ 8", read="postgres", error_level=ErrorLevel.RAISE).sql(
                "postgres"
            ),
            "SELECT CBRT(8)",
        )

    def test_hash_comment_dialects_treat_hash_gt_as_line_comment(self) -> None:
        # In dialects where `#` starts a line comment, `#>` / `#>>` must start a `#` comment
        # rather than being stolen by Postgres JSON operators.
        for dialect in ("mysql", "bigquery", "clickhouse", "doris", "singlestore"):
            for sql in ("SELECT 1 #> '$.k'\n + 2", "SELECT 1 #>> '$.k'\n + 2"):
                with self.subTest(dialect=dialect, sql=sql):
                    self._assert_same_ast_no_comments(sql, "SELECT 1 + 2", dialect)


if __name__ == "__main__":
    unittest.main()
