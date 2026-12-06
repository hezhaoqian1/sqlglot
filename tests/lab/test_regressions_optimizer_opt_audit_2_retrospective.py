from __future__ import annotations

import copy
import pickle
import sqlite3
import unittest

import duckdb

from sqlglot import Dialect, parse_one
from sqlglot.errors import TokenError
from sqlglot.optimizer import optimize
from sqlglot.optimizer.pushdown_projections import pushdown_projections
from sqlglot.optimizer.qualify import qualify
from sqlglot.optimizer.qualify_columns import qualify_columns, validate_qualify_columns
from sqlglot.optimizer.qualify_tables import qualify_tables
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


class TestOptAudit2Retrospective(unittest.TestCase):
    def _assert_fast_matches_slow(
        self,
        tok_cls: type[Tokenizer],
        sql: str,
        dialect: str | None = None,
    ) -> None:
        fast_tok = tok_cls(dialect=dialect)
        slow_tok = tok_cls(dialect=dialect)
        _disable_fast_path(slow_tok._core)
        self.assertEqual(
            _run_core(fast_tok._core, sql),
            _run_core(slow_tok._core, sql),
            f"dialect={dialect or tok_cls.__name__} sql={sql!r}",
        )

    def test_item1_qualify_outputs_avoids_circular_col0_in_nested_order_subquery_scopes(
        self,
    ) -> None:
        schema = {"x": {"a": "INT"}}
        queries = [
            (
                "SELECT x.a + 1 AS _col_0 FROM x ORDER BY (SELECT 1 FROM (SELECT _col_0 + 1) AS d)",
                False,
            ),
            (
                "SELECT x.a + 1 AS _col_0 FROM x ORDER BY (SELECT _col_0 + 1 UNION ALL SELECT 0 LIMIT 1)",
                True,
            ),
            (
                "SELECT x.a + 1 AS _col_0 FROM x ORDER BY (SELECT _col_0 + 1 UNION ALL SELECT 0 ORDER BY 1 DESC LIMIT 1)",
                False,
            ),
            (
                "SELECT x.a + 1 AS _col_0 FROM x ORDER BY (WITH d AS (SELECT _col_0 + 1) SELECT 1 FROM d)",
                False,
            ),
            (
                "SELECT x.a + 1 AS _col_0 FROM x ORDER BY (SELECT 1 FROM (SELECT (SELECT _col_0 + 1)) AS d)",
                False,
            ),
        ]

        con = duckdb.connect()
        try:
            con.execute("CREATE TABLE x (a INT); INSERT INTO x VALUES (3), (1), (2);")
            for sql, unordered_limit in queries:
                q_sql = qualify(parse_one(sql, read="duckdb"), schema=schema, dialect="duckdb").sql(
                    "duckdb"
                )
                opt_sql = optimize(
                    parse_one(sql, read="duckdb"), schema=schema, dialect="duckdb"
                ).sql("duckdb")

                self.assertNotIn('"_col_0" + 1 AS "_col_0"', q_sql)
                expected = con.execute(sql).fetchall()
                q_res = con.execute(q_sql).fetchall()
                opt_res = con.execute(opt_sql).fetchall()
                if unordered_limit:
                    self.assertEqual(sorted(q_res), sorted(expected), f"qualify: {q_sql}")
                    self.assertEqual(sorted(opt_res), sorted(expected), f"optimize: {opt_sql}")
                else:
                    self.assertEqual(q_res, expected, f"qualify: {q_sql}")
                    self.assertEqual(opt_res, expected, f"optimize: {opt_sql}")
        finally:
            con.close()

    def test_item2_set_operation_order_subquery_output_refs_preserved_live_duckdb_and_sqlite(
        self,
    ) -> None:
        schema = {
            "x": {"a": "INT", "b": "INT"},
            "y": {"a": "INT", "b": "INT"},
            "z": {"c": "INT"},
            "w": {"d": "INT"},
        }
        duckdb_queries = [
            (
                "SELECT s.a FROM ("
                "SELECT x.a AS a, x.b AS sort_key FROM x "
                "UNION ALL "
                "SELECT y.a AS a, y.b AS sort_key FROM y "
                "ORDER BY (SELECT MAX(c) FROM z WHERE c = sort_key) LIMIT 1"
                ") AS s"
            ),
            (
                "SELECT s.a FROM ("
                "SELECT x.a AS a, x.b AS sort_key FROM x "
                "UNION ALL "
                "SELECT y.a AS a, y.b AS sort_key FROM y "
                "ORDER BY EXISTS (SELECT 1 FROM z WHERE sort_key > 0) LIMIT 1"
                ") AS s"
            ),
            (
                "SELECT s.a FROM ("
                "SELECT x.a AS a, x.b AS sort_key FROM x "
                "UNION ALL "
                "SELECT y.a AS a, y.b AS sort_key FROM y "
                "ORDER BY (SELECT MAX(c) FROM z HAVING MAX(c) > sort_key) LIMIT 1"
                ") AS s"
            ),
            (
                "SELECT s.a FROM ("
                "SELECT x.a AS a, x.b AS sort_key FROM x "
                "UNION ALL "
                "SELECT y.a AS a, y.b AS sort_key FROM y "
                "ORDER BY EXISTS (SELECT 1 FROM z WHERE EXISTS (SELECT 1 FROM w WHERE w.d = sort_key)) LIMIT 1"
                ") AS s"
            ),
        ]

        con = duckdb.connect()
        try:
            con.execute(
                "CREATE TABLE x (a INT, b INT);"
                "CREATE TABLE y (a INT, b INT);"
                "CREATE TABLE z (c INT);"
                "CREATE TABLE w (d INT);"
                "INSERT INTO x VALUES (1, 30), (2, 10), (3, 20);"
                "INSERT INTO y VALUES (4, 5), (5, 25);"
                "INSERT INTO z VALUES (5), (10), (20), (25), (30);"
                "INSERT INTO w VALUES (5), (10);"
            )
            for sql in duckdb_queries:
                opt_sql = optimize(
                    parse_one(sql, read="duckdb"), schema=schema, dialect="duckdb"
                ).sql("duckdb")
                self.assertIn('"sort_key"', opt_sql)
                expected = con.execute(sql).fetchall()
                actual = con.execute(opt_sql).fetchall()
                self.assertEqual(actual, expected, f"opt_sql={opt_sql}")
        finally:
            con.close()

        # Verify SQLite dialect AST preserves sort_key through qualify_columns + pushdown_projections
        # and verify equivalent correlated ORDER BY subquery runs live in SQLite 3.53.1.
        sqlite_setop_ast = parse_one(duckdb_queries[0], read="sqlite")
        sqlite_setop_opt = pushdown_projections(
            qualify_columns(sqlite_setop_ast, schema=schema, dialect="sqlite")
        )
        self.assertIn("AS sort_key", sqlite_setop_opt.sql("sqlite"))

        sqlite_live_sql = (
            "SELECT x.a AS a, x.b AS sort_key FROM x "
            "ORDER BY (SELECT MAX(z.c) FROM z WHERE z.c = sort_key) LIMIT 1"
        )
        sqlite_live_opt = optimize(
            parse_one(sqlite_live_sql, read="sqlite"), schema=schema, dialect="sqlite"
        ).sql("sqlite")
        scon = sqlite3.connect(":memory:")
        try:
            scon.executescript(
                "CREATE TABLE x (a INT, b INT); CREATE TABLE z (c INT);"
                "INSERT INTO x VALUES (1, 30), (2, 10), (3, 20);"
                "INSERT INTO z VALUES (10), (20), (30);"
            )
            self.assertEqual(
                scon.execute(sqlite_live_opt).fetchall(),
                scon.execute(sqlite_live_sql).fetchall(),
            )
        finally:
            scon.close()

        # Upstream fixture pushdown_projections.sql:266 guard: when the ORDER BY subquery's own
        # source table `y` owns column `b`, `b` must NOT be treated as a SetOperation output ref.
        upstream_sql = (
            "SELECT t.a FROM ("
            "SELECT a, b FROM x UNION ALL SELECT a, b FROM x "
            "ORDER BY (SELECT 1 FROM y WHERE b = 5)"
            ") AS t"
        )
        upstream_opt = pushdown_projections(
            qualify_columns(qualify_tables(parse_one(upstream_sql)), schema=schema)
        )
        self.assertEqual(
            upstream_opt.sql(),
            "SELECT t.a AS a FROM ("
            "SELECT x.a AS a FROM x AS x UNION ALL SELECT x.a AS a FROM x AS x "
            "ORDER BY (SELECT 1 FROM y WHERE b = 5)"
            ") AS t",
        )

        # Outer CTE shadowing inside the SetOperation ORDER BY subquery: `sort_key` resolves to CTE `c`.
        cte_shadow_sql = (
            "WITH c AS (SELECT 1 AS sort_key) "
            "SELECT s.a FROM ("
            "SELECT x.a AS a, x.b AS sort_key FROM x "
            "UNION ALL "
            "SELECT y.a AS a, y.b AS sort_key FROM y "
            "ORDER BY (SELECT 1 FROM c WHERE sort_key = 1)"
            ") AS s"
        )
        cte_shadow_opt = pushdown_projections(
            qualify_columns(qualify_tables(parse_one(cte_shadow_sql)), schema=schema)
        )
        self.assertNotIn("x.b AS sort_key", cte_shadow_opt.sql())

    def test_item3_bigquery_case_insensitive_order_aliases_and_runtime_normalization_strategy(
        self,
    ) -> None:
        schema = {"x": {"a": "INT"}}

        # 1. BigQuery backtick-quoted alias referenced with different case in ORDER BY subquery
        bq1 = qualify_columns(
            parse_one("SELECT x.a + 1 AS `MyVal` FROM x ORDER BY (SELECT myval)", read="bigquery"),
            schema=schema,
            dialect="bigquery",
        )
        validate_qualify_columns(bq1, dialect="bigquery")
        self.assertEqual(
            bq1.sql("bigquery"),
            "SELECT x.a + 1 AS `MyVal` FROM x ORDER BY (SELECT myval AS _col_0)",
        )

        # 2. BigQuery safe outer rename rewrites differently-cased ORDER BY subquery alias ref
        bq2 = qualify_columns(
            parse_one(
                "SELECT s.z FROM (SELECT x.a + 1 AS `MyVal` FROM x ORDER BY (SELECT myval)) AS s(z)",
                read="bigquery",
            ),
            schema=schema,
            dialect="bigquery",
        )
        validate_qualify_columns(bq2, dialect="bigquery")
        self.assertEqual(
            bq2.sql("bigquery"),
            "SELECT s.z AS z FROM (SELECT x.a + 1 AS z FROM x ORDER BY (SELECT z AS _col_0)) AS s",
        )

        # 3. BigQuery unsafe outer rename (collides with x.a) preserves AS s(a)
        bq3 = qualify_columns(
            parse_one(
                "SELECT s.a FROM (SELECT x.a + 1 AS `MyVal` FROM x ORDER BY (SELECT myval)) AS s(a)",
                read="bigquery",
            ),
            schema=schema,
            dialect="bigquery",
        )
        validate_qualify_columns(bq3, dialect="bigquery")
        self.assertEqual(
            bq3.sql(),
            'SELECT s.a AS a FROM (SELECT x.a + 1 AS "MyVal" FROM x ORDER BY (SELECT myval AS _col_0)) AS s(a)',
        )

        # 4. Runtime normalization_strategy=case_sensitive overrides DuckDB's class-level CASE_INSENSITIVE
        duck_cs = qualify_columns(
            parse_one('SELECT x.a + 1 AS "MyVal" FROM x ORDER BY (SELECT myval)', read="duckdb"),
            schema=schema,
            dialect="duckdb, normalization_strategy=case_sensitive",
        )
        self.assertEqual(
            duck_cs.sql("duckdb"),
            'SELECT x.a + 1 AS "MyVal" FROM x ORDER BY (SELECT myval AS myval)',
        )

        # 5. Runtime normalization_strategy=case_insensitive overrides Postgres's class-level LOWERCASE
        pg_ci = qualify_columns(
            parse_one('SELECT x.a + 1 AS "MyVal" FROM x ORDER BY (SELECT myval)', read="postgres"),
            schema=schema,
            dialect="postgres, normalization_strategy=case_insensitive",
        )
        self.assertEqual(
            pg_ci.sql("postgres"),
            'SELECT x.a + 1 AS "MyVal" FROM x ORDER BY (SELECT myval AS _col_0)',
        )

        # 6. Full qualify() and optimize() on BigQuery (including case_sensitive meta preserving
        # mixed-case `MyVal` through normalize_identifiers -> validate_qualify_columns)
        for bq_sql in (
            "SELECT x.a + 1 AS `MyVal` FROM x ORDER BY (SELECT myval)",
            "SELECT x.a + 1 AS `MyVal` /* sqlglot.meta case_sensitive */ FROM x ORDER BY (SELECT myval)",
        ):
            q_top = qualify(parse_one(bq_sql, read="bigquery"), schema=schema, dialect="bigquery")
            o_top = optimize(parse_one(bq_sql, read="bigquery"), schema=schema, dialect="bigquery")
            self.assertIn("(SELECT `myval` AS `_col_0`)", q_top.sql("bigquery"))
            self.assertIn("(SELECT `myval` AS `_col_0`)", o_top.sql("bigquery"))

        # 7. Nested scalar subquery Counterexample A (t has `myval`) & B (t lacks `myval`):
        # BigQuery must keep `(SELECT myval)` bound to inner `MyVal` (never hijacked to `t.myval`
        # and never raising OptimizeError); case-sensitive Postgres MUST resolve it to `"t"."myval"`.
        schema_a = {"t": {"id": "INT", "myval": "INT"}, "x": {"a": "INT"}}
        schema_b = {"t": {"id": "INT"}, "x": {"a": "INT"}}

        for bq_nested in (
            (
                "SELECT t.id FROM t WHERE ("
                "SELECT x.a + 1 AS `MyVal` FROM x ORDER BY (SELECT myval) LIMIT 1"
                ") > 0"
            ),
            (
                "SELECT t.id FROM t WHERE ("
                "SELECT x.a + 1 AS `MyVal` /* sqlglot.meta case_sensitive */ FROM x "
                "ORDER BY (SELECT myval) LIMIT 1"
                ") > 0"
            ),
        ):
            for sc in (schema_a, schema_b):
                qc_n = qualify_columns(
                    parse_one(bq_nested, read="bigquery"), schema=sc, dialect="bigquery"
                )
                validate_qualify_columns(qc_n, dialect="bigquery")
                self.assertNotIn("t.myval", qc_n.sql("bigquery"))
                self.assertIn("(SELECT myval AS _col_0)", qc_n.sql("bigquery"))

                q_n = qualify(parse_one(bq_nested, read="bigquery"), schema=sc, dialect="bigquery")
                o_n = optimize(parse_one(bq_nested, read="bigquery"), schema=sc, dialect="bigquery")
                self.assertNotIn("`t`.`myval`", q_n.sql("bigquery"))
                self.assertNotIn("`t`.`myval`", o_n.sql("bigquery"))
                self.assertIn("(SELECT `myval` AS `_col_0`)", q_n.sql("bigquery"))
                self.assertIn("(SELECT `myval` AS `_col_0`)", o_n.sql("bigquery"))

        pg_nested = (
            "SELECT t.id FROM t WHERE ("
            'SELECT x.a + 1 AS "MyVal" FROM x ORDER BY (SELECT myval) LIMIT 1'
            ") > 0"
        )
        pg_q = qualify(parse_one(pg_nested, read="postgres"), schema=schema_a, dialect="postgres")
        pg_o = optimize(parse_one(pg_nested, read="postgres"), schema=schema_a, dialect="postgres")
        self.assertIn('(SELECT "t"."myval" AS "myval")', pg_q.sql("postgres"))
        self.assertIn('(SELECT "t"."myval" AS "myval")', pg_o.sql("postgres"))

    def test_item4_tokenizer_core_tables_o1_cache_and_mutation_safety(self) -> None:
        # Built-in dialect tokenizers reuse cached _CoreTables across instances
        for dialect_name in (
            None,
            "duckdb",
            "postgres",
            "snowflake",
            "bigquery",
            "sqlite",
            "mysql",
        ):
            d = Dialect.get_or_raise(dialect_name)
            t1 = d.tokenizer()
            t2 = d.tokenizer()
            self.assertIs(t1._core._tables, t2._core._tables, f"dialect={dialect_name}")

        # Container backward compatibility: dict/set subclass, .copy() returns plain dict/set,
        # and pickle/copy/deepcopy all succeed cleanly with fresh unique monotonic `_id`s.
        self.assertIsInstance(Tokenizer.KEYWORDS, dict)
        self.assertIs(type(Tokenizer.KEYWORDS.copy()), dict)
        self.assertIs(type(Tokenizer.COMMANDS.copy()), set)
        for container in (Tokenizer.KEYWORDS, Tokenizer.COMMANDS):
            unpickled = pickle.loads(pickle.dumps(container))
            shallow = copy.copy(container)
            deep = copy.deepcopy(container)
            self.assertEqual(unpickled, container)
            self.assertEqual(shallow, container)
            self.assertEqual(deep, container)
            ids = [
                getattr(container, "_id"),
                getattr(unpickled, "_id"),
                getattr(shallow, "_id"),
                getattr(deep, "_id"),
            ]
            self.assertEqual(len(set(ids)), 4, f"expected unique _id values, got {ids}")

        # In-place insert, same-length overwrite, delete, update, SINGLE_TOKENS, COMMANDS,
        # and plain-dict replacement all invalidate cached tables immediately.
        class DynTok(Tokenizer):
            KEYWORDS = dict(Tokenizer.KEYWORDS)
            SINGLE_TOKENS = dict(Tokenizer.SINGLE_TOKENS)
            COMMANDS = set(Tokenizer.COMMANDS)

        t_init1 = DynTok()
        t_init2 = DynTok()
        self.assertIs(t_init1._core._tables, t_init2._core._tables)
        self.assertEqual(t_init1.tokenize("SELECT foobar")[1].token_type, TokenType.VAR)

        # In-place insert
        DynTok.KEYWORDS["FOOBAR"] = TokenType.SELECT
        t_ins = DynTok()
        self.assertIsNot(t_ins._core._tables, t_init1._core._tables)
        self.assertEqual(t_ins.tokenize("SELECT foobar")[1].token_type, TokenType.SELECT)

        # Same-length in-place overwrite (len(KEYWORDS) unchanged!)
        DynTok.KEYWORDS["SELECT"] = TokenType.VAR
        t_over = DynTok()
        self.assertEqual(t_over.tokenize("SELECT foobar")[0].token_type, TokenType.VAR)

        # In-place delete
        del DynTok.KEYWORDS["FOOBAR"]
        self.assertEqual(DynTok().tokenize("SELECT foobar")[1].token_type, TokenType.VAR)

        # In-place update & |= / -= operators
        DynTok.KEYWORDS.update({"SELECT": TokenType.SELECT, "BARBAZ": TokenType.FROM})
        self.assertEqual(DynTok().tokenize("SELECT barbaz")[1].token_type, TokenType.FROM)
        DynTok.KEYWORDS |= {"QUXVAL": TokenType.WHERE}
        self.assertEqual(DynTok().tokenize("SELECT quxval")[1].token_type, TokenType.WHERE)

        # In-place SINGLE_TOKENS and COMMANDS mutations
        DynTok.SINGLE_TOKENS["!"] = TokenType.PLUS
        self.assertEqual(DynTok().tokenize("SELECT 1 ! 2")[2].token_type, TokenType.PLUS)
        DynTok.COMMANDS |= {TokenType.SELECT}
        self.assertEqual(
            [(tok.token_type, tok.text) for tok in DynTok().tokenize("SELECT a + b")],
            [(TokenType.SELECT, "SELECT"), (TokenType.STRING, "a + b")],
        )
        DynTok.COMMANDS -= {TokenType.SELECT}
        self.assertEqual(DynTok().tokenize("SELECT a")[1].token_type, TokenType.VAR)

        # Replacing class attribute with a brand-new plain dict falls back safely
        DynTok.KEYWORDS = {**Tokenizer.KEYWORDS, "PLAIN_REPL": TokenType.ORDER_BY}
        self.assertEqual(DynTok().tokenize("SELECT plain_repl")[1].token_type, TokenType.ORDER_BY)

    def test_item5_mysql_family_fast_string_scanning_and_parity(self) -> None:
        tricky_sqls = [
            "SELECT 'hello', \"world\", '', \"\"",
            "SELECT 'a''b', 'a\"\"b', 'a\"b', 'a\"\"\"', 'a\"\"', 'a\"'",
            'SELECT "a\'b", "a\'\'b", "a\'\'\'", "a\'\'", "a\'"',
            "SELECT \"a\\\"b\", 'a\\'b', 'a\\\\b', \"a\\\\b\", 'a\\\\''b', \"a\\\\\"\"b\"",
            "SELECT 'line1\nline2', \"cr\rline\"",
            'SELECT \'unterminated""',
            "SELECT \"unterminated''",
        ]
        for dialect_name in ("mysql", "doris", "starrocks", "singlestore"):
            d_cls = Dialect.get_or_raise(dialect_name)
            tok = d_cls.tokenizer()
            self.assertEqual(
                tok._core._tables.pure_quote_neg_look,
                {"'": True, '"': True},
                f"dialect={dialect_name}",
            )
            for sql in tricky_sqls:
                self._assert_fast_matches_slow(d_cls.tokenizer_class, sql, dialect=dialect_name)

        # Non-quote escape character MUST NOT enter pure_quote_neg_look
        class BangEscapeTokenizer(Tokenizer):
            QUOTES = ["'"]
            STRING_ESCAPES = ["'", "!"]

        bang_tok = BangEscapeTokenizer()
        self.assertNotIn("'", bang_tok._core._tables.pure_quote_neg_look)
        self._assert_fast_matches_slow(BangEscapeTokenizer, "SELECT 'a!'b', 'plain'")

    def test_item6_non_operator_comment_tokens_match_slow_path(self) -> None:
        class CustomNonOpCommentTokenizer(Tokenizer):
            KEYWORDS = {
                **Tokenizer.KEYWORDS,
                "MYHINT": TokenType.HINT,
                "MYBLOCK": TokenType.BLOCK_START,
                "MYBLOCK TWO": TokenType.ORDER_BY,
                "MYSTAGE": TokenType.STAGE_PATH,
            }
            SINGLE_TOKENS = {
                **Tokenizer.SINGLE_TOKENS,
                "$": TokenType.HINT,
            }

        for sql in (
            "SELECT MYHINT a -- trailing\nFROM t",
            "SELECT /* c */ MYBLOCK a MYBLOCK TWO b MYSTAGE c $ d FROM t",
        ):
            self._assert_fast_matches_slow(CustomNonOpCommentTokenizer, sql)

    def test_item7_qualify_tables_lazy_taken_aliases_preserves_collision_avoidance(self) -> None:
        # Query without anonymous sources produces exact qualified output
        plain = qualify_tables(parse_one("SELECT x.a FROM x JOIN y ON x.a = y.a"))
        self.assertEqual(plain.sql(), "SELECT x.a FROM x AS x JOIN y AS y ON x.a = y.a")

        # Query where table alias `_0` exists avoids synthesizing `_0` for anonymous derived table
        taken_tbl = qualify_tables(parse_one("SELECT * FROM _0, (SELECT 1)"))
        self.assertEqual(taken_tbl.sql(), "SELECT * FROM _0 AS _0, (SELECT 1) AS _1")

        # GENERATE_SERIES AS _0 clears source alias before calling _next_unique_alias():
        # lazy taken_aliases must still avoid colliding with `_0`.
        gen_series_taken = qualify_tables(
            parse_one("SELECT _0 FROM GENERATE_SERIES(1, 3) AS _0", read="postgres"),
            dialect="postgres",
        )
        self.assertEqual(
            gen_series_taken.sql("postgres"),
            "SELECT _0 FROM GENERATE_SERIES(1, 3) AS _1(_0)",
        )

        # UDTF column alias `_0` must also be avoided when synthesizing anonymous derived table alias
        udtf_col = qualify_tables(parse_one("SELECT * FROM (VALUES (1)) AS t(_0), (SELECT 1)"))
        self.assertEqual(
            udtf_col.sql(),
            "SELECT * FROM (VALUES (1)) AS t(_0), (SELECT 1) AS _1",
        )


if __name__ == "__main__":
    unittest.main()
