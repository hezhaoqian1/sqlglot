from __future__ import annotations

import typing as t
import unittest

import sqlglot
from sqlglot import Dialect, exp
from sqlglot.errors import ErrorLevel, ParseError
from sqlglot.parser import Parser
from sqlglot.tokens import Token, TokenType


class TestOptPerf2Parser(unittest.TestCase):
    def _assert_fast_matches_slow(self, sql: str, dialect: str | None = None) -> None:
        resolved = Dialect.get_or_raise(dialect)
        tokens = resolved.tokenize(sql)

        fast_parser = resolved.parser()
        fast_ast = fast_parser.parse(tokens, sql)[0]

        class SlowParser(resolved.parser_class):
            pass

        # Set AFTER class definition so Parser.__init_subclass__ cannot overwrite them.
        SlowParser._ALLOW_FAST_LITERAL = False
        SlowParser._ALLOW_FAST_EXPR_CSV = False
        SlowParser._ALLOW_FAST_VALUE_CSV = False
        SlowParser._ALLOW_FAST_IN_CSV = False
        SlowParser._HAS_CUSTOM_JOIN_PARTS = True

        slow_parser = SlowParser(dialect=resolved)
        self.assertFalse(slow_parser._ALLOW_FAST_LITERAL)
        self.assertFalse(slow_parser._ALLOW_FAST_EXPR_CSV)
        self.assertFalse(slow_parser._ALLOW_FAST_VALUE_CSV)
        self.assertFalse(slow_parser._ALLOW_FAST_IN_CSV)
        self.assertTrue(slow_parser._HAS_CUSTOM_JOIN_PARTS)

        slow_ast = slow_parser.parse(tokens, sql)[0]

        assert fast_ast is not None and slow_ast is not None
        self.assertEqual(fast_ast.sql(dialect), slow_ast.sql(dialect))
        self.assertEqual(fast_ast, slow_ast)

        fast_nodes = list(fast_ast.walk())
        slow_nodes = list(slow_ast.walk())
        self.assertEqual(len(fast_nodes), len(slow_nodes), sql)
        for fn, sn in zip(fast_nodes, slow_nodes):
            self.assertIs(type(fn), type(sn), sql)
            self.assertEqual(fn.comments, sn.comments, sql)
            self.assertEqual(fn._meta, sn._meta, sql)
            if fn._meta is not None and sn._meta is not None:
                self.assertEqual(list(fn._meta.keys()), list(sn._meta.keys()), sql)
            self.assertEqual(fn.arg_key, sn.arg_key, sql)
            self.assertEqual(fn.index, sn.index, sql)

    def test_fast_matches_slow_across_dialects_and_syntax(self) -> None:
        for fast_dialect in (None, "postgres", "snowflake", "bigquery", "sqlite", "hive"):
            pcls = Dialect.get_or_raise(fast_dialect).parser_class
            self.assertTrue(pcls._ALLOW_FAST_LITERAL, str(fast_dialect))
            self.assertTrue(pcls._ALLOW_FAST_EXPR_CSV, str(fast_dialect))
            self.assertTrue(pcls._ALLOW_FAST_VALUE_CSV, str(fast_dialect))
            self.assertTrue(pcls._ALLOW_FAST_IN_CSV, str(fast_dialect))

        cases: list[tuple[str | None, str]] = [
            ("postgres", "SELECT 1, 2, 'a', 'b', 3.14 FROM t WHERE x IN (1, 2, 'c', 4)"),
            ("postgres", "INSERT INTO t VALUES (1, 'a', 2.5), (3, DEFAULT, 'b')"),
            ("duckdb", "SELECT 1, 'x', foo: 1, [1, 2, 'a'] FROM t WHERE x IN (1, 2, 3)"),
            ("clickhouse", "SELECT 1, 'a', 1 ? 2 : 3 FROM t WHERE x IN [1, 2, 'c']"),
            ("clickhouse", "SELECT 1 APPLY(sum) FROM t"),
            ("clickhouse", "SELECT * FROM VALUES (1, 2, 3)"),
            ("mysql", "SELECT 1, 'a' 'b', 2 'alias_str' FROM t WHERE x IN (1, 2, 3)"),
            ("bigquery", "SELECT 1, 'a', [1, 2, 3] FROM t WHERE x IN (1, 2, 'z')"),
            ("snowflake", "SELECT 1, 'a', 2::INT FROM t WHERE x IN (1, 2, 3)"),
            ("sqlite", "SELECT 1, 'a', 2 FROM t WHERE x IN (1, 2, 'three')"),
            ("teradata", "SELECT '41'XC, 1 (FORMAT '999'), 2 FROM t WHERE x IN ('41'XC, 1, 'ok')"),
            ("hive", "SELECT 1BD, 2L, 3, 'a' FROM t WHERE x IN (1BD, 2, 'x')"),
            (None, "SELECT (1), (1,), (1, 2), (1, 2,), ()"),
            (None, "SELECT 1, 2, 3"),
            (None, "SELECT 1,"),
            (None, "SELECT (1,, 2)"),
            (None, "SELECT x IN (1), x IN (), x IN (1, 2 + 3, 'a', 4)"),
            (None, "SELECT 1 a, 'b' c, 2 + 3, 4::INT"),
        ]
        for dialect, sql in cases:
            with self.subTest(dialect=dialect, sql=sql):
                self._assert_fast_matches_slow(sql, dialect=dialect)

    def test_comments_positions_and_malformed_errors_exact_parity(self) -> None:
        comment_queries = [
            "SELECT (/* c */ 1)",
            "SELECT (/* c */ 1, 2)",
            "SELECT x IN (/* c */ 1, 2)",
            "SELECT x IN (/* c */)",
            "SELECT x IN (/* c */ 1, 2 /* d */, 3 /* e */)",
            "SELECT /* a */ 1, /* b */ 2 /* c */",
            "SELECT * FROM (VALUES (/* a */ 1, /* b */ 'x' /* c */)) AS t(a, b)",
            "SELECT (1 /* a */,)",
            "SELECT (1, /* b */)",
            "SELECT 1 /* a */, 2 /* b */, 3",
            "SELECT\n/* a */\n1,\n/* b */\n2",
            "SELECT 1, 2, /* c */",
        ]
        for sql in comment_queries:
            with self.subTest(sql=sql):
                self._assert_fast_matches_slow(sql)

        # Verify trailing comma produces Tuple while bare (1) produces Paren.
        single_paren = sqlglot.parse_one("SELECT (1)")
        self.assertIsInstance(single_paren.expressions[0], exp.Paren)
        trailing_tuple = sqlglot.parse_one("SELECT (1,)")
        self.assertIsInstance(trailing_tuple.expressions[0], exp.Tuple)
        self.assertEqual(len(trailing_tuple.expressions[0].expressions), 1)

        # Verify malformed IN lists raise identical ParseError under ErrorLevel.RAISE.
        resolved = Dialect.get_or_raise("postgres")

        class SlowPgParser(resolved.parser_class):
            pass

        SlowPgParser._ALLOW_FAST_LITERAL = False
        SlowPgParser._ALLOW_FAST_EXPR_CSV = False
        SlowPgParser._ALLOW_FAST_VALUE_CSV = False
        SlowPgParser._ALLOW_FAST_IN_CSV = False
        SlowPgParser._HAS_CUSTOM_JOIN_PARTS = True

        for bad_sql in ("SELECT x IN (1, 2", "SELECT x IN (1,"):
            with self.subTest(bad_sql=bad_sql):
                tokens = resolved.tokenize(bad_sql)
                with self.assertRaises(ParseError) as fast_exc:
                    resolved.parser(error_level=ErrorLevel.RAISE).parse(tokens, bad_sql)
                with self.assertRaises(ParseError) as slow_exc:
                    SlowPgParser(dialect=resolved, error_level=ErrorLevel.RAISE).parse(
                        tokens, bad_sql
                    )
                self.assertEqual(str(fast_exc.exception), str(slow_exc.exception))

    def test_set_operation_early_exit_preserves_modifiers_and_clickhouse_global(self) -> None:
        self.assertFalse(Dialect.get_or_raise("postgres").parser_class._HAS_CUSTOM_JOIN_PARTS)
        self.assertTrue(Dialect.get_or_raise("clickhouse").parser_class._HAS_CUSTOM_JOIN_PARTS)

        queries: list[tuple[str | None, str]] = [
            (None, "(SELECT 1 UNION SELECT 2) ORDER BY 1 LIMIT 1"),
            (None, "SELECT 1 UNION (SELECT 2) ORDER BY 1 LIMIT 1"),
            ("postgres", "SELECT 1 UNION ALL SELECT 2 INTERSECT SELECT 3 ORDER BY 1 LIMIT 2"),
            ("duckdb", "SELECT 1 UNION BY NAME SELECT 2"),
            ("clickhouse", "SELECT a FROM t1 GLOBAL INNER JOIN t2 ON t1.a = t2.a"),
            ("clickhouse", "SELECT a FROM t1 WHERE a GLOBAL IN (1, 2, 3)"),
        ]
        for dialect, sql in queries:
            with self.subTest(dialect=dialect, sql=sql):
                self._assert_fast_matches_slow(sql, dialect=dialect)

    def test_custom_parser_subclass_disables_fast_paths(self) -> None:
        class CustomNumberParser(Parser):
            PRIMARY_PARSERS = {
                **Parser.PRIMARY_PARSERS,
                TokenType.NUMBER: lambda self, token: self.expression(
                    exp.Literal(this=f"custom_{token.text}", is_string=False), token
                ),
            }

        self.assertFalse(CustomNumberParser._ALLOW_FAST_LITERAL)
        sql_n = "SELECT 1, 2 FROM t WHERE x IN (3, 4)"
        ast = CustomNumberParser().parse(sqlglot.tokenize(sql_n), sql_n)[0]
        assert ast is not None
        self.assertEqual(
            [lit.this for lit in ast.find_all(exp.Literal)],
            ["custom_1", "custom_2", "custom_3", "custom_4"],
        )

        class CustomStringParser(Parser):
            PRIMARY_PARSERS = {
                **Parser.PRIMARY_PARSERS,
                TokenType.STRING: lambda self, token: self.expression(
                    exp.Literal(this=f"s_{token.text}", is_string=True), token
                ),
            }

        self.assertFalse(CustomStringParser._ALLOW_FAST_LITERAL)
        sql_s = "SELECT 'a', 'b'"
        ast_s = CustomStringParser().parse(sqlglot.tokenize(sql_s), sql_s)[0]
        assert ast_s is not None
        self.assertEqual([lit.this for lit in ast_s.find_all(exp.Literal)], ["s_a", "s_b"])

        seen_expr: list[str] = []

        class CustomExpressionMethodParser(Parser):
            def expression(
                self,
                instance: exp.Expr,
                token: Token | None = None,
                comments: list[str] | None = None,
            ) -> exp.Expr:
                if isinstance(instance, exp.Literal):
                    seen_expr.append(instance.this)
                return super().expression(instance, token=token, comments=comments)

        self.assertFalse(CustomExpressionMethodParser._ALLOW_FAST_LITERAL)
        sql_e = "SELECT 1, 2 FROM t WHERE x IN (3, 'z')"
        CustomExpressionMethodParser().parse(sqlglot.tokenize(sql_e), sql_e)
        self.assertEqual(seen_expr, ["1", "2", "3", "z"])

        seen_parse_expr: list[str] = []

        class CustomParseExpressionParser(Parser):
            def _parse_expression(self) -> exp.Expr | None:
                res = super()._parse_expression()
                if isinstance(res, exp.Literal):
                    seen_parse_expr.append(res.this)
                return res

        self.assertFalse(CustomParseExpressionParser._ALLOW_FAST_EXPR_CSV)
        self.assertFalse(CustomParseExpressionParser._ALLOW_FAST_VALUE_CSV)
        sql_pe = "INSERT INTO t VALUES (1, 'a')"
        CustomParseExpressionParser().parse(sqlglot.tokenize(sql_pe), sql_pe)
        self.assertEqual(seen_parse_expr, ["1", "a"])

        seen_select_or_expr: list[str] = []

        class CustomSelectOrExprParser(Parser):
            def _parse_select_or_expression(self, alias: bool = False) -> exp.Expr | None:
                res = super()._parse_select_or_expression(alias=alias)
                if isinstance(res, exp.Literal):
                    seen_select_or_expr.append(res.this)
                return res

        self.assertFalse(CustomSelectOrExprParser._ALLOW_FAST_IN_CSV)
        sql_in = "SELECT * FROM t WHERE x IN (1, 'b', 3)"
        CustomSelectOrExprParser().parse(sqlglot.tokenize(sql_in), sql_in)
        self.assertEqual(seen_select_or_expr, ["1", "b", "3"])

        seen_val_expr: list[str] = []

        class CustomValueExprParser(Parser):
            def _parse_value_expression(self) -> exp.Expr | None:
                res = super()._parse_value_expression()
                if isinstance(res, exp.Literal):
                    seen_val_expr.append(res.this)
                return res

        self.assertFalse(CustomValueExprParser._ALLOW_FAST_VALUE_CSV)
        sql_val = "INSERT INTO t VALUES (10, 'y')"
        CustomValueExprParser().parse(sqlglot.tokenize(sql_val), sql_val)
        self.assertEqual(seen_val_expr, ["10", "y"])

        csv_calls = 0

        class CustomCsvParser(Parser):
            def _parse_csv(
                self,
                parse_method: t.Callable[[], t.Any],
                sep: TokenType = TokenType.COMMA,
            ) -> list[t.Any]:
                nonlocal csv_calls
                csv_calls += 1
                return super()._parse_csv(parse_method, sep=sep)

        self.assertFalse(CustomCsvParser._ALLOW_FAST_EXPR_CSV)
        self.assertFalse(CustomCsvParser._ALLOW_FAST_VALUE_CSV)
        self.assertFalse(CustomCsvParser._ALLOW_FAST_IN_CSV)
        sql_csv = "SELECT 1, 2 FROM t WHERE x IN (3, 4)"
        CustomCsvParser().parse(sqlglot.tokenize(sql_csv), sql_csv)
        self.assertGreaterEqual(csv_calls, 2)

        seen_atom: list[str] = []

        class CustomAtomParser(Parser):
            def _parse_atom(self) -> exp.Expr | None:
                res = super()._parse_atom()
                if isinstance(res, exp.Literal):
                    seen_atom.append(res.this)
                return res

        self.assertFalse(CustomAtomParser._ALLOW_FAST_LITERAL)
        sql_atom = "SELECT 1, 'p' FROM t WHERE x IN (2, 'q')"
        CustomAtomParser().parse(sqlglot.tokenize(sql_atom), sql_atom)
        self.assertEqual(seen_atom, ["1", "p", "2", "q"])

        seen_primary: list[str] = []

        class CustomPrimaryParser(Parser):
            def _parse_atom(self) -> exp.Expr | None:
                return None

            def _parse_primary(self) -> exp.Expr | None:
                res = super()._parse_primary()
                if isinstance(res, exp.Literal):
                    seen_primary.append(res.this)
                return res

        self.assertFalse(CustomPrimaryParser._ALLOW_FAST_LITERAL)
        sql_prim = "SELECT 1, 'p' FROM t WHERE x IN (2, 'q')"
        CustomPrimaryParser().parse(sqlglot.tokenize(sql_prim), sql_prim)
        self.assertEqual(seen_primary, ["1", "p", "2", "q"])

        class CustomPrimaryOnlyParser(Parser):
            def _parse_primary(self) -> exp.Expr | None:
                return super()._parse_primary()

        self.assertFalse(CustomPrimaryOnlyParser._ALLOW_FAST_LITERAL)

        class CustomJoinPartsParser(Parser):
            def _parse_join_parts(
                self,
            ) -> tuple[Token | None, Token | None, Token | None]:
                return super()._parse_join_parts()

        self.assertTrue(CustomJoinPartsParser._HAS_CUSTOM_JOIN_PARTS)


if __name__ == "__main__":
    unittest.main()
