from __future__ import annotations

import threading
import unittest
from unittest import mock

import sqlglot
from sqlglot import Dialect, exp
from sqlglot.errors import ErrorLevel, ParseError
from sqlglot.parser import Parser


def _assert_column_named_prior(case: unittest.TestCase, expression: exp.Expr) -> None:
    case.assertIsInstance(expression, exp.Column)
    assert isinstance(expression, exp.Column)
    case.assertIsInstance(expression.this, exp.Identifier)
    case.assertEqual(expression.name.lower(), "prior")


class TestC2ConnectByGlobalState(unittest.TestCase):
    def test_nested_connect_by_two_and_three_levels_deep(self) -> None:
        cases: tuple[tuple[str, int], ...] = (
            (
                "SELECT * FROM t CONNECT BY PRIOR a = (SELECT x FROM u CONNECT BY PRIOR y = z)",
                2,
            ),
            (
                "SELECT * FROM t CONNECT BY PRIOR a = ("
                "SELECT x FROM u CONNECT BY PRIOR y = ("
                "SELECT w FROM v CONNECT BY PRIOR m = n))",
                3,
            ),
            # Outer PRIOR appearing AFTER nested CONNECT BY verifies proper nesting restoration!
            (
                "SELECT * FROM t CONNECT BY (SELECT x FROM u CONNECT BY PRIOR y = z) = PRIOR a",
                2,
            ),
        )
        for sql, expected_prior_count in cases:
            for dialect in (None, "snowflake", "oracle", "postgres"):
                with self.subTest(dialect=dialect, depth=expected_prior_count, sql=sql):
                    parser_cls = Dialect.get_or_raise(dialect).parser_class
                    base_before = dict(Parser.NO_PAREN_FUNCTION_PARSERS)
                    dialect_before = dict(parser_cls.NO_PAREN_FUNCTION_PARSERS)

                    parsed = sqlglot.parse_one(sql, read=dialect, error_level=ErrorLevel.RAISE)

                    self.assertEqual(base_before, dict(Parser.NO_PAREN_FUNCTION_PARSERS))
                    self.assertEqual(dialect_before, dict(parser_cls.NO_PAREN_FUNCTION_PARSERS))
                    priors = list(parsed.find_all(exp.Prior))
                    self.assertEqual(
                        len(priors),
                        expected_prior_count,
                        msg=(
                            f"Expected {expected_prior_count} exp.Prior nodes "
                            f"(dialect={dialect!r}), got {len(priors)}: {parsed!r}"
                        ),
                    )
                    for prior_node in priors:
                        self.assertIsNotNone(
                            prior_node.this,
                            msg=f"exp.Prior missing operand (dialect={dialect!r}): {parsed!r}",
                        )

    def test_malformed_connect_by_does_not_poison_global_parser_state(self) -> None:
        bad_queries: tuple[str, ...] = (
            "SELECT * FROM t CONNECT BY PRIOR a = (",
            "SELECT * FROM t CONNECT BY PRIOR",
        )
        for bad_sql in bad_queries:
            for dialect in (None, "snowflake", "postgres"):
                for level in (ErrorLevel.IMMEDIATE, ErrorLevel.RAISE):
                    with self.subTest(dialect=dialect, error_level=level, sql=bad_sql):
                        parser_cls = Dialect.get_or_raise(dialect).parser_class
                        base_before = dict(Parser.NO_PAREN_FUNCTION_PARSERS)
                        dialect_before = dict(parser_cls.NO_PAREN_FUNCTION_PARSERS)
                        self.assertNotIn("PRIOR", base_before)
                        self.assertNotIn("PRIOR", dialect_before)

                        with self.assertRaises(ParseError):
                            sqlglot.parse_one(bad_sql, read=dialect, error_level=level)

                        self.assertEqual(
                            base_before,
                            dict(Parser.NO_PAREN_FUNCTION_PARSERS),
                            msg=(
                                "Base Parser.NO_PAREN_FUNCTION_PARSERS was mutated by "
                                f"malformed CONNECT BY: {bad_sql!r}"
                            ),
                        )
                        self.assertEqual(
                            dialect_before,
                            dict(parser_cls.NO_PAREN_FUNCTION_PARSERS),
                            msg=(
                                f"{parser_cls.__qualname__}.NO_PAREN_FUNCTION_PARSERS was "
                                f"mutated by malformed CONNECT BY: {bad_sql!r}"
                            ),
                        )

                        col_query = sqlglot.parse_one(
                            "SELECT prior FROM t", read=dialect, error_level=ErrorLevel.RAISE
                        )
                        self.assertIsNone(
                            col_query.find(exp.Prior),
                            msg=f"`SELECT prior FROM t` was poisoned into exp.Prior: {col_query!r}",
                        )
                        _assert_column_named_prior(self, col_query.expressions[0])

                        arith_query = sqlglot.parse_one(
                            "SELECT prior + 1 AS p FROM t",
                            read=dialect,
                            error_level=ErrorLevel.RAISE,
                        )
                        self.assertIsNone(
                            arith_query.find(exp.Prior),
                            msg=(
                                "`SELECT prior + 1 AS p FROM t` was poisoned into "
                                f"exp.Prior: {arith_query!r}"
                            ),
                        )
                        alias_expr = arith_query.expressions[0]
                        self.assertIsInstance(alias_expr, exp.Alias)
                        assert isinstance(alias_expr, exp.Alias)
                        self.assertIsInstance(alias_expr.this, exp.Add)
                        assert isinstance(alias_expr.this, exp.Add)
                        _assert_column_named_prior(self, alias_expr.this.this)

    def test_oracle_builtin_prior_preserved_after_connect_by(self) -> None:
        oracle_parser_cls = Dialect.get_or_raise("oracle").parser_class
        before = dict(oracle_parser_cls.NO_PAREN_FUNCTION_PARSERS)
        self.assertIn("PRIOR", before)

        for valid_sql in (
            "SELECT * FROM t CONNECT BY PRIOR a = b",
            "SELECT * FROM t CONNECT BY PRIOR a = (SELECT x FROM u CONNECT BY PRIOR y = z)",
        ):
            sqlglot.parse_one(valid_sql, read="oracle", error_level=ErrorLevel.RAISE)
            self.assertEqual(before, dict(oracle_parser_cls.NO_PAREN_FUNCTION_PARSERS))

        for bad_sql in (
            "SELECT * FROM t CONNECT BY PRIOR a = (",
            "SELECT * FROM t CONNECT BY PRIOR",
        ):
            for level in (ErrorLevel.IMMEDIATE, ErrorLevel.RAISE):
                with self.assertRaises(ParseError):
                    sqlglot.parse_one(bad_sql, read="oracle", error_level=level)
                self.assertEqual(before, dict(oracle_parser_cls.NO_PAREN_FUNCTION_PARSERS))

        select_prior = sqlglot.parse_one(
            "SELECT PRIOR a FROM t", read="oracle", error_level=ErrorLevel.RAISE
        )
        self.assertIsInstance(select_prior.expressions[0], exp.Prior)

        select_prior_cb = sqlglot.parse_one(
            "SELECT PRIOR a FROM t CONNECT BY PRIOR a = b",
            read="oracle",
            error_level=ErrorLevel.RAISE,
        )
        self.assertEqual(len(list(select_prior_cb.find_all(exp.Prior))), 2)

    def test_interleaved_and_concurrent_parsers_are_isolated(self) -> None:
        # 1. Deterministic synchronous interleaving without subclassing Parser (mypyc-safe!):
        # hook Dialect.to_json_path so that right in the middle of parsing
        # `CONNECT BY PRIOR a -> 'k' = b`, a separate sqlglot.parse_one("SELECT prior FROM t")
        # runs and MUST NOT observe Parser A's CONNECT BY state.
        dialect = Dialect()
        original_to_json_path = dialect.to_json_path
        triggered: list[bool] = []
        observed_class_has_prior: list[bool] = []
        observed_mid_parse: list[exp.Expr] = []

        def intercept_to_json_path(path: exp.Expr | None) -> exp.Expr | None:
            triggered.append(True)
            observed_class_has_prior.append("PRIOR" in Parser.NO_PAREN_FUNCTION_PARSERS)
            observed_mid_parse.append(
                sqlglot.parse_one("SELECT prior FROM t", error_level=ErrorLevel.RAISE)
            )
            return original_to_json_path(path)

        sql = "SELECT * FROM t CONNECT BY PRIOR a -> 'k' = b"
        with mock.patch.object(dialect, "to_json_path", side_effect=intercept_to_json_path):
            parsed_a = sqlglot.parse_one(sql, read=dialect, error_level=ErrorLevel.RAISE)

        self.assertTrue(triggered, msg="Expected to_json_path hook to fire inside CONNECT BY!")
        self.assertEqual(len(list(parsed_a.find_all(exp.Prior))), 1)
        self.assertEqual(
            observed_class_has_prior,
            [False] * len(triggered),
            msg="Global Parser.NO_PAREN_FUNCTION_PARSERS was mutated mid-parse!",
        )
        self.assertEqual(len(observed_mid_parse), len(triggered))
        for mid_ast in observed_mid_parse:
            self.assertIsNone(
                mid_ast.find(exp.Prior),
                msg=f"Concurrent Parser B was poisoned mid-parse: {mid_ast!r}",
            )
            _assert_column_named_prior(self, mid_ast.expressions[0])

        # 2. Lightweight 2-thread interleaved stress sanity check
        errors: list[BaseException] = []

        def worker_connect_by() -> None:
            try:
                for _ in range(40):
                    ast = sqlglot.parse_one(
                        "SELECT * FROM t CONNECT BY PRIOR a = b",
                        error_level=ErrorLevel.RAISE,
                    )
                    if len(list(ast.find_all(exp.Prior))) != 1:
                        raise AssertionError(f"Expected 1 Prior, got: {ast!r}")
            except BaseException as exc:
                errors.append(exc)

        def worker_prior_column() -> None:
            try:
                for _ in range(40):
                    ast = sqlglot.parse_one(
                        "SELECT prior FROM t",
                        error_level=ErrorLevel.RAISE,
                    )
                    if ast.find(exp.Prior) is not None:
                        raise AssertionError(f"Column `prior` parsed as exp.Prior: {ast!r}")
            except BaseException as exc:
                errors.append(exc)

        t1 = threading.Thread(target=worker_connect_by)
        t2 = threading.Thread(target=worker_prior_column)
        t1.start()
        t2.start()
        t1.join()
        t2.join()
        self.assertEqual(errors, [], msg=f"Concurrent parse errors: {errors!r}")

    def test_reused_parser_instance_and_ignore_error_level(self) -> None:
        dialect = Dialect.get_or_raise(None)
        parser = Parser(error_level=ErrorLevel.IMMEDIATE)
        bad_sql = "SELECT * FROM t CONNECT BY PRIOR a = ("

        with self.assertRaises(ParseError):
            parser.parse(dialect.tokenize(bad_sql), bad_sql)

        self.assertEqual(
            getattr(parser, "_prior_depth", None),
            0,
            msg="Reused Parser instance leaked nonzero _prior_depth after ParseError!",
        )

        # Reuse the exact same Parser instance to parse `SELECT prior FROM t`
        reused_sql = "SELECT prior FROM t"
        reused_ast = parser.parse(dialect.tokenize(reused_sql), reused_sql)[0]
        assert reused_ast is not None
        self.assertIsNone(
            reused_ast.find(exp.Prior),
            msg=f"Reused Parser instance poisoned `SELECT prior FROM t`: {reused_ast!r}",
        )
        _assert_column_named_prior(self, reused_ast.expressions[0])

        # Also check ErrorLevel.IGNORE on truncated `CONNECT BY PRIOR`
        base_before = dict(Parser.NO_PAREN_FUNCTION_PARSERS)
        sqlglot.parse_one("SELECT * FROM t CONNECT BY PRIOR", error_level=ErrorLevel.IGNORE)
        self.assertEqual(base_before, dict(Parser.NO_PAREN_FUNCTION_PARSERS))

        followup = sqlglot.parse_one("SELECT prior FROM t", error_level=ErrorLevel.RAISE)
        self.assertIsNone(followup.find(exp.Prior))
        _assert_column_named_prior(self, followup.expressions[0])

    def test_connect_by_and_start_with_prior_boundary_shapes(self) -> None:
        # Quoted or qualified `prior` columns inside CONNECT BY must remain exp.Column (0 exp.Prior)
        for sql in (
            'SELECT * FROM t CONNECT BY "prior" = 1',
            "SELECT * FROM t CONNECT BY t.prior = 1",
            "SELECT * FROM t CONNECT BY t.prior::INT = 1",
        ):
            with self.subTest(kind="column_in_connect_by", sql=sql):
                parsed = sqlglot.parse_one(sql, error_level=ErrorLevel.RAISE)
                self.assertEqual(list(parsed.find_all(exp.Prior)), [])
                cols = [c for c in parsed.find_all(exp.Column) if c.name.lower() == "prior"]
                self.assertEqual(len(cols), 1, msg=f"Expected 1 column `prior`: {parsed!r}")

        # PRIOR applied to parenthesized expression or qualified `t.prior` column (1 exp.Prior each)
        for sql in (
            "SELECT * FROM t CONNECT BY PRIOR (a + b) = c",
            "SELECT * FROM t CONNECT BY PRIOR t.prior = b",
        ):
            with self.subTest(kind="prior_unary_operand", sql=sql):
                parsed = sqlglot.parse_one(sql, error_level=ErrorLevel.RAISE)
                priors = list(parsed.find_all(exp.Prior))
                self.assertEqual(len(priors), 1, msg=f"Expected 1 exp.Prior: {parsed!r}")
                self.assertIsNotNone(priors[0].this)

        # START WITH before or after CONNECT BY: START WITH `prior` is a Column, CONNECT BY has 1 Prior
        for sql in (
            "SELECT * FROM t START WITH prior = 1 CONNECT BY PRIOR a = b",
            "SELECT * FROM t CONNECT BY PRIOR a = b START WITH prior = 1",
        ):
            with self.subTest(kind="start_with_prior_col", sql=sql):
                parsed = sqlglot.parse_one(sql, error_level=ErrorLevel.RAISE)
                connect = parsed.find(exp.Connect)
                self.assertIsNotNone(connect)
                assert connect is not None
                start_clause = connect.args.get("start")
                self.assertIsNotNone(start_clause)
                assert start_clause is not None
                self.assertEqual(list(start_clause.find_all(exp.Prior)), [])
                start_cols = [
                    c for c in start_clause.find_all(exp.Column) if c.name.lower() == "prior"
                ]
                self.assertEqual(
                    len(start_cols), 1, msg=f"START WITH `prior` must be Column: {parsed!r}"
                )
                self.assertEqual(len(list(parsed.find_all(exp.Prior))), 1)

        # Table named `prior` inside subquery in CONNECT BY must remain exp.Table (0 exp.Prior)
        tbl_sql = "SELECT * FROM t CONNECT BY a IN (SELECT x FROM prior)"
        parsed_tbl = sqlglot.parse_one(tbl_sql, error_level=ErrorLevel.RAISE)
        self.assertEqual(list(parsed_tbl.find_all(exp.Prior)), [])
        tables = [t.name.lower() for t in parsed_tbl.find_all(exp.Table)]
        self.assertIn("prior", tables)


if __name__ == "__main__":
    unittest.main()
