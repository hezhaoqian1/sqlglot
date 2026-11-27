from __future__ import annotations

import importlib.util
import sqlite3
import unittest
from typing import Any

import sqlglot
from sqlglot import Dialect, TokenType, exp
from sqlglot.errors import ErrorLevel
from sqlglot.executor import execute as sg_execute

MAJOR_DIALECTS: tuple[str, ...] = (
    "",
    "postgres",
    "duckdb",
    "mysql",
    "sqlite",
    "snowflake",
    "bigquery",
    "clickhouse",
    "spark",
    "trino",
    "tsql",
    "oracle",
)


def _has_duckdb() -> bool:
    return importlib.util.find_spec("duckdb") is not None


class TestWS1ScientificNotationTokenizer(unittest.TestCase):
    sqlite_conn: sqlite3.Connection
    duck_conn: Any

    @classmethod
    def setUpClass(cls) -> None:
        cls.sqlite_conn = sqlite3.connect(":memory:")
        if _has_duckdb():
            import duckdb

            cls.duck_conn = duckdb.connect(":memory:")
        else:
            cls.duck_conn = None

    @classmethod
    def tearDownClass(cls) -> None:
        cls.sqlite_conn.close()
        if cls.duck_conn is not None:
            cls.duck_conn.close()

    def _assert_all_literals_to_py_valid(self, expression: exp.Expr) -> None:
        for lit in expression.find_all(exp.Literal):
            # Must not raise ValueError: Invalid numeric literal: '1e5+2'
            lit.to_py()

    def _assert_live_numeric_equiv(self, sql: str, expected: float) -> None:
        sqlite_val = float(self.sqlite_conn.execute(sql).fetchall()[0][0])
        self.assertAlmostEqual(sqlite_val, expected, places=9, msg=f"SQLite mismatch on {sql!r}")

        if self.duck_conn is not None:
            duck_val = float(self.duck_conn.execute(sql).fetchall()[0][0])
            self.assertAlmostEqual(duck_val, expected, places=9, msg=f"DuckDB mismatch on {sql!r}")

        exec_val = float(sg_execute(sql).rows[0][0])
        self.assertAlmostEqual(
            exec_val, expected, places=9, msg=f"sqlglot.executor mismatch on {sql!r}"
        )

    def test_scientific_silent_alias_corruption(self) -> None:
        # `1e5+2e3` used to tokenize as NUMBER('1e5+2') + VAR('e3') -> `SELECT 1e5+2 AS e3`!
        ast_add = sqlglot.parse_one("SELECT 1e5+2e3", error_level=ErrorLevel.RAISE)
        self.assertIsNone(ast_add.find(exp.Alias), msg=f"Unexpected Alias in AST: {ast_add!r}")
        proj_add = ast_add.expressions[0]
        self.assertIsInstance(proj_add, exp.Add)
        assert isinstance(proj_add, exp.Add)
        self.assertEqual(proj_add.this.sql(), "1e5")
        self.assertEqual(proj_add.expression.sql(), "2e3")
        self._assert_all_literals_to_py_valid(ast_add)
        self._assert_live_numeric_equiv("SELECT 1e5+2e3", 102000.0)

        # `1e5-2e-3` used to tokenize as NUMBER('1e5-2'), VAR('e'), DASH('-'), NUMBER('3')!
        ast_sub = sqlglot.parse_one("SELECT 1e5-2e-3", error_level=ErrorLevel.RAISE)
        self.assertIsNone(ast_sub.find(exp.Alias), msg=f"Unexpected Alias in AST: {ast_sub!r}")
        proj_sub = ast_sub.expressions[0]
        self.assertIsInstance(proj_sub, exp.Sub)
        assert isinstance(proj_sub, exp.Sub)
        self.assertEqual(proj_sub.this.sql(), "1e5")
        self.assertEqual(proj_sub.expression.sql(), "2e-3")
        self._assert_all_literals_to_py_valid(ast_sub)
        self._assert_live_numeric_equiv("SELECT 1e5-2e-3", 99999.998)

    def test_scientific_precedence_and_arithmetic_corruption(self) -> None:
        # `1e5+2*10` must be Add(1e5, Mul(2, 10)) = 100020.0, NOT Mul('1e5+2', 10) = 1000020.0!
        ast_mul_r = sqlglot.parse_one("SELECT 1e5+2*10", error_level=ErrorLevel.RAISE)
        proj_r = ast_mul_r.expressions[0]
        self.assertIsInstance(proj_r, exp.Add)
        assert isinstance(proj_r, exp.Add)
        self.assertIsInstance(proj_r.this, exp.Literal)
        self.assertIsInstance(proj_r.expression, exp.Mul)
        self._assert_all_literals_to_py_valid(ast_mul_r)
        self._assert_live_numeric_equiv("SELECT 1e5+2*10", 100020.0)

        # `10*1e5+2` must be Add(Mul(10, 1e5), 2) = 1000002.0, NOT Mul(10, '1e5+2') = 1000020.0!
        ast_mul_l = sqlglot.parse_one("SELECT 10*1e5+2", error_level=ErrorLevel.RAISE)
        proj_l = ast_mul_l.expressions[0]
        self.assertIsInstance(proj_l, exp.Add)
        assert isinstance(proj_l, exp.Add)
        self.assertIsInstance(proj_l.this, exp.Mul)
        self.assertIsInstance(proj_l.expression, exp.Literal)
        self._assert_all_literals_to_py_valid(ast_mul_l)
        self._assert_live_numeric_equiv("SELECT 10*1e5+2", 1000002.0)

        cases: tuple[tuple[str, type[exp.Expr], float], ...] = (
            ("SELECT 1e5+2", exp.Add, 100002.0),
            ("SELECT 1e5-2", exp.Sub, 99998.0),
            ("SELECT 1e5+2/2", exp.Add, 100001.0),
            ("SELECT 1.5e2-3", exp.Sub, 147.0),
            ("SELECT 1.e5+2", exp.Add, 100002.0),
            ("SELECT .5e2+1", exp.Add, 51.0),
            ("SELECT .5e5+2", exp.Add, 50002.0),
            ("SELECT 1.5e5-2", exp.Sub, 149998.0),
            ("SELECT 1e0+1", exp.Add, 2.0),
        )
        for sql, expected_cls, expected_val in cases:
            with self.subTest(sql=sql):
                ast = sqlglot.parse_one(sql, error_level=ErrorLevel.RAISE)
                self.assertIsInstance(ast.expressions[0], expected_cls)
                self._assert_all_literals_to_py_valid(ast)
                self._assert_live_numeric_equiv(sql, expected_val)

    def test_dot_not_swallowed_after_scientific_exponent(self) -> None:
        dot_cases: tuple[tuple[str, list[tuple[TokenType, str]]], ...] = (
            (
                "SELECT 1e5.2",
                [
                    (TokenType.SELECT, "SELECT"),
                    (TokenType.NUMBER, "1e5"),
                    (TokenType.DOT, "."),
                    (TokenType.NUMBER, "2"),
                ],
            ),
            (
                "SELECT 1e5.a FROM t",
                [
                    (TokenType.SELECT, "SELECT"),
                    (TokenType.NUMBER, "1e5"),
                    (TokenType.DOT, "."),
                    (TokenType.VAR, "a"),
                    (TokenType.FROM, "FROM"),
                    (TokenType.VAR, "t"),
                ],
            ),
            (
                "SELECT 1e.5",
                [
                    (TokenType.SELECT, "SELECT"),
                    (TokenType.NUMBER, "1e"),
                    (TokenType.DOT, "."),
                    (TokenType.NUMBER, "5"),
                ],
            ),
            (
                "SELECT .5e5.2",
                [
                    (TokenType.SELECT, "SELECT"),
                    (TokenType.DOT, "."),
                    (TokenType.NUMBER, "5e5"),
                    (TokenType.DOT, "."),
                    (TokenType.NUMBER, "2"),
                ],
            ),
        )
        for dialect in ("", "duckdb", "postgres", "sqlite", "mysql"):
            tok_dialect = Dialect.get_or_raise(dialect)
            for sql, expected_toks in dot_cases:
                with self.subTest(dialect=dialect or "sqlglot", sql=sql):
                    toks = [(t.token_type, t.text) for t in tok_dialect.tokenize(sql)]
                    self.assertEqual(
                        toks,
                        expected_toks,
                        msg=f"Exponent swallowed `.` in {dialect or 'sqlglot'} for {sql!r}: {toks}",
                    )

    def test_underscore_numbers_dialect_suffixes_and_positive_controls(self) -> None:
        # Underscore-separated numbers in Trino, SQLite, DuckDB
        for dialect in ("trino", "sqlite", "duckdb"):
            with self.subTest(dialect=dialect, sql="SELECT 1_000e2+3"):
                ast = sqlglot.parse_one(
                    "SELECT 1_000e2+3", read=dialect, error_level=ErrorLevel.RAISE
                )
                self.assertIsInstance(ast.expressions[0], exp.Add)
                self._assert_all_literals_to_py_valid(ast)
            with self.subTest(dialect=dialect, sql="SELECT 1e1_5+2"):
                ast = sqlglot.parse_one(
                    "SELECT 1e1_5+2", read=dialect, error_level=ErrorLevel.RAISE
                )
                self.assertIsInstance(ast.expressions[0], exp.Add)
                self._assert_all_literals_to_py_valid(ast)
            with self.subTest(dialect=dialect, sql="SELECT 1e_5+2"):
                toks = [
                    (t.token_type, t.text)
                    for t in Dialect.get_or_raise(dialect).tokenize("SELECT 1e_5+2")
                ]
                self.assertEqual(
                    toks,
                    [
                        (TokenType.SELECT, "SELECT"),
                        (TokenType.NUMBER, "1"),
                        (TokenType.VAR, "e_5"),
                        (TokenType.PLUS, "+"),
                        (TokenType.NUMBER, "2"),
                    ],
                )
            with self.subTest(dialect=dialect, sql="SELECT 1e+_5"):
                toks = [
                    (t.token_type, t.text)
                    for t in Dialect.get_or_raise(dialect).tokenize("SELECT 1e+_5")
                ]
                self.assertEqual(
                    toks,
                    [
                        (TokenType.SELECT, "SELECT"),
                        (TokenType.NUMBER, "1e"),
                        (TokenType.PLUS, "+"),
                        (TokenType.VAR, "_5"),
                    ],
                )

        if self.duck_conn is not None:
            self.assertAlmostEqual(
                float(self.duck_conn.execute("SELECT 1_000e2+3").fetchall()[0][0]), 100003.0
            )
            self.assertAlmostEqual(
                float(self.duck_conn.execute("SELECT 1e1_5+2").fetchall()[0][0]),
                1000000000000002.0,
            )
        self.assertAlmostEqual(
            float(self.sqlite_conn.execute("SELECT 1_000e2+3").fetchall()[0][0]), 100003.0
        )
        self.assertAlmostEqual(
            float(self.sqlite_conn.execute("SELECT 1e1_5+2").fetchall()[0][0]),
            1000000000000002.0,
        )

        # Spark / Hive numeric type suffixes after scientific notation
        for dialect in ("spark", "hive"):
            for sql, expected_dtype in (
                ("SELECT 1e5d+2", exp.DType.DOUBLE),
                ("SELECT 1e5f+1", exp.DType.FLOAT),
                ("SELECT 1e-5BD+2", exp.DType.DECIMAL),
            ):
                with self.subTest(dialect=dialect, sql=sql):
                    ast = sqlglot.parse_one(sql, read=dialect, error_level=ErrorLevel.RAISE)
                    proj = ast.expressions[0]
                    self.assertIsInstance(proj, exp.Add)
                    assert isinstance(proj, exp.Add)
                    self.assertIsInstance(proj.this, exp.Cast)
                    assert isinstance(proj.this, exp.Cast)
                    self.assertEqual(proj.this.to.this, expected_dtype)
                    self._assert_all_literals_to_py_valid(ast)

        # Signed exponents and trailing-sign positive controls
        for sql, expected_val in (
            ("SELECT 1e+5+2", 100002.0),
            ("SELECT 1e-5-2", -1.99999),
            ("SELECT 1e+2", 100.0),
            ("SELECT 1e-2", 0.01),
        ):
            with self.subTest(control=sql):
                ast = sqlglot.parse_one(sql, error_level=ErrorLevel.RAISE)
                self._assert_all_literals_to_py_valid(ast)
                self._assert_live_numeric_equiv(sql, expected_val)

        for dialect in ("sqlite", "postgres", "mysql", "duckdb"):
            d_obj = Dialect.get_or_raise(dialect)
            self.assertEqual(
                [(t.token_type, t.text) for t in d_obj.tokenize("SELECT 1e+")],
                [(TokenType.SELECT, "SELECT"), (TokenType.NUMBER, "1e"), (TokenType.PLUS, "+")],
            )
            self.assertEqual(
                [(t.token_type, t.text) for t in d_obj.tokenize("SELECT 1e-")],
                [(TokenType.SELECT, "SELECT"), (TokenType.NUMBER, "1e"), (TokenType.DASH, "-")],
            )

        # Hex literal + unspaced arithmetic positive control (`0x1e+2` -> 30 + 2 = 32)
        for dialect in ("sqlite", "postgres", "mysql"):
            with self.subTest(hex_dialect=dialect):
                ast = sqlglot.parse_one("SELECT 0x1e+2", read=dialect, error_level=ErrorLevel.RAISE)
                self.assertIsInstance(ast.expressions[0], exp.Add)
        self.assertEqual(self.sqlite_conn.execute("SELECT 0x1e+2").fetchall(), [(32,)])

    def test_cross_dialect_scientific_arithmetic_sweep(self) -> None:
        for dialect in MAJOR_DIALECTS:
            for sql in ("SELECT 1e5+2e3", "SELECT 1e5+2*10"):
                with self.subTest(dialect=dialect or "sqlglot", sql=sql):
                    ast = sqlglot.parse_one(sql, read=dialect, error_level=ErrorLevel.RAISE)
                    self.assertIsNone(ast.find(exp.Alias))
                    self.assertIsInstance(ast.expressions[0], exp.Add)
                    self._assert_all_literals_to_py_valid(ast)


if __name__ == "__main__":
    unittest.main()
