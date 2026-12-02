import sqlite3
import unittest

import duckdb

import sqlglot
from sqlglot import exp


class TestMath9cBitwiseArithPrecedence(unittest.TestCase):
    def test_mysql_xor_high_precedence_wrapping(self):
        cases = (
            ("SELECT BITXOR(BITAND(6, 3), 1)", "SELECT (6 & 3) ^ 1"),
            ("SELECT BITXOR(1, BITAND(6, 3))", "SELECT 1 ^ (6 & 3)"),
            ("SELECT BITXOR(BITOR(1, 2), 4)", "SELECT (1 | 2) ^ 4"),
            ("SELECT BITXOR(BITSHIFTLEFT(1, 2), 3)", "SELECT (1 << 2) ^ 3"),
            ("SELECT BITXOR(BITSHIFTRIGHT(8, 1), 3)", "SELECT (8 >> 1) ^ 3"),
            ("SELECT BITXOR(1 + 2, 3)", "SELECT (1 + 2) ^ 3"),
            ("SELECT BITXOR(3, 5 - 2)", "SELECT 3 ^ (5 - 2)"),
            ("SELECT BITXOR(2, 3 * 4)", "SELECT 2 ^ (3 * 4)"),
            ("SELECT BITXOR(2 * 3, 4)", "SELECT (2 * 3) ^ 4"),
            ("SELECT BITXOR(8 / 2, 1)", "SELECT (8 / 2) ^ 1"),
            ("SELECT BITXOR(7 % 4, 1)", "SELECT (7 % 4) ^ 1"),
            ("SELECT BITXOR(2, BITXOR(3, 4))", "SELECT 2 ^ (3 ^ 4)"),
            ("SELECT -BITXOR(2, 3)", "SELECT -(2 ^ 3)"),
        )
        for src_sql, expected in cases:
            for dialect in ("mysql", "doris", "starrocks", "singlestore"):
                with self.subTest(src_sql=src_sql, dialect=dialect):
                    self.assertEqual(
                        sqlglot.transpile(src_sql, read="snowflake", write=dialect)[0],
                        expected,
                    )

        # MySQL DIV inside BitwiseXor must not double-wrap.
        intdiv_xor = exp.select(
            exp.BitwiseXor(
                this=exp.IntDiv(this=exp.Literal.number(7), expression=exp.Literal.number(3)),
                expression=exp.Literal.number(1),
            )
        )
        self.assertEqual(intdiv_xor.sql("mysql"), "SELECT (7 DIV 3) ^ 1")

        # Existing MySQL ^ precedence identities stay intact without redundant parens.
        for sql in (
            "SELECT 2 ^ 3 * 4",
            "SELECT 4 * 2 ^ 3",
            "SELECT 2 ^ 3 ^ 4",
            "SELECT ~2 ^ 3",
            "SELECT 2 ^ ~3",
        ):
            with self.subTest(identity=sql):
                self.assertEqual(sqlglot.transpile(sql, read="mysql", write="mysql")[0], sql)

    def test_mysql_xor_inside_arithmetic_to_other_dialects(self):
        # MySQL `2 ^ 3 * 4` means `(2 ^ 3) * 4 = 4`, NOT `2 ^ (3 * 4) = 14`.
        expected_by_dialect = {
            "postgres": "SELECT (2 # 3) * 4",
            "redshift": "SELECT (2 # 3) * 4",
            "tsql": "SELECT (2 ^ 3) * 4",
            "fabric": "SELECT (2 ^ 3) * 4",
            "bigquery": "SELECT (2 ^ 3) * 4",
            "spark": "SELECT (2 ^ 3) * 4",
            "duckdb": "SELECT XOR(2, 3) * 4",
            "snowflake": "SELECT BITXOR(2, 3) * 4",
            "mysql": "SELECT 2 ^ 3 * 4",
        }
        for dialect, expected in expected_by_dialect.items():
            with self.subTest(dialect=dialect):
                self.assertEqual(
                    sqlglot.transpile("SELECT 2 ^ 3 * 4", read="mysql", write=dialect)[0],
                    expected,
                )

    def test_tsql_fabric_level3_additive_bitwise_precedence(self):
        cases = (
            ("SELECT BITAND(1, 2 + 3)", "SELECT 1 & (2 + 3)"),
            ("SELECT BITAND(1, 5 - 2)", "SELECT 1 & (5 - 2)"),
            ("SELECT BITSHIFTLEFT(1, 1 + 1)", "SELECT 1 << (1 + 1)"),
            ("SELECT BITSHIFTRIGHT(16, 1 + 1)", "SELECT 16 >> (1 + 1)"),
            ("SELECT BITOR(4, 5 - 2)", "SELECT 4 | (5 - 2)"),
            ("SELECT BITXOR(6, 1 + 2)", "SELECT 6 ^ (1 + 2)"),
            ("SELECT BITAND(1 + 2, 3)", "SELECT 1 + 2 & 3"),
            ("SELECT 4 + BITAND(1, 2)", "SELECT 4 + (1 & 2)"),
            ("SELECT 4 - BITOR(1, 2)", "SELECT 4 - (1 | 2)"),
            ("SELECT 4 + BITAND(1, 2) + 1", "SELECT 4 + (1 & 2) + 1"),
            ("SELECT BITAND(1, 2) + 4", "SELECT (1 & 2) + 4"),
            ("SELECT BITOR(1, 2) * 3", "SELECT (1 | 2) * 3"),
            ("SELECT -BITOR(1, 2)", "SELECT -(1 | 2)"),
        )
        for src_sql, expected in cases:
            for dialect in ("tsql", "fabric"):
                with self.subTest(src_sql=src_sql, dialect=dialect):
                    self.assertEqual(
                        sqlglot.transpile(src_sql, read="snowflake", write=dialect)[0],
                        expected,
                    )

    def test_cross_dialect_bitwise_inside_arithmetic_and_unary(self):
        cases = (
            ("SELECT 4 + BITAND(1, 2)", "SELECT 4 + (1 & 2)"),
            ("SELECT BITAND(1, 2) + 4", "SELECT (1 & 2) + 4"),
            ("SELECT 4 - BITOR(1, 2)", "SELECT 4 - (1 | 2)"),
            ("SELECT BITOR(1, 2) * 3", "SELECT (1 | 2) * 3"),
            ("SELECT -BITOR(1, 2)", "SELECT -(1 | 2)"),
        )
        for src_sql, expected in cases:
            for dialect in ("duckdb", "sqlite", "postgres", "mysql", "bigquery", "spark"):
                with self.subTest(src_sql=src_sql, dialect=dialect):
                    self.assertEqual(
                        sqlglot.transpile(src_sql, read="snowflake", write=dialect)[0],
                        expected,
                    )

        self.assertEqual(
            sqlglot.transpile("SELECT -BITSHIFTRIGHT(1, 1)", read="snowflake", write="duckdb")[0],
            "SELECT -(CAST(1 AS INT128) >> 1)",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT -BITSHIFTRIGHT(1, 1)", read="snowflake", write="sqlite")[0],
            "SELECT -(1 >> 1)",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT -BITSHIFTRIGHT(1, 1)", read="snowflake", write="postgres")[0],
            "SELECT -(1 >> 1)",
        )

        # Concatenation (`||`) precedence: SQLite binds `||` tighter than `|`, and
        # DuckDB/Postgres evaluate `||` and `|` flat left-to-right; MySQL lowers `||` to CONCAT().
        for src_sql, expected in (
            ("SELECT BITOR(1, 2) || 'x'", "SELECT (1 | 2) || 'x'"),
            ("SELECT 'x' || BITOR(1, 2)", "SELECT 'x' || (1 | 2)"),
        ):
            for dialect in ("duckdb", "sqlite", "postgres", "bigquery", "spark"):
                with self.subTest(src_sql=src_sql, dialect=dialect):
                    self.assertEqual(
                        sqlglot.transpile(src_sql, read="snowflake", write=dialect)[0],
                        expected,
                    )
        self.assertEqual(
            sqlglot.transpile("SELECT BITOR(1, 2) || 'x'", read="snowflake", write="mysql")[0],
            "SELECT CONCAT(1 | 2, 'x')",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT 'x' || BITOR(1, 2)", read="snowflake", write="mysql")[0],
            "SELECT CONCAT('x', 1 | 2)",
        )

    def test_copy_false_does_not_mutate_ast(self):
        exprs = (
            sqlglot.parse_one("SELECT BITXOR(1 + 2, 3 * 4)", read="snowflake"),
            sqlglot.parse_one("SELECT BITAND(1, 2 + 3)", read="snowflake"),
            sqlglot.parse_one("SELECT 4 + BITAND(1, 2)", read="snowflake"),
            sqlglot.parse_one("SELECT -BITSHIFTRIGHT(1, 1)", read="snowflake"),
        )
        for expr in exprs:
            before = repr(expr)
            for dialect in ("mysql", "tsql", "duckdb", "sqlite", "postgres"):
                expr.sql(dialect=dialect, copy=False)
                self.assertEqual(repr(expr), before)

    def test_live_duckdb_and_sqlite_parity(self):
        cases = (
            ("SELECT 4 + BITAND(1, 2)", 4),
            ("SELECT BITAND(1, 2) + 4", 4),
            ("SELECT 4 - BITOR(1, 2)", 1),
            ("SELECT BITOR(1, 2) * 3", 9),
            ("SELECT 4 + BITAND(1, 2) + 1", 5),
            ("SELECT -BITOR(1, 2)", -3),
            ("SELECT -BITSHIFTRIGHT(1, 1)", 0),
            ("SELECT BITXOR(BITAND(6, 3), 1)", 3),
            ("SELECT BITXOR(1 + 2, 3)", 0),
            ("SELECT BITXOR(2, 3 * 4)", 14),
            ("SELECT BITAND(1, 2 + 3)", 1),
            ("SELECT BITSHIFTLEFT(1, 1 + 1)", 4),
            ("SELECT BITOR(1, 2) || 'x'", "3x"),
            ("SELECT 'x' || BITOR(1, 2)", "x3"),
        )
        duck_con = duckdb.connect()
        sq_con = sqlite3.connect(":memory:")
        try:
            for src_sql, expected in cases:
                with self.subTest(src_sql=src_sql):
                    duck_sql = sqlglot.transpile(src_sql, read="snowflake", write="duckdb")[0]
                    sq_sql = sqlglot.transpile(src_sql, read="snowflake", write="sqlite")[0]
                    self.assertEqual(duck_con.execute(duck_sql).fetchone()[0], expected)
                    self.assertEqual(sq_con.execute(sq_sql).fetchone()[0], expected)

            # MySQL `2 ^ 3 * 4` = `(2 ^ 3) * 4` = 4.
            mysql_expr = "SELECT 2 ^ 3 * 4"
            self.assertEqual(
                duck_con.execute(
                    sqlglot.transpile(mysql_expr, read="mysql", write="duckdb")[0]
                ).fetchone()[0],
                4,
            )
            self.assertEqual(
                sq_con.execute(
                    sqlglot.transpile(mysql_expr, read="mysql", write="sqlite")[0]
                ).fetchone()[0],
                4,
            )
        finally:
            duck_con.close()
            sq_con.close()
