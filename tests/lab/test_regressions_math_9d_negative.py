import sqlite3
import unittest

import duckdb

import sqlglot
from sqlglot import exp


class TestMath9dNegative(unittest.TestCase):
    def test_native_dialects_preserve_negative(self):
        for dialect in ("hive", "spark2", "spark", "databricks", "doris", "starrocks", ""):
            with self.subTest(dialect=dialect):
                self.assertEqual(
                    sqlglot.transpile("SELECT NEGATIVE(x)", read="spark", write=dialect)[0],
                    "SELECT NEGATIVE(x)",
                )

    def test_non_native_dialects_lower_negative_to_unary_minus(self):
        targets = (
            "duckdb",
            "sqlite",
            "postgres",
            "redshift",
            "mysql",
            "singlestore",
            "tsql",
            "fabric",
            "snowflake",
            "bigquery",
            "oracle",
            "presto",
            "trino",
            "athena",
            "clickhouse",
            "exasol",
            "drill",
            "teradata",
        )
        for dialect in targets:
            with self.subTest(dialect=dialect):
                self.assertEqual(
                    sqlglot.transpile("SELECT NEGATIVE(x)", read="spark", write=dialect)[0],
                    "SELECT -x",
                )

    def test_precedence_and_double_minus_safety(self):
        cases = (
            ("SELECT NEGATIVE(5)", "SELECT -5"),
            ("SELECT NEGATIVE(NULL)", "SELECT -NULL"),
            ("SELECT NEGATIVE(a + b)", "SELECT -(a + b)"),
            ("SELECT NEGATIVE(a * b)", "SELECT -(a * b)"),
            ("SELECT NEGATIVE((a + b))", "SELECT -(a + b)"),
            ("SELECT NEGATIVE(-5)", "SELECT -(-5)"),
            ("SELECT NEGATIVE(NEGATIVE(5))", "SELECT -(-5)"),
            ("SELECT NEGATIVE(a) + b", "SELECT -a + b"),
            ("SELECT a - NEGATIVE(b)", "SELECT a - (-b)"),
            ("SELECT -NEGATIVE(x)", "SELECT -(-x)"),
            ("SELECT POWER(NEGATIVE(2), 2)", "SELECT POWER(-2, 2)"),
            (
                "SELECT NEGATIVE(CASE WHEN x > 0 THEN x ELSE 1 END)",
                "SELECT -CASE WHEN x > 0 THEN x ELSE 1 END",
            ),
        )
        for src_sql, expected in cases:
            for dialect in ("duckdb", "sqlite", "postgres", "mysql", "snowflake", "bigquery"):
                with self.subTest(src_sql=src_sql, dialect=dialect):
                    self.assertEqual(
                        sqlglot.transpile(src_sql, read="spark", write=dialect)[0],
                        expected,
                    )

        infix_bitwise_cases = (
            ("SELECT NEGATIVE(1 | 2)", "SELECT -(1 | 2)"),
            ("SELECT NEGATIVE(~5)", "SELECT -(~5)"),
            ("SELECT ~NEGATIVE(x)", "SELECT ~(-x)"),
        )
        for src_sql, expected in infix_bitwise_cases:
            for dialect in ("duckdb", "sqlite", "postgres", "mysql", "bigquery"):
                with self.subTest(src_sql=src_sql, dialect=dialect):
                    self.assertEqual(
                        sqlglot.transpile(src_sql, read="spark", write=dialect)[0],
                        expected,
                    )
        self.assertEqual(
            sqlglot.transpile("SELECT NEGATIVE(1 | 2)", read="spark", write="snowflake")[0],
            "SELECT -(BITOR(1, 2))",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT NEGATIVE(~5)", read="spark", write="snowflake")[0],
            "SELECT -(BITNOT(5))",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT ~NEGATIVE(x)", read="spark", write="snowflake")[0],
            "SELECT BITNOT((-x))",
        )

        # Explicit exp.Pos AST nodes wrap cleanly without creating `-+` or `+-`.
        neg_pos = exp.select(exp.Negative(this=exp.Pos(this=exp.Literal.number(5))))
        pos_neg = exp.select(exp.Pos(this=exp.Negative(this=exp.column("x"))))
        for dialect in ("duckdb", "sqlite", "postgres", "mysql", "snowflake", "bigquery"):
            with self.subTest(pos_dialect=dialect):
                self.assertEqual(neg_pos.sql(dialect), "SELECT -(+5)")
                self.assertEqual(pos_neg.sql(dialect), "SELECT +(-x)")

        # Teradata infix `**` binds tighter than unary `-`, so `NEGATIVE(2) ** 2` must wrap.
        self.assertEqual(
            sqlglot.transpile("SELECT POWER(NEGATIVE(2), 2)", read="spark", write="teradata")[0],
            "SELECT (-2) ** 2",
        )
        # Malformed empty Negative AST node falls back gracefully without crashing.
        self.assertEqual(exp.Negative().sql("duckdb"), "NEGATIVE()")

    def test_clickhouse_negate_parsing(self):
        self.assertEqual(
            sqlglot.transpile("SELECT negate(x)", read="clickhouse", write="duckdb")[0],
            "SELECT -x",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT negate(a + b)", read="clickhouse", write="postgres")[0],
            "SELECT -(a + b)",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT negate(x)", read="clickhouse", write="spark")[0],
            "SELECT NEGATIVE(x)",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT negate(x)", read="clickhouse", write="clickhouse")[0],
            "SELECT -x",
        )

    def test_copy_false_does_not_mutate_ast(self):
        exprs = (
            sqlglot.parse_one("SELECT NEGATIVE(a + b)", read="spark"),
            sqlglot.parse_one("SELECT NEGATIVE(-5)", read="spark"),
            sqlglot.parse_one("SELECT a - NEGATIVE(b)", read="spark"),
            sqlglot.parse_one("SELECT ~NEGATIVE(x)", read="spark"),
        )
        for expr in exprs:
            before = repr(expr)
            for dialect in ("duckdb", "sqlite", "postgres", "teradata", "spark"):
                expr.sql(dialect=dialect, copy=False)
                self.assertEqual(repr(expr), before)

    def test_live_duckdb_and_sqlite_parity(self):
        cases = (
            ("SELECT NEGATIVE(5)", -5),
            ("SELECT NEGATIVE(-5)", 5),
            ("SELECT NEGATIVE(0)", 0),
            ("SELECT NEGATIVE(NULL)", None),
            ("SELECT NEGATIVE(2 + 3)", -5),
            ("SELECT NEGATIVE(1 | 2)", -3),
            ("SELECT NEGATIVE(NEGATIVE(7))", 7),
            ("SELECT 10 - NEGATIVE(3)", 13),
            ("SELECT -NEGATIVE(4)", 4),
            ("SELECT ~NEGATIVE(5)", 4),
        )
        duck_con = duckdb.connect()
        sq_con = sqlite3.connect(":memory:")
        try:
            for src_sql, expected in cases:
                with self.subTest(src_sql=src_sql):
                    duck_sql = sqlglot.transpile(src_sql, read="spark", write="duckdb")[0]
                    sq_sql = sqlglot.transpile(src_sql, read="spark", write="sqlite")[0]
                    self.assertEqual(duck_con.execute(duck_sql).fetchone()[0], expected)
                    self.assertEqual(sq_con.execute(sq_sql).fetchone()[0], expected)
        finally:
            duck_con.close()
            sq_con.close()
