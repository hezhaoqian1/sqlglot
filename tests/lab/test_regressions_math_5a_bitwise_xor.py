import sqlite3
import unittest

import duckdb
import sqlglot
from sqlglot import exp


class TestMath5aBitwiseXor(unittest.TestCase):
    """Cross-dialect TDD regressions for SQLite and ClickHouse BitwiseXor."""

    def test_sqlite_bitwise_xor_live_parity_with_duckdb(self):
        ddb = duckdb.connect()
        sq = sqlite3.connect(":memory:")

        # Exhaustive 64-bit signed integer matrix including negative, zero, INT64_MIN/MAX, NULL
        pairs = [
            (5, 3),
            (0, 0),
            (0, 42),
            (42, 42),
            (-5, 3),
            (5, -3),
            (-5, -3),
            (-1, 0),
            (-1, -1),
            (-(1 << 63), 1),
            ((1 << 63) - 1, -(1 << 63)),
            (123456789, 987654321),
        ]
        sources = [
            ("mysql", "{a} ^ {b}"),
            ("postgres", "{a} # {b}"),
            ("duckdb", "XOR({a}, {b})"),
            ("snowflake", "BITXOR({a}, {b})"),
            ("presto", "BITWISE_XOR({a}, {b})"),
            ("clickhouse", "bitXor({a}, {b})"),
        ]
        for src, tmpl in sources:
            for a, b in pairs:
                q = f"SELECT {tmpl.format(a=a, b=b)}"
                with self.subTest(src=src, a=a, b=b):
                    sqlite_sql = sqlglot.transpile(q, read=src, write="sqlite")[0]
                    duck_sql = sqlglot.transpile(q, read=src, write="duckdb")[0]
                    self.assertNotIn("^", sqlite_sql)
                    sv = sq.execute(sqlite_sql).fetchone()[0]
                    dv = ddb.execute(duck_sql).fetchone()[0]
                    self.assertEqual(sv, a ^ b, sqlite_sql)
                    self.assertEqual(dv, a ^ b, duck_sql)

        # NULL propagation
        for q in ("SELECT NULL ^ 5", "SELECT 5 ^ NULL", "SELECT NULL ^ NULL"):
            sqlite_sql = sqlglot.transpile(q, read="mysql", write="sqlite")[0]
            self.assertIsNone(sq.execute(sqlite_sql).fetchone()[0], sqlite_sql)

        # Operator precedence & chained XOR live in SQLite 3.53.1
        for src, q, expected in (
            ("mysql", "SELECT 5 ^ 3 ^ 7", 5 ^ 3 ^ 7),
            ("mysql", "SELECT ~(5 ^ 3)", ~(5 ^ 3)),
            ("mysql", "SELECT 2 * (5 ^ 3)", 2 * (5 ^ 3)),
            ("mysql", "SELECT 1 + (5 ^ 3)", 1 + (5 ^ 3)),
            ("mysql", "SELECT (5 ^ 3) | 8", (5 ^ 3) | 8),
            ("mysql", "SELECT (5 ^ 3) & 4", (5 ^ 3) & 4),
            ("mysql", "SELECT (5 ^ 3) << 1", (5 ^ 3) << 1),
            ("mysql", "SELECT (5 ^ 3) >> 1", (5 ^ 3) >> 1),
            ("mysql", "SELECT (1 + 4) ^ (1 + 2)", 5 ^ 3),
            ("mysql", "SELECT (5 ^ 3) = 6", 1),
            ("postgres", "SELECT (5 # 3) # 7", 5 ^ 3 ^ 7),
            ("duckdb", "SELECT 10 + XOR(5, 3) * 2", 10 + (5 ^ 3) * 2),
            ("duckdb", "SELECT 1 | XOR(5, 3)", 1 | (5 ^ 3)),
            ("duckdb", "SELECT 1 << XOR(5, 3)", 1 << (5 ^ 3)),
            ("duckdb", "SELECT ~XOR(5, 3)", ~(5 ^ 3)),
            ("duckdb", "SELECT -XOR(5, 3)", -(5 ^ 3)),
            ("duckdb", "SELECT XOR(5, 3) || 'x'", "6x"),
            ("duckdb", "SELECT XOR(5, 3 << 1)", 5 ^ (3 << 1)),
            ("duckdb", "SELECT XOR(5, 3 & 7)", 5 ^ (3 & 7)),
            ("duckdb", "SELECT XOR(5, 3 | 8)", 5 ^ (3 | 8)),
            ("duckdb", "SELECT XOR(5, 3) BETWEEN 1 AND 10", 1),
        ):
            with self.subTest(prec_src=src, q=q):
                sqlite_sql = sqlglot.transpile(q, read=src, write="sqlite")[0]
                self.assertEqual(sq.execute(sqlite_sql).fetchone()[0], expected, sqlite_sql)

    def test_clickhouse_bitxor_and_cross_dialect_sql(self):
        # ClickHouse bitXor parses to exp.BitwiseXor (not Anonymous) and round-trips cleanly
        ast = sqlglot.parse_one("SELECT bitXor(a, b)", read="clickhouse")
        self.assertIsInstance(ast.find(exp.BitwiseXor), exp.BitwiseXor)
        self.assertEqual(ast.sql("clickhouse"), "SELECT bitXor(a, b)")
        self.assertEqual(ast.sql("postgres"), "SELECT a # b")
        self.assertEqual(ast.sql("duckdb"), "SELECT XOR(a, b)")
        self.assertEqual(ast.sql("snowflake"), "SELECT BITXOR(a, b)")
        self.assertEqual(ast.sql("presto"), "SELECT BITWISE_XOR(a, b)")
        self.assertEqual(ast.sql("trino"), "SELECT BITWISE_XOR(a, b)")
        self.assertEqual(ast.sql("mysql"), "SELECT a ^ b")
        self.assertEqual(ast.sql("bigquery"), "SELECT a ^ b")
        self.assertEqual(ast.sql("spark"), "SELECT a ^ b")
        self.assertEqual(ast.sql("tsql"), "SELECT a ^ b")
        self.assertEqual(ast.sql("sqlite"), "SELECT (a | b) & ~(a & b)")
        # Explicit parens must not produce redundant double parens in SQLite
        self.assertEqual(
            sqlglot.transpile("SELECT (a ^ b)", read="mysql", write="sqlite")[0],
            "SELECT ((a | b) & ~(a & b))",
        )
        # Snowflake padside argument is unsupported on SQLite and ClickHouse (drops 3rd arg with warning)
        sf_pad = sqlglot.parse_one("SELECT BITXOR(a, b, 'L')", read="snowflake")
        for tgt, expected in (
            ("sqlite", "SELECT (a | b) & ~(a & b)"),
            ("clickhouse", "SELECT bitXor(a, b)"),
        ):
            with self.subTest(padside_tgt=tgt):
                with self.assertLogs("sqlglot", level="WARNING") as cm:
                    self.assertEqual(sf_pad.sql(tgt), expected)
                self.assertTrue(any("padside" in msg for msg in cm.output))

        # Other dialects -> ClickHouse emit valid bitXor(a, b) instead of invalid ^
        for src, q in (
            ("mysql", "SELECT a ^ b"),
            ("postgres", "SELECT a # b"),
            ("duckdb", "SELECT XOR(a, b)"),
            ("snowflake", "SELECT BITXOR(a, b)"),
            ("presto", "SELECT BITWISE_XOR(a, b)"),
            ("bigquery", "SELECT a ^ b"),
            ("spark", "SELECT a ^ b"),
        ):
            with self.subTest(to_ch_src=src, q=q):
                self.assertEqual(
                    sqlglot.transpile(q, read=src, write="clickhouse")[0],
                    "SELECT bitXor(a, b)",
                )

    def test_copy_false_non_mutation_and_malformed(self):
        for src, q in (
            ("mysql", "SELECT a ^ b"),
            ("mysql", "SELECT (a + 1) ^ (b - 2)"),
            ("mysql", "SELECT a ^ b ^ c"),
            ("clickhouse", "SELECT bitXor(a + 1, b - 2)"),
        ):
            for tgt in ("sqlite", "clickhouse", "postgres", "duckdb", "snowflake", "mysql"):
                with self.subTest(src=src, q=q, tgt=tgt):
                    ast = sqlglot.parse_one(q, read=src)
                    before_repr = repr(ast)
                    before_parents = [(id(n), id(n.parent)) for n in ast.walk()]
                    out1 = ast.sql(tgt, copy=False)
                    out2 = ast.sql(tgt, copy=False)
                    self.assertEqual(out1, out2)
                    self.assertEqual(repr(ast), before_repr)
                    self.assertEqual([(id(n), id(n.parent)) for n in ast.walk()], before_parents)

        # Malformed ASTs must not crash
        for malformed in (
            exp.BitwiseXor(),
            exp.BitwiseXor(this=exp.column("a")),
            exp.BitwiseXor(expression=exp.column("b")),
        ):
            for tgt in ("sqlite", "clickhouse"):
                with self.subTest(malformed=repr(malformed), tgt=tgt):
                    self.assertIsInstance(malformed.sql(tgt), str)


if __name__ == "__main__":
    unittest.main()
