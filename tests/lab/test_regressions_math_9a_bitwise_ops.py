import sqlite3
import unittest

import duckdb

import sqlglot
from sqlglot import exp


class TestRegressionsMath9aBitwiseOps(unittest.TestCase):
    def test_presto_family_parses_and_roundtrips_bitwise_shifts(self):
        for dialect in ("presto", "trino", "athena", "dune"):
            with self.subTest(dialect=dialect):
                ast = sqlglot.parse_one(
                    "SELECT BITWISE_LEFT_SHIFT(a, 2), BITWISE_RIGHT_SHIFT(b, 1)",
                    read=dialect,
                )
                self.assertIsInstance(ast.expressions[0], exp.BitwiseLeftShift)
                self.assertIsInstance(ast.expressions[1], exp.BitwiseRightShift)
                self.assertEqual(
                    ast.sql(dialect),
                    "SELECT BITWISE_LEFT_SHIFT(a, 2), BITWISE_RIGHT_SHIFT(b, 1)",
                )
                self.assertEqual(ast.sql("duckdb"), "SELECT a << 2, b >> 1")
                self.assertEqual(ast.sql("sqlite"), "SELECT a << 2, b >> 1")
                self.assertEqual(ast.sql("postgres"), "SELECT a << 2, b >> 1")
                self.assertEqual(ast.sql("mysql"), "SELECT a << 2, b >> 1")
                self.assertEqual(
                    ast.sql("snowflake"), "SELECT BITSHIFTLEFT(a, 2), BITSHIFTRIGHT(b, 1)"
                )
                self.assertEqual(ast.sql("spark"), "SELECT SHIFTLEFT(a, 2), SHIFTRIGHT(b, 1)")
                self.assertEqual(
                    ast.sql("clickhouse"), "SELECT bitShiftLeft(a, 2), bitShiftRight(b, 1)"
                )

    def test_clickhouse_parses_and_generates_bit_functions(self):
        sql = "SELECT bitAnd(a, b), bitOr(a, b), bitNot(c), bitShiftLeft(d, 2), bitShiftRight(e, 1)"
        ast = sqlglot.parse_one(sql, read="clickhouse")
        self.assertIsInstance(ast.expressions[0], exp.BitwiseAnd)
        self.assertIsInstance(ast.expressions[1], exp.BitwiseOr)
        self.assertIsInstance(ast.expressions[2], exp.BitwiseNot)
        self.assertIsInstance(ast.expressions[3], exp.BitwiseLeftShift)
        self.assertIsInstance(ast.expressions[4], exp.BitwiseRightShift)
        self.assertEqual(ast.sql("clickhouse"), sql)

        # Case-insensitive parsing in ClickHouseParser, canonical camelCase generation
        self.assertEqual(
            sqlglot.transpile(
                "SELECT BITAND(a, b), BITOR(a, b), BITNOT(c), "
                "BITSHIFTLEFT(d, 2), BITSHIFTRIGHT(e, 1)",
                read="clickhouse",
                write="clickhouse",
            )[0],
            sql,
        )

        # Cross-dialect transpilation from ClickHouse -> standard SQL & function-based dialects
        self.assertEqual(ast.sql("duckdb"), "SELECT a & b, a | b, ~c, d << 2, e >> 1")
        self.assertEqual(ast.sql("sqlite"), "SELECT a & b, a | b, ~c, d << 2, e >> 1")
        self.assertEqual(ast.sql("postgres"), "SELECT a & b, a | b, ~c, d << 2, e >> 1")
        self.assertEqual(ast.sql("mysql"), "SELECT a & b, a | b, ~c, d << 2, e >> 1")
        self.assertEqual(
            ast.sql("presto"),
            "SELECT BITWISE_AND(a, b), BITWISE_OR(a, b), BITWISE_NOT(c), "
            "BITWISE_LEFT_SHIFT(d, 2), BITWISE_RIGHT_SHIFT(e, 1)",
        )
        self.assertEqual(
            ast.sql("snowflake"),
            "SELECT BITAND(a, b), BITOR(a, b), BITNOT(c), BITSHIFTLEFT(d, 2), BITSHIFTRIGHT(e, 1)",
        )
        self.assertEqual(
            ast.sql("spark"),
            "SELECT a & b, a | b, ~c, SHIFTLEFT(d, 2), SHIFTRIGHT(e, 1)",
        )

        # Reverse direction: standard SQL / Presto / Snowflake / Spark -> ClickHouse
        for source, src_sql in (
            ("duckdb", "SELECT a & b, a | b, ~c, d << 2, e >> 1"),
            ("sqlite", "SELECT a & b, a | b, ~c, d << 2, e >> 1"),
            ("postgres", "SELECT a & b, a | b, ~c, d << 2, e >> 1"),
            (
                "presto",
                "SELECT BITWISE_AND(a, b), BITWISE_OR(a, b), BITWISE_NOT(c), "
                "BITWISE_LEFT_SHIFT(d, 2), BITWISE_RIGHT_SHIFT(e, 1)",
            ),
            (
                "snowflake",
                "SELECT BITAND(a, b), BITOR(a, b), BITNOT(c), "
                "BITSHIFTLEFT(d, 2), BITSHIFTRIGHT(e, 1)",
            ),
            ("spark", "SELECT a & b, a | b, ~c, SHIFTLEFT(d, 2), SHIFTRIGHT(e, 1)"),
        ):
            with self.subTest(source=source):
                self.assertEqual(
                    sqlglot.transpile(src_sql, read=source, write="clickhouse")[0],
                    sql,
                )

    def test_compound_bitwise_expressions_and_copy_false(self):
        expr = sqlglot.parse_one(
            "SELECT bitShiftLeft(bitAnd(a, b), 2), bitNot(bitShiftRight(c, 1))",
            read="clickhouse",
        )
        self.assertEqual(
            expr.sql("presto", copy=False),
            "SELECT BITWISE_LEFT_SHIFT(BITWISE_AND(a, b), 2), BITWISE_NOT(BITWISE_RIGHT_SHIFT(c, 1))",
        )
        self.assertEqual(
            expr.sql("snowflake", copy=False),
            "SELECT BITSHIFTLEFT(BITAND(a, b), 2), BITNOT(BITSHIFTRIGHT(c, 1))",
        )
        self.assertEqual(
            expr.sql("clickhouse", copy=False),
            "SELECT bitShiftLeft(bitAnd(a, b), 2), bitNot(bitShiftRight(c, 1))",
        )

    def test_extra_metadata_and_unsupported_args_in_clickhouse(self):
        # Snowflake sets requires_int128=True metadata on shifts; ClickHouse must emit 2 args
        # without raising under ErrorLevel.RAISE
        self.assertEqual(
            sqlglot.transpile(
                "SELECT BITSHIFTLEFT(x, 2), BITSHIFTRIGHT(y, 1)",
                read="snowflake",
                write="clickhouse",
                unsupported_level=sqlglot.ErrorLevel.RAISE,
            )[0],
            "SELECT bitShiftLeft(x, 2), bitShiftRight(y, 1)",
        )
        # padside is a real SQL argument in Snowflake binary BITAND/BITOR and warns under ClickHouse
        for expr_cls, func_name in ((exp.BitwiseAnd, "bitAnd"), (exp.BitwiseOr, "bitOr")):
            with self.subTest(func_name=func_name):
                with self.assertRaises(sqlglot.errors.UnsupportedError):
                    expr_cls(this=exp.column("a"), expression=exp.column("b"), padside="LEFT").sql(
                        "clickhouse", unsupported_level=sqlglot.ErrorLevel.RAISE
                    )
                self.assertEqual(
                    expr_cls(this=exp.column("a"), expression=exp.column("b"), padside="LEFT").sql(
                        "clickhouse", unsupported_level=sqlglot.ErrorLevel.IGNORE
                    ),
                    f"{func_name}(a, b)",
                )

    def test_live_duckdb_and_sqlite_parity(self):
        duck_con = duckdb.connect()
        sqlite_con = sqlite3.connect(":memory:")
        try:
            cases = [
                (
                    "clickhouse",
                    "SELECT bitAnd(13, 6), bitOr(13, 6), bitNot(5), bitShiftLeft(3, 4), bitShiftRight(40, 2)",
                    (4, 15, -6, 48, 10),
                ),
                (
                    "clickhouse",
                    "SELECT bitAnd(0, 255), bitOr(0, 255), bitNot(0), bitShiftLeft(1, 0), bitShiftRight(1, 0)",
                    (0, 255, -1, 1, 1),
                ),
                (
                    "clickhouse",
                    "SELECT bitAnd(NULL, 1), bitOr(NULL, 1), bitNot(NULL), bitShiftLeft(NULL, 2), bitShiftRight(8, NULL)",
                    (None, None, None, None, None),
                ),
                ("presto", "SELECT BITWISE_LEFT_SHIFT(3, 4), BITWISE_RIGHT_SHIFT(40, 2)", (48, 10)),
                ("trino", "SELECT BITWISE_LEFT_SHIFT(5, 3), BITWISE_RIGHT_SHIFT(100, 3)", (40, 12)),
            ]
            for source, query, expected in cases:
                for engine, dialect, con in (
                    ("duckdb", "duckdb", duck_con),
                    ("sqlite", "sqlite", sqlite_con),
                ):
                    sql = sqlglot.transpile(query, read=source, write=dialect)[0]
                    actual = con.execute(sql).fetchone()
                    with self.subTest(source=source, engine=engine, query=query):
                        self.assertEqual(actual, expected)
        finally:
            duck_con.close()
            sqlite_con.close()


if __name__ == "__main__":
    unittest.main()
