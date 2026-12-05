import sqlite3
import unittest

import duckdb

import sqlglot
from sqlglot import ErrorLevel, exp
from sqlglot.helper import logger as helper_logger
from sqlglot.optimizer.annotate_types import annotate_types


class TestMath11bGetbitAndClickHouseFactorial(unittest.TestCase):
    def test_clickhouse_factorial_case_sensitive(self) -> None:
        # ClickHouse factorial() is case-sensitive lowercase.
        ast = sqlglot.parse_one("SELECT factorial(5)", read="clickhouse")
        self.assertIsInstance(ast.expressions[0], exp.Factorial)
        self.assertEqual(ast.sql("clickhouse"), "SELECT factorial(5)")
        self.assertEqual(ast.sql("duckdb"), "SELECT FACTORIAL(5)")
        self.assertEqual(ast.sql("postgres"), "SELECT FACTORIAL(5)")
        self.assertEqual(ast.sql("snowflake"), "SELECT FACTORIAL(5)")
        self.assertEqual(ast.sql("spark"), "SELECT FACTORIAL(5)")

        for src in ("duckdb", "postgres", "snowflake", "spark"):
            with self.subTest(src=src):
                self.assertEqual(
                    sqlglot.transpile("SELECT FACTORIAL(5)", read=src, write="clickhouse")[0],
                    "SELECT factorial(5)",
                )

    def test_clickhouse_bittest_and_tsql_get_bit(self) -> None:
        # ClickHouse bitTest(num, pos) parses to exp.Getbit (0-based LSB).
        ch_ast = sqlglot.parse_one("SELECT bitTest(13, 2)", read="clickhouse")
        self.assertIsInstance(ch_ast.expressions[0], exp.Getbit)
        self.assertFalse(bool(ch_ast.expressions[0].args.get("zero_is_msb")))
        self.assertEqual(ch_ast.sql("clickhouse"), "SELECT bitTest(13, 2)")
        self.assertEqual(ch_ast.sql("snowflake"), "SELECT GETBIT(13, 2)")
        self.assertEqual(ch_ast.sql("spark"), "SELECT GETBIT(13, 2)")
        self.assertEqual(ch_ast.sql("tsql"), "SELECT GET_BIT(13, 2)")
        self.assertEqual(ch_ast.sql("fabric"), "SELECT GET_BIT(13, 2)")
        self.assertEqual(ch_ast.sql("sqlite"), "SELECT 13 >> 2 & 1")

        # T-SQL / Fabric native GET_BIT round-trips and transpiles cleanly.
        for dialect in ("tsql", "fabric"):
            with self.subTest(dialect=dialect):
                tsql_ast = sqlglot.parse_one("SELECT GET_BIT(10, 1)", read=dialect)
                self.assertIsInstance(tsql_ast.expressions[0], exp.Getbit)
                self.assertEqual(
                    tsql_ast.sql(dialect, unsupported_level=ErrorLevel.RAISE),
                    "SELECT GET_BIT(10, 1)",
                )
                self.assertEqual(tsql_ast.sql("clickhouse"), "SELECT bitTest(10, 1)")
                self.assertEqual(tsql_ast.sql("snowflake"), "SELECT GETBIT(10, 1)")
                self.assertEqual(tsql_ast.sql("sqlite"), "SELECT 10 >> 1 & 1")

        # Snowflake / Spark -> ClickHouse and T-SQL/Fabric
        for src, sql in (("snowflake", "SELECT GETBIT(11, 1)"), ("spark", "SELECT BIT_GET(11, 1)")):
            with self.subTest(src=src):
                self.assertEqual(
                    sqlglot.transpile(sql, read=src, write="clickhouse")[0],
                    "SELECT bitTest(11, 1)",
                )
                self.assertEqual(
                    sqlglot.transpile(sql, read=src, write="tsql")[0],
                    "SELECT GET_BIT(11, 1)",
                )
                self.assertEqual(
                    sqlglot.transpile(sql, read=src, write="fabric")[0],
                    "SELECT GET_BIT(11, 1)",
                )

    def test_zero_is_msb_warns_on_lsb_targets(self) -> None:
        duck_msb = sqlglot.parse_one("SELECT GET_BIT(CAST('0110010' AS BIT), 2)", read="duckdb")
        for target in ("clickhouse", "tsql", "sqlite"):
            with self.subTest(target=target):
                with self.assertLogs(helper_logger) as cm:
                    _ = duck_msb.sql(target)
                self.assertTrue(any("MSB" in msg for msg in cm.output))

        # Binary-typed GETBIT warns on SQLite rather than emitting invalid shift on BLOB.
        bin_expr = annotate_types(
            sqlglot.parse_one("SELECT GETBIT(CAST(x AS VARBINARY), 2)", read="snowflake"),
            dialect="snowflake",
        )
        with self.assertLogs(helper_logger) as cm_bin:
            out = bin_expr.sql("sqlite")
        self.assertEqual(out, "SELECT GETBIT(CAST(x AS BLOB), 2)")
        self.assertTrue(any("binary" in msg.lower() for msg in cm_bin.output))

    def test_getbit_precedence_and_live_duckdb_sqlite_parity(self) -> None:
        # 13 = 0b1101 -> bit0=1, bit1=0, bit2=1, bit3=1
        cases = [
            ("SELECT GETBIT(13, 0)", 1),
            ("SELECT GETBIT(13, 1)", 0),
            ("SELECT GETBIT(13, 2)", 1),
            ("SELECT GETBIT(13, 3)", 1),
            ("SELECT GETBIT(13, 0) * 2", 2),
            ("SELECT GETBIT(13, 0) + 1", 2),
            ("SELECT -GETBIT(13, 0)", -1),
            ("SELECT GETBIT(13, 0) || 'x'", "1x"),
            ("SELECT GETBIT(13, 1) | 2", 2),
            ("SELECT GETBIT(13 | 2, 1)", 1),
            ("SELECT GETBIT(NULL, 1)", None),
        ]

        con_d = duckdb.connect()
        con_s = sqlite3.connect(":memory:")
        try:
            for sf_sql, expected in cases:
                with self.subTest(sf_sql=sf_sql):
                    annotated = annotate_types(
                        sqlglot.parse_one(sf_sql, read="snowflake"), dialect="snowflake"
                    )
                    duck_sql = annotated.sql("duckdb")
                    sqlite_sql = sqlglot.transpile(sf_sql, read="snowflake", write="sqlite")[0]

                    duck_val = con_d.execute(duck_sql).fetchone()[0]
                    sqlite_val = con_s.execute(sqlite_sql).fetchone()[0]
                    self.assertEqual(duck_val, expected, msg=f"duckdb sql={duck_sql}")
                    self.assertEqual(sqlite_val, expected, msg=f"sqlite sql={sqlite_sql}")
        finally:
            con_d.close()
            con_s.close()

        # Verify no double parens when already parenthesized and exact standalone DuckDB/PG output
        standalone = annotate_types(
            sqlglot.parse_one("SELECT GETBIT(11, 1)", read="snowflake"), dialect="snowflake"
        )
        self.assertEqual(standalone.sql("duckdb"), "SELECT (11 >> 1) & 1")
        self.assertEqual(standalone.sql("postgres"), "SELECT 11 >> 1 & 1")

        wrapped = annotate_types(
            sqlglot.parse_one("SELECT (GETBIT(13, 0)) * 2", read="snowflake"), dialect="snowflake"
        )
        self.assertEqual(wrapped.sql("duckdb"), "SELECT ((13 >> 0) & 1) * 2")
        self.assertEqual(wrapped.sql("sqlite"), "SELECT (13 >> 0 & 1) * 2")

    def test_malformed_and_copy_false_non_mutating(self) -> None:
        self.assertEqual(exp.Getbit().sql("sqlite"), "GETBIT()")
        self.assertEqual(exp.Getbit().sql("duckdb"), "GET_BIT()")
        self.assertEqual(exp.Getbit().sql("clickhouse"), "bitTest()")
        self.assertEqual(exp.Getbit().sql("tsql"), "GET_BIT()")

        tree = annotate_types(
            sqlglot.parse_one("SELECT GETBIT(13, 0) * 2, FACTORIAL(5)", read="snowflake"),
            dialect="snowflake",
        )
        before = repr(tree)
        for dialect in ("duckdb", "postgres", "sqlite", "clickhouse", "tsql", "fabric"):
            with self.subTest(dialect=dialect):
                _ = tree.sql(dialect, copy=False)
                self.assertEqual(repr(tree), before)


if __name__ == "__main__":
    unittest.main()
