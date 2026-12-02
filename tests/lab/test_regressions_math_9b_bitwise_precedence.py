import sqlite3
import unittest

import duckdb

import sqlglot
from sqlglot.optimizer.annotate_types import annotate_types


class TestRegressionsMath9bBitwisePrecedence(unittest.TestCase):
    def test_bitwise_not_wraps_binary_operands_across_infix_dialects(self):
        infix_dialects = ("duckdb", "sqlite", "postgres", "mysql", "tsql", "bigquery", "spark")
        for target in infix_dialects:
            with self.subTest(target=target):
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT BITWISE_NOT(BITWISE_AND(5, 3))", read="presto", write=target
                    )[0],
                    "SELECT ~(5 & 3)",
                )
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT bitNot(bitOr(5, 3))", read="clickhouse", write=target
                    )[0],
                    "SELECT ~(5 | 3)",
                )
                self.assertEqual(
                    sqlglot.transpile("SELECT BITNOT(a + 1)", read="snowflake", write=target)[0],
                    "SELECT ~(a + 1)",
                )
                # Existing parentheses must not be doubled
                self.assertEqual(
                    sqlglot.transpile("SELECT ~(5 & 3)", read="postgres", write=target)[0],
                    "SELECT ~(5 & 3)",
                )

        # BitwiseNot wrapping BitwiseLeftShift (was DuckDB OutOfRangeException and SQLite -12 != -11)
        for target in ("duckdb", "sqlite", "postgres", "mysql", "tsql", "bigquery"):
            with self.subTest(target=target):
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT bitNot(bitShiftLeft(5, 1))", read="clickhouse", write=target
                    )[0],
                    "SELECT ~(5 << 1)",
                )

        # Postgres preserves spacing for unary + inside ~ (+~ / ~+ hazard)
        self.assertEqual(
            sqlglot.transpile("SELECT ~+a, +~a", read="postgres", write="postgres")[0],
            "SELECT ~ +a, + ~a",
        )

    def test_binary_bitwise_precedence_from_function_dialects(self):
        for target in ("duckdb", "sqlite", "postgres", "mysql", "tsql", "bigquery"):
            with self.subTest(target=target):
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT BITWISE_AND(1, BITWISE_OR(2, 3))", read="presto", write=target
                    )[0],
                    "SELECT 1 & (2 | 3)",
                )
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT BITWISE_AND(BITWISE_OR(1, 2), 4)", read="presto", write=target
                    )[0],
                    "SELECT (1 | 2) & 4",
                )
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT bitShiftLeft(bitAnd(6, 5), 1)", read="clickhouse", write=target
                    )[0],
                    "SELECT (6 & 5) << 1",
                )
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT bitShiftLeft(1, bitOr(2, 3))", read="clickhouse", write=target
                    )[0],
                    "SELECT 1 << (2 | 3)",
                )
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT BITWISE_LEFT_SHIFT(1, BITWISE_RIGHT_SHIFT(8, 2))",
                        read="presto",
                        write=target,
                    )[0],
                    "SELECT 1 << (8 >> 2)",
                )

    def test_flat_bitwise_precedence_in_duckdb_sqlite_postgres_tsql(self):
        # DuckDB, SQLite, PostgreSQL (and Redshift/Materialize/RisingWave), and T-SQL/Fabric
        # evaluate bitwise operators at equal left-to-right precedence (unlike MySQL/BigQuery
        # where << > & > |).
        for target in ("duckdb", "sqlite", "postgres", "redshift", "tsql", "fabric"):
            with self.subTest(target=target):
                self.assertEqual(
                    sqlglot.transpile("SELECT 1 | 2 & 4", read="mysql", write=target)[0],
                    "SELECT 1 | (2 & 4)",
                )
                self.assertEqual(
                    sqlglot.transpile("SELECT 6 & 5 << 1", read="mysql", write=target)[0],
                    "SELECT 6 & (5 << 1)",
                )
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT BITOR(1, BITAND(2, 4))", read="snowflake", write=target
                    )[0],
                    "SELECT 1 | (2 & 4)",
                )
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT bitAnd(6, bitShiftLeft(5, 1))", read="clickhouse", write=target
                    )[0],
                    "SELECT 6 & (5 << 1)",
                )

        # Postgres '#' (BitwiseXor) uses _bitwise_binary_sql and respects flat bitwise precedence
        self.assertEqual(
            sqlglot.transpile(
                "SELECT BITWISE_XOR(1, BITWISE_AND(2, 4)), BITWISE_XOR(BITWISE_OR(1, 2), 4)",
                read="presto",
                write="postgres",
            )[0],
            "SELECT 1 # (2 & 4), (1 | 2) # 4",
        )
        # T-SQL / Fabric wrap right-hand ^ inside |
        for target in ("tsql", "fabric"):
            with self.subTest(target=target):
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT BITWISE_OR(1, BITWISE_XOR(2, 3))", read="presto", write=target
                    )[0],
                    "SELECT 1 | (2 ^ 3)",
                )
        # DuckDB emits BitwiseXor as function XOR(...) so shift does not add redundant parens
        self.assertEqual(
            sqlglot.transpile(
                "SELECT bitShiftLeft(bitXor(a, b), 2)", read="clickhouse", write="duckdb"
            )[0],
            "SELECT XOR(a, b) << 2",
        )

    def test_duckdb_bitwise_non_mutation_under_copy_false(self):
        # BitwiseNot on Neg and Binary
        expr_not = sqlglot.parse_one("SELECT BITNOT(-5), BITNOT(BITAND(5, 3))", read="snowflake")
        self.assertEqual(expr_not.sql("duckdb", copy=False), "SELECT ~(-5), ~(5 & 3)")
        self.assertEqual(
            expr_not.sql("snowflake", copy=False), "SELECT BITNOT(-5), BITNOT(BITAND(5, 3))"
        )

        # BitwiseLeftShift with Snowflake requires_int128=True
        expr_shift = sqlglot.parse_one("SELECT BITSHIFTLEFT(255, 4)", read="snowflake")
        self.assertEqual(expr_shift.sql("duckdb", copy=False), "SELECT CAST(255 AS INT128) << 4")
        self.assertEqual(expr_shift.sql("snowflake", copy=False), "SELECT BITSHIFTLEFT(255, 4)")
        self.assertEqual(expr_shift.sql("clickhouse", copy=False), "SELECT bitShiftLeft(255, 4)")

        # Binary-typed bitwise ops (BIT/BLOB casting in DuckDB must not mutate AST)
        expr_bin = annotate_types(
            sqlglot.parse_one(
                "SELECT BITAND(X'0F'::BINARY, X'33'::BINARY), BITNOT(X'0F'::BINARY), "
                "BITSHIFTLEFT(X'002A'::BINARY, 1)",
                read="snowflake",
            ),
            dialect="snowflake",
        )
        before_sf = expr_bin.sql("snowflake", copy=False)
        duck_sql = expr_bin.sql("duckdb", copy=False)
        self.assertIn("AS BIT", duck_sql)
        self.assertEqual(expr_bin.sql("snowflake", copy=False), before_sf)

    def test_live_duckdb_and_sqlite_parity(self):
        duck_con = duckdb.connect()
        sqlite_con = sqlite3.connect(":memory:")
        try:
            cases = [
                ("presto", "SELECT BITWISE_NOT(BITWISE_AND(5, 3))", -2),
                ("clickhouse", "SELECT bitNot(bitOr(5, 3))", -8),
                ("clickhouse", "SELECT bitNot(bitShiftLeft(5, 1))", -11),
                ("snowflake", "SELECT BITNOT(5 + 1)", -7),
                ("presto", "SELECT BITWISE_AND(1, BITWISE_OR(2, 3))", 1),
                ("presto", "SELECT BITWISE_AND(BITWISE_OR(1, 2), 4)", 0),
                ("clickhouse", "SELECT bitShiftLeft(bitAnd(6, 5), 1)", 8),
                ("clickhouse", "SELECT bitShiftLeft(1, bitOr(2, 3))", 8),
                ("presto", "SELECT BITWISE_LEFT_SHIFT(1, BITWISE_RIGHT_SHIFT(8, 2))", 4),
                ("mysql", "SELECT 1 | 2 & 4", 1),
                ("mysql", "SELECT 6 & 5 << 1", 2),
                ("clickhouse", "SELECT bitAnd(6, bitShiftLeft(5, 1))", 2),
                ("snowflake", "SELECT BITOR(1, BITAND(2, 4))", 1),
            ]
            for source, query, expected in cases:
                for engine, dialect, con in (
                    ("duckdb", "duckdb", duck_con),
                    ("sqlite", "sqlite", sqlite_con),
                ):
                    sql = sqlglot.transpile(query, read=source, write=dialect)[0]
                    actual = con.execute(sql).fetchone()[0]
                    with self.subTest(source=source, engine=engine, query=query, sql=sql):
                        self.assertEqual(actual, expected)
        finally:
            duck_con.close()
            sqlite_con.close()


if __name__ == "__main__":
    unittest.main()
