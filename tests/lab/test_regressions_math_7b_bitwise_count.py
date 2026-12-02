import unittest

import duckdb
import sqlglot
from sqlglot import exp


class TestMath7bBitwiseCount(unittest.TestCase):
    """Cross-dialect TDD regressions for DuckDB BIT_COUNT and ClickHouse bitCount."""

    def test_duckdb_and_clickhouse_bitwise_count_parse_and_transpile(self):
        # DuckDB BIT_COUNT must parse to exp.BitwiseCount (not Anonymous)
        duck_ast = sqlglot.parse_one("SELECT BIT_COUNT(x)", read="duckdb")
        self.assertIsInstance(duck_ast.find(exp.BitwiseCount), exp.BitwiseCount)
        self.assertIsNone(duck_ast.find(exp.Anonymous))
        self.assertEqual(duck_ast.sql("duckdb"), "SELECT BIT_COUNT(x)")
        self.assertEqual(duck_ast.sql("clickhouse"), "SELECT bitCount(x)")
        self.assertEqual(duck_ast.sql("bigquery"), "SELECT BIT_COUNT(x)")
        self.assertEqual(duck_ast.sql("spark"), "SELECT BIT_COUNT(x)")
        self.assertEqual(duck_ast.sql("databricks"), "SELECT BIT_COUNT(x)")
        self.assertEqual(duck_ast.sql("mysql"), "SELECT BIT_COUNT(x)")
        self.assertEqual(duck_ast.sql("doris"), "SELECT BIT_COUNT(x)")

        # ClickHouse bitCount must parse to exp.BitwiseCount (not Anonymous)
        ch_ast = sqlglot.parse_one("SELECT bitCount(x)", read="clickhouse")
        self.assertIsInstance(ch_ast.find(exp.BitwiseCount), exp.BitwiseCount)
        self.assertIsNone(ch_ast.find(exp.Anonymous))
        self.assertEqual(ch_ast.sql("clickhouse"), "SELECT bitCount(x)")
        self.assertEqual(ch_ast.sql("duckdb"), "SELECT BIT_COUNT(x)")
        self.assertEqual(ch_ast.sql("bigquery"), "SELECT BIT_COUNT(x)")
        self.assertEqual(ch_ast.sql("spark"), "SELECT BIT_COUNT(x)")
        self.assertEqual(ch_ast.sql("mysql"), "SELECT BIT_COUNT(x)")
        self.assertEqual(ch_ast.sql("doris"), "SELECT BIT_COUNT(x)")

        # Other dialects -> ClickHouse emit bitCount(x) instead of invalid BITWISE_COUNT(x)
        for src in ("bigquery", "duckdb", "spark", "databricks", "mysql", "doris"):
            with self.subTest(to_ch_src=src):
                self.assertEqual(
                    sqlglot.transpile("SELECT BIT_COUNT(x)", read=src, write="clickhouse")[0],
                    "SELECT bitCount(x)",
                )

        # Live DuckDB 2.0.1 execution of ClickHouse bitCount
        ddb = duckdb.connect()
        for val_sql, expected in (
            ("0", 0),
            ("1", 1),
            ("7", 3),
            ("255", 8),
            ("1023", 10),
            ("NULL", None),
        ):
            with self.subTest(live_val=val_sql):
                duck_sql = sqlglot.transpile(
                    f"SELECT bitCount({val_sql})", read="clickhouse", write="duckdb"
                )[0]
                self.assertEqual(ddb.execute(duck_sql).fetchone()[0], expected, duck_sql)

    def test_copy_false_non_mutation_and_malformed(self):
        for src, q in (
            ("duckdb", "SELECT BIT_COUNT(x)"),
            ("clickhouse", "SELECT bitCount(x + 1)"),
        ):
            for tgt in ("duckdb", "clickhouse", "bigquery", "spark", "mysql", ""):
                with self.subTest(src=src, q=q, tgt=tgt):
                    ast = sqlglot.parse_one(q, read=src)
                    before_repr = repr(ast)
                    before_parents = [(id(n), id(n.parent)) for n in ast.walk()]
                    out1 = ast.sql(tgt, copy=False)
                    out2 = ast.sql(tgt, copy=False)
                    self.assertEqual(out1, out2)
                    self.assertEqual(repr(ast), before_repr)
                    self.assertEqual([(id(n), id(n.parent)) for n in ast.walk()], before_parents)

        # Malformed AST must not crash
        for tgt in ("duckdb", "clickhouse", "bigquery", ""):
            self.assertIsInstance(exp.BitwiseCount().sql(tgt), str)


if __name__ == "__main__":
    unittest.main()
