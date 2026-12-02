import unittest

import duckdb

import sqlglot
from sqlglot import exp
from sqlglot.errors import ErrorLevel, ParseError, UnsupportedError


class TestMath9fBankersRoundParsers(unittest.TestCase):
    def test_cross_dialect_bankers_round_two_args(self):
        sources = (
            ("hive", "SELECT BROUND(2.25, 1)"),
            ("spark2", "SELECT BROUND(2.25, 1)"),
            ("spark", "SELECT BROUND(2.25, 1)"),
            ("databricks", "SELECT BROUND(2.25, 1)"),
            ("duckdb", "SELECT ROUND_EVEN(2.25, 1)"),
            ("duckdb", "SELECT ROUNDBANKERS(2.25, 1)"),
            ("doris", "SELECT ROUND_BANKERS(2.25, 1)"),
            ("clickhouse", "SELECT roundBankers(2.25, 1)"),
        )
        expected_targets = {
            "hive": "SELECT BROUND(2.25, 1)",
            "spark2": "SELECT BROUND(2.25, 1)",
            "spark": "SELECT BROUND(2.25, 1)",
            "databricks": "SELECT BROUND(2.25, 1)",
            "duckdb": "SELECT ROUND_EVEN(2.25, 1)",
            "doris": "SELECT ROUND_BANKERS(2.25, 1)",
            "clickhouse": "SELECT roundBankers(2.25, 1)",
            "bigquery": "SELECT ROUND(2.25, 1, 'ROUND_HALF_EVEN')",
            "snowflake": "SELECT ROUND(2.25, 1, 'HALF_TO_EVEN')",
            "": "SELECT ROUND(2.25, 1, 'ROUND_HALF_EVEN')",
        }
        for src, sql in sources:
            tree = sqlglot.parse_one(sql, read=src)
            round_node = tree.find(exp.Round)
            self.assertIsNotNone(round_node, f"{src}: {sql} should parse into exp.Round")
            for tgt, expected in expected_targets.items():
                with self.subTest(src=src, sql=sql, tgt=tgt):
                    out = sqlglot.transpile(
                        sql, read=src, write=tgt, unsupported_level=ErrorLevel.RAISE
                    )[0]
                    self.assertEqual(out, expected)

    def test_cross_dialect_bankers_round_one_arg(self):
        one_arg_sources = (
            ("hive", "SELECT BROUND(2.5)"),
            ("spark", "SELECT BROUND(2.5)"),
            ("databricks", "SELECT BROUND(2.5)"),
            ("doris", "SELECT ROUND_BANKERS(2.5)"),
            ("clickhouse", "SELECT roundBankers(2.5)"),
        )
        expected_targets = {
            "hive": "SELECT BROUND(2.5)",
            "spark": "SELECT BROUND(2.5)",
            "doris": "SELECT ROUND_BANKERS(2.5)",
            "clickhouse": "SELECT roundBankers(2.5)",
            "duckdb": "SELECT ROUND_EVEN(2.5, 0)",
            "bigquery": "SELECT ROUND(2.5, 0, 'ROUND_HALF_EVEN')",
            "snowflake": "SELECT ROUND(2.5, 0, 'HALF_TO_EVEN')",
            "": "SELECT ROUND(2.5, 0, 'ROUND_HALF_EVEN')",
        }
        for src, sql in one_arg_sources:
            for tgt, expected in expected_targets.items():
                with self.subTest(src=src, sql=sql, tgt=tgt):
                    out = sqlglot.transpile(
                        sql, read=src, write=tgt, unsupported_level=ErrorLevel.RAISE
                    )[0]
                    self.assertEqual(out, expected)

    def test_unsupported_targets_raise_and_fallback_cleanly(self):
        for src, sql in (
            ("spark", "SELECT BROUND(2.25, 1)"),
            ("duckdb", "SELECT ROUND_EVEN(2.25, 1)"),
            ("doris", "SELECT ROUND_BANKERS(2.25, 1)"),
            ("clickhouse", "SELECT roundBankers(2.25, 1)"),
        ):
            for tgt in ("postgres", "mysql", "tsql", "oracle", "sqlite", "presto", "trino"):
                with self.subTest(src=src, tgt=tgt):
                    with self.assertRaises(UnsupportedError):
                        sqlglot.transpile(
                            sql, read=src, write=tgt, unsupported_level=ErrorLevel.RAISE
                        )
                    expected_fallback = (
                        "SELECT ROUND(CAST(2.25 AS DECIMAL), 1)"
                        if tgt == "postgres"
                        else "SELECT ROUND(2.25, 1)"
                    )
                    self.assertEqual(
                        sqlglot.transpile(
                            sql, read=src, write=tgt, unsupported_level=ErrorLevel.IGNORE
                        )[0],
                        expected_fallback,
                    )

    def test_malformed_zero_arg_raises_parse_error(self):
        for src, sql in (
            ("spark", "SELECT BROUND()"),
            ("duckdb", "SELECT ROUND_EVEN()"),
            ("doris", "SELECT ROUND_BANKERS()"),
            ("clickhouse", "SELECT roundBankers()"),
        ):
            with self.subTest(src=src, sql=sql):
                with self.assertRaises(ParseError):
                    sqlglot.parse_one(sql, read=src)

    def test_live_duckdb_execution_parity(self):
        cases = (
            ("spark", "SELECT BROUND(2.5)", 2.0),
            ("spark", "SELECT BROUND(3.5)", 4.0),
            ("spark", "SELECT BROUND(-2.5)", -2.0),
            ("spark", "SELECT BROUND(2.25, 1)", 2.2),
            ("spark", "SELECT BROUND(2.35, 1)", 2.4),
            ("doris", "SELECT ROUND_BANKERS(2.5)", 2.0),
            ("doris", "SELECT ROUND_BANKERS(3.5)", 4.0),
            ("doris", "SELECT ROUND_BANKERS(2.25, 1)", 2.2),
            ("clickhouse", "SELECT roundBankers(2.5)", 2.0),
            ("clickhouse", "SELECT roundBankers(3.5)", 4.0),
            ("clickhouse", "SELECT roundBankers(2.35, 1)", 2.4),
            ("duckdb", "SELECT ROUNDBANKERS(2.25, 1)", 2.2),
        )
        con = duckdb.connect()
        try:
            for src, sql, expected in cases:
                with self.subTest(src=src, sql=sql):
                    duck_sql = sqlglot.transpile(
                        sql, read=src, write="duckdb", unsupported_level=ErrorLevel.RAISE
                    )[0]
                    self.assertAlmostEqual(float(con.execute(duck_sql).fetchone()[0]), expected)
        finally:
            con.close()
