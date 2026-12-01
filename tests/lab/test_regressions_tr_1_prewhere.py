from __future__ import annotations

import sqlite3
import unittest

import duckdb

import sqlglot
from sqlglot import exp


class TestRegressionsTR1Prewhere(unittest.TestCase):
    def setUp(self) -> None:
        self.duck = duckdb.connect()
        self.sqlite = sqlite3.connect(":memory:")
        for conn in (self.duck, self.sqlite):
            conn.execute("CREATE TABLE t (a INT, b INT)")
            conn.execute(
                "INSERT INTO t VALUES (1, 10), (1, 20), (2, 10), (2, 30), (3, 20), (4, 40)"
            )

    def tearDown(self) -> None:
        self.duck.close()
        self.sqlite.close()

    def test_prewhere_only_merged_into_where_live(self) -> None:
        sql = "SELECT a, b FROM t PREWHERE a > 2 ORDER BY a, b"
        tree = sqlglot.parse_one(sql, read="clickhouse")
        # ClickHouse keeps PREWHERE natively
        self.assertEqual(tree.sql("clickhouse"), sql)

        expected = [(3, 20), (4, 40)]
        for dialect in ("duckdb", "sqlite"):
            out = tree.sql(dialect)
            self.assertIn("WHERE", out)
            self.assertNotIn("PREWHERE", out)
            rows = (self.duck if dialect == "duckdb" else self.sqlite).execute(out).fetchall()
            self.assertEqual(rows, expected, f"{dialect}: {out}")

        plain = sqlglot.parse_one("SELECT a, b FROM t PREWHERE a > 2", read="clickhouse")
        for dialect in (
            "",
            "postgres",
            "bigquery",
            "snowflake",
            "mysql",
            "spark",
            "tsql",
            "presto",
        ):
            out = plain.sql(dialect)
            self.assertEqual(out, "SELECT a, b FROM t WHERE a > 2", dialect)

    def test_prewhere_and_where_combined_with_or_precedence_live(self) -> None:
        # Both PREWHERE and WHERE contain OR — parenthesization is required so
        # (a = 1 OR a = 2) AND (b = 20 OR b = 30) is preserved.
        sql = "SELECT a, b FROM t PREWHERE a = 1 OR a = 2 WHERE b = 20 OR b = 30 ORDER BY a, b"
        tree = sqlglot.parse_one(sql, read="clickhouse")
        self.assertEqual(tree.sql("clickhouse"), sql)

        expected = [(1, 20), (2, 30)]
        for dialect in ("duckdb", "sqlite"):
            out = tree.sql(dialect)
            rows = (self.duck if dialect == "duckdb" else self.sqlite).execute(out).fetchall()
            self.assertEqual(rows, expected, f"{dialect}: {out}")

        self.assertEqual(
            tree.sql("postgres"),
            "SELECT a, b FROM t WHERE (a = 1 OR a = 2) AND (b = 20 OR b = 30) ORDER BY a, b",
        )

    def test_malformed_and_copy_false_immutability(self) -> None:
        # Malformed PREWHERE(this=None) does not crash
        malformed = exp.select("*").from_("t")
        malformed.set("prewhere", exp.PreWhere(this=None))
        self.assertEqual(malformed.sql("duckdb"), "SELECT * FROM t")

        # copy=False does not mutate AST or child .parent pointers
        tree = sqlglot.parse_one(
            "SELECT a FROM t PREWHERE a = 1 OR a = 2 WHERE b = 20", read="clickhouse"
        )
        pre = tree.args["prewhere"]
        wh = tree.args["where"]
        before = repr(tree)
        for dialect in ("duckdb", "sqlite", "postgres", ""):
            tree.sql(dialect, copy=False)
            self.assertEqual(repr(tree), before, dialect)
            self.assertIs(pre.this.parent, pre, dialect)
            self.assertIs(wh.this.parent, wh, dialect)


if __name__ == "__main__":
    unittest.main()
