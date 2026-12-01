from __future__ import annotations

import sqlite3
import unittest

import duckdb

import sqlglot
from sqlglot import ErrorLevel, exp


class TestRegressionsMath1bLogRequiresBase(unittest.TestCase):
    def test_log_requires_base_dialects_and_live_db_parity(self) -> None:
        dcon = duckdb.connect(":memory:")
        scon = sqlite3.connect(":memory:")
        try:
            # 1. Oracle, Trino, Athena, Dune, Exasol require explicit 2-arg LOG(base, x)
            #    (1-arg LOG(x) crashes Oracle ORA-00909 / Trino / Athena / Exasol)
            for src in ("postgres", "duckdb", "sqlite", "redshift", "teradata", "tableau"):
                for dst in ("oracle", "trino", "athena", "dune", "exasol"):
                    actual = sqlglot.transpile(
                        "SELECT LOG(100)",
                        read=src,
                        write=dst,
                        unsupported_level=ErrorLevel.RAISE,
                    )[0]
                    self.assertEqual(actual, "SELECT LOG(10, 100)", f"{src}->{dst}")

                    rt_duck = sqlglot.transpile(actual, read=dst, write="duckdb")[0]
                    rt_sqlite = sqlglot.transpile(actual, read=dst, write="sqlite")[0]
                    d_row = dcon.execute(rt_duck).fetchone()
                    s_row = scon.execute(rt_sqlite).fetchone()
                    assert d_row is not None and s_row is not None
                    self.assertAlmostEqual(d_row[0], 2.0, places=9, msg=f"{src}->{dst}->duckdb")
                    self.assertAlmostEqual(s_row[0], 2.0, places=9, msg=f"{src}->{dst}->sqlite")

            # 2. build_logarithm: LOG_BASE_FIRST=None (Presto/ClickHouse) must NOT invert 2-arg LOG(2, 8)
            for src in ("presto", "clickhouse"):
                q_duck = sqlglot.transpile("SELECT LOG(2, 8)", read=src, write="duckdb")[0]
                q_sqlite = sqlglot.transpile("SELECT LOG(2, 8)", read=src, write="sqlite")[0]
                self.assertEqual(q_duck, "SELECT LOG(2, 8)", f"{src}->duckdb")
                self.assertEqual(q_sqlite, "SELECT LOG(2, 8)", f"{src}->sqlite")
                d_row = dcon.execute(q_duck).fetchone()
                s_row = scon.execute(q_sqlite).fetchone()
                assert d_row is not None and s_row is not None
                self.assertAlmostEqual(d_row[0], 3.0, places=9)
                self.assertAlmostEqual(s_row[0], 3.0, places=9)

                # And BigQuery/TSQL still swap cleanly because LOG_BASE_FIRST is False
                self.assertEqual(
                    sqlglot.transpile("SELECT LOG(2, 8)", read=src, write="bigquery")[0],
                    "SELECT LOG(8, 2)",
                )
        finally:
            dcon.close()
            scon.close()

    def test_over_arity_and_copy_false_non_mutation(self) -> None:
        # Over-arity (>2 args) falls back to exp.Anonymous without silently dropping args
        for dialect in (
            "postgres",
            "duckdb",
            "bigquery",
            "oracle",
            "trino",
            "presto",
            "clickhouse",
        ):
            tree = sqlglot.parse_one("SELECT LOG(2, 8, 99)", read=dialect)
            self.assertIsInstance(tree.expressions[0], exp.Anonymous, dialect)
            self.assertEqual(tree.sql(dialect), "SELECT LOG(2, 8, 99)", dialect)

        # copy=False non-mutation & .parent preservation across LOG_REQUIRES_BASE targets
        tree = sqlglot.parse_one("SELECT LOG(x) FROM t", read="postgres")
        before = repr(tree)
        children = [(node, node.parent) for node in tree.walk() if node is not tree]
        for target in ("oracle", "trino", "athena", "dune", "exasol"):
            first = tree.sql(dialect=target, copy=False, unsupported_level=ErrorLevel.RAISE)
            second = tree.sql(dialect=target, copy=False, unsupported_level=ErrorLevel.RAISE)
            self.assertEqual(first, second, target)
            self.assertEqual(repr(tree), before, f"{target} mutated repr")
            for node, parent in children:
                self.assertIs(node.parent, parent, f"{target} mutated parent of {node!r}")


if __name__ == "__main__":
    unittest.main()
