from __future__ import annotations

import math
import sqlite3
import unittest

import duckdb

import sqlglot
from sqlglot import ErrorLevel, exp
from sqlglot.errors import UnsupportedError


class TestRegressionsMath1aLogBase10VsLn(unittest.TestCase):
    def test_single_arg_base10_log_cross_dialect_and_live_db_parity(self) -> None:
        dcon = duckdb.connect(":memory:")
        scon = sqlite3.connect(":memory:")
        try:
            # Verify real DB ground truth: 1-arg LOG(100) is base-10 (= 2.0), LN(100) is natural (~4.605)
            d_log10 = dcon.execute("SELECT LOG(100)").fetchone()
            s_log10 = scon.execute("SELECT LOG(100)").fetchone()
            assert d_log10 is not None and s_log10 is not None
            self.assertAlmostEqual(d_log10[0], 2.0, places=9)
            self.assertAlmostEqual(s_log10[0], 2.0, places=9)

            # 1. Base-10 1-arg LOG(100) from Postgres/DuckDB/SQLite/Redshift/Teradata
            #    must NEVER emit 1-arg LOG(100) or LN(100) in LN-defaulting dialects or Presto!
            expected_targets: dict[str, str] = {
                "duckdb": "SELECT LOG(100)",
                "sqlite": "SELECT LOG(100)",
                "postgres": "SELECT LOG(100)",
                "redshift": "SELECT LOG(100)",
                "teradata": "SELECT LOG(100)",
                "tableau": "SELECT LOG(100)",
                "mysql": "SELECT LOG(10, 100)",
                "doris": "SELECT LOG(10, 100)",
                "starrocks": "SELECT LOG(10, 100)",
                "singlestore": "SELECT LOG(10, 100)",
                "spark": "SELECT LOG(10, 100)",
                "spark2": "SELECT LOG(10, 100)",
                "databricks": "SELECT LOG(10, 100)",
                "hive": "SELECT LOG(10, 100)",
                "dremio": "SELECT LOG(10, 100)",
                "drill": "SELECT LOG(10, 100)",
                "snowflake": "SELECT LOG(10, 100)",
                "bigquery": "SELECT LOG(100, 10)",
                "tsql": "SELECT LOG(100, 10)",
                "fabric": "SELECT LOG(100, 10)",
                "clickhouse": "SELECT LOG10(100)",
                "presto": "SELECT LOG10(100)",
            }
            for src in ("postgres", "duckdb", "sqlite", "redshift", "teradata", "tableau"):
                for dst, expected_sql in expected_targets.items():
                    actual = sqlglot.transpile(
                        "SELECT LOG(100)",
                        read=src,
                        write=dst,
                        unsupported_level=ErrorLevel.RAISE,
                    )[0]
                    self.assertEqual(actual, expected_sql, f"{src}->{dst}")

                    # Round-trip back to BOTH live DuckDB 2.0.1 and SQLite 3.53.1 -> must still equal 2.0!
                    rt_duck = sqlglot.transpile(actual, read=dst, write="duckdb")[0]
                    rt_sqlite = sqlglot.transpile(actual, read=dst, write="sqlite")[0]
                    d_row = dcon.execute(rt_duck).fetchone()
                    s_row = scon.execute(rt_sqlite).fetchone()
                    assert d_row is not None and s_row is not None
                    self.assertAlmostEqual(
                        d_row[0], 2.0, places=9, msg=f"{src}->{dst}->duckdb: {rt_duck}"
                    )
                    self.assertAlmostEqual(
                        s_row[0], 2.0, places=9, msg=f"{src}->{dst}->sqlite: {rt_sqlite}"
                    )

            # 2. Snowflake ODBC {fn LOG(5)} is natural logarithm LN(5), NOT base-10 LOG(5)
            expected_ln5 = math.log(5.0)
            self.assertEqual(
                sqlglot.transpile("SELECT {fn LOG(5)}", read="snowflake", write="snowflake")[0],
                "SELECT LN(5)",
            )
            for dst, expected_sql in (
                ("duckdb", "SELECT LN(5)"),
                ("sqlite", "SELECT LN(5)"),
                ("postgres", "SELECT LN(5)"),
                ("mysql", "SELECT LN(5)"),
                ("bigquery", "SELECT LN(5)"),
                ("tsql", "SELECT LOG(5)"),
            ):
                q = sqlglot.transpile("SELECT {fn LOG(5)}", read="snowflake", write=dst)[0]
                self.assertEqual(q, expected_sql, f"snowflake-> {dst}")
                if dst == "duckdb":
                    row = dcon.execute(q).fetchone()
                    assert row is not None
                    self.assertAlmostEqual(row[0], expected_ln5, places=9)
                elif dst == "sqlite":
                    row = scon.execute(q).fetchone()
                    assert row is not None
                    self.assertAlmostEqual(row[0], expected_ln5, places=9)

            # 3. Natural-log 1-arg LOG(100) from LN-defaulting dialects preserves LN semantics everywhere
            expected_ln100 = math.log(100.0)
            for src in ("mysql", "bigquery", "tsql", "spark", "hive", "clickhouse"):
                q_duck = sqlglot.transpile("SELECT LOG(100)", read=src, write="duckdb")[0]
                q_sqlite = sqlglot.transpile("SELECT LOG(100)", read=src, write="sqlite")[0]
                self.assertEqual(q_duck, "SELECT LN(100)", f"{src}->duckdb")
                self.assertEqual(q_sqlite, "SELECT LN(100)", f"{src}->sqlite")
                d_row = dcon.execute(q_duck).fetchone()
                s_row = scon.execute(q_sqlite).fetchone()
                assert d_row is not None and s_row is not None
                self.assertAlmostEqual(d_row[0], expected_ln100, places=9)
                self.assertAlmostEqual(s_row[0], expected_ln100, places=9)
        finally:
            dcon.close()
            scon.close()

    def test_presto_clickhouse_base_literal_check_copy_false_and_malformed(self) -> None:
        # Parenthesized & float numeric literals 2/10 lower to LOG2/LOG10 in Presto/ClickHouse
        for target in ("presto", "clickhouse"):
            self.assertEqual(
                sqlglot.transpile(
                    "SELECT LOG((2), x), LOG(10.0, x)",
                    read="postgres",
                    write=target,
                    unsupported_level=ErrorLevel.RAISE,
                )[0],
                "SELECT LOG2(x), LOG10(x)",
            )
            # Non-numeric string '2' or quoted column "2" must NOT silently turn into LOG2(x)
            for bad_sql in ("SELECT LOG('2', x)", 'SELECT LOG("2", x)', "SELECT LOG(3, x)"):
                with self.assertRaises(UnsupportedError, msg=f"{target}: {bad_sql}"):
                    sqlglot.transpile(
                        bad_sql,
                        read="postgres",
                        write=target,
                        unsupported_level=ErrorLevel.RAISE,
                    )

        # copy=False non-mutation & .parent preservation
        tree = sqlglot.parse_one("SELECT LOG(x) FROM t", read="postgres")
        before = repr(tree)
        children = [(node, node.parent) for node in tree.walk() if node is not tree]
        for target in ("mysql", "bigquery", "tsql", "snowflake", "presto", "clickhouse", "tableau"):
            first = tree.sql(dialect=target, copy=False, unsupported_level=ErrorLevel.IGNORE)
            second = tree.sql(dialect=target, copy=False, unsupported_level=ErrorLevel.IGNORE)
            self.assertEqual(first, second, target)
            self.assertEqual(repr(tree), before, f"{target} mutated repr")
            for node, parent in children:
                self.assertIs(node.parent, parent, f"{target} mutated parent of {node!r}")

        # Malformed ASTs do not crash
        for malformed in (
            exp.Log(),
            exp.Log(
                this=exp.Literal(this="not_a_number", is_string=False), expression=exp.column("x")
            ),
        ):
            for target in ("postgres", "mysql", "bigquery", "snowflake", "presto", "clickhouse"):
                self.assertIsInstance(
                    malformed.sql(target, unsupported_level=ErrorLevel.IGNORE), str
                )


if __name__ == "__main__":
    unittest.main()
