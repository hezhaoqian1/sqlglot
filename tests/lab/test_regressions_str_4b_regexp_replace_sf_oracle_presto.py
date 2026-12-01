from __future__ import annotations

import unittest

import duckdb

import sqlglot
from sqlglot import ErrorLevel, exp
from sqlglot.errors import UnsupportedError


class TestRegressionsStr4bRegexpReplaceSfOraclePresto(unittest.TestCase):
    def test_snowflake_and_oracle_strip_g_pad_slots_and_preserve_single_replace(self) -> None:
        con = duckdb.connect(":memory:")
        try:
            # 1. Postgres / DuckDB -> Snowflake / Oracle:
            #    - 'g' stripped cleanly (no 4th-arg 'g' crash!)
            #    - 'gi' strips 'g' and pads (1, 0, 'i')
            #    - 3-arg / 'i' (single_replace=True without 'g') pads (1, 1) / (1, 1, 'i')
            #    - Round-tripping back to DuckDB 2.0.1 matches original live DuckDB result!
            for src in ("postgres", "duckdb"):
                cases = [
                    (
                        "SELECT REGEXP_REPLACE('a1b2c3', '[0-9]', 'X', 'g')",
                        "SELECT REGEXP_REPLACE('a1b2c3', '[0-9]', 'X')",
                        "SELECT REGEXP_REPLACE('a1b2c3', '[0-9]', 'X')",
                        "aXbXcX",
                    ),
                    (
                        "SELECT REGEXP_REPLACE('aAbBcC', '[a-c]', 'X', 'gi')",
                        "SELECT REGEXP_REPLACE('aAbBcC', '[a-c]', 'X', 1, 0, 'i')",
                        "SELECT REGEXP_REPLACE('aAbBcC', '[a-c]', 'X', 1, 0, 'i')",
                        "XXXXXX",
                    ),
                    (
                        "SELECT REGEXP_REPLACE('a1b2c3', '[0-9]', 'X')",
                        "SELECT REGEXP_REPLACE('a1b2c3', '[0-9]', 'X', 1, 1)",
                        "SELECT REGEXP_REPLACE('a1b2c3', '[0-9]', 'X', 1, 1)",
                        "aXb2c3",
                    ),
                    (
                        "SELECT REGEXP_REPLACE('aAbBcC', '[a-c]', 'X', 'i')",
                        "SELECT REGEXP_REPLACE('aAbBcC', '[a-c]', 'X', 1, 1, 'i')",
                        "SELECT REGEXP_REPLACE('aAbBcC', '[a-c]', 'X', 1, 1, 'i')",
                        "XAbBcC",
                    ),
                ]
                for sql_in, exp_sf, exp_ora, expected_val in cases:
                    q_sf = sqlglot.transpile(
                        sql_in, read=src, write="snowflake", unsupported_level=ErrorLevel.RAISE
                    )[0]
                    q_ora = sqlglot.transpile(
                        sql_in, read=src, write="oracle", unsupported_level=ErrorLevel.RAISE
                    )[0]
                    self.assertEqual(q_sf, exp_sf, f"{src}->snowflake: {sql_in}")
                    self.assertEqual(q_ora, exp_ora, f"{src}->oracle: {sql_in}")

                    # Live DuckDB semantic round-trip check
                    rt_sf = sqlglot.transpile(q_sf, read="snowflake", write="duckdb")[0]
                    rt_ora = sqlglot.transpile(q_ora, read="oracle", write="duckdb")[0]
                    self.assertEqual(con.execute(rt_sf).fetchone(), (expected_val,), rt_sf)
                    self.assertEqual(con.execute(rt_ora).fetchone(), (expected_val,), rt_ora)
        finally:
            con.close()

        # 2. Dotall 's' -> Oracle 'n'; Oracle native 'n' preserved on round-trip
        self.assertEqual(
            sqlglot.transpile(
                "SELECT REGEXP_REPLACE(s, 'a.b', 'X', 1, 0, 'is')",
                read="snowflake",
                write="oracle",
                unsupported_level=ErrorLevel.RAISE,
            )[0],
            "SELECT REGEXP_REPLACE(s, 'a.b', 'X', 1, 0, 'in')",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT REGEXP_REPLACE(s, 'a.b', 'X', 1, 0, 'in')",
                read="oracle",
                write="oracle",
                unsupported_level=ErrorLevel.RAISE,
            )[0],
            "SELECT REGEXP_REPLACE(s, 'a.b', 'X', 1, 0, 'in')",
        )
        # Unsupported flags warn in Snowflake ('p', 'n') and Oracle ('p', 'e')
        with self.assertRaises(UnsupportedError):
            sqlglot.transpile(
                "SELECT REGEXP_REPLACE(s, 'a', 'b', 1, 'p')",
                read="redshift",
                write="snowflake",
                unsupported_level=ErrorLevel.RAISE,
            )
        with self.assertRaises(UnsupportedError):
            sqlglot.transpile(
                "SELECT REGEXP_REPLACE(s, 'a', 'b', 1, 'p')",
                read="redshift",
                write="oracle",
                unsupported_level=ErrorLevel.RAISE,
            )

        # 3. Programmatic occurrence/modifiers without position pads position=1 in Snowflake & Oracle
        occ_only = exp.RegexpReplace(
            this=exp.column("s"),
            expression=exp.Literal.string("[0-9]"),
            replacement=exp.Literal.string("X"),
            occurrence=exp.Literal.number(2),
        )
        for target in ("snowflake", "oracle"):
            self.assertEqual(occ_only.sql(target), "REGEXP_REPLACE(s, '[0-9]', 'X', 1, 2)")

    def test_presto_bigquery_and_hive_regexp_replace(self) -> None:
        # 1. Postgres/DuckDB global 'g' -> Presto/Trino/Athena/BigQuery/Hive: clean 3-arg, ZERO warnings!
        for src in ("postgres", "duckdb"):
            for target in ("presto", "trino", "athena", "bigquery", "hive"):
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT REGEXP_REPLACE(s, '[0-9]', 'X', 'g')",
                        read=src,
                        write=target,
                        unsupported_level=ErrorLevel.RAISE,
                    )[0],
                    "SELECT REGEXP_REPLACE(s, '[0-9]', 'X')",
                    f"{src}->{target}",
                )
                # Default position=1, occurrence=0 also warning-free
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT REGEXP_REPLACE(s, '[0-9]', 'X', 1, 0)",
                        read="oracle",
                        write=target,
                        unsupported_level=ErrorLevel.RAISE,
                    )[0],
                    "SELECT REGEXP_REPLACE(s, '[0-9]', 'X')",
                    f"oracle(1,0)->{target}",
                )

                # Single-replace (3-arg Postgres/DuckDB without 'g') MUST warn instead of silently replacing all!
                with self.assertRaises(UnsupportedError, msg=f"{src}->{target} single_replace"):
                    sqlglot.transpile(
                        "SELECT REGEXP_REPLACE(s, '[0-9]', 'X')",
                        read=src,
                        write=target,
                        unsupported_level=ErrorLevel.RAISE,
                    )

        # 2. Non-default position / occurrence / non-'g' flags warn and never emit illegal >3-arg SQL in Presto
        for target in ("presto", "trino", "athena", "bigquery", "hive"):
            for sql_in in (
                "SELECT REGEXP_REPLACE(s, '[0-9]', 'X', 2, 0)",
                "SELECT REGEXP_REPLACE(s, '[0-9]', 'X', 1, 2)",
                "SELECT REGEXP_REPLACE(s, '[0-9]', 'X', 1, 0, 'i')",
            ):
                with self.assertRaises(UnsupportedError, msg=f"{target}: {sql_in}"):
                    sqlglot.transpile(
                        sql_in,
                        read="oracle",
                        write=target,
                        unsupported_level=ErrorLevel.RAISE,
                    )
                self.assertEqual(
                    sqlglot.transpile(
                        sql_in,
                        read="oracle",
                        write=target,
                        unsupported_level=ErrorLevel.IGNORE,
                    )[0],
                    "SELECT REGEXP_REPLACE(s, '[0-9]', 'X')",
                )

    def test_copy_false_non_mutation_and_malformed_ast(self) -> None:
        queries = (
            ("postgres", "SELECT REGEXP_REPLACE(s, pat, repl, 'gi') FROM t"),
            ("oracle", "SELECT REGEXP_REPLACE(s, pat, repl, 2, 1, 'in') FROM t"),
            ("snowflake", "SELECT REGEXP_REPLACE(s, pat, repl, 1, 0, 'is') FROM t"),
        )
        for src, sql in queries:
            tree = sqlglot.parse_one(sql, read=src)
            before = repr(tree)
            children = [(node, node.parent) for node in tree.walk() if node is not tree]
            for target in ("snowflake", "oracle", "presto", "trino", "bigquery", "hive"):
                first = tree.sql(dialect=target, copy=False, unsupported_level=ErrorLevel.IGNORE)
                second = tree.sql(dialect=target, copy=False, unsupported_level=ErrorLevel.IGNORE)
                self.assertEqual(first, second, f"{src}->{target}")
                self.assertEqual(repr(tree), before, f"{src}->{target} mutated repr")
                for node, parent in children:
                    self.assertIs(
                        node.parent, parent, f"{src}->{target} mutated parent of {node!r}"
                    )

        for malformed in (exp.RegexpReplace(), exp.RegexpReplace(this=exp.column("s"))):
            for target in ("snowflake", "oracle", "presto", "bigquery", "hive"):
                self.assertIsInstance(malformed.sql(target), str)


if __name__ == "__main__":
    unittest.main()
