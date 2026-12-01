from __future__ import annotations

import unittest

import duckdb

import sqlglot
from sqlglot import ErrorLevel, exp
from sqlglot.errors import UnsupportedError


class TestRegressionsStr4cRegexpReplaceMySQLFamily(unittest.TestCase):
    def test_mysql_singlestore_doris_and_starrocks_regexp_replace(self) -> None:
        con = duckdb.connect(":memory:")
        try:
            # 1. Postgres / DuckDB / SingleStore -> MySQL -> DuckDB 2.0.1 live parity
            for src in ("postgres", "duckdb", "singlestore"):
                for sql_in, exp_mysql, expected_val in (
                    (
                        "SELECT REGEXP_REPLACE('a1b2c3', '[0-9]', 'X', 'g')",
                        "SELECT REGEXP_REPLACE('a1b2c3', '[0-9]', 'X')",
                        "aXbXcX",
                    ),
                    (
                        "SELECT REGEXP_REPLACE('aAbBcC', '[a-c]', 'X', 'gi')",
                        "SELECT REGEXP_REPLACE('aAbBcC', '[a-c]', 'X', 1, 0, 'i')",
                        "XXXXXX",
                    ),
                    (
                        "SELECT REGEXP_REPLACE('a1b2c3', '[0-9]', 'X')",
                        "SELECT REGEXP_REPLACE('a1b2c3', '[0-9]', 'X', 1, 1)",
                        "aXb2c3",
                    ),
                    (
                        "SELECT REGEXP_REPLACE('aAbBcC', '[a-c]', 'X', 'i')",
                        "SELECT REGEXP_REPLACE('aAbBcC', '[a-c]', 'X', 1, 1, 'i')",
                        "XAbBcC",
                    ),
                    (
                        "SELECT REGEXP_REPLACE('aAbBcC', '[a-c]', 'X', 'gici')",
                        "SELECT REGEXP_REPLACE('aAbBcC', '[a-c]', 'X', 1, 0, 'ci')",
                        "XXXXXX",
                    ),
                    (
                        "SELECT REGEXP_REPLACE('a1b2c3', '[0-9]', 'X', '')",
                        "SELECT REGEXP_REPLACE('a1b2c3', '[0-9]', 'X', 1, 1)",
                        "aXb2c3",
                    ),
                ):
                    q_my = sqlglot.transpile(
                        sql_in, read=src, write="mysql", unsupported_level=ErrorLevel.RAISE
                    )[0]
                    self.assertEqual(q_my, exp_mysql, f"{src}->mysql: {sql_in}")
                    rt = sqlglot.transpile(q_my, read="mysql", write="duckdb")[0]
                    self.assertEqual(con.execute(rt).fetchone(), (expected_val,), rt)

            # NULL modifiers on DuckDB & SingleStore (4th arg is always modifiers) -> preserved in MySQL
            for src in ("duckdb", "singlestore"):
                q_my = sqlglot.transpile(
                    "SELECT REGEXP_REPLACE('a1b2c3', '[0-9]', 'X', NULL)",
                    read=src,
                    write="mysql",
                    unsupported_level=ErrorLevel.RAISE,
                )[0]
                self.assertEqual(q_my, "SELECT REGEXP_REPLACE('a1b2c3', '[0-9]', 'X', 1, 1, NULL)")

            # 2. SingleStore parser + generator round-trip and SingleStore -> DuckDB live parity
            for ss_sql, expected_val in (
                ("SELECT REGEXP_REPLACE('a1b2c3', '[0-9]', 'X')", "aXb2c3"),
                ("SELECT REGEXP_REPLACE('a1b2c3', '[0-9]', 'X', 'g')", "aXbXcX"),
                ("SELECT REGEXP_REPLACE('aAbBcC', '[a-c]', 'X', 'i')", "XAbBcC"),
                ("SELECT REGEXP_REPLACE('aAbBcC', '[a-c]', 'X', 'gi')", "XXXXXX"),
                ("SELECT REGEXP_REPLACE('aAbBcC', '[a-c]', 'X', 'c')", "XAbBcC"),
            ):
                self.assertEqual(
                    sqlglot.transpile(
                        ss_sql,
                        read="singlestore",
                        write="singlestore",
                        unsupported_level=ErrorLevel.RAISE,
                    )[0],
                    ss_sql,
                )
                q_duck = sqlglot.transpile(
                    ss_sql,
                    read="singlestore",
                    write="duckdb",
                    unsupported_level=ErrorLevel.RAISE,
                )[0]
                self.assertEqual(con.execute(q_duck).fetchone(), (expected_val,), q_duck)
        finally:
            con.close()

        # MySQL flag translation, 2-arg padding, native flags, and warnings
        self.assertEqual(
            sqlglot.transpile(
                "SELECT REGEXP_REPLACE(s, 'a.b', 'X', 1, 0, 'is')",
                read="snowflake",
                write="mysql",
                unsupported_level=ErrorLevel.RAISE,
            )[0],
            "SELECT REGEXP_REPLACE(s, 'a.b', 'X', 1, 0, 'in')",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT REGEXP_REPLACE(s, 'a.b', 'X', 1, 0, 'nu')",
                read="mysql",
                write="mysql",
                unsupported_level=ErrorLevel.RAISE,
            )[0],
            "SELECT REGEXP_REPLACE(s, 'a.b', 'X', 1, 0, 'nu')",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT REGEXP_REPLACE(s, '[0-9]')",
                read="oracle",
                write="mysql",
                unsupported_level=ErrorLevel.RAISE,
            )[0],
            "SELECT REGEXP_REPLACE(s, '[0-9]', '')",
        )
        for src, bad_my in (
            ("redshift", "SELECT REGEXP_REPLACE(s, 'a', 'b', 1, 'p')"),
            ("duckdb", "SELECT REGEXP_REPLACE(s, 'a', 'b', flags_col)"),
            ("singlestore", "SELECT REGEXP_REPLACE(s, 'a', 'b', flags_col)"),
            ("postgres", "SELECT REGEXP_REPLACE(s, 'a', 'b', CAST(flags_col AS TEXT))"),
        ):
            with self.assertRaises(UnsupportedError, msg=f"{src}->mysql: {bad_my}"):
                sqlglot.transpile(
                    bad_my, read=src, write="mysql", unsupported_level=ErrorLevel.RAISE
                )

        # SingleStore cross-dialect lowering (overrides MySQLGenerator: 3..4 args, default single-replace)
        for src, sql_in, expected_ss in (
            (
                "snowflake",
                "SELECT REGEXP_REPLACE(s, '[0-9]', 'X')",
                "SELECT REGEXP_REPLACE(s, '[0-9]', 'X', 'g')",
            ),
            (
                "oracle",
                "SELECT REGEXP_REPLACE(s, '[0-9]', 'X', 1, 0, 'i')",
                "SELECT REGEXP_REPLACE(s, '[0-9]', 'X', 'ig')",
            ),
            (
                "oracle",
                "SELECT REGEXP_REPLACE(s, '[0-9]', 'X', 1, 1, 'i')",
                "SELECT REGEXP_REPLACE(s, '[0-9]', 'X', 'i')",
            ),
            (
                "postgres",
                "SELECT REGEXP_REPLACE(s, '[0-9]', 'X', 1, 1, 'gi')",
                "SELECT REGEXP_REPLACE(s, '[0-9]', 'X', 'i')",
            ),
            (
                "postgres",
                "SELECT REGEXP_REPLACE(s, '[0-9]', 'X')",
                "SELECT REGEXP_REPLACE(s, '[0-9]', 'X')",
            ),
            (
                "postgres",
                "SELECT REGEXP_REPLACE(s, '[0-9]', 'X', 'ici')",
                "SELECT REGEXP_REPLACE(s, '[0-9]', 'X', 'ci')",
            ),
            (
                "snowflake",
                "SELECT REGEXP_REPLACE(s, '[0-9]', 'X', 1, 0, NULL)",
                "SELECT REGEXP_REPLACE(s, '[0-9]', 'X', NULL)",
            ),
            (
                "oracle",
                "SELECT REGEXP_REPLACE(s, '[0-9]')",
                "SELECT REGEXP_REPLACE(s, '[0-9]', '', 'g')",
            ),
        ):
            self.assertEqual(
                sqlglot.transpile(
                    sql_in, read=src, write="singlestore", unsupported_level=ErrorLevel.RAISE
                )[0],
                expected_ss,
                f"{src}->singlestore: {sql_in}",
            )

        for bad_ss in (
            "SELECT REGEXP_REPLACE(s, '[0-9]', 'X', 2, 0)",
            "SELECT REGEXP_REPLACE(s, '[0-9]', 'X', 1, 2)",
            "SELECT REGEXP_REPLACE(s, '[0-9]', 'X', 1, 0, 'm')",
            "SELECT REGEXP_REPLACE(s, '[0-9]', 'X', 1, 0, flags_col)",
        ):
            with self.assertRaises(UnsupportedError, msg=f"singlestore: {bad_ss}"):
                sqlglot.transpile(
                    bad_ss,
                    read="snowflake",
                    write="singlestore",
                    unsupported_level=ErrorLevel.RAISE,
                )

        # SingleStore -> Snowflake/Oracle preserves single-replace vs global
        self.assertEqual(
            sqlglot.transpile(
                "SELECT REGEXP_REPLACE(s, '[0-9]', 'X')",
                read="singlestore",
                write="snowflake",
                unsupported_level=ErrorLevel.RAISE,
            )[0],
            "SELECT REGEXP_REPLACE(s, '[0-9]', 'X', 1, 1)",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT REGEXP_REPLACE(s, '[0-9]', 'X', 'gi')",
                read="singlestore",
                write="oracle",
                unsupported_level=ErrorLevel.RAISE,
            )[0],
            "SELECT REGEXP_REPLACE(s, '[0-9]', 'X', 1, 0, 'i')",
        )

        # 3. Doris & StarRocks (override MySQLGenerator): strictly 3 args, always global
        for target in ("doris", "starrocks"):
            self.assertEqual(
                sqlglot.transpile(
                    "SELECT REGEXP_REPLACE(s, '[0-9]', 'X', 'g')",
                    read="postgres",
                    write=target,
                    unsupported_level=ErrorLevel.RAISE,
                )[0],
                "SELECT REGEXP_REPLACE(s, '[0-9]', 'X')",
            )
            self.assertEqual(
                sqlglot.transpile(
                    "SELECT REGEXP_REPLACE(s, '[0-9]', 'X', 'g')",
                    read="singlestore",
                    write=target,
                    unsupported_level=ErrorLevel.RAISE,
                )[0],
                "SELECT REGEXP_REPLACE(s, '[0-9]', 'X')",
            )
            self.assertEqual(
                sqlglot.transpile(
                    "SELECT REGEXP_REPLACE(s, '[0-9]', 'X', 1, 0)",
                    read="oracle",
                    write=target,
                    unsupported_level=ErrorLevel.RAISE,
                )[0],
                "SELECT REGEXP_REPLACE(s, '[0-9]', 'X')",
            )
            for src, bad_ds in (
                ("postgres", "SELECT REGEXP_REPLACE(s, '[0-9]', 'X')"),
                ("singlestore", "SELECT REGEXP_REPLACE(s, '[0-9]', 'X')"),
                ("oracle", "SELECT REGEXP_REPLACE(s, '[0-9]', 'X', 2, 0)"),
                ("oracle", "SELECT REGEXP_REPLACE(s, '[0-9]', 'X', 1, 2)"),
                ("oracle", "SELECT REGEXP_REPLACE(s, '[0-9]', 'X', 1, 0, 'i')"),
            ):
                with self.assertRaises(UnsupportedError, msg=f"{target}: {src} {bad_ds}"):
                    sqlglot.transpile(
                        bad_ds,
                        read=src,
                        write=target,
                        unsupported_level=ErrorLevel.RAISE,
                    )

    def test_copy_false_non_mutation_and_malformed_ast(self) -> None:
        queries = (
            ("postgres", "SELECT REGEXP_REPLACE(s, pat, repl, 'gi') FROM t"),
            ("singlestore", "SELECT REGEXP_REPLACE(s, pat, repl, 'i') FROM t"),
            ("snowflake", "SELECT REGEXP_REPLACE(s, pat, repl, 2, 1, 'is') FROM t"),
        )
        for src, sql in queries:
            tree = sqlglot.parse_one(sql, read=src)
            before = repr(tree)
            children = [(node, node.parent) for node in tree.walk() if node is not tree]
            for target in ("mysql", "singlestore", "doris", "starrocks"):
                first = tree.sql(dialect=target, copy=False, unsupported_level=ErrorLevel.IGNORE)
                second = tree.sql(dialect=target, copy=False, unsupported_level=ErrorLevel.IGNORE)
                self.assertEqual(first, second, f"{src}->{target}")
                self.assertEqual(repr(tree), before, f"{src}->{target} mutated repr")
                for node, parent in children:
                    self.assertIs(
                        node.parent, parent, f"{src}->{target} mutated parent of {node!r}"
                    )

        for malformed in (exp.RegexpReplace(), exp.RegexpReplace(this=exp.column("s"))):
            for target in ("mysql", "singlestore", "doris", "starrocks"):
                self.assertIsInstance(malformed.sql(target), str)

        # SingleStore over-arity (>4 args) falls back to exp.Anonymous without dropping args
        over_arity = sqlglot.parse_one(
            "SELECT REGEXP_REPLACE(s, p, r, 1, 0, 'i')", read="singlestore"
        )
        self.assertIsInstance(over_arity.expressions[0], exp.Anonymous)
        self.assertEqual(over_arity.sql("singlestore"), "SELECT REGEXP_REPLACE(s, p, r, 1, 0, 'i')")


if __name__ == "__main__":
    unittest.main()
