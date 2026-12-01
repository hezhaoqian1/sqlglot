from __future__ import annotations

import unittest

import duckdb

import sqlglot
from sqlglot import ErrorLevel, exp
from sqlglot.errors import UnsupportedError


class TestRegressionsStr4dRegexpReplaceSparkExasolClickHouse(unittest.TestCase):
    def test_spark_exasol_and_clickhouse_regexp_replace(self) -> None:
        con = duckdb.connect(":memory:")
        try:
            # 1. ClickHouse parser + generator + live DuckDB 2.0.1 (Google RE2) round-trip parity
            for src, sql_in, expected_ch, expected_val in (
                (
                    "postgres",
                    "SELECT REGEXP_REPLACE('a1b2c3', '[0-9]', 'X')",
                    "SELECT replaceRegexpOne('a1b2c3', '[0-9]', 'X')",
                    "aXb2c3",
                ),
                (
                    "postgres",
                    "SELECT REGEXP_REPLACE('a1b2c3', '[0-9]', 'X', 'g')",
                    "SELECT replaceRegexpAll('a1b2c3', '[0-9]', 'X')",
                    "aXbXcX",
                ),
                (
                    "postgres",
                    "SELECT REGEXP_REPLACE('aAbBcC', '[a-c]', 'X', 'i')",
                    "SELECT replaceRegexpOne('aAbBcC', '(?i)[a-c]', 'X')",
                    "XAbBcC",
                ),
                (
                    "postgres",
                    "SELECT REGEXP_REPLACE('aAbBcC', '[a-c]', 'X', 'gi')",
                    "SELECT replaceRegexpAll('aAbBcC', '(?i)[a-c]', 'X')",
                    "XXXXXX",
                ),
                (
                    "postgres",
                    "SELECT REGEXP_REPLACE('aAbBcC', '[a-c]', 'X', 1, 1, 'gi')",
                    "SELECT replaceRegexpOne('aAbBcC', '(?i)[a-c]', 'X')",
                    "XAbBcC",
                ),
                (
                    "snowflake",
                    "SELECT REGEXP_REPLACE('aAbBcC', '[a-c]', 'X', 1, 0, 'ic')",
                    "SELECT replaceRegexpAll('aAbBcC', '[a-c]', 'X')",
                    "XAXBXC",
                ),
                (
                    "snowflake",
                    "SELECT REGEXP_REPLACE('aAbBcC', '[a-c]', 'X', 1, 0, 'ci')",
                    "SELECT replaceRegexpAll('aAbBcC', '(?i)[a-c]', 'X')",
                    "XXXXXX",
                ),
                (
                    "snowflake",
                    "SELECT REGEXP_REPLACE('a\nb', 'a.b', 'X', 1, 0, 's')",
                    "SELECT replaceRegexpAll('a\\nb', '(?s)a.b', 'X')",
                    "X",
                ),
                (
                    "oracle",
                    "SELECT REGEXP_REPLACE('a1b2c3', '[0-9]')",
                    "SELECT replaceRegexpAll('a1b2c3', '[0-9]', '')",
                    "abc",
                ),
            ):
                q_ch = sqlglot.transpile(
                    sql_in, read=src, write="clickhouse", unsupported_level=ErrorLevel.RAISE
                )[0]
                self.assertEqual(q_ch, expected_ch, f"{src}->clickhouse: {sql_in}")
                rt = sqlglot.transpile(
                    q_ch, read="clickhouse", write="duckdb", unsupported_level=ErrorLevel.RAISE
                )[0]
                self.assertEqual(con.execute(rt).fetchone(), (expected_val,), rt)

            # ClickHouse native round-trip & ClickHouse -> DuckDB / MySQL / Snowflake
            for ch_sql, expected_val in (
                ("SELECT replaceRegexpOne('a1b2c3', '[0-9]', 'X')", "aXb2c3"),
                ("SELECT replaceRegexpAll('a1b2c3', '[0-9]', 'X')", "aXbXcX"),
            ):
                self.assertEqual(
                    sqlglot.transpile(
                        ch_sql,
                        read="clickhouse",
                        write="clickhouse",
                        unsupported_level=ErrorLevel.RAISE,
                    )[0],
                    ch_sql,
                )
                q_duck = sqlglot.transpile(
                    ch_sql,
                    read="clickhouse",
                    write="duckdb",
                    unsupported_level=ErrorLevel.RAISE,
                )[0]
                self.assertEqual(con.execute(q_duck).fetchone(), (expected_val,), q_duck)

            # Exasol -> DuckDB round-trip parity for single-replace and global
            for src, sql_in, expected_exa, expected_val in (
                (
                    "postgres",
                    "SELECT REGEXP_REPLACE('a1b2c3', '[0-9]', 'X')",
                    "SELECT REGEXP_REPLACE('a1b2c3', '[0-9]', 'X', 1, 1)",
                    "aXb2c3",
                ),
                (
                    "postgres",
                    "SELECT REGEXP_REPLACE('a1b2c3', '[0-9]', 'X', 'g')",
                    "SELECT REGEXP_REPLACE('a1b2c3', '[0-9]', 'X')",
                    "aXbXcX",
                ),
                (
                    "postgres",
                    "SELECT REGEXP_REPLACE('a1b2c3', '[0-9]', 'X', 'cg')",
                    "SELECT REGEXP_REPLACE('a1b2c3', '[0-9]', 'X')",
                    "aXbXcX",
                ),
            ):
                q_exa = sqlglot.transpile(
                    sql_in, read=src, write="exasol", unsupported_level=ErrorLevel.RAISE
                )[0]
                self.assertEqual(q_exa, expected_exa, f"{src}->exasol: {sql_in}")
                rt = sqlglot.transpile(
                    q_exa, read="exasol", write="duckdb", unsupported_level=ErrorLevel.RAISE
                )[0]
                self.assertEqual(con.execute(rt).fetchone(), (expected_val,), rt)
        finally:
            con.close()

        # ClickHouse dynamic pattern inline flag CONCAT, BigQuery RawString, alias, and warnings
        self.assertEqual(
            sqlglot.transpile(
                "SELECT REGEXP_REPLACE(s, pat_col, 'X', 1, 0, 'im')",
                read="snowflake",
                write="clickhouse",
                unsupported_level=ErrorLevel.RAISE,
            )[0],
            "SELECT replaceRegexpAll(s, CONCAT('(?im)', pat_col), 'X')",
        )
        self.assertEqual(
            sqlglot.transpile(
                r"SELECT REGEXP_REPLACE(s, r'[0-9]\d', 'X')",
                read="bigquery",
                write="clickhouse",
                unsupported_level=ErrorLevel.RAISE,
            )[0],
            r"SELECT replaceRegexpAll(s, '[0-9]\\d', 'X')",
        )
        raw_with_flag = exp.RegexpReplace(
            this=exp.column("s"),
            expression=exp.RawString(this=r"[a-z]\d"),
            replacement=exp.Literal.string("X"),
            modifiers=exp.Literal.string("i"),
        )
        self.assertEqual(
            raw_with_flag.sql("clickhouse", unsupported_level=ErrorLevel.RAISE),
            r"replaceRegexpAll(s, '(?i)[a-z]\\d', 'X')",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT REGEXP_REPLACE(s, '[0-9]', 'X')",
                read="clickhouse",
                write="clickhouse",
                unsupported_level=ErrorLevel.RAISE,
            )[0],
            "SELECT replaceRegexpAll(s, '[0-9]', 'X')",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT replaceRegexpOne(s, '[0-9]', 'X')",
                read="clickhouse",
                write="mysql",
                unsupported_level=ErrorLevel.RAISE,
            )[0],
            "SELECT REGEXP_REPLACE(s, '[0-9]', 'X', 1, 1)",
        )
        for src, bad_ch in (
            ("snowflake", "SELECT REGEXP_REPLACE(s, '[0-9]', 'X', 2, 0)"),
            ("snowflake", "SELECT REGEXP_REPLACE(s, '[0-9]', 'X', 1, 2)"),
            ("oracle", "SELECT REGEXP_REPLACE(s, '[0-9]', 'X', 1, 0, 'n')"),
            ("oracle", "SELECT REGEXP_REPLACE(s, '[0-9]', 'X', 1, 0, 'x')"),
            ("snowflake", "SELECT REGEXP_REPLACE(s, '[0-9]', 'X', 1, 0, flags_col)"),
        ):
            with self.assertRaises(UnsupportedError, msg=f"{src}->clickhouse: {bad_ch}"):
                sqlglot.transpile(
                    bad_ch, read=src, write="clickhouse", unsupported_level=ErrorLevel.RAISE
                )

        # 2. Exasol 2-arg preservation, padding, and warnings
        self.assertEqual(
            sqlglot.transpile(
                "SELECT REGEXP_REPLACE(s, '[0-9]')",
                read="oracle",
                write="exasol",
                unsupported_level=ErrorLevel.RAISE,
            )[0],
            "SELECT REGEXP_REPLACE(s, '[0-9]')",
        )
        for src, bad_exa in (
            ("postgres", "SELECT REGEXP_REPLACE(s, '[0-9]', 'X', 'i')"),
            ("snowflake", "SELECT REGEXP_REPLACE(s, '[0-9]', 'X', 1, 0, 'm')"),
            ("snowflake", "SELECT REGEXP_REPLACE(s, '[0-9]', 'X', 1, 0, flags_col)"),
        ):
            with self.assertRaises(UnsupportedError, msg=f"{src}->exasol: {bad_exa}"):
                sqlglot.transpile(
                    bad_exa, read=src, write="exasol", unsupported_level=ErrorLevel.RAISE
                )

        # 3. Spark2 / Spark / Databricks: 3..4 args (position supported), warns on occurrence/modifiers/single_replace
        for target in ("spark2", "spark", "databricks"):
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
                    "SELECT REGEXP_REPLACE(s, '[0-9]', 'X', 3, 0)",
                    read="oracle",
                    write=target,
                    unsupported_level=ErrorLevel.RAISE,
                )[0],
                "SELECT REGEXP_REPLACE(s, '[0-9]', 'X', 3)",
            )
            self.assertEqual(
                sqlglot.transpile(
                    "SELECT REGEXP_REPLACE(s, '[0-9]')",
                    read="oracle",
                    write=target,
                    unsupported_level=ErrorLevel.RAISE,
                )[0],
                "SELECT REGEXP_REPLACE(s, '[0-9]', '')",
            )
            for src, bad_sp in (
                ("postgres", "SELECT REGEXP_REPLACE(s, '[0-9]', 'X')"),
                ("clickhouse", "SELECT replaceRegexpOne(s, '[0-9]', 'X')"),
                ("oracle", "SELECT REGEXP_REPLACE(s, '[0-9]', 'X', 1, 2)"),
                ("oracle", "SELECT REGEXP_REPLACE(s, '[0-9]', 'X', 1, 0, 'i')"),
                ("snowflake", "SELECT REGEXP_REPLACE(s, '[0-9]', 'X', 1, 0, flags_col)"),
            ):
                with self.assertRaises(UnsupportedError, msg=f"{target}: {src} {bad_sp}"):
                    sqlglot.transpile(
                        bad_sp, read=src, write=target, unsupported_level=ErrorLevel.RAISE
                    )

    def test_copy_false_non_mutation_over_arity_and_malformed_ast(self) -> None:
        queries = (
            ("postgres", "SELECT REGEXP_REPLACE(s, pat, repl, 'gi') FROM t"),
            ("snowflake", "SELECT REGEXP_REPLACE(s, pat, repl, 2, 1, 'is') FROM t"),
            ("clickhouse", "SELECT replaceRegexpOne(s, pat, repl) FROM t"),
        )
        for src, sql in queries:
            tree = sqlglot.parse_one(sql, read=src)
            before = repr(tree)
            children = [(node, node.parent) for node in tree.walk() if node is not tree]
            for target in ("spark2", "spark", "databricks", "exasol", "clickhouse"):
                first = tree.sql(dialect=target, copy=False, unsupported_level=ErrorLevel.IGNORE)
                second = tree.sql(dialect=target, copy=False, unsupported_level=ErrorLevel.IGNORE)
                self.assertEqual(first, second, f"{src}->{target}")
                self.assertEqual(repr(tree), before, f"{src}->{target} mutated repr")
                for node, parent in children:
                    self.assertIs(
                        node.parent, parent, f"{src}->{target} mutated parent of {node!r}"
                    )

        for malformed in (exp.RegexpReplace(), exp.RegexpReplace(this=exp.column("s"))):
            for target in ("spark2", "spark", "databricks", "exasol", "clickhouse"):
                self.assertIsInstance(malformed.sql(target), str)

        # Over-arity guards fall back to exp.Anonymous without dropping args
        for dialect, sql in (
            ("exasol", "SELECT REGEXP_REPLACE(s, p, r, 1, 0, 'i')"),
            ("clickhouse", "SELECT REGEXP_REPLACE(s, p, r, 1, 0, 'i')"),
            ("clickhouse", "SELECT replaceRegexpAll(s, p, r, 'extra')"),
            ("clickhouse", "SELECT replaceRegexpOne(s, p, r, 'extra')"),
        ):
            tree = sqlglot.parse_one(sql, read=dialect)
            self.assertIsInstance(tree.expressions[0], exp.Anonymous, f"{dialect}: {sql}")
            self.assertEqual(tree.sql(dialect), sql, f"{dialect}: {sql}")


if __name__ == "__main__":
    unittest.main()
