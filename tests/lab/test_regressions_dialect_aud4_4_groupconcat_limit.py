import sqlite3
import unittest

import duckdb

import sqlglot
from sqlglot import ErrorLevel, UnsupportedError


class TestAUD44GroupConcatLimit(unittest.TestCase):
    def test_bigquery_roundtrip_preserves_limit_without_warnings(self):
        for sql in (
            "SELECT STRING_AGG(a, ',' LIMIT 2) FROM t",
            "SELECT STRING_AGG(DISTINCT a, ',' ORDER BY b LIMIT 2) FROM t",
        ):
            with self.subTest(sql=sql):
                gen = sqlglot.Dialect.get_or_raise("bigquery").generator()
                out = gen.generate(sqlglot.parse_one(sql, read="bigquery"))
                self.assertEqual(out, sql)
                self.assertEqual(gen.unsupported_messages, [])

    def test_within_group_and_non_limit_dialects_warn_and_emit_valid_sql(self):
        ordered_sql = "SELECT STRING_AGG(DISTINCT a, ',' ORDER BY b LIMIT 2) FROM t"
        unordered_sql = "SELECT STRING_AGG(a, ',' LIMIT 2) FROM t"

        for target in (
            "snowflake",
            "oracle",
            "spark",
            "databricks",
            "trino",
            "redshift",
            "exasol",
            "duckdb",
            "postgres",
            "sqlite",
            "tsql",
            "presto",
            "mysql",
            "starrocks",
            "singlestore",
            "doris",
        ):
            for sql in (ordered_sql, unordered_sql):
                with self.subTest(target=target, sql=sql):
                    with self.assertRaises(UnsupportedError):
                        sqlglot.transpile(
                            sql,
                            read="bigquery",
                            write=target,
                            unsupported_level=ErrorLevel.RAISE,
                        )
                    out = sqlglot.transpile(
                        sql,
                        read="bigquery",
                        write=target,
                        unsupported_level=ErrorLevel.IGNORE,
                    )[0]
                    self.assertNotIn("LIMIT", out.upper())

        # T-SQL must unwrap LIMIT before ORDER BY and DISTINCT, emitting valid WITHIN GROUP and both warnings
        tsql_gen = sqlglot.Dialect.get_or_raise("tsql").generator()
        tsql_out = tsql_gen.generate(sqlglot.parse_one(ordered_sql, read="bigquery"))
        self.assertEqual(tsql_out, "SELECT STRING_AGG(a, ',') WITHIN GROUP (ORDER BY b) FROM t")
        self.assertTrue(any("LIMIT" in msg for msg in tsql_gen.unsupported_messages))
        self.assertTrue(any("DISTINCT" in msg for msg in tsql_gen.unsupported_messages))

    def test_live_duckdb_and_sqlite_execution_under_ignore(self):
        dcon = duckdb.connect()
        try:
            dcon.execute("CREATE TABLE t (a VARCHAR, b INT)")
            dcon.execute("INSERT INTO t VALUES ('b', 2), ('a', 1), ('c', 3)")
            for sql, expected in (
                ("SELECT STRING_AGG(a, ',' LIMIT 2) FROM t", [("b,a,c",)]),
                ("SELECT STRING_AGG(a, ',' ORDER BY b LIMIT 2) FROM t", [("a,b,c",)]),
                ("SELECT STRING_AGG(DISTINCT a, ',' ORDER BY a LIMIT 2) FROM t", [("a,b,c",)]),
            ):
                with self.subTest(engine="duckdb", sql=sql):
                    out = sqlglot.transpile(
                        sql,
                        read="bigquery",
                        write="duckdb",
                        unsupported_level=ErrorLevel.IGNORE,
                    )[0]
                    self.assertEqual(dcon.execute(out).fetchall(), expected, msg=out)
        finally:
            dcon.close()

        scon = sqlite3.connect(":memory:")
        try:
            scon.executescript(
                "CREATE TABLE t (a TEXT, b INT);"
                "INSERT INTO t VALUES ('b', 2), ('a', 1), ('a', 3), ('c', 4);"
            )
            for sql, expected in (
                ("SELECT STRING_AGG(a, ',' LIMIT 2) FROM t", [("b,a,a,c",)]),
                ("SELECT STRING_AGG(a, ',' ORDER BY b LIMIT 2) FROM t", [("a,b,a,c",)]),
                ("SELECT STRING_AGG(DISTINCT a, ',' ORDER BY b LIMIT 2) FROM t", [("a,b,c",)]),
                (
                    "SELECT STRING_AGG(a, ',' ORDER BY b LIMIT 2) OVER () FROM t LIMIT 1",
                    [("b,a,a,c",)],
                ),
            ):
                with self.subTest(engine="sqlite", sql=sql):
                    out = sqlglot.transpile(
                        sql,
                        read="bigquery",
                        write="sqlite",
                        unsupported_level=ErrorLevel.IGNORE,
                    )[0]
                    self.assertEqual(scon.execute(out).fetchall(), expected, msg=out)
        finally:
            scon.close()

    def test_clickhouse_limit_default_separator_and_copy_false(self):
        # ClickHouse groupConcat(sep, limit)(expr) requires sep in slot 0 when limit is present
        self.assertEqual(
            sqlglot.transpile(
                "SELECT STRING_AGG(a LIMIT 2) FROM t", read="bigquery", write="clickhouse"
            )[0],
            "SELECT groupConcat('', 2)(a) FROM t",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT STRING_AGG(a, ',' LIMIT 2) FROM t", read="bigquery", write="clickhouse"
            )[0],
            "SELECT groupConcat(',', 2)(a) FROM t",
        )

    def test_generate_copy_false_does_not_mutate_ast(self):
        sql = "SELECT STRING_AGG(DISTINCT a, ',' ORDER BY b LIMIT 2) FROM t"
        for target in (
            "bigquery",
            "snowflake",
            "duckdb",
            "sqlite",
            "tsql",
            "clickhouse",
            "presto",
            "mysql",
            "doris",
        ):
            with self.subTest(target=target):
                ast = sqlglot.parse_one(sql, read="bigquery")
                gen = sqlglot.Dialect.get_or_raise(target).generator(
                    unsupported_level=ErrorLevel.IGNORE
                )
                first = gen.generate(ast, copy=False)
                second = gen.generate(ast, copy=False)
                self.assertEqual(first, second)
                self.assertEqual(ast.sql("bigquery"), sql)
