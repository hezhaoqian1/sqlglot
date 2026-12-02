import unittest

import sqlglot
from sqlglot import ErrorLevel


class TestStr1GroupConcatDefaultSeparator(unittest.TestCase):
    """Cross-dialect TDD regressions for GroupConcat default comma separator in Snowflake & Presto."""

    def test_default_comma_sources_preserve_separator_in_snowflake(self):
        # MySQL, SQLite, BigQuery, and DuckDB default to ',' when separator is omitted,
        # whereas Snowflake LISTAGG(a) defaults to '' (silently dropping all commas).
        cases = [
            ("mysql", "SELECT GROUP_CONCAT(a) FROM t", "SELECT LISTAGG(a, ',') FROM t"),
            (
                "mysql",
                "SELECT GROUP_CONCAT(DISTINCT a) FROM t",
                "SELECT LISTAGG(DISTINCT a, ',') FROM t",
            ),
            (
                "mysql",
                "SELECT GROUP_CONCAT(DISTINCT a ORDER BY b DESC) FROM t",
                "SELECT LISTAGG(DISTINCT a, ',') WITHIN GROUP (ORDER BY b DESC NULLS LAST) FROM t",
            ),
            ("sqlite", "SELECT GROUP_CONCAT(a) FROM t", "SELECT LISTAGG(a, ',') FROM t"),
            ("bigquery", "SELECT STRING_AGG(a) FROM t", "SELECT LISTAGG(a, ',') FROM t"),
            ("duckdb", "SELECT STRING_AGG(a) FROM t", "SELECT LISTAGG(a, ',') FROM t"),
            ("duckdb", "SELECT GROUP_CONCAT(a) FROM t", "SELECT LISTAGG(a, ',') FROM t"),
            ("duckdb", "SELECT LISTAGG(a) FROM t", "SELECT LISTAGG(a, ',') FROM t"),
        ]
        for src, q, expected in cases:
            with self.subTest(src=src, q=q):
                self.assertEqual(sqlglot.transpile(q, read=src, write="snowflake")[0], expected)

        # Dialects whose 1-arg LISTAGG defaults to '' must preserve '' in Snowflake
        for src, q, expected in (
            ("snowflake", "SELECT LISTAGG(a) FROM t", "SELECT LISTAGG(a, '') FROM t"),
            (
                "oracle",
                "SELECT LISTAGG(a) WITHIN GROUP (ORDER BY a) FROM t",
                "SELECT LISTAGG(a, '') WITHIN GROUP (ORDER BY a) FROM t",
            ),
            (
                "redshift",
                "SELECT LISTAGG(a) WITHIN GROUP (ORDER BY a) FROM t",
                "SELECT LISTAGG(a, '') WITHIN GROUP (ORDER BY a) FROM t",
            ),
            ("spark", "SELECT LISTAGG(a) FROM t", "SELECT LISTAGG(a, '') FROM t"),
        ):
            with self.subTest(src=src, q=q):
                self.assertEqual(sqlglot.transpile(q, read=src, write="snowflake")[0], expected)

    def test_default_comma_sources_emit_valid_two_arg_array_join_in_presto(self):
        # Presto ARRAY_JOIN(arr, delimiter) requires 2 arguments; omitting ',' produced
        # invalid 1-arg ARRAY_JOIN(ARRAY_AGG(a)).
        cases = [
            (
                "mysql",
                "SELECT GROUP_CONCAT(a) FROM t",
                "SELECT ARRAY_JOIN(ARRAY_AGG(a), ',') FROM t",
            ),
            (
                "mysql",
                "SELECT GROUP_CONCAT(DISTINCT a) FROM t",
                "SELECT ARRAY_JOIN(ARRAY_AGG(DISTINCT a), ',') FROM t",
            ),
            (
                "mysql",
                "SELECT GROUP_CONCAT(DISTINCT a ORDER BY b DESC) FROM t",
                "SELECT ARRAY_JOIN(ARRAY_AGG(DISTINCT a ORDER BY b DESC), ',') FROM t",
            ),
            (
                "sqlite",
                "SELECT GROUP_CONCAT(a) FROM t",
                "SELECT ARRAY_JOIN(ARRAY_AGG(a), ',') FROM t",
            ),
            (
                "bigquery",
                "SELECT STRING_AGG(a) FROM t",
                "SELECT ARRAY_JOIN(ARRAY_AGG(a), ',') FROM t",
            ),
            (
                "duckdb",
                "SELECT STRING_AGG(a) FROM t",
                "SELECT ARRAY_JOIN(ARRAY_AGG(a), ',') FROM t",
            ),
            (
                "snowflake",
                "SELECT LISTAGG(a) FROM t",
                "SELECT ARRAY_JOIN(ARRAY_AGG(a), '') FROM t",
            ),
            (
                "oracle",
                "SELECT LISTAGG(a) WITHIN GROUP (ORDER BY a) FROM t",
                "SELECT ARRAY_JOIN(ARRAY_AGG(a ORDER BY a), '') FROM t",
            ),
        ]
        for src, q, expected in cases:
            with self.subTest(src=src, q=q):
                self.assertEqual(
                    sqlglot.transpile(
                        q, read=src, write="presto", unsupported_level=ErrorLevel.RAISE
                    )[0],
                    expected,
                )

        # LIMIT still warns and preserves default ',' separator in both Snowflake and Presto
        self.assertEqual(
            sqlglot.transpile(
                "SELECT STRING_AGG(a ORDER BY b LIMIT 2) FROM t",
                read="bigquery",
                write="snowflake",
                unsupported_level=ErrorLevel.IGNORE,
            )[0],
            "SELECT LISTAGG(a, ',') WITHIN GROUP (ORDER BY b NULLS FIRST) FROM t",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT STRING_AGG(a ORDER BY b LIMIT 2) FROM t",
                read="bigquery",
                write="presto",
                unsupported_level=ErrorLevel.IGNORE,
            )[0],
            "SELECT ARRAY_JOIN(ARRAY_AGG(a ORDER BY b NULLS FIRST), ',') FROM t",
        )

    def test_copy_false_non_mutation_and_idempotence(self):
        for src, q in (
            ("mysql", "SELECT GROUP_CONCAT(a) FROM t"),
            ("mysql", "SELECT GROUP_CONCAT(DISTINCT a ORDER BY b DESC) FROM t"),
            ("bigquery", "SELECT STRING_AGG(a ORDER BY b LIMIT 2) FROM t"),
        ):
            for tgt in ("snowflake", "presto"):
                with self.subTest(src=src, tgt=tgt, q=q):
                    ast = sqlglot.parse_one(q, read=src)
                    before_repr = repr(ast)
                    before_parents = [(id(n), id(n.parent)) for n in ast.walk()]
                    out1 = ast.sql(tgt, copy=False, unsupported_level=ErrorLevel.IGNORE)
                    out2 = ast.sql(tgt, copy=False, unsupported_level=ErrorLevel.IGNORE)
                    self.assertEqual(out1, out2)
                    self.assertEqual(repr(ast), before_repr)
                    self.assertEqual([(id(n), id(n.parent)) for n in ast.walk()], before_parents)


if __name__ == "__main__":
    unittest.main()
