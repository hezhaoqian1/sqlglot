from __future__ import annotations

import unittest

import sqlglot
from sqlglot import exp
from sqlglot.errors import ErrorLevel, ParseError


class TestParserCrashRegressions(unittest.TestCase):
    """Tier 2 crash regressions for parser.py (_kv_to_prop_eq, build_var_map, () => 1 & Snowflake)."""

    def test_kv_to_prop_eq_missing_key_slice_never_crashes(self) -> None:
        # Before fix, missing-key Slice in `{...}` crashed with:
        # AttributeError: 'NoneType' object has no attribute 'name'.
        slice_queries: tuple[str, ...] = (
            "SELECT {: 1}",
            "SELECT {:}",
            "SELECT {a: 1, : 2}",
        )
        for dialect in ("", "duckdb", "postgres"):
            for sql in slice_queries:
                with self.subTest(dialect=dialect or "sqlglot", sql=sql):
                    for strict_level in (ErrorLevel.RAISE, ErrorLevel.IMMEDIATE):
                        with self.assertRaises(ParseError):
                            sqlglot.parse_one(sql, read=dialect, error_level=strict_level)

                    for lenient_level in (ErrorLevel.IGNORE, ErrorLevel.WARN):
                        tree = sqlglot.parse_one(sql, read=dialect, error_level=lenient_level)
                        self.assertIsNotNone(tree)

        # In Snowflake, `: 1` parses as a Placeholder, while `{:}` parses as a missing-key Slice.
        for strict_level in (ErrorLevel.RAISE, ErrorLevel.IMMEDIATE):
            with self.assertRaises(ParseError):
                sqlglot.parse_one("SELECT {:}", read="snowflake", error_level=strict_level)
        for lenient_level in (ErrorLevel.IGNORE, ErrorLevel.WARN):
            tree = sqlglot.parse_one("SELECT {:}", read="snowflake", error_level=lenient_level)
            self.assertIsNotNone(tree)

    def test_build_var_map_odd_args_never_crashes(self) -> None:
        # Before fix, odd arg counts crashed build_var_map with IndexError: list index out of range.
        var_map_dialects: tuple[str, ...] = (
            "hive",
            "spark",
            "spark2",
            "databricks",
            "clickhouse",
            "starrocks",
        )
        odd_cases: tuple[tuple[str, tuple[str, ...]], ...] = (
            ("SELECT VAR_MAP('x')", ("", "doris")),
            ("SELECT MAP('a')", var_map_dialects),
            ("SELECT MAP('a', 1, 'b')", var_map_dialects),
            ("SELECT OBJECT_CONSTRUCT('a')", ("snowflake",)),
            ("SELECT OBJECT_CONSTRUCT('a', 1, 'b')", ("snowflake",)),
        )

        for sql, dialects in odd_cases:
            for dialect in dialects:
                with self.subTest(dialect=dialect or "sqlglot", sql=sql):
                    with self.assertRaises(ParseError) as ctx:
                        sqlglot.parse_one(sql, read=dialect, error_level=ErrorLevel.RAISE)
                    self.assertIn("even number of arguments", str(ctx.exception))

        # Positive controls for valid even-arg and 0-arg MAP / OBJECT_CONSTRUCT calls.
        for dialect in var_map_dialects:
            with self.subTest(positive_map_dialect=dialect):
                m2 = sqlglot.parse_one(
                    "SELECT MAP('a', 1, 'b', 2)", read=dialect, error_level=ErrorLevel.RAISE
                )
                self.assertIsInstance(m2.find(exp.VarMap), exp.VarMap)
                m0 = sqlglot.parse_one("SELECT MAP()", read=dialect, error_level=ErrorLevel.RAISE)
                self.assertIsNotNone(m0)

        sf_obj = sqlglot.parse_one(
            "SELECT OBJECT_CONSTRUCT('a', 1)", read="snowflake", error_level=ErrorLevel.RAISE
        )
        self.assertEqual(sf_obj.sql("snowflake"), "SELECT OBJECT_CONSTRUCT('a', 1)")

    def test_empty_farrow_lambda_and_snowflake_typed_lambda_never_crash(self) -> None:
        # Before fix, `SELECT F(() => 1)` crashed with IndexError on expressions[0], and
        # Snowflake TYPED_LAMBDA_ARGS could crash with AttributeError on None lambda args.
        farrow_dialects: tuple[str, ...] = ("", "snowflake", "duckdb", "postgres", "spark")
        for dialect in farrow_dialects:
            for sql in ("SELECT F(() => 1)", "SELECT () => 1"):
                with self.subTest(dialect=dialect or "sqlglot", sql=sql):
                    for strict_level in (ErrorLevel.RAISE, ErrorLevel.IMMEDIATE):
                        with self.assertRaises(ParseError):
                            sqlglot.parse_one(sql, read=dialect, error_level=strict_level)

                    for lenient_level in (ErrorLevel.IGNORE, ErrorLevel.WARN):
                        tree = sqlglot.parse_one(sql, read=dialect, error_level=lenient_level)
                        self.assertIsNotNone(tree)

        for sql in ("SELECT F(=> 1)", "SELECT F(-> 1)"):
            with self.subTest(dialect="snowflake", sql=sql):
                for strict_level in (ErrorLevel.RAISE, ErrorLevel.IMMEDIATE):
                    with self.assertRaises(ParseError):
                        sqlglot.parse_one(sql, read="snowflake", error_level=strict_level)

                for lenient_level in (ErrorLevel.IGNORE, ErrorLevel.WARN):
                    tree = sqlglot.parse_one(sql, read="snowflake", error_level=lenient_level)
                    self.assertIsNotNone(tree)

    def test_positive_controls_preserved(self) -> None:
        # 0-arg arrow lambda under lenient ErrorLevel preserves exp.Lambda without crashing.
        zero_lambda = sqlglot.parse_one("SELECT F(() -> 1)", error_level=ErrorLevel.IGNORE)
        lam = zero_lambda.find(exp.Lambda)
        self.assertIsNotNone(lam)
        if lam is not None:
            self.assertEqual(lam.this, exp.Literal.number(1))

        # Standard arrow lambdas, kwargs, typed Snowflake lambdas, and struct/dict literals.
        self.assertEqual(
            sqlglot.parse_one("SELECT F(x -> x + 1)", error_level=ErrorLevel.RAISE).sql(),
            "SELECT F(x -> x + 1)",
        )
        self.assertEqual(
            sqlglot.parse_one("SELECT F((x, y) -> x + y)", error_level=ErrorLevel.RAISE).sql(),
            "SELECT F((x, y) -> x + y)",
        )
        self.assertEqual(
            sqlglot.parse_one("SELECT F(a => 1)", error_level=ErrorLevel.RAISE).sql(),
            "SELECT F(a => 1)",
        )
        self.assertEqual(
            sqlglot.parse_one(
                "SELECT TRANSFORM(a, (x INT) -> x + 1)",
                read="snowflake",
                error_level=ErrorLevel.RAISE,
            ).sql("snowflake"),
            "SELECT TRANSFORM(a, x -> CAST(x AS INT) + 1)",
        )
        self.assertEqual(
            sqlglot.parse_one("SELECT {a: 1}", read="duckdb", error_level=ErrorLevel.RAISE).sql(
                "duckdb"
            ),
            "SELECT {'a': 1}",
        )


if __name__ == "__main__":
    unittest.main()
