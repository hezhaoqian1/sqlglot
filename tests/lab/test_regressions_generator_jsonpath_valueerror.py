from __future__ import annotations

import unittest

import sqlglot
from sqlglot import Dialect, Dialects, exp
from sqlglot.errors import ErrorLevel, UnsupportedError
from sqlglot.jsonpath import parse as parse_json_path

ALL_DIALECTS: tuple[str, ...] = tuple(d.value for d in Dialects)

JSON_PATHS: tuple[str, ...] = (
    "$..a",
    "$..*",
    "$[?(@.a)]",
    "$[0,1]",
    "$[*]",
    "$[(@.length - 1)]",
)

RESTRICTED_DIALECTS: tuple[str, ...] = (
    "postgres",
    "bigquery",
    "clickhouse",
    "snowflake",
    "sqlite",
    "spark",
    "tsql",
    "hive",
    "databricks",
    "redshift",
    "duckdb",
    "trino",
)

RECURSIVE_SUPPORTED_DIALECTS: tuple[str, ...] = (
    "",
    "mysql",
    "oracle",
    "presto",
    "doris",
    "starrocks",
)


class TestGeneratorJSONPathValueErrorRegressions(unittest.TestCase):
    """Tier 2 crash regressions for Generator unhandled ValueError on unsupported JSONPathPart."""

    def test_all_dialects_all_jsonpath_parts_never_raise_value_error(self) -> None:
        # Full 33-dialect x 6-JSONPathPart sweep via both SELECT JSON_EXTRACT(...) and parse_json_path().
        for path in JSON_PATHS:
            extract_expr = sqlglot.parse_one(
                f"SELECT JSON_EXTRACT(x, '{path}')",
                error_level=ErrorLevel.RAISE,
            )
            path_expr = parse_json_path(path)
            for dialect in ALL_DIALECTS:
                with self.subTest(dialect=dialect or "sqlglot", path=path):
                    # Must never raise ValueError (default ErrorLevel warns cleanly).
                    out_extract = extract_expr.sql(dialect=dialect)
                    out_path = path_expr.sql(dialect=dialect)
                    self.assertIsInstance(out_extract, str)
                    self.assertIsInstance(out_path, str)

    def test_restricted_dialects_raise_unsupported_error_never_value_error(self) -> None:
        restricted_cases: tuple[tuple[str, str], ...] = (
            ("$..a", "JSONPathRecursive"),
            ("$[?(@.a)]", "JSONPathSelector"),
            ("$[0,1]", "JSONPathUnion"),
        )
        for dialect in RESTRICTED_DIALECTS:
            for path, part_name in restricted_cases:
                with self.subTest(dialect=dialect, path=path):
                    path_expr = parse_json_path(path)
                    with self.assertRaises(UnsupportedError) as ctx:
                        path_expr.sql(dialect=dialect, unsupported_level=ErrorLevel.RAISE)
                    self.assertIn("Unsupported JSONPathPart type", str(ctx.exception))
                    self.assertIn(part_name, str(ctx.exception))

            # Direct Generator.sql() call on a bare JSONPathPart also raises UnsupportedError.
            with self.subTest(dialect=dialect, case="direct_generator_sql"):
                with self.assertRaises(UnsupportedError) as ctx:
                    exp.JSONPathRecursive(this="a").sql(
                        dialect=dialect, unsupported_level=ErrorLevel.RAISE
                    )
                self.assertIn("Unsupported JSONPathPart type JSONPathRecursive", str(ctx.exception))

    def test_positive_controls_supported_dialects_emit_cleanly(self) -> None:
        path_expr = parse_json_path("$..a")
        for dialect in RECURSIVE_SUPPORTED_DIALECTS:
            with self.subTest(dialect=dialect or "sqlglot"):
                out = path_expr.sql(dialect=dialect, unsupported_level=ErrorLevel.RAISE)
                self.assertEqual(out, "'$..a'")

    def test_non_jsonpath_unknown_expression_still_raises_value_error(self) -> None:
        # Non-JSONPathPart unknown expressions must still raise ValueError (never silently swallowed).
        gen = Dialect.get_or_raise("").generator(unsupported_level=ErrorLevel.IGNORE)
        with self.assertRaises(ValueError) as ctx:
            gen.sql(exp.Expr())
        self.assertIn("Unsupported expression type Expr", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
