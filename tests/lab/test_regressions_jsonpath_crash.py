from __future__ import annotations

import random
import unittest

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError, TokenError
from sqlglot.jsonpath import parse as parse_json_path


class TestJSONPathCrashRegressions(unittest.TestCase):
    """Tier 2 crash regressions for sqlglot/jsonpath.py (EOF IndexError & adjacent nested brackets)."""

    def test_eof_filter_and_script_raise_parse_error_never_index_error(self) -> None:
        eof_paths: tuple[str, ...] = (
            "$[?",
            "$[(",
            "[?",
            "[(",
            "$[1:?",
            "$[1:(",
            "$[?[?",
            "$[?[(",
            "..[?",
            "..[(",
            "[:?",
            "[:(",
            "$[?(@.a == 1)",
            "$[(@.length - 1)",
            "$[?[0][1]",
        )
        for path in eof_paths:
            with self.subTest(path=path):
                with self.assertRaises(ParseError):
                    parse_json_path(path)

    def test_full_sql_json_extract_and_arrow_resilience(self) -> None:
        sql_templates: tuple[str, ...] = (
            "SELECT JSON_EXTRACT(x, '$[?')",
            "SELECT JSON_EXTRACT(x, '$[(')",
            "SELECT x -> '$[?'",
            "SELECT x -> '$[('",
        )
        dialects: tuple[str, ...] = (
            "duckdb",
            "postgres",
            "mysql",
            "sqlite",
            "snowflake",
            "bigquery",
        )
        for dialect in dialects:
            for sql in sql_templates:
                with self.subTest(dialect=dialect, sql=sql):
                    # Must never leak IndexError through Dialect.to_json_path()!
                    tree = sqlglot.parse_one(sql, read=dialect)
                    self.assertIsInstance(tree, exp.Select)
                    self.assertTrue(tree.sql(dialect=dialect))

    def test_adjacent_nested_brackets_preserved_and_roundtrip(self) -> None:
        cases: tuple[tuple[str, type[exp.JSONPathPart], str], ...] = (
            ("$[?[0][1]]", exp.JSONPathFilter, "[0][1]"),
            ("$[?(@.a[0][1] == 2)]", exp.JSONPathFilter, "(@.a[0][1] == 2)"),
            ("$[(@.x[0][1])]", exp.JSONPathScript, "@.x[0][1])"),
            ("$[?[0][1][2]]", exp.JSONPathFilter, "[0][1][2]"),
        )
        for path, inner_cls, expected_this in cases:
            with self.subTest(path=path):
                parsed = parse_json_path(path)
                self.assertIsInstance(parsed, exp.JSONPath)
                self.assertEqual(len(parsed.expressions), 2)
                selector = parsed.expressions[1]
                self.assertIsInstance(selector, exp.JSONPathSelector)
                self.assertIsInstance(selector.this, inner_cls)
                self.assertEqual(selector.this.this, expected_this)
                self.assertEqual(parsed.sql(), f"'{path}'")

    def test_positive_controls_preserved_identically(self) -> None:
        cases: tuple[tuple[str, type[exp.JSONPathPart], str], ...] = (
            ("$[?]", exp.JSONPathFilter, ""),
            ("$[(]", exp.JSONPathScript, ""),
            ("$[?(@.a == 1)]", exp.JSONPathFilter, "(@.a == 1)"),
            ("$[?(@.a[0] == 1)]", exp.JSONPathFilter, "(@.a[0] == 1)"),
            ("$[(@.length - 1)]", exp.JSONPathScript, "@.length - 1)"),
            ("$[?(@.a == ']')]", exp.JSONPathFilter, "(@.a == ']')"),
        )
        for path, inner_cls, expected_this in cases:
            with self.subTest(path=path):
                parsed = parse_json_path(path)
                self.assertIsInstance(parsed, exp.JSONPath)
                self.assertEqual(len(parsed.expressions), 2)
                selector = parsed.expressions[1]
                self.assertIsInstance(selector, exp.JSONPathSelector)
                self.assertIsInstance(selector.this, inner_cls)
                self.assertEqual(selector.this.this, expected_this)
                self.assertEqual(parse_json_path(path), parsed)
                if "'" not in path:
                    self.assertEqual(parsed.sql(), f"'{path}'")

    def test_seeded_malformed_jsonpath_fuzz_never_crashes(self) -> None:
        rng = random.Random(2026)
        alphabet: tuple[str, ...] = (
            "$",
            ".",
            "..",
            "[",
            "]",
            "(",
            ")",
            "?",
            ":",
            ",",
            "*",
            "@",
            "'a'",
            "0",
            "1",
            "==",
            " ",
        )
        dialects: tuple[str, ...] = ("", "bigquery", "postgres", "mysql")

        for idx in range(600):
            length = rng.randint(0, 12)
            path = "".join(rng.choice(alphabet) for _ in range(length))
            dialect = dialects[idx % len(dialects)]
            try:
                parsed = parse_json_path(path, dialect=dialect)
            except (ParseError, TokenError):
                continue
            except Exception as exc:
                self.fail(
                    f"JSONPath parser crashed with {type(exc).__name__} on dialect={dialect!r}, "
                    f"path={path!r}: {exc}"
                )
            self.assertIsInstance(parsed, exp.JSONPath)


if __name__ == "__main__":
    unittest.main()
