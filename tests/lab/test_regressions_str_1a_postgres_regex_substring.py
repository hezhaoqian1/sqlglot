from __future__ import annotations

import unittest

import duckdb

import sqlglot
from sqlglot import exp
from sqlglot.errors import ErrorLevel, ParseError


class TestRegressionsStr1aPostgresRegexSubstring(unittest.TestCase):
    def setUp(self) -> None:
        self.duck = duckdb.connect()

    def tearDown(self) -> None:
        self.duck.close()

    def test_1_postgres_substring_from_pattern_live_duckdb_and_cross_dialect(self) -> None:
        # Postgres POSIX regex SUBSTRING(str FROM pattern) previously parsed as exp.Substring,
        # crashing DuckDB with `Conversion Error: Could not convert string '...' to INT64`.
        cases = (
            ("SELECT SUBSTRING('Thomas' FROM '...$')", "mas"),
            ("SELECT SUBSTRING('abc123def' FROM '[0-9]+')", "123"),
            ("SELECT SUBSTRING('abc123def' FROM 'abc([0-9]+)')", "123"),
            ("SELECT SUBSTRING('abc123def' FROM '([a-z]+)([0-9]+)')", "abc"),
            ("SELECT SUBSTRING('abc123def' FROM '(?:abc)([0-9]+)')", "123"),
            ("SELECT SUBSTRING('abc123def', 'abc([0-9]+)')", "123"),
            ("SELECT SUBSTRING('abc123def' FROM ('abc([0-9]+)'))", "123"),
            ("SELECT SUBSTRING('xyz' FROM '[0-9]+')", None),
            ("SELECT SUBSTRING('b' FROM '(a)?b')", None),
            ("SELECT SUBSTRING('' FROM '.*')", ""),
            (r"SELECT SUBSTRING('abc123' FROM E'\\d+')", "123"),
            (r"SELECT SUBSTRING('abc123' FROM E'abc(\\d+)')", "123"),
            (r"SELECT SUBSTRING('(abc)' FROM E'\\(abc\\)')", "(abc)"),
        )
        for pg_sql, expected in cases:
            with self.subTest(pg_sql=pg_sql):
                tree = sqlglot.parse_one(pg_sql, read="postgres")
                self.assertIsInstance(tree.expressions[0], exp.RegexpExtract)
                duck_sql = tree.sql("duckdb")
                self.assertEqual(self.duck.execute(duck_sql).fetchone()[0], expected, duck_sql)

        # Round-trip in Postgres (incl. E'...' ByteString and column named `similar`) & cross-dialect
        self.assertEqual(
            sqlglot.transpile(
                "SELECT SUBSTRING('Thomas' FROM '...$')", read="postgres", write="postgres"
            )[0],
            "SELECT SUBSTRING('Thomas' FROM '...$')",
        )
        self.assertEqual(
            sqlglot.transpile(
                r"SELECT SUBSTRING('abc123' FROM E'\\d+')", read="postgres", write="postgres"
            )[0],
            r"SELECT SUBSTRING('abc123' FROM e'\\d+')",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT SUBSTRING(similar FROM '[0-9]+') FROM t", read="postgres", write="duckdb"
            )[0],
            "SELECT ARRAY_EXTRACT(REGEXP_EXTRACT_ALL(\"similar\", '[0-9]+'), 1) FROM t",
        )
        # Postgres-specific POSIX ARE regexes that Python `re` cannot compile stay exp.Substring
        # so PG round-trip never downgrades them to 2-arg REGEXP_SUBSTR (which changes group/PG<15)
        for are_sql in (
            "SELECT SUBSTRING('abc123' FROM '(?c)abc([0-9]+)')",
            r"SELECT SUBSTRING('abc123' FROM '\m([0-9]+)\M')",
            r"SELECT SUBSTRING('abc123' FROM '\y([0-9]+)\y')",
            "SELECT SUBSTRING('abc123' FROM '[invalid')",
        ):
            with self.subTest(are_sql=are_sql):
                tree = sqlglot.parse_one(are_sql, read="postgres")
                self.assertIsInstance(tree.expressions[0], exp.Substring)
                self.assertEqual(tree.sql("postgres"), are_sql)
        self.assertEqual(
            sqlglot.transpile(
                "SELECT SUBSTRING('Thomas' FROM '...$')", read="postgres", write="spark"
            )[0],
            "SELECT REGEXP_EXTRACT('Thomas', '...$', 0)",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT SUBSTRING('abc123def' FROM 'abc([0-9]+)')",
                read="postgres",
                write="bigquery",
            )[0],
            "SELECT REGEXP_EXTRACT('abc123def', 'abc([0-9]+)')",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT SUBSTRING('abc123def' FROM 'abc([0-9]+)')",
                read="postgres",
                write="snowflake",
            )[0],
            "SELECT REGEXP_SUBSTR('abc123def', 'abc([0-9]+)', 1, 1, 'c', 1)",
        )

        # Positional SUBSTRING and SUBSTR remain exp.Substring
        for pos_sql in (
            "SELECT SUBSTRING('abcdef' FROM 2 FOR 3)",
            "SELECT SUBSTRING('abcdef' FROM 2)",
            "SELECT SUBSTRING('abcdef', 2, 3)",
            "SELECT SUBSTR('abcdef', 2, 3)",
        ):
            with self.subTest(pos_sql=pos_sql):
                self.assertIsInstance(
                    sqlglot.parse_one(pos_sql, read="postgres").expressions[0], exp.Substring
                )

    def test_2_postgres_substring_similar_escape_parses_cleanly(self) -> None:
        # SQL:2003 SUBSTRING(str SIMILAR pattern ESCAPE esc) previously crashed with ParseError
        tree = sqlglot.parse_one(
            "SELECT SUBSTRING('Thomas' SIMILAR '%#\"o_a#\"_' ESCAPE '#')", read="postgres"
        )
        self.assertIsInstance(tree.expressions[0], exp.Substring)
        self.assertEqual(
            tree.sql("postgres"), "SELECT SUBSTRING('Thomas' FROM '%#\"o_a#\"_' FOR '#')"
        )
        # SUBSTRING(... SIMILAR pat) even without ESCAPE stays exp.Substring (not POSIX regex)
        sim_no_esc = sqlglot.parse_one(
            "SELECT SUBSTRING('Thomas' SIMILAR '%o_a%')", read="postgres"
        )
        self.assertIsInstance(sim_no_esc.expressions[0], exp.Substring)
        # Ensure SIMILAR TO predicate is unaffected
        pred = sqlglot.parse_one("SELECT 'abc' SIMILAR TO 'a%'", read="postgres")
        self.assertIsInstance(pred.expressions[0], exp.SimilarTo)

    def test_3_postgres_regexp_substr_parse_and_live_duckdb(self) -> None:
        # Postgres 15+ REGEXP_SUBSTR(str, pat [, start [, N [, flags [, subexpr]]]])
        cases = (
            ("SELECT REGEXP_SUBSTR('abc123def', '[0-9]+')", "123"),
            ("SELECT REGEXP_SUBSTR('abc123def', 'abc([0-9]+)')", "abc123"),
            ("SELECT REGEXP_SUBSTR('abc123def', 'abc([0-9]+)', 1, 1, '', 1)", "123"),
            ("SELECT REGEXP_SUBSTR('a1b2c3', '[0-9]', 1, 2)", "2"),
            ("SELECT REGEXP_SUBSTR('a1b2c3', '[0-9]', 3, 1)", "2"),
            ("SELECT REGEXP_SUBSTR('ABC123', 'abc([0-9]+)', 1, 1, 'i', 1)", "123"),
            ("SELECT REGEXP_SUBSTR('xyz', '[0-9]+')", None),
            ("SELECT REGEXP_SUBSTR('abc', '[a-z]', 10)", None),
        )
        for pg_sql, expected in cases:
            with self.subTest(pg_sql=pg_sql):
                tree = sqlglot.parse_one(pg_sql, read="postgres")
                self.assertIsInstance(tree.expressions[0], exp.RegexpExtract)
                duck_sql = tree.sql("duckdb")
                self.assertEqual(self.duck.execute(duck_sql).fetchone()[0], expected, duck_sql)

        # Whole-match REGEXP_SUBSTR on pattern with capture group must NOT downgrade to SUBSTRING
        self.assertEqual(
            sqlglot.transpile(
                "SELECT REGEXP_SUBSTR('abc123def', 'abc([0-9]+)')",
                read="postgres",
                write="postgres",
            )[0],
            "SELECT REGEXP_SUBSTR('abc123def', 'abc([0-9]+)')",
        )

    def test_4_cross_dialect_regexp_extract_to_postgres_and_safety(self) -> None:
        # Previously emitted non-existent Postgres function `REGEXP_EXTRACT(...)`
        cases = (
            (
                "bigquery",
                "SELECT REGEXP_EXTRACT('abc123', '[0-9]+')",
                "SELECT SUBSTRING('abc123' FROM '[0-9]+')",
            ),
            (
                "bigquery",
                "SELECT REGEXP_EXTRACT('abc123', 'abc([0-9]+)')",
                "SELECT SUBSTRING('abc123' FROM 'abc([0-9]+)')",
            ),
            (
                "snowflake",
                "SELECT REGEXP_SUBSTR('abc123', 'abc([0-9]+)')",
                "SELECT REGEXP_SUBSTR('abc123', 'abc([0-9]+)')",
            ),
            (
                "snowflake",
                "SELECT REGEXP_SUBSTR('AB', '(a)(b)', 1, 1, 'i', 2)",
                "SELECT REGEXP_SUBSTR('AB', '(a)(b)', 1, 1, 'i', 2)",
            ),
            (
                "snowflake",
                "SELECT REGEXP_SUBSTR('abc123', 'abc([0-9]+)', 1, 1, 'e', 1)",
                "SELECT REGEXP_SUBSTR('abc123', 'abc([0-9]+)', 1, 1, '', 1)",
            ),
            (
                "redshift",
                "SELECT REGEXP_SUBSTR('abc123', 'abc([0-9]+)', 1, 1, 'e')",
                "SELECT REGEXP_SUBSTR('abc123', 'abc([0-9]+)', 1, 1, '', 1)",
            ),
            (
                "spark",
                "SELECT REGEXP_EXTRACT(col, pat, 2)",
                "SELECT REGEXP_SUBSTR(col, pat, 1, 1, '', 2)",
            ),
            (
                "duckdb",
                "SELECT REGEXP_EXTRACT(col, pat)",
                "SELECT REGEXP_SUBSTR(col, pat)",
            ),
        )
        for src, sql, expected in cases:
            with self.subTest(src=src, sql=sql):
                self.assertEqual(sqlglot.transpile(sql, read=src, write="postgres")[0], expected)

        # Redshift keeps its own TRANSFORMS[exp.RegexpExtract] -> REGEXP_SUBSTR AND does not
        # inherit Postgres's regex SUBSTRING conversion (which would emit invalid REGEXP_SUBSTR(..., 0))
        self.assertEqual(
            sqlglot.transpile(
                "SELECT REGEXP_SUBSTR(abc, 'pattern(group)', 2) FROM t",
                read="redshift",
                write="redshift",
            )[0],
            "SELECT REGEXP_SUBSTR(abc, 'pattern(group)', 2) FROM t",
        )
        self.assertIsInstance(
            sqlglot.parse_one(
                "SELECT SUBSTRING('Thomas' FROM '...$')", read="redshift"
            ).expressions[0],
            exp.Substring,
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT SUBSTRING('Thomas' FROM '...$')", read="redshift", write="redshift"
            )[0],
            "SELECT SUBSTRING('Thomas' FROM '...$')",
        )

        # copy=False AST non-mutation check
        tree = sqlglot.parse_one("SELECT REGEXP_EXTRACT('abc123', 'abc([0-9]+)')", read="bigquery")
        before = repr(tree)
        self.assertEqual(
            tree.sql("postgres", copy=False), "SELECT SUBSTRING('abc123' FROM 'abc([0-9]+)')"
        )
        self.assertEqual(
            tree.sql("postgres", copy=False), "SELECT SUBSTRING('abc123' FROM 'abc([0-9]+)')"
        )
        self.assertEqual(repr(tree), before)

        # Malformed 0/1-arg REGEXP_SUBSTR raises under RAISE and does not crash under IGNORE
        for bad in ("SELECT REGEXP_SUBSTR()", "SELECT REGEXP_SUBSTR('abc')"):
            with self.subTest(bad=bad):
                with self.assertRaises(ParseError):
                    sqlglot.parse_one(bad, read="postgres", error_level=ErrorLevel.RAISE)
                ignored = sqlglot.parse_one(bad, read="postgres", error_level=ErrorLevel.IGNORE)
                self.assertIsInstance(ignored.sql("postgres"), str)


if __name__ == "__main__":
    unittest.main()
