import unittest

import sqlglot
from sqlglot import exp
from sqlglot.errors import ErrorLevel, UnsupportedError


class TestRegressionsStr1dRedshiftSingleStoreBigQueryExasolRegexp(unittest.TestCase):
    def test_redshift_regexp_extract_positional_and_flags(self) -> None:
        # Previously: DuckDB REGEXP_EXTRACT(s, 'a(b)c') -> REGEXP_SUBSTR(s, 'a(b)c', 0) (position=0 crash!)
        self.assertEqual(
            sqlglot.transpile(
                "SELECT REGEXP_EXTRACT(s, 'a(b)c')",
                read="duckdb",
                write="redshift",
                unsupported_level=ErrorLevel.RAISE,
            )[0],
            "SELECT REGEXP_SUBSTR(s, 'a(b)c')",
        )
        # Previously: DuckDB group=1 -> REGEXP_SUBSTR(s, 'a(b)c', 1) (position=1 whole match, silent wrong result!)
        self.assertEqual(
            sqlglot.transpile(
                "SELECT REGEXP_EXTRACT(s, 'a(b)c', 1)",
                read="duckdb",
                write="redshift",
                unsupported_level=ErrorLevel.RAISE,
            )[0],
            "SELECT REGEXP_SUBSTR(s, 'a(b)c', 1, 1, 'e')",
        )
        # Previously: DuckDB group=1, flags='i' -> REGEXP_SUBSTR(s, 'a(b)c', 1, 'i') ('i' in occurrence crash!)
        self.assertEqual(
            sqlglot.transpile(
                "SELECT REGEXP_EXTRACT(s, 'a(b)c', 1, 'i')",
                read="duckdb",
                write="redshift",
                unsupported_level=ErrorLevel.RAISE,
            )[0],
            "SELECT REGEXP_SUBSTR(s, 'a(b)c', 1, 1, 'ie')",
        )
        # Oracle NULL match_param + subexpr=1 -> Redshift 'e'
        self.assertEqual(
            sqlglot.transpile(
                "SELECT REGEXP_SUBSTR(s, 'a(b)c', 2, 3, NULL, 1)",
                read="oracle",
                write="redshift",
                unsupported_level=ErrorLevel.RAISE,
            )[0],
            "SELECT REGEXP_SUBSTR(s, 'a(b)c', 2, 3, 'e')",
        )
        # Snowflake explicit group=0 with 'e' flag MUST strip 'e' so Redshift extracts whole match
        self.assertEqual(
            sqlglot.transpile(
                "SELECT REGEXP_SUBSTR(s, 'a(b)c', 1, 1, 'e', 0)",
                read="snowflake",
                write="redshift",
                unsupported_level=ErrorLevel.RAISE,
            )[0],
            "SELECT REGEXP_SUBSTR(s, 'a(b)c', 1, 1)",
        )
        # Redshift native 'e' and 'p' round-trip cleanly
        for sql in (
            "SELECT REGEXP_SUBSTR(s, 'a(b)c', 1, 1, 'e')",
            "SELECT REGEXP_SUBSTR(s, 'a(b)c', 1, 1, 'ip')",
            "SELECT REGEXP_SUBSTR(s, 'a(b)c', 2)",
        ):
            self.assertEqual(
                sqlglot.transpile(
                    sql, read="redshift", write="redshift", unsupported_level=ErrorLevel.RAISE
                )[0],
                sql,
            )
        # Group >= 2 or unsupported flags ('m', 's', 'x') must warn/raise and never emit 6 args
        with self.assertRaises(UnsupportedError):
            sqlglot.transpile(
                "SELECT REGEXP_SUBSTR(s, 'a(b)c', 1, 1, 'i', 2)",
                read="snowflake",
                write="redshift",
                unsupported_level=ErrorLevel.RAISE,
            )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT REGEXP_SUBSTR(s, 'a(b)c', 1, 1, 'i', 2)",
                read="snowflake",
                write="redshift",
                unsupported_level=ErrorLevel.IGNORE,
            )[0],
            "SELECT REGEXP_SUBSTR(s, 'a(b)c', 1, 1, 'i')",
        )
        with self.assertRaises(UnsupportedError):
            sqlglot.transpile(
                "SELECT REGEXP_EXTRACT(s, 'a.b', 0, 's')",
                read="duckdb",
                write="redshift",
                unsupported_level=ErrorLevel.RAISE,
            )
        # Parenthesized group (0) and (1)
        self.assertEqual(
            sqlglot.transpile(
                "SELECT REGEXP_EXTRACT(s, 'a(b)c', (1))",
                read="duckdb",
                write="redshift",
                unsupported_level=ErrorLevel.RAISE,
            )[0],
            "SELECT REGEXP_SUBSTR(s, 'a(b)c', 1, 1, 'e')",
        )

    def test_singlestore_regexp_extract_positional_and_flags(self) -> None:
        # Previously: DuckDB group=0, flags='i' -> REGEXP_SUBSTR(s, 'a(b)c', 'i') ('i' in position crash!)
        self.assertEqual(
            sqlglot.transpile(
                "SELECT REGEXP_EXTRACT(s, 'a(b)c', 0, 'i')",
                read="duckdb",
                write="singlestore",
                unsupported_level=ErrorLevel.RAISE,
            )[0],
            "SELECT REGEXP_SUBSTR(s, 'a(b)c', 1, 1, 'i')",
        )
        # Previously: DuckDB whole-match group=0 emitted spurious warning
        self.assertEqual(
            sqlglot.transpile(
                "SELECT REGEXP_EXTRACT(s, 'a(b)c')",
                read="duckdb",
                write="singlestore",
                unsupported_level=ErrorLevel.RAISE,
            )[0],
            "SELECT REGEXP_SUBSTR(s, 'a(b)c')",
        )
        # Non-zero capture group or unsupported flags ('m', 's', 'p') must warn/raise
        with self.assertRaises(UnsupportedError):
            sqlglot.transpile(
                "SELECT REGEXP_EXTRACT(s, 'a(b)c', 1)",
                read="duckdb",
                write="singlestore",
                unsupported_level=ErrorLevel.RAISE,
            )
        with self.assertRaises(UnsupportedError):
            sqlglot.transpile(
                "SELECT REGEXP_SUBSTR(s, 'a(b)c', 1, 1, 'e')",
                read="redshift",
                write="singlestore",
                unsupported_level=ErrorLevel.RAISE,
            )
        with self.assertRaises(UnsupportedError):
            sqlglot.transpile(
                "SELECT REGEXP_SUBSTR(s, 'a.b', 1, 1, 'n')",
                read="mysql",
                write="singlestore",
                unsupported_level=ErrorLevel.RAISE,
            )
        # 'e' on 0-group pattern (even parenthesized) is whole match -> no warning
        self.assertEqual(
            sqlglot.transpile(
                "SELECT REGEXP_SUBSTR(s, ('a[0-9]'), 1, 1, 'e')",
                read="redshift",
                write="singlestore",
                unsupported_level=ErrorLevel.RAISE,
            )[0],
            "SELECT REGEXP_SUBSTR(s, ('a[0-9]'), 1, 1)",
        )

    def test_bigquery_and_exasol_regexp_extract_positional_and_warnings(self) -> None:
        # Occurrence without position MUST pad position=1 across all 4 dialects (not pass occurrence as position!)
        prog = exp.RegexpExtract(
            this=exp.column("s"),
            expression=exp.Literal.string("a"),
            occurrence=exp.Literal.number(2),
        )
        for target, expected in (
            ("redshift", "REGEXP_SUBSTR(s, 'a', 1, 2)"),
            ("singlestore", "REGEXP_SUBSTR(s, 'a', 1, 2)"),
            ("bigquery", "REGEXP_EXTRACT(s, 'a', 1, 2)"),
            ("exasol", "REGEXP_SUBSTR(s, 'a', 1, 2)"),
        ):
            before = repr(prog)
            self.assertEqual(prog.sql(dialect=target, copy=False), expected)
            self.assertEqual(repr(prog), before)

        # BigQuery: compatible group=1 (1-group pattern) and group=0 (0-group pattern) succeed cleanly
        self.assertEqual(
            sqlglot.transpile(
                "SELECT REGEXP_EXTRACT(s, 'a(b)c', 1)",
                read="duckdb",
                write="bigquery",
                unsupported_level=ErrorLevel.RAISE,
            )[0],
            "SELECT REGEXP_EXTRACT(s, 'a(b)c')",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT REGEXP_SUBSTR(s, 'a[0-9]', 2, 3)",
                read="oracle",
                write="bigquery",
                unsupported_level=ErrorLevel.RAISE,
            )[0],
            "SELECT REGEXP_EXTRACT(s, 'a[0-9]', 2, 3)",
        )
        # BigQuery: conflicting group=0 (incl. omitted group=None from Redshift/SingleStore/Exasol),
        # >1 capturing group, group=2, or flags='i' must warn
        for src, sql in (
            ("oracle", "SELECT REGEXP_SUBSTR(s, 'a(b)c')"),
            ("redshift", "SELECT REGEXP_SUBSTR(s, 'a(b)c')"),
            ("singlestore", "SELECT REGEXP_SUBSTR(s, 'a(b)c')"),
            ("exasol", "SELECT REGEXP_SUBSTR(s, 'a(b)c')"),
            ("redshift", "SELECT REGEXP_SUBSTR(s, '(a)(b)')"),
            ("snowflake", "SELECT REGEXP_SUBSTR(s, '(a)(b)', 1, 1, 'c', 2)"),
            ("duckdb", "SELECT REGEXP_EXTRACT(s, 'a(b)c', 1, 'i')"),
            ("duckdb", "SELECT REGEXP_EXTRACT(s, 'a[0-9]', 1)"),
        ):
            with self.assertRaises(UnsupportedError):
                sqlglot.transpile(
                    sql, read=src, write="bigquery", unsupported_level=ErrorLevel.RAISE
                )

        # BigQuery parenthesized 1-group pattern preserves group=1 (round-trip clean & DuckDB group=1)
        self.assertEqual(
            sqlglot.transpile(
                "SELECT REGEXP_EXTRACT(s, ('a(b)c'))",
                read="bigquery",
                write="bigquery",
                unsupported_level=ErrorLevel.RAISE,
            )[0],
            "SELECT REGEXP_EXTRACT(s, ('a(b)c'))",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT REGEXP_EXTRACT(s, ('a(b)c'))",
                read="bigquery",
                write="duckdb",
                unsupported_level=ErrorLevel.RAISE,
            )[0],
            "SELECT ARRAY_EXTRACT(REGEXP_EXTRACT_ALL(s, ('a(b)c'), 1), 1)",
        )

        # Exasol: previously emitted REGEXP_SUBSTR(s, 'a(b)c', 0) and 6-arg REGEXP_SUBSTR(...)!
        self.assertEqual(
            sqlglot.transpile(
                "SELECT REGEXP_EXTRACT(s, 'a(b)c')",
                read="duckdb",
                write="exasol",
                unsupported_level=ErrorLevel.RAISE,
            )[0],
            "SELECT REGEXP_SUBSTR(s, 'a(b)c')",
        )
        with self.assertRaises(UnsupportedError):
            sqlglot.transpile(
                "SELECT REGEXP_SUBSTR(s, 'a(b)c', 1, 1, 'i', 2)",
                read="snowflake",
                write="exasol",
                unsupported_level=ErrorLevel.RAISE,
            )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT REGEXP_SUBSTR(s, 'a(b)c', 2, 3, 'i', 2)",
                read="snowflake",
                write="exasol",
                unsupported_level=ErrorLevel.IGNORE,
            )[0],
            "SELECT REGEXP_SUBSTR(s, 'a(b)c', 2, 3)",
        )

        # Malformed 0/1-arg AST renders safely across all 4 dialects without fabricating args
        malformed = exp.RegexpExtract(this=exp.column("s"))
        for target, expected in (
            ("redshift", "REGEXP_SUBSTR(s)"),
            ("singlestore", "REGEXP_SUBSTR(s)"),
            ("bigquery", "REGEXP_EXTRACT(s)"),
            ("exasol", "REGEXP_SUBSTR(s)"),
        ):
            self.assertEqual(malformed.sql(target), expected)


if __name__ == "__main__":
    unittest.main()
