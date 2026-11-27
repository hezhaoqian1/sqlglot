from __future__ import annotations

import unittest

import sqlglot
from sqlglot.errors import ErrorLevel, UnsupportedError

NULL_UNSUPPORTED_DIALECTS: tuple[str, ...] = (
    "bigquery",
    "mysql",
    "starrocks",
    "tsql",
    "fabric",
)

NAMED_WINDOW_UNSUPPORTED_DIALECTS: tuple[str, ...] = (
    "mysql",
    "starrocks",
    "tsql",
    "fabric",
)

NULL_SUPPORTED_DIALECTS: tuple[str, ...] = (
    "postgres",
    "duckdb",
    "snowflake",
    "doris",
)


class TestGeneratorOrderedCrashRegressions(unittest.TestCase):
    """Tier 2 crash regressions for Generator.ordered_sql (Filter/WithinGroup/named WINDOW)."""

    def test_filter_over_with_frame_does_not_crash(self) -> None:
        sql = (
            "SELECT SUM(x) FILTER (WHERE y > 0) OVER ("
            "ORDER BY z DESC NULLS FIRST ROWS BETWEEN 1 PRECEDING AND CURRENT ROW"
            ") FROM t"
        )
        expr = sqlglot.parse_one(sql, read="postgres", error_level=ErrorLevel.RAISE)

        for dialect in NULL_UNSUPPORTED_DIALECTS:
            with self.subTest(dialect=dialect):
                out = expr.sql(dialect=dialect)
                self.assertIn("ROWS BETWEEN 1 PRECEDING AND CURRENT ROW", out)
                self.assertNotIn("NULLS FIRST", out)

                with self.assertRaises(UnsupportedError) as ctx:
                    expr.sql(dialect=dialect, unsupported_level=ErrorLevel.RAISE)
                self.assertIn("SUM", str(ctx.exception))

        # Doris has NULL_ORDERING_SUPPORTED = True and preserves NULLS FIRST cleanly.
        doris_out = expr.sql(dialect="doris", unsupported_level=ErrorLevel.RAISE)
        self.assertIn("DESC NULLS FIRST", doris_out)

    def test_within_group_over_with_frame_does_not_crash(self) -> None:
        sql = (
            "SELECT PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY x) OVER ("
            "ORDER BY z DESC NULLS FIRST ROWS BETWEEN 1 PRECEDING AND CURRENT ROW"
            ") FROM t"
        )
        expr = sqlglot.parse_one(sql, read="postgres", error_level=ErrorLevel.RAISE)

        for dialect in NULL_UNSUPPORTED_DIALECTS:
            with self.subTest(dialect=dialect):
                out = expr.sql(dialect=dialect)
                self.assertIn("ROWS BETWEEN 1 PRECEDING AND CURRENT ROW", out)
                self.assertNotIn("NULLS FIRST", out)

                with self.assertRaises(UnsupportedError) as ctx:
                    expr.sql(dialect=dialect, unsupported_level=ErrorLevel.RAISE)
                self.assertIn("PERCENTILE_CONT", str(ctx.exception))

        doris_out = expr.sql(dialect="doris", unsupported_level=ErrorLevel.RAISE)
        self.assertIn("DESC NULLS FIRST", doris_out)

    def test_named_window_clause_with_frame_does_not_crash(self) -> None:
        sql = (
            "SELECT SUM(x) OVER w FROM t "
            "WINDOW w AS (ORDER BY z DESC NULLS FIRST ROWS BETWEEN 1 PRECEDING AND CURRENT ROW)"
        )
        expr = sqlglot.parse_one(sql, read="postgres", error_level=ErrorLevel.RAISE)

        for dialect in NAMED_WINDOW_UNSUPPORTED_DIALECTS:
            with self.subTest(dialect=dialect):
                out = expr.sql(dialect=dialect)
                self.assertIn("ROWS BETWEEN 1 PRECEDING AND CURRENT ROW", out)
                self.assertNotIn("NULLS FIRST", out)

                with self.assertRaises(UnsupportedError) as ctx:
                    expr.sql(dialect=dialect, unsupported_level=ErrorLevel.RAISE)
                self.assertIn("w", str(ctx.exception))

        # BigQuery intentionally detaches named WINDOW definitions in BigQuery.Generator.ordered_sql
        # because a WINDOW definition can be shared across functions; Doris supports NULLS FIRST.
        for dialect in ("bigquery", "doris"):
            with self.subTest(dialect=dialect):
                out = expr.sql(dialect=dialect, unsupported_level=ErrorLevel.RAISE)
                self.assertIn("ROWS BETWEEN 1 PRECEDING AND CURRENT ROW", out)

    def test_bigquery_filter_over_without_frame_strips_nulls_first(self) -> None:
        sql = "SELECT SUM(x) FILTER (WHERE y > 0) OVER (ORDER BY z DESC NULLS FIRST) FROM t"
        expr = sqlglot.parse_one(sql, read="postgres", error_level=ErrorLevel.RAISE)

        out = expr.sql(dialect="bigquery")
        self.assertNotIn("NULLS FIRST", out)

        with self.assertRaises(UnsupportedError) as ctx:
            expr.sql(dialect="bigquery", unsupported_level=ErrorLevel.RAISE)
        self.assertIn("SUM", str(ctx.exception))

    def test_positive_controls_preserved(self) -> None:
        # Non-default NULLS ordering across NULL_ORDERING_SUPPORTED = True dialects:
        # `ASC NULLS FIRST` is non-default in Postgres/Snowflake (nulls_are_large) and DuckDB
        # (nulls_are_last), while `DESC NULLS FIRST` is non-default in DuckDB & Doris.
        asc_filter_sql = (
            "SELECT SUM(x) FILTER (WHERE y > 0) OVER ("
            "ORDER BY z ASC NULLS FIRST ROWS BETWEEN 1 PRECEDING AND CURRENT ROW"
            ") FROM t"
        )
        asc_named_sql = (
            "SELECT SUM(x) OVER w FROM t "
            "WINDOW w AS (ORDER BY z ASC NULLS FIRST ROWS BETWEEN 1 PRECEDING AND CURRENT ROW)"
        )
        for dialect in ("postgres", "duckdb", "snowflake"):
            for sql in (asc_filter_sql, asc_named_sql):
                with self.subTest(dialect=dialect, sql=sql):
                    expr = sqlglot.parse_one(sql, read="postgres", error_level=ErrorLevel.RAISE)
                    out = expr.sql(dialect=dialect, unsupported_level=ErrorLevel.RAISE)
                    self.assertIn("ASC NULLS FIRST", out)

        desc_filter_sql = (
            "SELECT SUM(x) FILTER (WHERE y > 0) OVER ("
            "ORDER BY z DESC NULLS FIRST ROWS BETWEEN 1 PRECEDING AND CURRENT ROW"
            ") FROM t"
        )
        for dialect in ("duckdb", "doris"):
            with self.subTest(dialect=dialect, sql=desc_filter_sql):
                expr = sqlglot.parse_one(
                    desc_filter_sql, read="postgres", error_level=ErrorLevel.RAISE
                )
                out = expr.sql(dialect=dialect, unsupported_level=ErrorLevel.RAISE)
                self.assertIn("DESC NULLS FIRST", out)

        # Plain SUM(x) OVER (ORDER BY z DESC NULLS FIRST) unchanged in BigQuery, MySQL, TSQL.
        plain_sql = "SELECT SUM(x) OVER (ORDER BY z DESC NULLS FIRST) FROM t"
        plain_expr = sqlglot.parse_one(plain_sql, read="postgres", error_level=ErrorLevel.RAISE)
        self.assertEqual(
            plain_expr.sql(dialect="bigquery"),
            "SELECT SUM(x) OVER (ORDER BY z DESC) FROM t",
        )
        self.assertEqual(
            plain_expr.sql(dialect="mysql"),
            "SELECT SUM(x) OVER (ORDER BY CASE WHEN z IS NULL THEN 1 ELSE 0 END DESC, z DESC) FROM t",
        )
        self.assertEqual(
            plain_expr.sql(dialect="tsql"),
            "SELECT SUM(x) OVER (ORDER BY CASE WHEN z IS NULL THEN 1 ELSE 0 END DESC, z DESC) FROM t",
        )


if __name__ == "__main__":
    unittest.main()
