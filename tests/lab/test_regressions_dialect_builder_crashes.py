from __future__ import annotations

import unittest

import sqlglot
from sqlglot import exp
from sqlglot.errors import ErrorLevel, ParseError

POSTGRES_FAMILY_DIALECTS: tuple[str, ...] = (
    "postgres",
    "redshift",
    "materialize",
    "risingwave",
)


class TestDialectBuilderCrashRegressions(unittest.TestCase):
    """Tier 2 crash regressions for ClickHouse VALUES (), Postgres LEVENSHTEIN_LESS_EQUAL, GENERATE_SERIES."""

    def test_clickhouse_empty_values_never_crashes(self) -> None:
        # Before fix, empty `VALUES ()` in ClickHouse raised IndexError: list index out of range.
        empty_queries: tuple[str, ...] = (
            "SELECT * FROM VALUES ()",
            "INSERT INTO t VALUES ()",
        )
        for sql in empty_queries:
            for level in (
                ErrorLevel.RAISE,
                ErrorLevel.IMMEDIATE,
                ErrorLevel.IGNORE,
                ErrorLevel.WARN,
            ):
                with self.subTest(sql=sql, level=level):
                    try:
                        tree = sqlglot.parse_one(sql, read="clickhouse", error_level=level)
                    except ParseError:
                        # Clean ParseError under strict levels is acceptable; IndexError is never.
                        self.assertIn(level, (ErrorLevel.RAISE, ErrorLevel.IMMEDIATE))
                    else:
                        self.assertIsNotNone(tree)
                        self.assertTrue(tree.sql("clickhouse"))

        # Positive controls: non-empty VALUES preserved identically.
        self.assertEqual(
            sqlglot.parse_one(
                "SELECT * FROM VALUES (1, 2)", read="clickhouse", error_level=ErrorLevel.RAISE
            ).sql("clickhouse"),
            "SELECT * FROM VALUES ((1), (2))",
        )
        self.assertEqual(
            sqlglot.parse_one(
                "SELECT * FROM VALUES ((1, 2))", read="clickhouse", error_level=ErrorLevel.RAISE
            ).sql("clickhouse"),
            "SELECT * FROM VALUES ((1, 2))",
        )
        self.assertEqual(
            sqlglot.parse_one(
                "INSERT INTO t VALUES (1, 2), (3, 4)",
                read="clickhouse",
                error_level=ErrorLevel.RAISE,
            ).sql("clickhouse"),
            "INSERT INTO t VALUES ((1), (2)), ((3), (4))",
        )

    def test_postgres_family_levenshtein_less_equal_never_crashes(self) -> None:
        # Before fix, `LEVENSHTEIN_LESS_EQUAL()` crashed with IndexError: pop from empty list,
        # and 1/2-arg calls mis-popped string args into `max_dist`.
        for dialect in POSTGRES_FAMILY_DIALECTS:
            # 0-arg call is missing required `this`: clean ParseError on RAISE/IMMEDIATE,
            # crash-free on IGNORE/WARN.
            zero_arg_sql = "SELECT LEVENSHTEIN_LESS_EQUAL()"
            with self.subTest(dialect=dialect, sql=zero_arg_sql):
                for strict_level in (ErrorLevel.RAISE, ErrorLevel.IMMEDIATE):
                    with self.assertRaises(ParseError):
                        sqlglot.parse_one(zero_arg_sql, read=dialect, error_level=strict_level)
                for lenient_level in (ErrorLevel.IGNORE, ErrorLevel.WARN):
                    tree = sqlglot.parse_one(zero_arg_sql, read=dialect, error_level=lenient_level)
                    self.assertIsNotNone(tree)

            # 1-arg and 2-arg calls must never crash and must NOT pop string args into `max_dist`.
            for sql, expected_expr in (
                ("SELECT LEVENSHTEIN_LESS_EQUAL('a')", None),
                ("SELECT LEVENSHTEIN_LESS_EQUAL('a', 'b')", exp.Literal.string("b")),
            ):
                for level in (
                    ErrorLevel.RAISE,
                    ErrorLevel.IMMEDIATE,
                    ErrorLevel.IGNORE,
                    ErrorLevel.WARN,
                ):
                    with self.subTest(dialect=dialect, sql=sql, level=level):
                        tree = sqlglot.parse_one(sql, read=dialect, error_level=level)
                        lev = tree.find(exp.Levenshtein)
                        self.assertIsNotNone(lev)
                        if lev is not None:
                            self.assertEqual(lev.this, exp.Literal.string("a"))
                            self.assertEqual(lev.expression, expected_expr)
                            self.assertIsNone(lev.args.get("max_dist"))

            # Positive controls: valid 3-arg and 6-arg calls preserved identically.
            with self.subTest(dialect=dialect, positive="3-arg"):
                t3 = sqlglot.parse_one(
                    "SELECT LEVENSHTEIN_LESS_EQUAL('a', 'b', 2)",
                    read=dialect,
                    error_level=ErrorLevel.RAISE,
                )
                lev3 = t3.find(exp.Levenshtein)
                self.assertIsNotNone(lev3)
                if lev3 is not None:
                    self.assertEqual(lev3.this, exp.Literal.string("a"))
                    self.assertEqual(lev3.expression, exp.Literal.string("b"))
                    self.assertEqual(lev3.args.get("max_dist"), exp.Literal.number(2))
                self.assertEqual(t3.sql(dialect), "SELECT LEVENSHTEIN_LESS_EQUAL('a', 'b', 2)")

            with self.subTest(dialect=dialect, positive="6-arg"):
                t6 = sqlglot.parse_one(
                    "SELECT LEVENSHTEIN_LESS_EQUAL('a', 'b', 1, 2, 3, 4)",
                    read=dialect,
                    error_level=ErrorLevel.RAISE,
                )
                lev6 = t6.find(exp.Levenshtein)
                self.assertIsNotNone(lev6)
                if lev6 is not None:
                    self.assertEqual(lev6.this, exp.Literal.string("a"))
                    self.assertEqual(lev6.expression, exp.Literal.string("b"))
                    self.assertEqual(lev6.args.get("ins_cost"), exp.Literal.number(1))
                    self.assertEqual(lev6.args.get("del_cost"), exp.Literal.number(2))
                    self.assertEqual(lev6.args.get("sub_cost"), exp.Literal.number(3))
                    self.assertEqual(lev6.args.get("max_dist"), exp.Literal.number(4))
                self.assertEqual(
                    t6.sql(dialect),
                    "SELECT LEVENSHTEIN_LESS_EQUAL('a', 'b', 1, 2, 3, 4)",
                )

            # 7-arg over-arity call exceeds max 6 args: clean ParseError on RAISE/IMMEDIATE,
            # crash-free on IGNORE/WARN.
            over_arity_sql = "SELECT LEVENSHTEIN_LESS_EQUAL('a', 'b', 1, 2, 3, 4, 5)"
            with self.subTest(dialect=dialect, sql=over_arity_sql):
                for strict_level in (ErrorLevel.RAISE, ErrorLevel.IMMEDIATE):
                    with self.assertRaises(ParseError):
                        sqlglot.parse_one(over_arity_sql, read=dialect, error_level=strict_level)
                for lenient_level in (ErrorLevel.IGNORE, ErrorLevel.WARN):
                    tree = sqlglot.parse_one(
                        over_arity_sql, read=dialect, error_level=lenient_level
                    )
                    self.assertIsNotNone(tree)

    def test_postgres_generate_series_keyword_unit_step_never_crashes(self) -> None:
        # Before fix, `'1 date'`, `'1 time'`, `'1 true'`, `'1 null'` raised AssertionError,
        # `'1 as'` silently dropped `'as'`, and `'1 select'`/`'1 from'`/`'1 and'` raised ParseError!
        malformed_steps: tuple[str, ...] = (
            "1 date",
            "1 time",
            "1 true",
            "1 null",
            "1 as",
            "1 select",
            "1 from",
            "1 and",
            "1 collate",
            "1e",
        )
        for step_text in malformed_steps:
            sql = f"SELECT GENERATE_SERIES(1, 10, '{step_text}')"
            with self.subTest(step=step_text):
                tree = sqlglot.parse_one(sql, read="postgres", error_level=ErrorLevel.RAISE)
                gs = tree.find(exp.GenerateSeries)
                self.assertIsNotNone(gs)
                if gs is not None:
                    step = gs.args.get("step")
                    self.assertIsInstance(step, exp.Literal)
                    self.assertNotIsInstance(step, exp.Alias)
                    self.assertEqual(step, exp.Literal.string(step_text))
                self.assertEqual(tree.sql("postgres"), sql)

        # Positive controls: valid interval strings still parse into exp.Interval!
        valid_interval_steps: tuple[tuple[str, bool | None], ...] = (
            ("1 day", None),
            ("-1.5 days", True),
            ("2 hours", None),
            ("1 mon", None),
            ("15 minutes", None),
        )
        for step_text, expected_fraction in valid_interval_steps:
            sql = f"SELECT GENERATE_SERIES(1, 10, '{step_text}')"
            with self.subTest(valid_interval=step_text):
                tree = sqlglot.parse_one(sql, read="postgres", error_level=ErrorLevel.RAISE)
                gs = tree.find(exp.GenerateSeries)
                self.assertIsNotNone(gs)
                if gs is not None:
                    step = gs.args.get("step")
                    self.assertIsInstance(step, exp.Interval)
                    if isinstance(step, exp.Interval):
                        self.assertIs(step.args.get("fraction_in_string"), expected_fraction)


if __name__ == "__main__":
    unittest.main()
