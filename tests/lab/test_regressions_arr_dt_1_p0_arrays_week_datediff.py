import sqlite3
import unittest

import duckdb

import sqlglot
from sqlglot import exp


class TestArrDt1P0ArraysWeekDatediff(unittest.TestCase):
    def setUp(self) -> None:
        self.duck = duckdb.connect(":memory:")
        self.sqlite = sqlite3.connect(":memory:")

    def tearDown(self) -> None:
        self.duck.close()
        self.sqlite.close()

    def test_array_overlaps_precedence_live_duckdb(self) -> None:
        cases = [
            (
                "SELECT NOT ARRAYS_OVERLAP([1, NULL], [2, NULL])",
                "SELECT NOT (([1, NULL] && [2, NULL])"
                " OR (ARRAY_LENGTH([1, NULL]) <> LIST_COUNT([1, NULL])"
                " AND ARRAY_LENGTH([2, NULL]) <> LIST_COUNT([2, NULL])))",
                [(False,)],
            ),
            (
                "SELECT FALSE AND ARRAYS_OVERLAP([1, NULL], [2, NULL])",
                "SELECT FALSE AND (([1, NULL] && [2, NULL])"
                " OR (ARRAY_LENGTH([1, NULL]) <> LIST_COUNT([1, NULL])"
                " AND ARRAY_LENGTH([2, NULL]) <> LIST_COUNT([2, NULL])))",
                [(False,)],
            ),
            (
                "SELECT ARRAYS_OVERLAP([1, NULL], [2, NULL]) = FALSE",
                "SELECT (([1, NULL] && [2, NULL])"
                " OR (ARRAY_LENGTH([1, NULL]) <> LIST_COUNT([1, NULL])"
                " AND ARRAY_LENGTH([2, NULL]) <> LIST_COUNT([2, NULL]))) = FALSE",
                [(False,)],
            ),
            (
                "SELECT TRUE OR ARRAYS_OVERLAP([1, NULL], [2, NULL])",
                "SELECT TRUE OR ([1, NULL] && [2, NULL])"
                " OR (ARRAY_LENGTH([1, NULL]) <> LIST_COUNT([1, NULL])"
                " AND ARRAY_LENGTH([2, NULL]) <> LIST_COUNT([2, NULL]))",
                [(True,)],
            ),
            # Top-level SELECT keeps exact existing form (no redundant outer parens)
            (
                "SELECT ARRAYS_OVERLAP([1, NULL], [2, NULL])",
                "SELECT ([1, NULL] && [2, NULL])"
                " OR (ARRAY_LENGTH([1, NULL]) <> LIST_COUNT([1, NULL])"
                " AND ARRAY_LENGTH([2, NULL]) <> LIST_COUNT([2, NULL]))",
                [(True,)],
            ),
            # Already parenthesized keeps no double parens
            (
                "SELECT NOT (ARRAYS_OVERLAP([1, NULL], [2, NULL]))",
                "SELECT NOT (([1, NULL] && [2, NULL])"
                " OR (ARRAY_LENGTH([1, NULL]) <> LIST_COUNT([1, NULL])"
                " AND ARRAY_LENGTH([2, NULL]) <> LIST_COUNT([2, NULL])))",
                [(False,)],
            ),
        ]
        for sql, expected_out, expected_rows in cases:
            out = sqlglot.transpile(sql, read="snowflake", write="duckdb")[0]
            with self.subTest(sql=sql, out=out):
                self.assertEqual(out, expected_out)
                self.assertEqual(self.duck.execute(out).fetchall(), expected_rows)

        # Malformed ArrayOverlaps with missing operands must not crash
        self.assertEqual(exp.ArrayOverlaps(null_safe=True).sql("duckdb"), "&&")

    def test_array_contains_boolean_false_check_null_and_copy_false(self) -> None:
        # Redshift ARRAY_CONTAINS(arr, NULL, FALSE) -> check_null=exp.Boolean(False) must NOT match NULL!
        sql_false = "SELECT ARRAY_CONTAINS(ARRAY(1, NULL), NULL, FALSE)"
        out_false = sqlglot.transpile(sql_false, read="redshift", write="duckdb")[0]
        self.assertEqual(out_false, "SELECT ARRAY_CONTAINS([1, NULL], NULL)")
        self.assertEqual(self.duck.execute(out_false).fetchall(), [(None,)])

        # Redshift ARRAY_CONTAINS(arr, NULL, TRUE) -> check_null=exp.Boolean(True) MUST return TRUE
        sql_true = "SELECT ARRAY_CONTAINS(ARRAY(1, NULL), NULL, TRUE)"
        out_true = sqlglot.transpile(sql_true, read="redshift", write="duckdb")[0]
        self.assertEqual(self.duck.execute(out_true).fetchall(), [(True,)])

        # Snowflake ARRAY_CONTAINS(NULL, [1, NULL]) -> check_null=True still returns TRUE
        sql_sf = "SELECT ARRAY_CONTAINS(NULL, [1, NULL])"
        out_sf = sqlglot.transpile(sql_sf, read="snowflake", write="duckdb")[0]
        self.assertEqual(self.duck.execute(out_sf).fetchall(), [(True,)])

        # copy=False immutability on check_null=True
        expr = sqlglot.parse_one(sql_sf, read="snowflake")
        ac = expr.find(exp.ArrayContains)
        assert ac is not None
        orig_this, orig_expr = ac.this, ac.expression
        s1 = expr.sql("duckdb", copy=False)
        s2 = expr.sql("duckdb", copy=False)
        self.assertEqual(s1, s2)
        self.assertIs(orig_this.parent, ac)
        self.assertIs(orig_expr.parent, ac)

    def test_snowflake_quoted_week_datediff_live_duckdb_and_presto(self) -> None:
        # Fri 2024-12-13 -> Tue 2024-12-17 crosses Monday boundary (Snowflake result: 1, NOT 0)
        q_quoted = "SELECT DATEDIFF('week', DATE '2024-12-13', DATE '2024-12-17')"
        q_unquoted = "SELECT DATEDIFF(WEEK, DATE '2024-12-13', DATE '2024-12-17')"

        duck_quoted = sqlglot.transpile(q_quoted, read="snowflake", write="duckdb")[0]
        duck_unquoted = sqlglot.transpile(q_unquoted, read="snowflake", write="duckdb")[0]
        self.assertEqual(duck_quoted, duck_unquoted)
        self.assertEqual(self.duck.execute(duck_quoted).fetchall(), [(1,)])

        # Presto quoted 'isoweek' must normalize to 'WEEK' (not invalid 'isoweek')
        presto_iso = sqlglot.transpile(
            "SELECT DATEDIFF('isoweek', DATE '2024-12-13', DATE '2024-12-17')",
            read="snowflake",
            write="presto",
        )[0]
        self.assertNotIn("'isoweek'", presto_iso.lower())
        self.assertIn("DATE_TRUNC('WEEK'", presto_iso)

    def test_snowflake_quoted_week_last_day_all_6_dialects_live_duckdb_sqlite(self) -> None:
        # Fri 2024-03-15 -> Monday-based week ends Sun 2024-03-17
        q_quoted = "SELECT LAST_DAY(DATE '2024-03-15', 'week')"
        q_unquoted = "SELECT LAST_DAY(DATE '2024-03-15', WEEK)"
        q_iso = "SELECT LAST_DAY(DATE '2024-03-15', 'isoweek')"

        for dialect in ("duckdb", "sqlite", "postgres", "presto", "tsql", "exasol"):
            with self.subTest(dialect=dialect):
                out_q = sqlglot.transpile(q_quoted, read="snowflake", write=dialect)[0]
                out_u = sqlglot.transpile(q_unquoted, read="snowflake", write=dialect)[0]
                out_iso = sqlglot.transpile(q_iso, read="snowflake", write=dialect)[0]
                self.assertEqual(out_q, out_u)
                self.assertEqual(out_iso, out_u)
                self.assertNotIn("LAST_DAY(", out_q)

        # Live execution in DuckDB 2.0.1 and SQLite 3.53.1 across full week (Mon..Sun)
        dates = [
            ("2024-03-11", "2024-03-17"),
            ("2024-03-15", "2024-03-17"),
            ("2024-03-17", "2024-03-17"),
            ("2024-03-18", "2024-03-24"),
        ]
        for dt, expected in dates:
            q = f"SELECT LAST_DAY(DATE '{dt}', 'week')"
            duck_sql = sqlglot.transpile(q, read="snowflake", write="duckdb")[0]
            sqlite_sql = sqlglot.transpile(q, read="snowflake", write="sqlite")[0]
            with self.subTest(dt=dt):
                self.assertEqual(str(self.duck.execute(duck_sql).fetchall()[0][0]), expected)
                self.assertEqual(self.sqlite.execute(sqlite_sql).fetchall()[0][0], expected)

    def test_sqlite_exact_datediff_date_part_boundary_false_live_sqlite_vs_duckdb(self) -> None:
        # Presto/Spark/Databricks/StarRocks elapsed DATE_DIFF sets date_part_boundary=False
        cases = [
            # Leap Feb: 29 days = 1 full month (JULIANDAY/30.0 wrongly returned 0!)
            ("SELECT DATE_DIFF('month', DATE '2024-02-01', DATE '2024-03-01')", "presto", 1),
            # 30 days inside 31-day Jan = 0 full months (JULIANDAY/30.0 wrongly returned 1!)
            ("SELECT DATE_DIFF('month', DATE '2024-01-01', DATE '2024-01-31')", "presto", 0),
            # Leap year 365 days = 0 full years (JULIANDAY/365.0 wrongly returned 1!)
            ("SELECT DATE_DIFF('year', DATE '2024-01-01', DATE '2024-12-31')", "presto", 0),
            ("SELECT DATE_DIFF('year', DATE '2024-01-01', DATE '2025-01-01')", "presto", 1),
            # Negative elapsed diffs
            ("SELECT DATE_DIFF('month', DATE '2024-03-01', DATE '2024-02-01')", "presto", -1),
            ("SELECT DATE_DIFF('year', DATE '2024-12-31', DATE '2024-01-01')", "presto", 0),
            # Spark/Databricks 3-arg elapsed DATEDIFF
            ("SELECT DATEDIFF(MONTH, DATE '2024-02-01', DATE '2024-03-01')", "spark", 1),
            ("SELECT DATEDIFF(YEAR, DATE '2024-01-01', DATE '2024-12-31')", "databricks", 0),
            # Sub-day exact elapsed diffs (avoid JULIANDAY float precision truncation)
            (
                "SELECT DATE_DIFF('minute', TIMESTAMP '2024-01-01 00:00:00', TIMESTAMP '2024-01-01 00:05:00')",
                "presto",
                5,
            ),
            (
                "SELECT DATE_DIFF('second', TIMESTAMP '2024-01-01 00:00:00', TIMESTAMP '2024-01-01 01:00:00')",
                "presto",
                3600,
            ),
        ]
        for sql, read, expected in cases:
            sqlite_sql = sqlglot.transpile(sql, read=read, write="sqlite")[0]
            duck_sql = sqlglot.transpile(sql, read=read, write="duckdb")[0]
            with self.subTest(sql=sql, read=read, sqlite_sql=sqlite_sql):
                self.assertEqual(self.sqlite.execute(sqlite_sql).fetchall(), [(expected,)])
                self.assertEqual(self.duck.execute(duck_sql).fetchall(), [(expected,)])


if __name__ == "__main__":
    unittest.main()
