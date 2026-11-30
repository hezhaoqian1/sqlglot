import sqlite3
import unittest

import duckdb

from sqlglot import ErrorLevel, parse_one
from sqlglot.generators.duckdb import MAX_BIT_POSITION
from sqlglot.optimizer.annotate_types import annotate_types


class TestAUD65DuckDBCopyFalseAndSingleton(unittest.TestCase):
    def _assert_parent_pointers_intact(self, tree):
        for node in tree.walk():
            for child in node.iter_expressions():
                self.assertIs(child.parent, node, msg=f"corrupted parent on {child!r}")

    def test_date_diff_week_copy_false_preserves_ast_and_live_sqlite_result(self):
        dcon = duckdb.connect()
        scon = sqlite3.connect(":memory:")
        try:
            # Sat 2024-01-06 -> Sun 2024-01-07 crosses a Sunday week boundary (TSQL DATEDIFF = 1)
            tree = parse_one("SELECT DATEDIFF(WEEK, '2024-01-06', '2024-01-07')", read="tsql")
            before_repr = repr(tree)
            before_tsql = tree.sql("tsql")

            duck_sql = tree.sql("duckdb", copy=False, unsupported_level=ErrorLevel.RAISE)
            self.assertEqual(dcon.execute(duck_sql).fetchall(), [(1,)], msg=duck_sql)

            # AST must NOT have WeekStart(SUNDAY) overwritten by 'WEEK' or corrupted parent pointers
            self.assertEqual(repr(tree), before_repr)
            self._assert_parent_pointers_intact(tree)
            self.assertEqual(tree.sql("tsql", copy=False), before_tsql)

            # Re-generating for SQLite from the same AST must STILL yield 1 (not 0!)
            sqlite_sql = tree.sql("sqlite", copy=False)
            self.assertEqual(scon.execute(sqlite_sql).fetchall(), [(1,)], msg=sqlite_sql)
            self.assertEqual(
                tree.sql("duckdb", copy=False, unsupported_level=ErrorLevel.RAISE), duck_sql
            )
        finally:
            dcon.close()
            scon.close()

    def test_week_trunc_and_timestamp_diff_copy_false_preserve_parents(self):
        cases = [
            ("bigquery", "SELECT DATE_TRUNC(d, WEEK(SUNDAY)) FROM t"),
            ("bigquery", "SELECT DATE_TRUNC(d, WEEK(MONDAY)) FROM t"),
            ("bigquery", "SELECT TIMESTAMP_TRUNC(ts, WEEK(SUNDAY), 'UTC') FROM t"),
            ("bigquery", "SELECT TIMESTAMP_TRUNC(ts, DAY, 'UTC') FROM t"),
            ("bigquery", "SELECT DATETIME_TRUNC(dt, WEEK(SUNDAY)) FROM t"),
            ("snowflake", "SELECT DATEDIFF(WEEK, d1, d2) FROM t"),
        ]
        for read_dialect, sql in cases:
            with self.subTest(read=read_dialect, sql=sql):
                tree = parse_one(sql, read=read_dialect)
                before_repr = repr(tree)
                first = tree.sql("duckdb", copy=False)
                self.assertEqual(repr(tree), before_repr)
                self._assert_parent_pointers_intact(tree)
                second = tree.sql("duckdb", copy=False)
                self.assertEqual(first, second)

        # Annotated TimestampDiff hitting boundary_for_date branch under copy=False
        sf_ts = annotate_types(
            parse_one("SELECT TIMESTAMPDIFF(WEEK, t.a, t.b) FROM t", read="snowflake"),
            schema={"t": {"a": "DATE", "b": "DATE"}},
            dialect="snowflake",
        )
        before_repr = repr(sf_ts)
        first = sf_ts.sql("duckdb", copy=False)
        self.assertEqual(repr(sf_ts), before_repr)
        self._assert_parent_pointers_intact(sf_ts)
        self.assertEqual(sf_ts.sql("duckdb", copy=False), first)

    def test_bitmap_bit_position_does_not_mutate_global_singleton_or_input_ast(self):
        tree = parse_one("SELECT BITMAP_BIT_POSITION(x) FROM t", read="snowflake")
        before_repr = repr(tree)

        first = tree.sql("duckdb", copy=False)
        second = tree.sql("duckdb", copy=False)
        self.assertEqual(first, second)
        self.assertEqual(repr(tree), before_repr)
        self._assert_parent_pointers_intact(tree)

        # Module-level singleton MAX_BIT_POSITION must NEVER gain a parent pointer
        self.assertIsNone(MAX_BIT_POSITION.parent)

        # Even with default copy=True, MAX_BIT_POSITION must remain unpolluted
        _ = parse_one("SELECT BITMAP_BIT_POSITION(y) FROM t", read="snowflake").sql("duckdb")
        self.assertIsNone(MAX_BIT_POSITION.parent)

        # Malformed 0-arg calls under ErrorLevel.IGNORE must not crash on None.copy()
        for read_dialect, bad_sql in (
            ("bigquery", "SELECT TIMESTAMP_TRUNC()"),
            ("bigquery", "SELECT DATE_TRUNC()"),
            ("snowflake", "SELECT BITMAP_BIT_POSITION()"),
        ):
            with self.subTest(read=read_dialect, bad_sql=bad_sql):
                bad = parse_one(bad_sql, read=read_dialect, error_level=ErrorLevel.IGNORE)
                self.assertIsInstance(bad.sql("duckdb", copy=False), str)


if __name__ == "__main__":
    unittest.main()
