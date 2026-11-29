import sqlite3
import unittest

import duckdb

import sqlglot
from sqlglot.optimizer import optimize
from sqlglot.optimizer.merge_subqueries import merge_subqueries


class TestW32MergeOrderLiveDB(unittest.TestCase):
    duck: duckdb.DuckDBPyConnection
    lite: sqlite3.Connection

    SCHEMA = {
        "x": {"id": "INT", "v": "INT"},
        "a": {"id": "INT"},
    }

    @classmethod
    def setUpClass(cls) -> None:
        cls.duck = duckdb.connect()
        cls.duck.execute(
            "CREATE TABLE x (id INT, v INT);"
            "INSERT INTO x VALUES (1, 10), (2, NULL), (3, 5), (4, 20);"
            "CREATE TABLE a (id INT);"
        )
        cls.lite = sqlite3.connect(":memory:")
        cls.lite.executescript(
            "CREATE TABLE x (id INT, v INT);"
            "INSERT INTO x VALUES (1, 10), (2, NULL), (3, 5), (4, 20);"
            "CREATE TABLE a (id INT);"
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls.duck.close()
        cls.lite.close()

    def _assert_duckdb_ordered_equiv(
        self, sql: str, expected_rows: list[tuple[object, ...]]
    ) -> str:
        orig_rows = self.duck.execute(sql).fetchall()
        self.assertEqual(orig_rows, expected_rows)
        opt_sql = optimize(
            sqlglot.parse_one(sql, read="duckdb"), schema=self.SCHEMA, dialect="duckdb"
        ).sql("duckdb")
        opt_rows = self.duck.execute(opt_sql).fetchall()
        self.assertEqual(
            opt_rows,
            orig_rows,
            f"DuckDB optimize() mismatch!\nORIG: {sql}\nOPT : {opt_sql}",
        )
        return opt_sql

    def _assert_sqlite_ordered_equiv(
        self, sql: str, expected_rows: list[tuple[object, ...]]
    ) -> str:
        orig_rows = self.lite.execute(sql).fetchall()
        self.assertEqual(orig_rows, expected_rows)
        opt_sql = optimize(
            sqlglot.parse_one(sql, read="sqlite"), schema=self.SCHEMA, dialect="sqlite"
        ).sql("sqlite")
        opt_rows = self.lite.execute(opt_sql).fetchall()
        self.assertEqual(
            opt_rows,
            orig_rows,
            f"SQLite optimize() mismatch!\nORIG: {sql}\nOPT : {opt_sql}",
        )
        return opt_sql

    def test_dropped_colliding_and_computed_order_aliases_live_duckdb_and_sqlite(self) -> None:
        cases = [
            # Dropped alias under LIMIT (DuckDB Binder Error; SQLite treated "sort_k" as string literal)
            (
                "SELECT q.v FROM (SELECT x.id AS sort_k, x.v FROM x ORDER BY sort_k DESC) AS q LIMIT 2",
                [(20,), (5,)],
            ),
            # Colliding alias (both engines silently sorted by x.v instead of x.id)
            (
                "SELECT q.v AS sort_k FROM (SELECT x.id AS sort_k, x.v FROM x ORDER BY sort_k DESC) AS q",
                [(20,), (5,), (None,), (10,)],
            ),
            # Computed expression alias inside arithmetic preserves operator precedence
            (
                "SELECT q.v FROM (SELECT x.id + 10 AS sort_k, x.v FROM x ORDER BY sort_k * -1) AS q LIMIT 2",
                [(20,), (5,)],
            ),
            # Same-name inner table and outer derived-table alias (`x`)
            (
                "SELECT x.v FROM (SELECT x.id AS sort_k, x.v FROM x ORDER BY sort_k DESC) AS x LIMIT 2",
                [(20,), (5,)],
            ),
            # Positional ordinal ORDER BY 1 DESC when outer drops column 1
            (
                "SELECT q.v FROM (SELECT x.id AS sort_k, x.v FROM x ORDER BY 1 DESC) AS q LIMIT 2",
                [(20,), (5,)],
            ),
            # Outer scalar subquery containing COUNT(*) must not cause _should_merge_order to drop ORDER BY
            (
                "SELECT q.id, (SELECT COUNT(*) FROM a) AS cnt "
                "FROM (SELECT x.id, x.v FROM x ORDER BY x.id DESC) AS q LIMIT 2",
                [(4, 0), (3, 0)],
            ),
        ]

        for sql, expected in cases:
            with self.subTest(sql=sql):
                self._assert_duckdb_ordered_equiv(sql, expected)
                self._assert_sqlite_ordered_equiv(sql, expected)

        # Direct merge_subqueries (without qualify_columns) resolves ordinal ORDER BY 1 DESC cleanly
        # and does not break correlated subqueries inside ORDER BY referencing dropped aliases.
        for direct_sql in (
            "SELECT q.v FROM (SELECT x.id AS sort_k, x.v FROM x ORDER BY 1 DESC) AS q LIMIT 2",
            "SELECT q.v FROM (SELECT x.id AS sort_k, x.v FROM x ORDER BY (SELECT sort_k) DESC) AS q LIMIT 2",
        ):
            with self.subTest(direct_sql=direct_sql):
                merged_sql = merge_subqueries(sqlglot.parse_one(direct_sql, read="duckdb")).sql(
                    "duckdb"
                )
                self.assertEqual(self.duck.execute(merged_sql).fetchall(), [(20,), (5,)])
                self.assertEqual(self.lite.execute(merged_sql).fetchall(), [(20,), (5,)])

    def test_constant_alias_window_order_all_agg_and_srf_live_duckdb(self) -> None:
        # Numeric literal alias must NOT inline into positional ORDER BY 1
        const_sql = "SELECT q.v FROM (SELECT 1 AS sort_k, x.v FROM x ORDER BY sort_k) AS q"
        opt_const = optimize(
            sqlglot.parse_one(const_sql, read="duckdb"), schema=self.SCHEMA, dialect="duckdb"
        ).sql("duckdb")
        self.assertNotIn("ORDER BY 1", opt_const)

        # ORDER BY ALL DESC in DuckDB must not narrow sort keys to outer's projected columns
        self._assert_duckdb_ordered_equiv(
            "SELECT q.v FROM (SELECT x.id, x.v FROM x ORDER BY ALL DESC) AS q LIMIT 2",
            [(20,), (5,)],
        )

        # ORDER BY COUNT(*) on empty table turns inner query into 1-row ungrouped aggregate
        self._assert_duckdb_ordered_equiv(
            "SELECT q.k FROM (SELECT 1 AS k FROM a ORDER BY COUNT(*)) AS q GROUP BY q.k",
            [(1,)],
        )
        self._assert_duckdb_ordered_equiv(
            "SELECT q.k FROM (SELECT 1 AS k FROM a ORDER BY COUNT(*)) AS q ORDER BY q.k",
            [(1,)],
        )

        # ORDER BY empty-array UNNEST yields 0 rows; must not be dropped by outer ORDER BY
        self._assert_duckdb_ordered_equiv(
            "SELECT q.v FROM (SELECT x.v FROM x ORDER BY UNNEST(CAST([] AS INT[]))) AS q ORDER BY q.v",
            [],
        )

        # Window function directly in inner ORDER BY must not move past outer WHERE
        self._assert_duckdb_ordered_equiv(
            "SELECT q.id FROM ("
            "SELECT x.id, x.v FROM x ORDER BY SUM(x.v) OVER (ORDER BY x.id) DESC"
            ") AS q WHERE q.id IN (1, 3)",
            [(3,), (1,)],
        )

        # Renamed window alias in inner ORDER BY must not fail
        self._assert_duckdb_ordered_equiv(
            "SELECT q.rn AS r FROM ("
            "SELECT ROW_NUMBER() OVER (ORDER BY x.id) AS rn FROM x ORDER BY rn DESC"
            ") AS q LIMIT 2",
            [(4,), (3,)],
        )

        # Outer DISTINCT ON without outer ORDER BY relies on inner ORDER BY to select rows
        distinct_on_sql = (
            "SELECT DISTINCT ON (q.id % 2) q.id "
            "FROM (SELECT x.id, x.v FROM x ORDER BY x.id DESC) AS q"
        )
        self.assertEqual(sorted(self.duck.execute(distinct_on_sql).fetchall()), [(3,), (4,)])
        opt_distinct_on = optimize(
            sqlglot.parse_one(distinct_on_sql, read="duckdb"), schema=self.SCHEMA, dialect="duckdb"
        ).sql("duckdb")
        self.assertEqual(sorted(self.duck.execute(opt_distinct_on).fetchall()), [(3,), (4,)])

    def test_order_alias_inlining_respects_copy_budget(self) -> None:
        big_expr = " + ".join("x.id" for _ in range(50))
        repeated_order = " + ".join("k" for _ in range(30))
        sql = f"SELECT q.v FROM (SELECT {big_expr} AS k, x.v FROM x ORDER BY {repeated_order}) AS q"
        tree = sqlglot.parse_one(sql, read="duckdb")
        orig_nodes = sum(1 for _ in tree.walk())
        merged = merge_subqueries(tree, max_copy_factor=1, min_copy_budget=10)
        merged_nodes = sum(1 for _ in merged.walk())
        self.assertEqual(merged_nodes, orig_nodes)


if __name__ == "__main__":
    unittest.main()
