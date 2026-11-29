import unittest

import duckdb

import sqlglot
from sqlglot import exp
from sqlglot.optimizer import optimize, qualify
from sqlglot.optimizer.merge_subqueries import merge_subqueries


class TestOptAlias2MergeCteColAliases(unittest.TestCase):
    def setUp(self) -> None:
        self.duck = duckdb.connect()
        self.duck.execute("CREATE TABLE a (id INT, val INT)")
        self.duck.execute("INSERT INTO a VALUES (1, 10), (2, 20), (3, 30)")
        self.duck.execute("CREATE TABLE b (k INT, v INT, st STRUCT(f INT))")
        self.duck.execute("INSERT INTO b VALUES (1, 100, {'f': 7}), (2, 200, {'f': 9})")
        self.schema = {
            "a": {"id": "INT", "val": "INT"},
            "b": {"k": "INT", "v": "INT", "st": "STRUCT<f INT>"},
        }

    def tearDown(self) -> None:
        self.duck.close()

    def _assert_duckdb_equiv(self, sql: str) -> None:
        orig = self.duck.execute(sql).fetchall()
        qualified = qualify.qualify(
            sqlglot.parse_one(sql, read="duckdb"),
            schema=self.schema,
            dialect="duckdb",
        )
        self.assertEqual(
            self.duck.execute(qualified.sql("duckdb")).fetchall(),
            orig,
            f"qualify mismatch for: {sql}\nqualified: {qualified.sql('duckdb')}",
        )
        optimized = optimize(
            sqlglot.parse_one(sql, read="duckdb"),
            schema=self.schema,
            dialect="duckdb",
        )
        self.assertEqual(
            self.duck.execute(optimized.sql("duckdb")).fetchall(),
            orig,
            f"optimize mismatch for: {sql}\noptimized: {optimized.sql('duckdb')}",
        )

    def test_duckdb_cte_column_aliases_under_optimize(self) -> None:
        queries = [
            (
                "cte_ref_full_aliases",
                "WITH cte AS (SELECT b.k, b.v, b.st FROM b) "
                "SELECT a.id, ds.x, ds.y FROM a JOIN cte AS ds(x, y, z) ON a.id = ds.x ORDER BY a.id",
            ),
            (
                "cte_ref_swapped_aliases_no_silent_row_loss",
                "WITH cte AS (SELECT b.k, b.v, b.st FROM b) "
                "SELECT a.id, ds.k, ds.v FROM a JOIN cte AS ds(v, k, st) ON a.id = ds.v ORDER BY a.id",
            ),
            (
                "cte_ref_partial_aliases",
                "WITH cte AS (SELECT b.k, b.v, b.st FROM b) "
                "SELECT a.id, ds.x, ds.v FROM a JOIN cte AS ds(x) ON a.id = ds.x ORDER BY a.id",
            ),
            (
                "cte_ref_struct_alias",
                "WITH cte AS (SELECT b.k, b.v, b.st FROM b) "
                "SELECT a.id, ds.s.f FROM a JOIN cte AS ds(x, y, s) ON a.id = ds.x ORDER BY a.id",
            ),
            (
                "cte_ref_select_star",
                "WITH cte AS (SELECT b.k, b.v, b.st FROM b) "
                "SELECT * FROM a JOIN cte AS ds(x, y, s) ON a.id = ds.x ORDER BY a.id",
            ),
            (
                "cte_ref_left_join_const_alias_preserved",
                "WITH cte AS (SELECT b.k, 1 AS flag FROM b) "
                "SELECT a.id, ds.f FROM a LEFT JOIN cte AS ds(x, f) ON a.id = ds.x ORDER BY a.id",
            ),
            (
                "cte_ref_order_by_swapped_aliases",
                "WITH cte AS (SELECT b.k AS k, b.v AS v FROM b ORDER BY v DESC) "
                "SELECT ds.v AS v, ds.k AS k FROM cte AS ds(v, k)",
            ),
            (
                "cte_ref_order_by_renamed_inner_alias",
                "WITH cte AS (SELECT b.k AS k, b.v AS v FROM b ORDER BY v DESC) "
                "SELECT ds.x, ds.y FROM cte AS ds(x, y)",
            ),
            (
                "cte_ref_group_by_numeric_literal_alias",
                "WITH cte AS (SELECT b.k, 1 AS one FROM b) "
                "SELECT ds.c, COUNT(*) FROM cte AS ds(x, c) GROUP BY ds.c",
            ),
            (
                "cte_ref_order_by_numeric_literal_alias",
                "WITH cte AS (SELECT b.k, 2 AS two FROM b) "
                "SELECT ds.x, ds.c FROM cte AS ds(x, c) ORDER BY ds.c, ds.x DESC",
            ),
            (
                "cte_ref_window_with_outer_where",
                "WITH cte AS (SELECT b.k, ROW_NUMBER() OVER (ORDER BY b.v DESC) AS rn FROM b) "
                "SELECT ds.x, ds.r FROM cte AS ds(x, r) WHERE ds.x = 1",
            ),
            (
                "cte_def_and_ref_aliases",
                "WITH cte(p, q, r) AS (SELECT b.k, b.v, b.st FROM b) "
                "SELECT a.id, ds.x, ds.q FROM a JOIN cte AS ds(x) ON a.id = ds.x ORDER BY a.id",
            ),
            (
                "cte_ref_using_aliased_col",
                "WITH cte AS (SELECT b.k, b.v FROM b) "
                "SELECT id, ds.y FROM a JOIN cte AS ds(id, y) USING (id) ORDER BY id",
            ),
            (
                "cte_multi_ref_different_aliases",
                "WITH cte AS (SELECT b.k, b.v FROM b) "
                "SELECT d1.x, d2.q FROM cte AS d1(x, y) JOIN cte AS d2(p, q) ON d1.x = d2.p ORDER BY d1.x",
            ),
        ]

        for name, sql in queries:
            with self.subTest(case=name):
                self._assert_duckdb_equiv(sql)

    def test_standalone_merge_subqueries_respects_alias_column_lists(self) -> None:
        # Standalone merge on CTE with swapped column aliases
        merged_cte = merge_subqueries(
            sqlglot.parse_one(
                "WITH cte AS (SELECT b.k AS k, b.v AS v FROM b) "
                "SELECT ds.v, ds.k FROM cte AS ds(v, k)"
            )
        )
        self.assertEqual(
            self.duck.execute(merged_cte.sql("duckdb")).fetchall(),
            [(1, 100), (2, 200)],
        )

        # Standalone merge on derived table with swapped column aliases
        merged_dt = merge_subqueries(
            sqlglot.parse_one(
                "SELECT ds.v, ds.k FROM (SELECT b.k AS k, b.v AS v FROM b) AS ds(v, k)"
            )
        )
        self.assertEqual(
            self.duck.execute(merged_dt.sql("duckdb")).fetchall(),
            [(1, 100), (2, 200)],
        )

        # Standalone merge on CTE with SELECT * and column aliases must NOT merge
        star_cte = merge_subqueries(
            sqlglot.parse_one("WITH cte AS (SELECT * FROM b) SELECT ds.x FROM cte AS ds(x, y, z)")
        )
        self.assertIsNotNone(star_cte.args.get("with_"))

        # Volatile projection referenced by both outer SELECT and inner ORDER BY via renamed alias must NOT merge
        vol_cte = merge_subqueries(
            sqlglot.parse_one(
                "WITH cte AS (SELECT RANDOM() AS r, b.k AS k FROM b ORDER BY r) "
                "SELECT ds.x AS x, ds.y AS y FROM cte AS ds(x, y)"
            )
        )
        self.assertIsNotNone(vol_cte.args.get("with_"))

        # Duplicate exposed names (partial alias colliding with remaining column) must NOT merge
        dup_cte = merge_subqueries(
            sqlglot.parse_one(
                "WITH cte AS (SELECT b.k AS k, b.v AS v FROM b) SELECT ds.v FROM cte AS ds(v)"
            )
        )
        self.assertIsNotNone(dup_cte.args.get("with_"))

        # Excess alias columns beyond projection count must NOT merge or crash
        excess_cte = merge_subqueries(
            sqlglot.parse_one(
                "WITH cte AS (SELECT b.k AS k FROM b) "
                "SELECT a.id FROM a JOIN cte AS ds(x, y) ON a.id = ds.x"
            )
        )
        self.assertIsNotNone(excess_cte.args.get("with_"))
        self.assertIsInstance(excess_cte.find(exp.CTE), exp.CTE)


if __name__ == "__main__":
    unittest.main()
