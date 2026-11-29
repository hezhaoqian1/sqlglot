import unittest

import duckdb

import sqlglot
from sqlglot.optimizer import optimize
from sqlglot.optimizer.journal import Journal, revert
from sqlglot.optimizer.pushdown_projections import (
    projection_reachability,
    prune_projections,
    pushdown_projections,
)


class TestB8PushdownProjectionsLiveDuckDB(unittest.TestCase):
    con: duckdb.DuckDBPyConnection

    SCHEMA = {
        "t": {"id": "INT", "grp": "INT", "val": "INT"},
    }

    @classmethod
    def setUpClass(cls) -> None:
        cls.con = duckdb.connect()
        cls.con.execute(
            "CREATE TABLE t (id INT, grp INT, val INT);"
            "INSERT INTO t VALUES (1, 1, 10), (2, 1, 20), (3, 2, 5), (4, 2, 30);"
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls.con.close()

    def _assert_duckdb_equiv(
        self,
        sql: str,
        expected_rows: list[tuple[object, ...]],
        *,
        check_pushdown_only: bool = True,
        check_full_optimize: bool = True,
    ) -> None:
        orig_rows = sorted(self.con.execute(sql).fetchall(), key=str)
        self.assertEqual(orig_rows, sorted(expected_rows, key=str))

        if check_pushdown_only:
            pp_sql = pushdown_projections(sqlglot.parse_one(sql, read="duckdb")).sql("duckdb")
            self.assertEqual(
                sorted(self.con.execute(pp_sql).fetchall(), key=str),
                orig_rows,
                f"pushdown_projections() mismatch!\nORIG: {sql}\nPP  : {pp_sql}",
            )

        if check_full_optimize:
            opt_sql = optimize(
                sqlglot.parse_one(sql, read="duckdb"), schema=self.SCHEMA, dialect="duckdb"
            ).sql("duckdb")
            self.assertEqual(
                sorted(self.con.execute(opt_sql).fetchall(), key=str),
                orig_rows,
                f"optimize() mismatch!\nORIG: {sql}\nOPT : {opt_sql}",
            )

    def test_qualify_preserves_at_least_one_window_projection_live_duckdb(self) -> None:
        # Before B-8, even full optimize() pruned ALL window projections under `QUALIFY id > 1`,
        # crashing DuckDB with `Binder Error: at least one window function must appear...`.
        self._assert_duckdb_equiv(
            "SELECT q.id FROM ("
            "SELECT t.id AS id, ROW_NUMBER() OVER (PARTITION BY t.grp ORDER BY t.val DESC) AS rn "
            "FROM t AS t QUALIFY t.id > 1"
            ") AS q",
            [(2,), (3,), (4,)],
        )
        self._assert_duckdb_equiv(
            "SELECT COUNT(*) FROM ("
            "SELECT t.id AS id, ROW_NUMBER() OVER (PARTITION BY t.grp ORDER BY t.val DESC) AS rn "
            "FROM t AS t QUALIFY t.id > 1"
            ") AS q",
            [(3,)],
        )
        # Multiple unreferenced windows: keep only one window AND keep its upstream CTE column (`val`).
        self._assert_duckdb_equiv(
            "WITH base AS (SELECT t.id AS id, t.grp AS grp, t.val AS val FROM t AS t), "
            "win AS ("
            "SELECT base.id AS id, "
            "ROW_NUMBER() OVER (PARTITION BY base.grp ORDER BY base.val DESC) AS rn, "
            "SUM(base.val) OVER (PARTITION BY base.grp) AS s "
            "FROM base AS base QUALIFY base.id > 1"
            ") SELECT win.id FROM win AS win",
            [(2,), (3,), (4,)],
        )
        # Nested QUALIFY CTEs: keeping outer's sole window must also keep inner's sole window.
        self._assert_duckdb_equiv(
            "WITH q1 AS ("
            "SELECT t.id AS id, t.val AS val, ROW_NUMBER() OVER (ORDER BY t.id) AS rn1 "
            "FROM t AS t QUALIFY t.id > 1"
            "), q2 AS ("
            "SELECT q1.id AS id, SUM(q1.val) OVER (ORDER BY q1.id) AS s2 "
            "FROM q1 AS q1 QUALIFY q1.id < 4"
            ") SELECT q2.id FROM q2 AS q2",
            [(2,), (3,)],
        )

    def test_alias_refs_in_qualify_having_group_by_and_window_live_duckdb(self) -> None:
        # Unqualified alias in QUALIFY
        self._assert_duckdb_equiv(
            "SELECT q.id FROM ("
            "SELECT t.id AS id, ROW_NUMBER() OVER (PARTITION BY t.grp ORDER BY t.val DESC) AS rn "
            "FROM t AS t QUALIFY rn = 1"
            ") AS q",
            [(2,), (4,)],
        )
        # Unqualified alias in HAVING
        self._assert_duckdb_equiv(
            "SELECT q.grp FROM ("
            "SELECT t.grp AS grp, SUM(t.val) AS s FROM t AS t GROUP BY t.grp HAVING s > 25"
            ") AS q",
            [(1,), (2,)],
        )
        # Unqualified alias in GROUP BY
        self._assert_duckdb_equiv(
            "SELECT q.id FROM ("
            "SELECT t.id AS id, t.val % 2 AS parity FROM t AS t GROUP BY t.id, parity"
            ") AS q",
            [(1,), (2,), (3,), (4,)],
        )
        # Unqualified alias in named WINDOW clause
        self._assert_duckdb_equiv(
            "SELECT q.rn FROM ("
            "SELECT t.id AS id, t.grp + 1 AS g, ROW_NUMBER() OVER w AS rn "
            "FROM t AS t WINDOW w AS (PARTITION BY g ORDER BY t.val)"
            ") AS q",
            [(1,), (1,), (2,), (2,)],
            check_full_optimize=False,
        )
        # Correlated subquery inside QUALIFY referencing SELECT alias
        self._assert_duckdb_equiv(
            "SELECT q.id FROM ("
            "SELECT t.id AS id, t.grp + 10 AS g, ROW_NUMBER() OVER (ORDER BY t.id) AS rn "
            "FROM t AS t QUALIFY EXISTS (SELECT 1 WHERE g > 11)"
            ") AS q",
            [(3,), (4,)],
            check_full_optimize=False,
        )
        # Correlated scalar subquery inside named WINDOW referencing SELECT alias
        self._assert_duckdb_equiv(
            "SELECT q.rn FROM ("
            "SELECT t.id AS id, t.grp + 1 AS g, ROW_NUMBER() OVER w AS rn "
            "FROM t AS t WINDOW w AS (PARTITION BY (SELECT g) ORDER BY t.val)"
            ") AS q",
            [(1,), (1,), (2,), (2,)],
            check_full_optimize=False,
        )
        # Inline QUALIFY window with scalar subquery referencing SELECT alias
        self._assert_duckdb_equiv(
            "SELECT q.id FROM ("
            "SELECT t.id AS id, t.val * 2 AS v2 "
            "FROM t AS t QUALIFY ROW_NUMBER() OVER (PARTITION BY t.grp ORDER BY (SELECT v2) DESC) = 1"
            ") AS q",
            [(2,), (4,)],
            check_full_optimize=False,
        )

    def test_qualify_union_and_per_root_journal_revert_live_duckdb(self) -> None:
        # UNION ALL with QUALIFY branch
        self._assert_duckdb_equiv(
            "SELECT u.id FROM ("
            "SELECT t.id AS id, ROW_NUMBER() OVER (PARTITION BY t.grp ORDER BY t.val) AS rn "
            "FROM t AS t QUALIFY t.id > 1 "
            "UNION ALL "
            "SELECT t.id AS id, t.val AS rn FROM t AS t WHERE t.id = 1"
            ") AS u",
            [(1,), (2,), (3,), (4,)],
        )
        # UNION ALL BY NAME with QUALIFY branch
        self._assert_duckdb_equiv(
            "SELECT u.id FROM ("
            "SELECT t.id AS id, ROW_NUMBER() OVER (ORDER BY t.id) AS rn "
            "FROM t AS t QUALIFY t.id > 2 "
            "UNION ALL BY NAME "
            "SELECT t.id AS id FROM t AS t WHERE t.id = 1"
            ") AS u",
            [(1,), (3,), (4,)],
            check_full_optimize=False,
        )
        # Dead QUALIFY CTE is still removed cleanly
        dead_sql = (
            "WITH dead AS ("
            "SELECT t.id AS id, ROW_NUMBER() OVER (ORDER BY t.id) AS rn "
            "FROM t AS t QUALIFY t.id > 1"
            ") SELECT t.id AS id FROM t AS t"
        )
        dead_pruned = pushdown_projections(sqlglot.parse_one(dead_sql, read="duckdb")).sql("duckdb")
        self.assertEqual(dead_pruned, "SELECT t.id AS id FROM t AS t")
        self.assertEqual(
            sorted(self.con.execute(dead_pruned).fetchall()),
            [(1,), (2,), (3,), (4,)],
        )

        # Per-root reachability + Journal/revert on a 2-window QUALIFY CTE
        multi_root_sql = (
            "WITH base AS (SELECT t.id AS id, t.grp AS grp, t.val AS val FROM t AS t), "
            "win AS ("
            "SELECT base.id AS id, "
            "ROW_NUMBER() OVER (PARTITION BY base.grp ORDER BY base.id) AS rn1, "
            "SUM(base.val) OVER (ORDER BY base.id) AS s2 "
            "FROM base AS base QUALIFY base.id > 1"
            ") SELECT win.s2 AS out0, win.id AS out1 FROM win AS win"
        )
        tree = sqlglot.parse_one(multi_root_sql, read="duckdb")
        orig_sql = tree.sql("duckdb")
        reach = projection_reachability(tree, whole_query=False)
        for root_idx in (0, 1):
            journal = Journal()
            prune_projections(reach, root=root_idx, journal=journal)
            pruned_sql = tree.sql("duckdb")
            self.assertEqual(
                sorted(self.con.execute(pruned_sql).fetchall(), key=str),
                sorted(
                    [(r[root_idx],) for r in self.con.execute(orig_sql).fetchall()],
                    key=str,
                ),
            )
            revert(journal)
            self.assertEqual(tree.sql("duckdb"), orig_sql)

    def test_unused_extra_window_still_pruned_when_another_window_is_used(self) -> None:
        sql = (
            "SELECT q.rn FROM ("
            "SELECT t.id AS id, "
            "SUM(t.val) OVER (PARTITION BY t.grp) AS unused_win, "
            "ROW_NUMBER() OVER (PARTITION BY t.grp ORDER BY t.val) AS rn "
            "FROM t AS t QUALIFY t.id >= 1"
            ") AS q"
        )
        pruned = pushdown_projections(sqlglot.parse_one(sql, read="duckdb")).sql("duckdb")
        self.assertNotIn("unused_win", pruned)
        self.assertIn("rn", pruned)


if __name__ == "__main__":
    unittest.main()
