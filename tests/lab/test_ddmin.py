from __future__ import annotations

import sqlite3
import unittest

import sqlglot
from sqlglot import ErrorLevel, exp
from tests.lab.ddmin import ddmin_list, minimize_sql


def _buggy_hoist_derived_where_after_right_join(sql: str) -> str:
    """Deliberate buggy transform mimicking BUG-1 (merge_subqueries RIGHT JOIN data loss)."""
    tree = sqlglot.parse_one(sql, read="sqlite")
    if not isinstance(tree, exp.Select):
        return sql
    joins = list(tree.args.get("joins") or [])
    has_right = any(j.side == "RIGHT" for j in joins)
    if not has_right:
        return sql
    for join in joins:
        if join.side or not isinstance(join.this, exp.Subquery):
            continue
        inner = join.this.this
        if not isinstance(inner, exp.Select):
            continue
        inner_where = inner.args.get("where")
        inner_from = inner.args.get("from_")
        if inner_where is None or not isinstance(inner_from, exp.From):
            continue
        if inner_where.find(exp.Select) is None:
            continue
        alias = join.this.args.get("alias")
        tbl = inner_from.this.copy()
        if alias is not None:
            tbl.set("alias", alias.copy())
        join.set("this", tbl)
        alias_name = alias.name if isinstance(alias, exp.TableAlias) else tbl.alias_or_name
        inner_tbl_name = inner_from.this.alias_or_name
        hoisted = inner_where.this.copy()
        for col in hoisted.find_all(exp.Column):
            if col.table == inner_tbl_name:
                col.set("table", exp.to_identifier(alias_name))
        tree.where(hoisted, copy=False)
        break
    return tree.sql(dialect="sqlite")


def _buggy_sqlite_text_add_to_concat(sql: str) -> str:
    """Deliberate buggy transform mimicking BUG-3 (SQLite text '+' rewritten to '||')."""
    tree = sqlglot.parse_one(sql, read="sqlite")

    def _rewrite(node: exp.Expr) -> exp.Expr:
        if isinstance(node, exp.Add) and (node.left.is_string or node.right.is_string):
            return exp.DPipe(this=node.left.copy(), expression=node.right.copy())
        return node

    return tree.transform(_rewrite).sql(dialect="sqlite")


class TestDDMin(unittest.TestCase):
    conn: sqlite3.Connection

    @classmethod
    def setUpClass(cls) -> None:
        cls.conn = sqlite3.connect(":memory:")
        cls.conn.execute("CREATE TABLE t1 (id INT, grp INT, val INT, label VARCHAR)")
        cls.conn.execute("CREATE TABLE t2 (id INT, grp INT, score INT, tag VARCHAR)")
        cls.conn.execute("CREATE TABLE t3 (id INT, ref_id INT, weight INT)")
        cls.conn.executemany(
            "INSERT INTO t1 VALUES (?, ?, ?, ?)",
            [(1, 1, 10, "a"), (2, 1, 0, "b"), (3, 2, -5, "c"), (None, 2, 15, None)],
        )
        cls.conn.executemany(
            "INSERT INTO t2 VALUES (?, ?, ?, ?)",
            [(1, 1, 100, "x"), (2, 1, 50, "y"), (4, 2, 200, "z")],
        )
        cls.conn.executemany(
            "INSERT INTO t3 VALUES (?, ?, ?)",
            [(1, 1, 5), (2, 2, -2), (3, 9, 10)],
        )
        cls.conn.commit()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.conn.close()

    def test_ddmin_list_single_element_logarithmic_steps(self) -> None:
        items = list(range(512))
        calls = 0

        def _pred(subset: list[int]) -> bool:
            nonlocal calls
            calls += 1
            return 371 in subset

        minimized = ddmin_list(items, _pred, min_size=0)
        self.assertEqual(minimized, [371])
        self.assertLessEqual(calls, 30, msg=f"Expected O(log N) calls, got {calls}")

    def test_ddmin_list_pair_dependency_is_1_minimal(self) -> None:
        items = list(range(128))

        def _pred(subset: list[int]) -> bool:
            return 17 in subset and 93 in subset

        minimized = ddmin_list(items, _pred, min_size=0)
        self.assertEqual(minimized, [17, 93])
        # Verify 1-minimality: removing any single element breaks predicate
        for i in range(len(minimized)):
            self.assertFalse(_pred(minimized[:i] + minimized[i + 1 :]))

    def test_ddmin_list_respects_min_size(self) -> None:
        minimized = ddmin_list([10, 20, 30, 40], lambda s: len(s) >= 1, min_size=1)
        self.assertEqual(len(minimized), 1)

    def test_minimize_sql_shrinks_bloated_right_join_divergence_in_sqlite(self) -> None:
        bloated_sql = """
        WITH
          unused_cte_1 AS (SELECT id, val FROM t1 WHERE val > -100),
          unused_cte_2 AS (SELECT id, score FROM t2 WHERE score >= 0),
          unused_cte_3 AS (SELECT id, weight FROM t3 WHERE weight IS NOT NULL)
        SELECT
          a.id,
          a.grp,
          COALESCE(a.val, 0) + 100 AS calc_val,
          CASE WHEN a.val > 0 THEN 'positive_long_label' WHEN a.val < 0 THEN 'negative' ELSE 'zero' END AS bucket,
          d.score,
          c.weight
        FROM t1 AS a
        INNER JOIN (
          SELECT t2.id, t2.grp, t2.score, t2.tag
          FROM t2
          WHERE t2.id NOT IN (SELECT ref_id FROM t3 WHERE ref_id IS NOT NULL)
            AND (t2.score > -999 OR t2.tag = 'extra_noise')
        ) AS d ON a.id = d.id AND a.grp = d.grp
        LEFT JOIN t2 AS noise_j ON a.id = noise_j.id
        RIGHT JOIN t3 AS c ON d.id = c.ref_id
        WHERE (c.weight > -1000 OR c.weight IS NULL)
          AND (a.val IS NULL OR a.val IN (-5, 0, 10, 15, 20, 30, 40))
        ORDER BY c.weight DESC, a.id ASC
        LIMIT 50
        """

        def _reproduces_divergence(cand: str) -> bool:
            try:
                orig_rows = sorted(self.conn.execute(cand).fetchall(), key=str)
                buggy_sql = _buggy_hoist_derived_where_after_right_join(cand)
                if buggy_sql == cand:
                    return False
                buggy_rows = sorted(self.conn.execute(buggy_sql).fetchall(), key=str)
            except Exception:
                return False
            return orig_rows != buggy_rows

        res = minimize_sql(bloated_sql, _reproduces_divergence, read="sqlite", max_steps=250)

        self.assertTrue(_reproduces_divergence(res.minimized_sql))
        self.assertLess(res.minimized_len, res.original_len * 0.45)
        self.assertLess(res.minimized_nodes, res.original_nodes * 0.45)
        self.assertGreater(res.cache_hits, 0)
        self.assertNotIn("unused_cte_1", res.minimized_sql)
        self.assertNotIn("noise_j", res.minimized_sql)
        self.assertNotIn("ORDER BY", res.minimized_sql)
        self.assertNotIn("LIMIT", res.minimized_sql)

    def test_minimize_sql_shrinks_bloated_sqlite_text_add_divergence(self) -> None:
        bloated_sql = """
        WITH
          dead_1 AS (SELECT id, val FROM t1),
          dead_2 AS (SELECT id, score FROM t2)
        SELECT
          a.id,
          a.grp,
          a.val + 99999 AS big_num,
          CASE WHEN a.id = 1 THEN 'long_branch_1' WHEN a.id = 2 THEN 'long_branch_2' ELSE 'long_else' END AS lbl,
          a.label + '55555' AS broken_expr
        FROM t1 AS a
        LEFT JOIN t2 AS b ON a.id = b.id
        LEFT JOIN t3 AS c ON a.id = c.ref_id
        WHERE a.id IN (1, 2, 3, 4, 5, 6, 7, 8)
          AND (a.val > -100 OR a.val IS NULL)
          AND a.grp >= 0
        ORDER BY a.id DESC, a.grp ASC
        LIMIT 25
        """

        def _reproduces_text_add(cand: str) -> bool:
            try:
                orig_rows = sorted(self.conn.execute(cand).fetchall(), key=str)
                buggy_sql = _buggy_sqlite_text_add_to_concat(cand)
                if buggy_sql == cand:
                    return False
                buggy_rows = sorted(self.conn.execute(buggy_sql).fetchall(), key=str)
            except Exception:
                return False
            return orig_rows != buggy_rows

        res = minimize_sql(bloated_sql, _reproduces_text_add, read="sqlite", max_steps=250)

        self.assertTrue(_reproduces_text_add(res.minimized_sql))
        self.assertLess(res.minimized_len, 60, msg=f"Not minimal enough: {res.minimized_sql}")
        self.assertLess(res.minimized_nodes, 16)
        self.assertNotIn("dead_1", res.minimized_sql)
        self.assertNotIn("JOIN", res.minimized_sql)
        self.assertNotIn("WHERE", res.minimized_sql)

    def test_minimize_sql_shrinks_bloated_ast_pattern_across_ctes_and_unions(self) -> None:
        bloated_sql = """
        WITH
          c1 AS (SELECT id, grp, val FROM t1 WHERE val > 0 AND grp IN (1, 2, 3, 4)),
          c2 AS (SELECT id, JSON_EXTRACT(label, '$..a[0:2]') AS jp, val + 10 AS v FROM t1 WHERE id > 0)
        SELECT c1.id, c1.val, COALESCE(c2.jp, 'fallback_string') AS out_jp
        FROM c1
        LEFT JOIN c2 ON c1.id = c2.id
        UNION ALL
        SELECT id, val, 'other_branch_string' FROM t1 WHERE val < 0
        """

        def _has_recursive_json_path(cand: str) -> bool:
            ast = sqlglot.parse_one(cand, read="", error_level=ErrorLevel.RAISE)
            return ast.find(exp.JSONPathRecursive) is not None

        res = minimize_sql(bloated_sql, _has_recursive_json_path, read="", max_steps=200)

        self.assertTrue(_has_recursive_json_path(res.minimized_sql))
        self.assertLess(res.minimized_len, 65, msg=f"Got: {res.minimized_sql}")
        self.assertNotIn("UNION", res.minimized_sql)
        self.assertNotIn("WITH", res.minimized_sql)
        self.assertNotIn("JOIN", res.minimized_sql)

    def test_minimize_sql_verifies_parse_and_handles_non_failing_input(self) -> None:
        sql = "SELECT a.id, a.val FROM t1 AS a WHERE a.id = 1 AND a.val = 10"
        # Non-failing predicate returns unchanged in 1 step
        res_no_fail = minimize_sql(sql, lambda _s: False, read="sqlite", max_steps=50)
        self.assertEqual(res_no_fail.minimized_sql, sql)
        self.assertEqual(res_no_fail.steps, 1)

        # Always-true predicate still guarantees valid parseable SQL output
        res_always = minimize_sql(sql, lambda _s: True, read="sqlite", max_steps=80)
        parsed = sqlglot.parse_one(
            res_always.minimized_sql, read="sqlite", error_level=ErrorLevel.RAISE
        )
        self.assertIsNotNone(parsed)
        self.assertLess(res_always.minimized_len, res_always.original_len)


if __name__ == "__main__":
    unittest.main()
