from __future__ import annotations

import unittest

import duckdb

from sqlglot import parse_one
from sqlglot.optimizer import optimize
from sqlglot.optimizer.eliminate_ctes import eliminate_ctes
from sqlglot.optimizer.eliminate_subqueries import eliminate_subqueries


class TestOptElim2CteAndLateral(unittest.TestCase):
    def setUp(self) -> None:
        self.con = duckdb.connect()
        self.con.execute(
            """
            CREATE TABLE a (id INT, x INT);
            INSERT INTO a VALUES (1, 10), (2, 20);
            CREATE TABLE b (id INT, v INT);
            INSERT INTO b VALUES (1, 100), (2, 200);
            CREATE TABLE c (id INT, x INT);
            INSERT INTO c VALUES (1, 5), (2, 6);
            CREATE TABLE t (x INT, y INT);
            INSERT INTO t VALUES (1, 10), (2, 20);
            CREATE TABLE u (z INT);
            INSERT INTO u VALUES (99);
            CREATE TABLE ta (id INT, x INT, arr INT[]);
            INSERT INTO ta VALUES (1, 10, [1, 2]), (2, 20, [3]), (3, 30, []);
            CREATE TABLE ua (id INT, z INT, arr INT[]);
            INSERT INTO ua VALUES (1, 100, [7, 8]), (2, 200, [9]);
            CREATE TABLE u_noarr (id INT, z INT);
            INSERT INTO u_noarr VALUES (1, 100), (2, 200);
            CREATE TABLE ts (id INT, items STRUCT(k INT, vals INT[])[]);
            INSERT INTO ts VALUES (1, [{'k': 1, 'vals': [10, 20]}, {'k': 2, 'vals': [30]}]), (2, []);
            """
        )
        self.schema = {
            "a": {"id": "INT", "x": "INT"},
            "b": {"id": "INT", "v": "INT"},
            "c": {"id": "INT", "x": "INT"},
            "t": {"x": "INT", "y": "INT"},
            "u": {"z": "INT"},
            "ta": {"id": "INT", "x": "INT", "arr": "ARRAY<INT>"},
            "ua": {"id": "INT", "z": "INT", "arr": "ARRAY<INT>"},
            "u_noarr": {"id": "INT", "z": "INT"},
            "ts": {"id": "INT", "items": "ARRAY<STRUCT<k INT, vals ARRAY<INT>>>"},
        }

    def tearDown(self) -> None:
        self.con.close()

    def _assert_duckdb_parity(self, sql: str) -> None:
        expected = self.con.execute(sql).fetchall()

        opt_sql = optimize(parse_one(sql, read="duckdb"), schema=self.schema, dialect="duckdb").sql(
            "duckdb"
        )
        self.assertEqual(
            self.con.execute(opt_sql).fetchall(),
            expected,
            f"optimize() mismatch:\n  orig: {sql}\n  opt:  {opt_sql}",
        )

        # Also verify standalone eliminate_subqueries + eliminate_ctes without qualify/merge
        es = eliminate_subqueries(parse_one(sql, read="duckdb"))
        root_with = es.args.get("with_")
        if root_with is not None:
            cte_names = [cte.alias.lower() for cte in root_with.expressions if cte.alias]
            self.assertEqual(
                len(cte_names),
                len(set(cte_names)),
                f"Duplicate case-folded root CTE names {cte_names} in: {es.sql('duckdb')}",
            )
        es_ec_sql = eliminate_ctes(es).sql("duckdb")
        self.assertEqual(
            self.con.execute(es_ec_sql).fetchall(),
            expected,
            f"eliminate_subqueries+eliminate_ctes mismatch:\n  orig: {sql}\n  out:  {es_ec_sql}",
        )

    def test_2a_hoisted_cte_and_derived_not_captured_by_unhoisted_intermediate_cte(self) -> None:
        cases = [
            (
                "materialized_same_name_cte",
                "SELECT o.id, ("
                "  WITH tmp AS MATERIALIZED (SELECT id, x + o.x AS x FROM a) "
                "  SELECT tmp.x + ("
                "    WITH tmp AS MATERIALIZED (SELECT id, v AS x FROM b) "
                "    SELECT tmp.x FROM tmp WHERE tmp.id = o.id LIMIT 1"
                "  ) "
                "  FROM tmp JOIN c AS o ON tmp.id = o.id WHERE o.id = 1 LIMIT 1"
                ") AS r FROM c AS o ORDER BY o.id",
            ),
            (
                "plain_same_name_cte",
                "SELECT o.id, ("
                "  WITH tmp AS (SELECT id, x + o.x AS x FROM a) "
                "  SELECT tmp.x + ("
                "    WITH tmp AS (SELECT id, v AS x FROM b) "
                "    SELECT tmp.x FROM tmp WHERE tmp.id = o.id LIMIT 1"
                "  ) "
                "  FROM tmp WHERE tmp.id = o.id LIMIT 1"
                ") AS r FROM c AS o ORDER BY o.id",
            ),
            (
                "derived_table_same_alias_as_unhoisted_cte",
                "SELECT o.id, ("
                "  WITH tmp AS (SELECT id, x + o.x AS x FROM a) "
                "  SELECT tmp.x + ("
                "    SELECT tmp.x FROM (SELECT id, v AS x FROM b) AS tmp "
                "    WHERE tmp.id = o.id LIMIT 1"
                "  ) "
                "  FROM tmp WHERE tmp.id = o.id LIMIT 1"
                ") AS r FROM c AS o ORDER BY o.id",
            ),
            (
                "recursive_intermediate_cte_shadows_inner_cte",
                "SELECT ("
                "  WITH RECURSIVE tmp AS ("
                "    SELECT 1 AS x UNION ALL SELECT x + 1 FROM tmp WHERE x < 2"
                "  ) "
                "  SELECT MAX(tmp.x) + ("
                "    WITH tmp AS (SELECT 100 AS x) SELECT tmp.x FROM tmp LIMIT 1"
                "  ) FROM tmp"
                ") AS r",
            ),
            (
                "case_folded_intermediate_cte_alias",
                "SELECT o.id, ("
                "  WITH TMP AS MATERIALIZED (SELECT id, x + o.x AS x FROM a) "
                "  SELECT TMP.x + ("
                "    WITH tmp AS MATERIALIZED (SELECT id, v AS x FROM b) "
                "    SELECT tmp.x FROM tmp WHERE tmp.id = o.id LIMIT 1"
                "  ) "
                "  FROM TMP WHERE TMP.id = o.id LIMIT 1"
                ") AS r FROM c AS o ORDER BY o.id",
            ),
            (
                "dedup_must_not_reuse_root_cte_shadowed_by_unhoisted_cte",
                "WITH tmp AS (SELECT id, v AS x FROM b ORDER BY id LIMIT 10) "
                "SELECT o.id, ("
                "  WITH tmp AS MATERIALIZED (SELECT id, x + o.x AS x FROM a) "
                "  SELECT tmp.x + ("
                "    SELECT s.x FROM (SELECT id, v AS x FROM b ORDER BY id LIMIT 10) AS s "
                "    WHERE s.id = o.id LIMIT 1"
                "  ) "
                "  FROM tmp WHERE tmp.id = o.id LIMIT 1"
                ") AS r FROM c AS o ORDER BY o.id",
            ),
            (
                "inner_cte_inside_body_of_unhoisted_recursive_cte",
                "SELECT ("
                "  WITH RECURSIVE tmp AS ("
                "    SELECT (WITH tmp AS (SELECT 10 AS x) SELECT x FROM tmp LIMIT 1) AS x "
                "    UNION ALL "
                "    SELECT x + 1 FROM tmp WHERE x < 11"
                "  ) "
                "  SELECT MAX(x) FROM tmp"
                ") AS r",
            ),
            (
                "inner_cte_inside_body_of_unhoisted_correlated_cte",
                "SELECT o.id, ("
                "  WITH tmp AS MATERIALIZED ("
                "    SELECT a.id, a.x + o.x + ("
                "      WITH tmp AS MATERIALIZED (SELECT v FROM b WHERE id = 1 LIMIT 1) "
                "      SELECT v FROM tmp"
                "    ) AS x FROM a"
                "  ) "
                "  SELECT tmp.x FROM tmp WHERE tmp.id = o.id LIMIT 1"
                ") AS r FROM c AS o ORDER BY o.id",
            ),
            (
                "transitive_unhoisted_cte_shadows_inner_cte",
                "SELECT o.id, ("
                "  WITH base AS MATERIALIZED (SELECT id, x + o.x AS x FROM a), "
                "       tmp AS MATERIALIZED (SELECT id, x FROM base) "
                "  SELECT tmp.x + ("
                "    WITH tmp AS MATERIALIZED (SELECT id, v AS x FROM b) "
                "    SELECT tmp.x FROM tmp WHERE tmp.id = o.id LIMIT 1"
                "  ) "
                "  FROM tmp WHERE tmp.id = o.id LIMIT 1"
                ") AS r FROM c AS o ORDER BY o.id",
            ),
            (
                "sibling_cte_body_shadows_earlier_unhoisted_cte",
                "SELECT o.id, ("
                "  WITH base AS MATERIALIZED (SELECT id, x + o.x AS x FROM a), "
                "       tmp AS MATERIALIZED ("
                "         SELECT base.id, base.x + ("
                "           WITH base AS MATERIALIZED (SELECT id, v AS x FROM b) "
                "           SELECT base.x FROM base WHERE base.id = o.id LIMIT 1"
                "         ) AS x FROM base"
                "       ) "
                "  SELECT tmp.x FROM tmp WHERE tmp.id = o.id LIMIT 1"
                ") AS r FROM c AS o ORDER BY o.id",
            ),
            (
                "descendant_unhoisted_cte_collides_with_renamed_cte",
                "WITH x AS MATERIALIZED (SELECT 1 AS v) "
                "SELECT o.id, ("
                "  WITH x AS MATERIALIZED (SELECT id, v FROM b) "
                "  SELECT ("
                "    WITH x_2 AS MATERIALIZED (SELECT id, x + o.x AS v FROM a) "
                "    SELECT x.v + x_2.v FROM x JOIN x_2 ON x.id = x_2.id "
                "    WHERE x.id = o.id LIMIT 1"
                "  ) "
                ") + (SELECT v FROM x LIMIT 1) AS r FROM c AS o ORDER BY o.id",
            ),
            (
                "parenthesized_subquery_attached_with_ancestor_dedup",
                "WITH tmp AS (SELECT id, v AS x FROM b ORDER BY id LIMIT 10) "
                "SELECT o.id, ("
                "  WITH tmp AS MATERIALIZED (SELECT id, x + o.x AS x FROM a) "
                "  ("
                "    SELECT tmp.x + ("
                "      SELECT s.x FROM (SELECT id, v AS x FROM b ORDER BY id LIMIT 10) AS s "
                "      WHERE s.id = o.id LIMIT 1"
                "    ) AS x "
                "    FROM tmp WHERE tmp.id = o.id"
                "  ) LIMIT 1"
                ") AS r FROM c AS o ORDER BY o.id",
            ),
            (
                "parenthesized_subquery_attached_with_descendant_dedup",
                "WITH tmp AS (SELECT id, v AS x FROM b ORDER BY id LIMIT 10) "
                "SELECT o.id, ("
                "  WITH s AS (SELECT id, v AS x FROM b ORDER BY id LIMIT 10) "
                "  SELECT ("
                "    WITH tmp AS MATERIALIZED (SELECT id, x + o.x AS x FROM a) "
                "    (SELECT s.x + tmp.x AS x FROM s JOIN tmp ON s.id = tmp.id WHERE s.id = o.id) "
                "    LIMIT 1"
                "  ) "
                ") + (SELECT x FROM tmp WHERE id = 1 LIMIT 1) AS r "
                "FROM c AS o ORDER BY o.id",
            ),
            (
                "case_insensitive_taken_collision_on_shadowed_rename",
                "WITH TMP_2 AS MATERIALIZED (SELECT 1000 AS x) "
                "SELECT o.id, ("
                "  WITH tmp AS MATERIALIZED (SELECT id, x + o.x AS x FROM a) "
                "  SELECT tmp.x + ("
                "    WITH tmp AS MATERIALIZED (SELECT id, v AS x FROM b) "
                "    SELECT tmp.x FROM tmp WHERE tmp.id = o.id LIMIT 1"
                "  ) "
                "  FROM tmp WHERE tmp.id = o.id LIMIT 1"
                ") + (SELECT x FROM TMP_2 LIMIT 1) AS r "
                "FROM c AS o ORDER BY o.id",
            ),
        ]
        for label, sql in cases:
            with self.subTest(label=label):
                self._assert_duckdb_parity(sql)

    def test_2b_duckdb_implicit_lateral_derived_tables_not_hoisted(self) -> None:
        cases = [
            (
                "simple_qualified_lateral_derived",
                "SELECT t.x, d.val FROM t, (SELECT t.x + 1 AS val) AS d ORDER BY t.x",
            ),
            (
                "simple_unqualified_fromless_lateral_derived",
                "SELECT t.x, d.val FROM t, (SELECT x + 1 AS val) AS d ORDER BY t.x",
            ),
            (
                "unqualified_outer_with_local_lateral_alias",
                "SELECT t.x, d.doubled FROM t, "
                "(SELECT x + 1 AS val, val * 2 AS doubled) AS d ORDER BY t.x",
            ),
            (
                "nested_derived_referencing_inner_preceding_sibling",
                "SELECT t.x, d1.val FROM t, "
                "(SELECT d2.val FROM u AS t, (SELECT t.z AS val) AS d2) AS d1 ORDER BY t.x",
            ),
            (
                "nested_derived_referencing_outer_past_later_same_alias",
                "SELECT t.x, d1.val FROM t, "
                "(SELECT d2.val FROM (SELECT t.x AS val) AS d2, u AS t) AS d1 ORDER BY t.x",
            ),
            (
                "nested_derived_referencing_outer_past_right_join_lhs",
                "SELECT t.x, d1.val FROM t, "
                "(SELECT d2.val FROM u AS t RIGHT JOIN (SELECT t.x AS val) AS d2 ON TRUE) AS d1 "
                "ORDER BY t.x",
            ),
            (
                "union_all_lateral_derived",
                "SELECT t.x, d.val FROM t JOIN "
                "(SELECT t.x AS val UNION ALL SELECT t.y AS val) AS d ON TRUE "
                "ORDER BY t.x, d.val",
            ),
            (
                "local_cte_inside_lateral_derived",
                "SELECT t.x, d.val FROM t JOIN "
                "(WITH cte AS (SELECT t.x AS val) SELECT cte.val FROM cte) AS d ON TRUE "
                "ORDER BY t.x",
            ),
            (
                "local_cte_inside_lateral_derived_past_inner_same_alias",
                "SELECT t.x, d.val FROM t JOIN "
                "(WITH cte AS (SELECT t.x AS val) SELECT cte.val FROM u AS t, cte) AS d ON TRUE "
                "ORDER BY t.x",
            ),
            (
                "scalar_subquery_inside_lateral_derived",
                "SELECT t.x, d.val FROM t, "
                "(SELECT (SELECT MAX(u.z) + t.x FROM u) AS val) AS d ORDER BY t.x",
            ),
            (
                "explicit_lateral_inside_derived_referencing_outer",
                "SELECT t.x, d1.val FROM t, "
                "(SELECT d2.val FROM LATERAL (SELECT t.x AS val) AS d2, u AS t) AS d1 ORDER BY t.x",
            ),
            (
                "right_join_nested_rhs_sibling_lateral_derived",
                "SELECT d.val FROM a RIGHT JOIN "
                "(u JOIN (SELECT u.z + 1 AS val) AS d ON TRUE) ON FALSE ORDER BY d.val NULLS LAST",
            ),
            (
                "table_column_whole_row_lateral_derived",
                "SELECT t.x, d.row_t.y AS ry FROM t, (SELECT t AS row_t) AS d ORDER BY t.x",
            ),
            (
                "case_folded_upper_alias_lateral_derived",
                "SELECT T.x, d.val FROM t AS T, (SELECT t.x + 1 AS val) AS d ORDER BY T.x",
            ),
            (
                "case_folded_upper_ref_lateral_derived",
                "SELECT t.x, d.val FROM t, (SELECT T.x + 1 AS val) AS d ORDER BY t.x",
            ),
            (
                "subquery_attached_with_inside_lateral_derived",
                "SELECT t.x, d1.val FROM t, ("
                "  SELECT (WITH cte AS (SELECT t.x AS val) (SELECT cte.val FROM cte) LIMIT 1) AS val"
                ") AS d1 ORDER BY t.x",
            ),
            (
                "union_all_order_by_limit_lateral_derived",
                "SELECT t.x, d.val FROM t, "
                "(SELECT t.x AS val UNION ALL SELECT t.y AS val ORDER BY val DESC LIMIT 1) AS d "
                "ORDER BY t.x, d.val",
            ),
            (
                "semi_join_on_subquery_inside_lateral_derived",
                "SELECT t.x, d.z FROM t, ("
                "  SELECT u.z FROM u SEMI JOIN a AS t ON EXISTS (SELECT 1 WHERE t.x = 10)"
                ") AS d ORDER BY t.x, d.z",
            ),
            (
                "where_and_having_select_alias_vs_outer_col",
                "SELECT t.x, d.val FROM t, (SELECT 99 AS x, 1 AS val WHERE x = 1) AS d ORDER BY t.x",
            ),
            (
                "correlated_exists_outer_alias_not_over_shadowed_by_derived_sibling",
                "SELECT t.x FROM t WHERE EXISTS ("
                "  SELECT 1 FROM (SELECT d2.val FROM u AS t JOIN (SELECT t.x AS val) AS d2 ON TRUE) AS d1"
                ") ORDER BY t.x",
            ),
        ]
        for label, sql in cases:
            with self.subTest(label=label):
                if label == "correlated_exists_outer_alias_not_over_shadowed_by_derived_sibling":
                    # Standalone eliminate_subqueries must stay conservative under can_be_correlated=True
                    expected = self.con.execute(sql).fetchall()
                    es = eliminate_ctes(eliminate_subqueries(parse_one(sql, read="duckdb"))).sql(
                        "duckdb"
                    )
                    self.assertEqual(self.con.execute(es).fetchall(), expected, es)
                else:
                    self._assert_duckdb_parity(sql)

        # Shadowed outer unqualified columns (SHADOWED_OUTER_META) and unqualified outer refs
        # alongside a local FROM source are qualified/tagged by optimize().
        for label, sql in (
            (
                "shadowed_outer_scalar_subquery_meta",
                "SELECT t.x, d.val FROM t, (SELECT (SELECT x FROM u AS t LIMIT 1) AS val) AS d "
                "ORDER BY t.x",
            ),
            (
                "unqualified_outer_col_with_local_from_table",
                "SELECT t.x, d.val FROM t, (SELECT x + z AS val FROM u) AS d ORDER BY t.x",
            ),
        ):
            with self.subTest(label=label):
                expected = self.con.execute(sql).fetchall()
                opt_sql = optimize(
                    parse_one(sql, read="duckdb"), schema=self.schema, dialect="duckdb"
                ).sql("duckdb")
                self.assertEqual(self.con.execute(opt_sql).fetchall(), expected, opt_sql)

        # Positive control: self-contained outer derived table (whose inner d2 references inner u AS t)
        # can still be hoisted to a root CTE while keeping d2 inline inside d1.
        self_contained = eliminate_subqueries(
            parse_one(
                "SELECT t.x, d1.val FROM t, "
                "(SELECT d2.val FROM u AS t, (SELECT t.z AS val) AS d2) AS d1",
                read="duckdb",
            )
        )
        root_with = self_contained.args.get("with_")
        self.assertIsNotNone(root_with)
        self.assertEqual([cte.alias for cte in root_with.expressions], ["d1"])

        # Positive control: optimize() expands local lateral column aliases so d is still hoisted,
        # while schema-less standalone eliminate_subqueries() stays conservative on bare identifiers.
        local_alias_sql = (
            "SELECT t.x, d.val FROM t, (SELECT 1 AS k, k + 1 AS val) AS d ORDER BY t.x"
        )
        local_alias_opt = optimize(
            parse_one(local_alias_sql, read="duckdb"), schema=self.schema, dialect="duckdb"
        )
        self.assertEqual(
            self.con.execute(local_alias_opt.sql("duckdb")).fetchall(),
            self.con.execute(local_alias_sql).fetchall(),
        )
        local_alias_es = eliminate_subqueries(parse_one(local_alias_sql, read="duckdb"))
        self.assertIsNone(local_alias_es.args.get("with_"))

    def test_2b_nested_lateral_and_unnest_duckdb_parity(self) -> None:
        cases = [
            (
                "derived_unnest_outer_arr",
                "SELECT ta.id, d.v FROM ta, (SELECT v FROM UNNEST(ta.arr) AS _(v)) AS d "
                "ORDER BY ta.id, d.v",
            ),
            (
                "derived_unnest_then_nested_derived",
                "SELECT ta.id, d.v, d.w FROM ta, ("
                "  SELECT u1.v, d2.w FROM UNNEST(ta.arr) AS u1(v), "
                "  (SELECT u1.v + ta.x AS w) AS d2"
                ") AS d ORDER BY ta.id, d.v",
            ),
            (
                "outer_unnest_then_derived",
                "SELECT ta.id, u1.v, d.w FROM ta, UNNEST(ta.arr) AS u1(v), "
                "(SELECT u1.v * 10 AS w) AS d ORDER BY ta.id, u1.v",
            ),
            (
                "derived_with_chained_lateral_and_unnest",
                "SELECT ta.id, d.v, d.s FROM ta, ("
                "  SELECT u1.v, l2.s FROM UNNEST(ta.arr) AS u1(v), "
                "  LATERAL (SELECT u1.v + l3.k AS s FROM LATERAL (SELECT ta.x + u1.v AS k) AS l3) AS l2"
                ") AS d ORDER BY ta.id, d.v",
            ),
            (
                "double_nested_unnest_with_derived",
                "SELECT ta.id, d.v, d.v2 FROM ta, ("
                "  SELECT u1.v, d2.v2 FROM UNNEST(ta.arr) AS u1(v), "
                "  (SELECT u2.v2 FROM UNNEST([u1.v, u1.v + ta.x]) AS u2(v2)) AS d2"
                ") AS d ORDER BY ta.id, d.v, d.v2",
            ),
            (
                "unnest_outer_past_later_same_alias",
                "SELECT t.id, d.v, d.z FROM ta AS t, ("
                "  SELECT u1.v, t.z FROM UNNEST(t.arr) AS u1(v), ua AS t"
                ") AS d ORDER BY t.id, d.v, d.z",
            ),
            (
                "unnest_inner_preceding_same_alias",
                "SELECT t.id, d.v FROM ta AS t, ("
                "  SELECT u1.v FROM ua AS t, UNNEST(t.arr) AS u1(v)"
                ") AS d ORDER BY t.id, d.v",
            ),
            (
                "lateral_with_cte_referencing_unnest_and_outer",
                "SELECT ta.id, u1.v, d.w FROM ta, UNNEST(ta.arr) AS u1(v), "
                "(WITH cte AS (SELECT u1.v + ta.x AS w) SELECT cte.w FROM cte) AS d "
                "ORDER BY ta.id, u1.v",
            ),
            (
                "lateral_union_all_with_unnest",
                "SELECT ta.id, d.v FROM ta, LATERAL ("
                "  SELECT u1.v FROM UNNEST(ta.arr) AS u1(v) "
                "  UNION ALL "
                "  SELECT d2.v FROM (SELECT ta.x AS v) AS d2"
                ") AS d ORDER BY ta.id, d.v",
            ),
            (
                "left_join_derived_unnest_empty_array",
                "SELECT ta.id, d.v FROM ta LEFT JOIN "
                "(SELECT u1.v FROM UNNEST(ta.arr) AS u1(v)) AS d ON TRUE "
                "ORDER BY ta.id, d.v NULLS LAST",
            ),
            (
                "right_join_rhs_unnest_and_derived",
                "SELECT d.w FROM ta RIGHT JOIN ("
                "  ua JOIN UNNEST(ua.arr) AS u1(v) ON TRUE "
                "  JOIN (SELECT u1.v + ua.z AS w) AS d ON TRUE"
                ") ON FALSE ORDER BY d.w NULLS LAST",
            ),
            (
                "unnest_inside_derived_past_right_join_same_alias",
                "SELECT t.id, d1.v FROM ta AS t, ("
                "  SELECT d2.v FROM u_noarr AS t RIGHT JOIN "
                "  (SELECT u1.v FROM UNNEST(t.arr) AS u1(v)) AS d2 ON TRUE"
                ") AS d1 ORDER BY t.id, d1.v NULLS LAST",
            ),
            (
                "explicit_lateral_unnest_past_right_join_same_alias",
                "SELECT t.id, d1.v FROM ta AS t, ("
                "  SELECT u1.v FROM u_noarr AS t RIGHT JOIN "
                "  LATERAL UNNEST(t.arr) AS u1(v) ON TRUE"
                ") AS d1 ORDER BY t.id, d1.v NULLS LAST",
            ),
            (
                "direct_unnest_past_right_join_same_alias",
                "SELECT t.id, d1.v FROM ta AS t, ("
                "  SELECT u1.v FROM u_noarr AS t RIGHT JOIN "
                "  UNNEST(t.arr) AS u1(v) ON TRUE"
                ") AS d1 ORDER BY t.id, d1.v NULLS LAST",
            ),
            (
                "explicit_lateral_subquery_past_right_join_same_alias",
                "SELECT t.id, d1.v FROM ta AS t, ("
                "  SELECT l.v FROM u_noarr AS t RIGHT JOIN "
                "  LATERAL (SELECT t.x AS v) AS l ON TRUE"
                ") AS d1 ORDER BY t.id, d1.v NULLS LAST",
            ),
            (
                "nested_struct_array_unnest_and_lateral",
                "SELECT ts.id, d.k, d.v FROM ts, ("
                "  SELECT e.item.k AS k, l.v FROM UNNEST(ts.items) AS e(item), "
                "  LATERAL (SELECT v FROM (SELECT u2.v FROM UNNEST(e.item.vals) AS u2(v)) AS d2) AS l"
                ") AS d ORDER BY ts.id, d.k, d.v",
            ),
            (
                "tvf_range_and_unnest_in_derived",
                "SELECT ta.id, d.r, d.v FROM ta, ("
                "  SELECT rg.r, u1.v FROM RANGE(1, ta.id + 1) AS rg(r), "
                "  (SELECT u1.v FROM UNNEST(ta.arr) AS u1(v) WHERE u1.v >= rg.r) AS u1"
                ") AS d ORDER BY ta.id, d.r, d.v",
            ),
            (
                "exists_subquery_with_unnest_inside_derived",
                "SELECT ta.id, d.z FROM ta, ("
                "  SELECT u_noarr.z FROM u_noarr "
                "  WHERE EXISTS (SELECT 1 FROM UNNEST(ta.arr) AS u1(v) WHERE u1.v = u_noarr.id)"
                ") AS d ORDER BY ta.id, d.z",
            ),
            (
                "three_deep_derived_lateral_cte_unnest",
                "SELECT ta.id, d1.total FROM ta, ("
                "  SELECT l.total FROM LATERAL ("
                "    WITH cte AS (SELECT u1.v FROM UNNEST(ta.arr) AS u1(v)) "
                "    SELECT d2.total FROM (SELECT SUM(cte.v) + ta.x AS total FROM cte) AS d2"
                "  ) AS l"
                ") AS d1 ORDER BY ta.id",
            ),
            (
                "chained_sibling_unnest_and_derived",
                "SELECT ta.id, d.a, d.b FROM ta, ("
                "  SELECT u1.a, u2.b FROM UNNEST(ta.arr) AS u1(a), "
                "  LATERAL UNNEST([u1.a, u1.a * 10]) AS u2(b), "
                "  (SELECT u2.b + u1.a AS c) AS d2 WHERE d2.c > 2"
                ") AS d ORDER BY ta.id, d.a, d.b",
            ),
            (
                "full_join_rhs_group_unnest_and_lateral",
                "SELECT d.w FROM u_noarr FULL JOIN ("
                "  ta JOIN LATERAL (SELECT u1.v + ta.x AS w FROM UNNEST(ta.arr) AS u1(v)) AS l ON TRUE "
                "  JOIN (SELECT l.w * 2 AS w) AS d ON TRUE"
                ") ON FALSE ORDER BY d.w NULLS LAST",
            ),
            (
                "select_list_unnest_in_derived",
                "SELECT ta.id, d.v FROM ta, (SELECT UNNEST(ta.arr) + ta.x AS v) AS d "
                "ORDER BY ta.id, d.v",
            ),
            (
                "derived_inside_explicit_lateral_with_unnest",
                "SELECT ta.id, l.w FROM ta, LATERAL ("
                "  SELECT d2.v + 1 AS w FROM (SELECT u1.v FROM UNNEST(ta.arr) AS u1(v)) AS d2"
                ") AS l ORDER BY ta.id, l.w",
            ),
            (
                "unqualified_unnest_in_derived",
                "SELECT ta.id, d.v FROM ta, (SELECT u1.v FROM UNNEST(arr) AS u1(v)) AS d "
                "ORDER BY ta.id, d.v",
            ),
            (
                "unqualified_scalar_subquery_on_outer_unnest",
                "SELECT ta.id, u1.v, d.s FROM ta, UNNEST(ta.arr) AS u1(v), "
                "(SELECT (SELECT v + x) AS s) AS d ORDER BY ta.id, u1.v",
            ),
            (
                "semi_join_with_unnest_inside_derived",
                "SELECT ta.id, d.z FROM ta, ("
                "  SELECT u_noarr.z FROM u_noarr SEMI JOIN UNNEST(ta.arr) AS u1(v) ON u1.v = u_noarr.id"
                ") AS d ORDER BY ta.id, d.z",
            ),
            (
                "case_folded_lateral_unnest_alias",
                "SELECT ta.id, d.w FROM ta, UNNEST(ta.arr) AS U1(v), "
                "(SELECT u1.v + ta.x AS w) AS d ORDER BY ta.id, d.w",
            ),
        ]
        for label, sql in cases:
            with self.subTest(label=label):
                self._assert_duckdb_parity(sql)

        # Unqualified UNNEST(arr) alongside a local FROM table requires schema qualification via optimize()
        unqual_with_from = (
            "SELECT ta.id, d.z, d.v FROM ta, "
            "(SELECT u_noarr.z, u1.v FROM u_noarr, UNNEST(arr) AS u1(v)) AS d "
            "ORDER BY ta.id, d.z, d.v"
        )
        expected = self.con.execute(unqual_with_from).fetchall()
        opt_sql = optimize(
            parse_one(unqual_with_from, read="duckdb"), schema=self.schema, dialect="duckdb"
        ).sql("duckdb")
        self.assertEqual(self.con.execute(opt_sql).fetchall(), expected, opt_sql)

        # Positive control: self-contained UNNEST on inner preceding sibling can still be hoisted
        self_contained_unnest = eliminate_subqueries(
            parse_one(
                "SELECT t.id, d.v FROM ta AS t, "
                "(SELECT u1.v FROM ua AS t, UNNEST(t.arr) AS u1(v)) AS d",
                read="duckdb",
            )
        )
        root_with = self_contained_unnest.args.get("with_")
        self.assertIsNotNone(root_with)
        self.assertEqual([cte.alias for cte in root_with.expressions], ["d"])

    def test_2b_right_full_join_outer_preceding_visibility_and_case_folding(self) -> None:
        cases = [
            (
                "cross_join_nested_right_join_lateral",
                "SELECT a.id, l.v FROM ta AS a "
                "CROSS JOIN (u_noarr AS b RIGHT JOIN LATERAL (SELECT a.x AS v) AS l ON TRUE) "
                "ORDER BY a.id, l.v",
            ),
            (
                "cross_join_nested_right_join_unnest",
                "SELECT a.id, u.v FROM ta AS a "
                "CROSS JOIN (u_noarr AS b RIGHT JOIN UNNEST(a.arr) AS u(v) ON TRUE) "
                "ORDER BY a.id, u.v",
            ),
            (
                "comma_join_right_join_lateral",
                "SELECT a.id, l.v FROM ta AS a, "
                "u_noarr AS b RIGHT JOIN LATERAL (SELECT a.x AS v) AS l ON TRUE "
                "ORDER BY a.id, l.v",
            ),
            (
                "comma_join_inner_then_right_join_lateral",
                "SELECT a.id, l.v FROM ta AS a, "
                "u_noarr AS b INNER JOIN ua AS c ON b.id = c.id "
                "RIGHT JOIN LATERAL (SELECT a.x AS v) AS l ON TRUE "
                "ORDER BY a.id, l.v",
            ),
            (
                "left_join_nested_full_join_lateral",
                "SELECT a.id, l.v FROM ta AS a "
                "LEFT JOIN (u_noarr AS b FULL JOIN LATERAL (SELECT a.x AS v) AS l ON FALSE) ON TRUE "
                "ORDER BY a.id, l.v NULLS LAST",
            ),
            (
                "double_nested_right_join_sees_middle_source",
                "SELECT b.id, l.v FROM ta AS a "
                "RIGHT JOIN (ua AS b CROSS JOIN (u_noarr AS c RIGHT JOIN LATERAL (SELECT b.z AS v) AS l ON TRUE)) ON FALSE "
                "ORDER BY b.id, l.v",
            ),
            (
                "parenthesized_right_join_rhs_sees_own_sibling",
                "SELECT b.id, l.v FROM "
                "(ta AS a RIGHT JOIN (ua AS b CROSS JOIN LATERAL (SELECT b.z AS v) AS l) ON FALSE) "
                "ORDER BY b.id, l.v",
            ),
            (
                "double_parenthesized_right_join_rhs_sees_own_sibling",
                "SELECT c.id, l.v FROM "
                "((ta AS a CROSS JOIN u_noarr AS b) RIGHT JOIN (ua AS c CROSS JOIN LATERAL (SELECT c.z AS v) AS l) ON FALSE) "
                "ORDER BY c.id, l.v",
            ),
            (
                "nested_shadowed_alias_binds_inner_not_outer",
                "SELECT outer_a.id, sub.v FROM ta AS a, "
                "(SELECT a.id, l.v FROM ua AS a "
                " CROSS JOIN (u_noarr AS b RIGHT JOIN LATERAL (SELECT a.z AS v) AS l ON TRUE)) AS sub, "
                "ta AS outer_a "
                "WHERE outer_a.id = 1 AND sub.id = 1 ORDER BY outer_a.id, sub.v",
            ),
            (
                "cross_join_nested_right_join_implicit_lateral_derived",
                "SELECT a.id, d.v FROM ta AS a "
                "CROSS JOIN (u_noarr AS b RIGHT JOIN (SELECT a.x AS v) AS d ON TRUE) "
                "ORDER BY a.id, d.v",
            ),
            (
                "comma_join_right_join_implicit_lateral_derived",
                "SELECT a.id, d.v FROM ta AS a, "
                "u_noarr AS b RIGHT JOIN (SELECT a.x AS v) AS d ON TRUE "
                "ORDER BY a.id, d.v",
            ),
            (
                "right_join_lhs_still_hidden_falls_through_to_outer_scope",
                "SELECT a.id, (SELECT COUNT(*) FROM ua AS a "
                " RIGHT JOIN LATERAL (SELECT a.x AS v) AS l ON TRUE) AS cnt "
                "FROM ta AS a ORDER BY a.id",
            ),
            (
                "case_insensitive_enclosing_local_source_inside_subquery_with",
                "SELECT O.id, d.v FROM a AS O, "
                "(SELECT (WITH w AS (SELECT o.x AS k) SELECT w.k FROM w) AS v) AS d "
                "ORDER BY O.id",
            ),
            (
                "case_insensitive_enclosing_table_alias_inside_scalar_subquery",
                "SELECT O.id, (SELECT d.v FROM (SELECT (SELECT o.x) AS v) AS d) AS r "
                "FROM a AS O ORDER BY O.id",
            ),
            (
                "case_insensitive_subquery_attached_with_inside_scalar_subquery",
                "SELECT O.id, ("
                "  SELECT d.v FROM ("
                "    SELECT (WITH w AS (SELECT o.x AS k) (SELECT w.k FROM w) LIMIT 1) AS v"
                "  ) AS d"
                ") AS r FROM a AS O ORDER BY O.id",
            ),
            (
                "ansi_nested_join_on_unnest_owner_is_join",
                "SELECT a.id, ("
                "  SELECT l.v FROM u_noarr AS k "
                "  LEFT JOIN UNNEST([1]) AS a(z) "
                "    RIGHT JOIN LATERAL (SELECT a.x AS v) AS l ON TRUE "
                "  ON TRUE LIMIT 1"
                ") AS v FROM ta AS a ORDER BY a.id",
            ),
            (
                "ansi_nested_join_on_unnest_sibling_has_joins",
                "SELECT a.id, ("
                "  SELECT l.v FROM u_noarr AS k "
                "  LEFT JOIN UNNEST([1]) AS m(z) "
                "    INNER JOIN ua AS a ON m.z = a.id "
                "  ON TRUE "
                "  RIGHT JOIN LATERAL (SELECT a.x AS v) AS l ON TRUE LIMIT 1"
                ") AS v FROM ta AS a ORDER BY a.id",
            ),
            (
                "ansi_nested_join_on_unnest_rhs_inner_join_lateral",
                "SELECT a.id, ("
                "  SELECT l.v FROM ua AS a "
                "  RIGHT JOIN UNNEST([1]) AS m(z) "
                "    INNER JOIN LATERAL (SELECT m.z + a.x AS v) AS l ON TRUE "
                "  ON TRUE LIMIT 1"
                ") AS v FROM ta AS a ORDER BY a.id",
            ),
            (
                "from_unnest_right_join_lateral_hides_lhs",
                "SELECT a.id, ("
                "  SELECT l.v FROM UNNEST([1]) AS a(z) "
                "  RIGHT JOIN LATERAL (SELECT a.x AS v) AS l ON TRUE LIMIT 1"
                ") AS v FROM ta AS a ORDER BY a.id",
            ),
        ]
        for label, sql in cases:
            with self.subTest(label=label):
                self._assert_duckdb_parity(sql)

        # Verify standalone eliminate_subqueries does not hoist d or bind hidden LHS.
        for label, sql in (
            (
                "standalone_cross_right_derived",
                "SELECT a.id, d.v FROM ta AS a "
                "CROSS JOIN (u_noarr AS b RIGHT JOIN (SELECT a.x AS v) AS d ON TRUE) "
                "ORDER BY a.id, d.v",
            ),
            (
                "standalone_comma_right_derived",
                "SELECT a.id, d.v FROM ta AS a, "
                "u_noarr AS b RIGHT JOIN (SELECT a.x AS v) AS d ON TRUE "
                "ORDER BY a.id, d.v",
            ),
            (
                "standalone_case_insensitive_enclosing_alias",
                "SELECT O.id, ("
                "  SELECT d.v FROM ("
                "    SELECT (WITH w AS (SELECT o.x AS k) (SELECT w.k FROM w) LIMIT 1) AS v"
                "  ) AS d"
                ") AS r FROM a AS O ORDER BY O.id",
            ),
        ):
            with self.subTest(label=label):
                rewritten = eliminate_subqueries(parse_one(sql, read="duckdb"))
                self.assertEqual(
                    self.con.execute(rewritten.sql("duckdb")).fetchall(),
                    self.con.execute(sql).fetchall(),
                    rewritten.sql("duckdb"),
                )


if __name__ == "__main__":
    unittest.main()
