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
            """
        )
        self.schema = {
            "a": {"id": "INT", "x": "INT"},
            "b": {"id": "INT", "v": "INT"},
            "c": {"id": "INT", "x": "INT"},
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


if __name__ == "__main__":
    unittest.main()
