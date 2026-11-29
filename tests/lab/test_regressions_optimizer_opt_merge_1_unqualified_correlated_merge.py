import sqlite3
import unittest

import duckdb

import sqlglot
from sqlglot.optimizer import optimize, qualify
from sqlglot.optimizer.merge_subqueries import merge_subqueries


class TestOptMerge1UnqualifiedCorrelatedMerge(unittest.TestCase):
    def setUp(self) -> None:
        self.duck = duckdb.connect()
        self.duck.execute("CREATE TABLE a (id INT, v INT)")
        self.duck.execute("INSERT INTO a VALUES (1, 10), (2, -5)")
        self.duck.execute("CREATE TABLE b (id INT, w INT)")
        self.duck.execute("INSERT INTO b VALUES (1, 1), (2, 2)")
        self.schema = {"a": {"id": "INT", "v": "INT"}, "b": {"id": "INT", "w": "INT"}}

        self.sqlite = sqlite3.connect(":memory:")
        self.sqlite.execute("CREATE TABLE a (id INT, v INT)")
        self.sqlite.execute("INSERT INTO a VALUES (1, 10), (2, -5)")
        self.sqlite.execute("CREATE TABLE b (id INT, w INT)")
        self.sqlite.execute("INSERT INTO b VALUES (1, 1), (2, 2)")

    def tearDown(self) -> None:
        self.duck.close()
        self.sqlite.close()

    def _assert_duckdb_equiv(self, sql: str, *, use_schema: bool = True) -> None:
        orig = self.duck.execute(sql).fetchall()
        schema = self.schema if use_schema else None
        if use_schema:
            qualified = qualify.qualify(
                sqlglot.parse_one(sql, read="duckdb"),
                schema=schema,
                dialect="duckdb",
            )
            self.assertEqual(
                self.duck.execute(qualified.sql("duckdb")).fetchall(),
                orig,
                f"qualify mismatch for: {sql}\nqualified: {qualified.sql('duckdb')}",
            )
        optimized = optimize(
            sqlglot.parse_one(sql, read="duckdb"),
            schema=schema,
            dialect="duckdb",
        )
        self.assertEqual(
            self.duck.execute(optimized.sql("duckdb")).fetchall(),
            orig,
            f"optimize(schema={use_schema}) mismatch for: {sql}\noptimized: {optimized.sql('duckdb')}",
        )

    def _assert_sqlite_equiv(self, sql: str, *, use_schema: bool = True) -> None:
        orig = self.sqlite.execute(sql).fetchall()
        schema = self.schema if use_schema else None
        if use_schema:
            qualified = qualify.qualify(
                sqlglot.parse_one(sql, read="sqlite"),
                schema=schema,
                dialect="sqlite",
            )
            self.assertEqual(
                self.sqlite.execute(qualified.sql("sqlite")).fetchall(),
                orig,
                f"qualify mismatch for: {sql}\nqualified: {qualified.sql('sqlite')}",
            )
        optimized = optimize(
            sqlglot.parse_one(sql, read="sqlite"),
            schema=schema,
            dialect="sqlite",
        )
        self.assertEqual(
            self.sqlite.execute(optimized.sql("sqlite")).fetchall(),
            orig,
            f"optimize(schema={use_schema}) mismatch for: {sql}\noptimized: {optimized.sql('sqlite')}",
        )

    def test_duckdb_unqualified_correlated_having_and_qualify_block_unsafe_merge(self) -> None:
        queries = [
            (
                "having_outer_agg_renamed_cte",
                "WITH a_cte AS (SELECT a.id, a.v AS v2 FROM a) "
                "SELECT a_cte.id, (SELECT d.v2 FROM (SELECT b.id AS v2 FROM b GROUP BY b.id HAVING SUM(v2) > 0 LIMIT 1) AS d) AS r "
                "FROM a_cte ORDER BY a_cte.id",
            ),
            (
                "having_outer_agg_transformed_cte_no_silent_flip",
                "WITH a_cte AS (SELECT a.id, -a.v AS v FROM a) "
                "SELECT a_cte.id, (SELECT d.v FROM (SELECT b.id AS v FROM b GROUP BY b.id HAVING SUM(v) > 0 LIMIT 1) AS d) AS r "
                "FROM a_cte ORDER BY a_cte.id",
            ),
            (
                "having_outer_agg_renamed_derived_table",
                "SELECT d_out.id, (SELECT d.v2 FROM (SELECT b.id AS v2 FROM b GROUP BY b.id HAVING SUM(v2) > 0 LIMIT 1) AS d) AS r "
                "FROM (SELECT a.id, a.v AS v2 FROM a) AS d_out ORDER BY d_out.id",
            ),
            (
                "having_outer_agg_transformed_derived_table",
                "SELECT d_out.id, (SELECT d.v FROM (SELECT b.id AS v FROM b GROUP BY b.id HAVING SUM(v) > 0 LIMIT 1) AS d) AS r "
                "FROM (SELECT a.id, -a.v AS v FROM a) AS d_out ORDER BY d_out.id",
            ),
            (
                "qualify_shadowed_renamed_cte",
                "WITH a_cte AS (SELECT a.id, a.v AS v2 FROM a) "
                "SELECT a_cte.id, (SELECT a_cte.id FROM b AS a_cte QUALIFY ROW_NUMBER() OVER () >= 1 AND v2 > 0 ORDER BY a_cte.id LIMIT 1) AS r "
                "FROM a_cte ORDER BY a_cte.id",
            ),
            (
                "qualify_shadowed_transformed_cte_no_silent_flip",
                "WITH a_cte AS (SELECT a.id, -a.v AS v FROM a) "
                "SELECT a_cte.id, (SELECT a_cte.id FROM b AS a_cte QUALIFY ROW_NUMBER() OVER () >= 1 AND v > 0 ORDER BY a_cte.id LIMIT 1) AS r "
                "FROM a_cte ORDER BY a_cte.id",
            ),
            (
                "qualify_shadowed_transformed_derived_table",
                "SELECT d_out.id, (SELECT d_out.id FROM b AS d_out QUALIFY ROW_NUMBER() OVER () >= 1 AND v > 0 ORDER BY d_out.id LIMIT 1) AS r "
                "FROM (SELECT a.id, -a.v AS v FROM a) AS d_out ORDER BY d_out.id",
            ),
            (
                "having_shadowed_transformed_cte_no_silent_flip",
                "WITH a_cte AS (SELECT a.id, -a.v AS v FROM a) "
                "SELECT a_cte.id, (SELECT a_cte.id FROM b AS a_cte GROUP BY a_cte.id HAVING COUNT(a_cte.id) + v > 0 ORDER BY a_cte.id LIMIT 1) AS r "
                "FROM a_cte ORDER BY a_cte.id",
            ),
            (
                "having_outer_agg_cte_ref_col_alias_list",
                "WITH a_cte AS (SELECT a.id, a.v FROM a) "
                "SELECT ds.id, (SELECT d.v2 FROM (SELECT b.id AS v2 FROM b GROUP BY b.id HAVING SUM(v2) > 0 LIMIT 1) AS d) AS r "
                "FROM a_cte AS ds(id, v2) ORDER BY ds.id",
            ),
            (
                "qualify_in_lateral_shadowed_transformed_cte",
                "WITH a_cte AS (SELECT a.id, -a.v AS v FROM a) "
                "SELECT a_cte.id, l.rid FROM a_cte, "
                "LATERAL (SELECT a_cte.id AS rid FROM b AS a_cte QUALIFY ROW_NUMBER() OVER () >= 1 AND v > 0 ORDER BY a_cte.id LIMIT 1) AS l "
                "ORDER BY a_cte.id",
            ),
            (
                "having_in_exists_transformed_cte",
                "WITH a_cte AS (SELECT a.id, -a.v AS v FROM a) "
                "SELECT a_cte.id FROM a_cte "
                "WHERE EXISTS (SELECT b.id AS v FROM b GROUP BY b.id HAVING SUM(v) > 0) "
                "ORDER BY a_cte.id",
            ),
            (
                "qualify_in_union_branch_transformed_cte",
                "WITH a_cte AS (SELECT a.id, -a.v AS v FROM a) "
                "SELECT a_cte.id, (SELECT r FROM ("
                "  SELECT a_cte.id AS r FROM b AS a_cte QUALIFY ROW_NUMBER() OVER () >= 1 AND v > 0 "
                "  UNION ALL SELECT 99 AS r"
                ") AS u ORDER BY r LIMIT 1) AS r "
                "FROM a_cte ORDER BY a_cte.id",
            ),
        ]

        for name, sql in queries:
            for use_schema in (True, False):
                with self.subTest(case=name, use_schema=use_schema):
                    self._assert_duckdb_equiv(sql, use_schema=use_schema)

    def test_sqlite_unqualified_correlated_having_blocks_unsafe_merge(self) -> None:
        queries = [
            (
                "sqlite_having_shadowed_renamed_cte",
                "WITH a_cte AS (SELECT a.id, a.v AS v2 FROM a) "
                "SELECT a_cte.id, (SELECT a_cte.id FROM b AS a_cte GROUP BY a_cte.id HAVING COUNT(a_cte.id) + v2 > 0 ORDER BY a_cte.id LIMIT 1) AS r "
                "FROM a_cte ORDER BY a_cte.id",
            ),
            (
                "sqlite_having_shadowed_transformed_cte_no_silent_flip",
                "WITH a_cte AS (SELECT a.id, -a.v AS v FROM a) "
                "SELECT a_cte.id, (SELECT a_cte.id FROM b AS a_cte GROUP BY a_cte.id HAVING COUNT(a_cte.id) + v > 0 ORDER BY a_cte.id LIMIT 1) AS r "
                "FROM a_cte ORDER BY a_cte.id",
            ),
            (
                "sqlite_having_shadowed_transformed_derived_table",
                "SELECT d_out.id, (SELECT d_out.id FROM b AS d_out GROUP BY d_out.id HAVING COUNT(d_out.id) + v > 0 ORDER BY d_out.id LIMIT 1) AS r "
                "FROM (SELECT a.id, -a.v AS v FROM a) AS d_out ORDER BY d_out.id",
            ),
        ]

        for name, sql in queries:
            for use_schema in (True, False):
                with self.subTest(case=name, use_schema=use_schema):
                    self._assert_sqlite_equiv(sql, use_schema=use_schema)

    def test_standalone_merge_subqueries_unqualified_correlated_refs(self) -> None:
        # Unqualified WHERE ref in correlated subquery matching renamed/transformed CTE must not merge
        e1 = merge_subqueries(
            sqlglot.parse_one(
                "WITH a_cte AS (SELECT a.id AS id, -a.v AS v FROM a) "
                "SELECT a_cte.id, (SELECT b.id FROM b WHERE v > 0 ORDER BY b.id LIMIT 1) AS r FROM a_cte"
            )
        )
        self.assertEqual(self.duck.execute(e1.sql("duckdb")).fetchall(), [(1, None), (2, 1)])

        # Unrelated outer HAVING referring to outer SELECT alias still merges cleanly
        e2 = merge_subqueries(
            sqlglot.parse_one(
                "WITH a_cte AS (SELECT a.id AS id, a.v AS v FROM a) "
                "SELECT a_cte.id AS id, SUM(a_cte.v) AS total FROM a_cte GROUP BY a_cte.id HAVING id > 0"
            )
        )
        self.assertIsNone(e2.args.get("with_"))


if __name__ == "__main__":
    unittest.main()
