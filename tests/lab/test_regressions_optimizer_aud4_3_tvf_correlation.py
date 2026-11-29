import sqlite3
import unittest

import duckdb

import sqlglot
from sqlglot import exp
from sqlglot.optimizer import optimize, qualify
from sqlglot.optimizer.eliminate_joins import eliminate_joins
from sqlglot.optimizer.eliminate_subqueries import eliminate_subqueries
from sqlglot.optimizer.merge_subqueries import merge_subqueries
from sqlglot.optimizer.optimize_joins import optimize_joins
from sqlglot.optimizer.pushdown_projections import pushdown_projections
from sqlglot.optimizer.unnest_subqueries import unnest_subqueries


class TestAud43TvfCorrelation(unittest.TestCase):
    def setUp(self) -> None:
        self.duck = duckdb.connect()
        self.duck.execute("CREATE TABLE a (id INT, lim INT, extra INT, header INT)")
        self.duck.execute("INSERT INTO a VALUES (1, 2, 10, 99), (2, 3, 20, 88)")
        self.duck.execute("CREATE TABLE b (id INT, b_lim INT)")
        self.duck.execute("INSERT INTO b VALUES (1, 2), (2, 1)")
        self.duck.execute("CREATE TABLE c (id INT)")
        self.duck.execute("INSERT INTO c VALUES (1), (2)")
        self.duck.execute("CREATE MACRO my_tvf(n) AS TABLE SELECT i AS v FROM range(n) AS t(i)")
        self.duck.execute(
            "CREATE MACRO my_named_tvf(n := 1) AS TABLE SELECT i AS v FROM range(n) AS t(i)"
        )
        self.duck.execute(
            "CREATE MACRO my_bool_tvf(flag) AS TABLE "
            "SELECT i AS v FROM range(CASE WHEN flag THEN 2 ELSE 1 END) AS t(i)"
        )
        self.duck_schema = {
            "a": {"id": "INT", "lim": "INT", "extra": "INT", "header": "INT"},
            "b": {"id": "INT", "b_lim": "INT"},
            "c": {"id": "INT"},
        }

        self.sqlite = sqlite3.connect(":memory:")
        self.sqlite.execute("CREATE TABLE a (id INT, js TEXT, extra INT)")
        self.sqlite.execute("INSERT INTO a VALUES (1, '[1, 2]', 10), (2, '[99]', 20)")
        self.sqlite.execute("CREATE TABLE b (id INT, js TEXT, b_js TEXT)")
        self.sqlite.execute("INSERT INTO b VALUES (1, '[1, 2]', '[1, 5]'), (2, '[99]', '[2]')")
        self.sqlite.execute("CREATE TABLE c (id INT, js TEXT)")
        self.sqlite.execute("INSERT INTO c VALUES (1, '[1]'), (2, '[1, 2, 3]')")
        self.sqlite_schema = {
            "a": {"id": "INT", "js": "TEXT", "extra": "INT"},
            "b": {"id": "INT", "js": "TEXT", "b_js": "TEXT"},
            "c": {"id": "INT", "js": "TEXT"},
        }

    def tearDown(self) -> None:
        self.duck.close()
        self.sqlite.close()

    def _assert_duckdb_equiv(self, sql: str, *, use_schema: bool = True) -> None:
        orig = self.duck.execute(sql).fetchall()
        schema = self.duck_schema if use_schema else None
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
        schema = self.sqlite_schema if use_schema else None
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

    def test_duckdb_correlated_tvf_all_optimizer_passes(self) -> None:
        queries = [
            # eliminate_subqueries: derived table / CTE inside scalar subquery, EXISTS, LATERAL
            (
                "derived_distinct_in_scalar",
                "SELECT a.id, (SELECT COUNT(*) FROM (SELECT DISTINCT x.v FROM my_tvf(lim) AS x) AS d) AS cnt FROM a ORDER BY a.id",
            ),
            (
                "cte_limit_in_scalar",
                "SELECT a.id, (WITH d AS (SELECT x.v FROM my_tvf(lim) AS x LIMIT 10) SELECT COUNT(*) FROM d) AS cnt FROM a ORDER BY a.id",
            ),
            (
                "derived_order_limit_in_scalar",
                "SELECT a.id, (SELECT MAX(d.v) FROM (SELECT x.v FROM my_tvf(lim) AS x ORDER BY x.v DESC LIMIT 1) AS d) AS mv FROM a ORDER BY a.id",
            ),
            (
                "nested_derived_in_lateral",
                "SELECT a.id, d.cnt FROM a, LATERAL (SELECT COUNT(*) AS cnt FROM (SELECT x.v FROM my_tvf(lim) AS x LIMIT 5) AS inner_d) AS d ORDER BY a.id",
            ),
            (
                "exists_derived_limit",
                "SELECT a.id FROM a WHERE EXISTS (SELECT 1 FROM (SELECT x.v FROM my_tvf(lim) AS x LIMIT 5) AS d WHERE d.v > 1) ORDER BY a.id",
            ),
            # unnest_subqueries: IN and EXISTS with correlated WHERE + TVF
            (
                "unnest_in_tvf",
                "SELECT a.id FROM a WHERE a.id IN (SELECT x.v FROM my_tvf(lim) AS x) ORDER BY a.id",
            ),
            (
                "unnest_in_derived_tvf",
                "SELECT a.id FROM a WHERE a.id IN (SELECT d.v FROM (SELECT x.v FROM my_tvf(lim) AS x LIMIT 5) AS d) ORDER BY a.id",
            ),
            (
                "decorrelate_exists_with_where_eq_and_tvf",
                "SELECT a.id FROM a WHERE EXISTS (SELECT 1 FROM my_tvf(lim) AS x WHERE x.v = a.id) ORDER BY a.id",
            ),
            # pushdown_projections: outer & same-scope CTE columns referenced inside TVF
            (
                "pushdown_outer_cte_grouped_tvf",
                "WITH a_cte AS (SELECT a.id, MAX(a.lim) AS lim, MAX(a.extra) AS extra FROM a GROUP BY a.id) "
                "SELECT a_cte.id, (SELECT COUNT(*) FROM my_tvf(lim) AS x) AS cnt FROM a_cte ORDER BY a_cte.id",
            ),
            (
                "pushdown_same_scope_cte_tvf",
                "WITH a_cte AS (SELECT a.id, MAX(a.lim) AS lim, MAX(a.extra) AS extra FROM a GROUP BY a.id) "
                "SELECT a_cte.id, x.v FROM a_cte, my_tvf(lim) AS x ORDER BY a_cte.id, x.v",
            ),
            # optimize_joins: do not reorder TVF before preceding source
            (
                "optimize_joins_no_reorder_before_a",
                "SELECT a.id, b.id, x.v FROM b JOIN a ON a.id = b.id, my_tvf(lim) AS x WHERE b.b_lim > 0 ORDER BY a.id, b.id, x.v",
            ),
            # eliminate_joins: keep LEFT JOIN needed by TVF (same scope and descendant subquery)
            (
                "eliminate_joins_same_scope_tvf",
                "SELECT a.id, x.v FROM a LEFT JOIN (SELECT b.id, MAX(b.b_lim) AS b_lim FROM b GROUP BY b.id) AS u ON a.id = u.id, my_tvf(b_lim) AS x ORDER BY a.id, x.v",
            ),
            (
                "eliminate_joins_subquery_tvf",
                "SELECT a.id FROM a LEFT JOIN (SELECT b.id, MAX(b.b_lim) AS b_lim FROM b GROUP BY b.id) AS u ON a.id = u.id "
                "WHERE EXISTS (SELECT 1 FROM my_tvf(b_lim) AS x WHERE x.v = 1) ORDER BY a.id",
            ),
            # merge_subqueries: renaming CTE referenced by TVF
            (
                "merge_subqueries_renaming_cte_tvf",
                "WITH a_cte AS (SELECT a.id, a.lim AS lim2 FROM a) "
                "SELECT a_cte.id, (SELECT COUNT(*) FROM (SELECT x.v FROM my_tvf(lim2) AS x LIMIT 5) AS d) AS cnt FROM a_cte ORDER BY a_cte.id",
            ),
            # Named := argument and boolean = argument in TVF
            (
                "named_property_eq_tvf",
                "SELECT a.id, (SELECT COUNT(*) FROM (SELECT x.v FROM my_named_tvf(n := lim) AS x LIMIT 5) AS d) AS cnt FROM a ORDER BY a.id",
            ),
            (
                "boolean_eq_tvf_preserved",
                "SELECT a.id, (SELECT COUNT(*) FROM (SELECT x.v FROM my_bool_tvf(lim = 2) AS x LIMIT 5) AS d) AS cnt FROM a ORDER BY a.id",
            ),
            # Shadowed outer alias: must not qualify to inner alias `a`, must not hoist/unnest/prune
            (
                "shadowed_self_alias_tvf",
                "SELECT a.id, (SELECT COUNT(*) FROM (SELECT a.v FROM my_tvf(lim) AS a LIMIT 5) AS d) AS cnt FROM a ORDER BY a.id",
            ),
            (
                "shadowed_sibling_alias_tvf",
                "SELECT a.id, (SELECT COUNT(*) FROM (SELECT x.v FROM b AS a, my_tvf(lim) AS x LIMIT 5) AS d) AS cnt FROM a ORDER BY a.id",
            ),
            (
                "shadowed_outer_cte_grouped_tvf",
                "WITH a_cte AS (SELECT a.id, MAX(a.lim) AS lim, MAX(a.extra) AS extra FROM a GROUP BY a.id) "
                "SELECT a_cte.id, (SELECT COUNT(*) FROM my_tvf(lim) AS a_cte) AS cnt FROM a_cte ORDER BY a_cte.id",
            ),
            # merge_subqueries: transformed or renamed CTE/derived columns referenced by unqualified TVFs
            (
                "merge_shadowed_transformed_cte_tvf",
                "WITH a_cte AS (SELECT a.id, a.lim + 1 AS lim FROM a) "
                "SELECT a_cte.id, (SELECT COUNT(*) FROM my_tvf(lim) AS a_cte) AS cnt FROM a_cte ORDER BY a_cte.id",
            ),
            (
                "merge_shadowed_renamed_cte_tvf",
                "WITH a_cte AS (SELECT a.id, a.lim AS lim2 FROM a) "
                "SELECT a_cte.id, (SELECT COUNT(*) FROM my_tvf(lim2) AS a_cte) AS cnt FROM a_cte ORDER BY a_cte.id",
            ),
            (
                "merge_shadowed_renamed_derived_tvf",
                "SELECT d.id, (SELECT COUNT(*) FROM my_tvf(lim2) AS d) AS cnt "
                "FROM (SELECT a.id, a.lim AS lim2 FROM a) AS d ORDER BY d.id",
            ),
            (
                "merge_shadowed_sibling_renamed_cte_tvf",
                "WITH a_cte AS (SELECT a.id, a.lim AS lim2 FROM a) "
                "SELECT a_cte.id, (SELECT COUNT(*) FROM b AS a_cte, my_tvf(lim2) AS x) AS cnt FROM a_cte ORDER BY a_cte.id",
            ),
            (
                "merge_boolean_eq_outer_renamed_cte_tvf",
                "WITH a_cte AS (SELECT a.id, a.lim AS lim2 FROM a) "
                "SELECT a_cte.id, (SELECT COUNT(*) FROM (SELECT x.v FROM my_bool_tvf(lim2 = 2) AS x LIMIT 5) AS d) AS cnt "
                "FROM a_cte ORDER BY a_cte.id",
            ),
            (
                "merge_boolean_eq_same_scope_renamed_cte_tvf",
                "WITH a_cte AS (SELECT a.id, a.lim AS lim2 FROM a) "
                "SELECT a_cte.id, x.v FROM a_cte, my_bool_tvf(lim2 = 2) AS x ORDER BY a_cte.id, x.v",
            ),
            # USING joins + TVFs: expand to COALESCE instead of ambiguous column or outer hijack
            (
                "using_join_same_scope_tvf",
                "SELECT a.id, x.v FROM a JOIN b USING (id), my_tvf(id) AS x ORDER BY a.id, x.v",
            ),
            (
                "using_left_join_same_scope_tvf",
                "SELECT a.id, x.v FROM a LEFT JOIN b USING (id), my_tvf(id) AS x ORDER BY a.id, x.v",
            ),
            (
                "using_join_in_subquery_no_outer_hijack",
                "SELECT c.id, (SELECT COUNT(*) FROM a JOIN b USING (id), my_tvf(id) AS x) AS cnt "
                "FROM c ORDER BY c.id",
            ),
            (
                "tvf_before_using_join_binds_outer",
                "SELECT c.id, (SELECT COUNT(*) FROM my_tvf(id) AS x, a JOIN b USING (id)) AS cnt "
                "FROM c ORDER BY c.id",
            ),
        ]

        for name, sql in queries:
            for use_schema in (True, False):
                with self.subTest(case=name, use_schema=use_schema):
                    self._assert_duckdb_equiv(sql, use_schema=use_schema)

    def test_sqlite_json_each_correlated_all_optimizer_passes(self) -> None:
        queries = [
            (
                "sqlite_in_json_each",
                "SELECT a.id FROM a WHERE a.id IN (SELECT j.value FROM json_each(js) AS j) ORDER BY a.id",
            ),
            (
                "sqlite_exists_where_eq_json_each",
                "SELECT a.id FROM a WHERE EXISTS (SELECT 1 FROM json_each(js) AS j WHERE j.value = a.id) ORDER BY a.id",
            ),
            (
                "sqlite_pushdown_outer_cte_json_each",
                "WITH a_cte AS (SELECT a.id, MAX(a.js) AS js, MAX(a.extra) AS extra FROM a GROUP BY a.id) "
                "SELECT a_cte.id, (SELECT COUNT(*) FROM json_each(js) AS j) AS cnt FROM a_cte ORDER BY a_cte.id",
            ),
            (
                "sqlite_pushdown_same_scope_cte_json_each",
                "WITH a_cte AS (SELECT a.id, MAX(a.js) AS js, MAX(a.extra) AS extra FROM a GROUP BY a.id) "
                "SELECT a_cte.id, j.value FROM a_cte, json_each(js) AS j ORDER BY a_cte.id, j.value",
            ),
            (
                "sqlite_eliminate_joins_json_each",
                "SELECT a.id, j.value FROM a LEFT JOIN (SELECT b.id, MAX(b.b_js) AS b_js FROM b GROUP BY b.id) AS u ON a.id = u.id, json_each(b_js) AS j ORDER BY a.id, j.value",
            ),
            (
                "sqlite_derived_limit_json_each",
                "SELECT a.id, (SELECT COUNT(*) FROM (SELECT j.value FROM json_each(js) AS j LIMIT 10) AS d) AS cnt FROM a ORDER BY a.id",
            ),
            (
                "sqlite_merge_shadowed_renamed_cte_json_each",
                "WITH a_cte AS (SELECT a.id, a.js AS js2 FROM a) "
                "SELECT a_cte.id, (SELECT COUNT(*) FROM json_each(js2) AS a_cte) AS cnt FROM a_cte ORDER BY a_cte.id",
            ),
            (
                "sqlite_merge_shadowed_renamed_derived_json_each",
                "SELECT d.id, (SELECT COUNT(*) FROM json_each(js2) AS d) AS cnt "
                "FROM (SELECT a.id, a.js AS js2 FROM a) AS d ORDER BY d.id",
            ),
            (
                "sqlite_using_join_same_scope_json_each",
                "SELECT a.id, j.value FROM a JOIN b USING (js), json_each(js) AS j ORDER BY a.id, j.value",
            ),
            (
                "sqlite_using_join_subquery_json_each",
                "SELECT c.id, (SELECT COUNT(*) FROM a JOIN b USING (js), json_each(js) AS j) AS cnt "
                "FROM c ORDER BY c.id",
            ),
        ]

        for name, sql in queries:
            for use_schema in (True, False):
                with self.subTest(case=name, use_schema=use_schema):
                    self._assert_sqlite_equiv(sql, use_schema=use_schema)

    def test_tvf_named_eq_option_and_forward_sibling_not_wrongly_qualified(self) -> None:
        # DuckDB built-in TVF key=value named option must NOT be qualified to `a.header`
        q_csv = qualify.qualify(
            sqlglot.parse_one(
                "SELECT a.id FROM a, read_csv('f.csv', header = true) AS r",
                read="duckdb",
            ),
            schema=self.duck_schema,
            dialect="duckdb",
        )
        self.assertIn("header = TRUE", q_csv.sql("duckdb").replace('"header"', "header"))
        self.assertNotIn('"a"."header"', q_csv.sql("duckdb"))

        # Forward sibling `a` after `my_tvf(lim)` must NOT be bound inside `my_tvf`
        q_fwd = qualify.qualify(
            sqlglot.parse_one("SELECT a.id, x.v FROM my_tvf(lim) AS x, a", read="duckdb"),
            schema=self.duck_schema,
            dialect="duckdb",
        )
        self.assertNotIn('MY_TVF("a"."lim")', q_fwd.sql("duckdb"))

        # Unknown preceding source must stop outer binding so local unknown column is not hijacked
        q_unk = qualify.qualify(
            sqlglot.parse_one(
                "SELECT a.id, (SELECT x.v FROM read_parquet('f.parquet') AS r, my_tvf(lim) AS x) FROM a",
                read="duckdb",
            ),
            schema=self.duck_schema,
            dialect="duckdb",
        )
        self.assertNotIn('MY_TVF("a"."lim")', q_unk.sql("duckdb"))

        # Ambiguous local preceding columns must NOT be hijacked to an outer table
        q_ambig = qualify.qualify(
            sqlglot.parse_one(
                "SELECT c.id, (SELECT COUNT(*) FROM a, b, my_tvf(id) AS x) AS cnt FROM c",
                read="duckdb",
            ),
            schema=self.duck_schema,
            dialect="duckdb",
        )
        self.assertNotIn('MY_TVF("c"."id")', q_ambig.sql("duckdb"))

        # Top-level non-correlated TVF derived table still hoists cleanly & foo(bar) stays valid
        q_foo = qualify.qualify(
            sqlglot.parse_one("SELECT * FROM foo(bar) AS t(c1, c2)", read="duckdb"),
            schema=self.duck_schema,
            dialect="duckdb",
        )
        self.assertIn("FOO(", q_foo.sql("duckdb"))

        hoisted = eliminate_subqueries(
            sqlglot.parse_one("SELECT d.c1 FROM (SELECT t.c1 FROM foo(bar) AS t LIMIT 5) AS d")
        )
        self.assertIsNotNone(hoisted.args.get("with_"))

    def test_standalone_rules_preserve_unqualified_tvf_correlation(self) -> None:
        # Standalone eliminate_subqueries without qualify
        e1 = eliminate_subqueries(
            sqlglot.parse_one(
                "SELECT a.id, (SELECT COUNT(*) FROM (SELECT x.v FROM my_tvf(lim) AS x LIMIT 5) AS d) FROM a"
            )
        )
        self.assertIsNone(e1.args.get("with_"))

        # Standalone unnest_subqueries without qualify (both IN and correlated EXISTS)
        e2 = unnest_subqueries(
            sqlglot.parse_one("SELECT a.id FROM a WHERE a.id IN (SELECT x.v FROM my_tvf(lim) AS x)")
        )
        self.assertIsNotNone(e2.find(exp.In))

        e3 = unnest_subqueries(
            sqlglot.parse_one(
                "SELECT a.id FROM a WHERE EXISTS (SELECT 1 FROM my_tvf(lim) AS x WHERE x.v = a.id)"
            )
        )
        self.assertIsNotNone(e3.find(exp.Exists))

        # Standalone pushdown_projections without qualify
        e4 = pushdown_projections(
            sqlglot.parse_one(
                "WITH a_cte AS (SELECT a.id, a.lim, a.extra FROM a) "
                "SELECT a_cte.id, (SELECT COUNT(*) FROM my_tvf(lim) AS x) FROM a_cte"
            )
        )
        cte_names = [s.alias_or_name for s in e4.args["with_"].expressions[0].this.selects]
        self.assertIn("lim", cte_names)
        self.assertNotIn("extra", cte_names)

        # Standalone optimize_joins without qualify
        e5 = optimize_joins(
            sqlglot.parse_one(
                "SELECT a.id, b.id, x.v FROM b JOIN a ON a.id = b.id, my_tvf(lim) AS x"
            )
        )
        join_names = [j.alias_or_name for j in e5.args.get("joins", [])]
        self.assertLess(join_names.index("a"), join_names.index("x"))

        # Standalone eliminate_joins without qualify
        e6 = eliminate_joins(
            sqlglot.parse_one(
                "SELECT a.id, x.v FROM a "
                "LEFT JOIN (SELECT b.id, MAX(b.b_lim) AS b_lim FROM b GROUP BY b.id) AS u ON a.id = u.id, "
                "my_tvf(b_lim) AS x"
            )
        )
        self.assertIn("u", [j.alias_or_name for j in e6.args.get("joins", [])])

        # Standalone merge_subqueries without qualify
        e7 = merge_subqueries(
            sqlglot.parse_one(
                "WITH a_cte AS (SELECT a.id, a.lim AS lim2 FROM a) "
                "SELECT a_cte.id, x.v FROM a_cte, my_tvf(lim2) AS x"
            )
        )
        self.assertIsNotNone(e7.args.get("with_"))


if __name__ == "__main__":
    unittest.main()
