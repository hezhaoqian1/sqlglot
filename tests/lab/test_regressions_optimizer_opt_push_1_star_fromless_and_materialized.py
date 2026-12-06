from __future__ import annotations

import sqlite3
import unittest

import duckdb

from sqlglot import exp, parse_one
from sqlglot.optimizer import optimize
from sqlglot.optimizer.merge_subqueries import merge_subqueries
from sqlglot.optimizer.pushdown_predicates import nodes_for_predicate, pushdown_predicates
from sqlglot.optimizer.scope import build_scope


class TestOptPush1StarFromlessAndMaterialized(unittest.TestCase):
    def test_star_with_shadowing_alias_and_star_modifiers_live_duckdb(self) -> None:
        with duckdb.connect(":memory:") as con:
            con.execute("CREATE TABLE t (a INT, b INT)")
            con.execute("INSERT INTO t VALUES (1, 10), (2, 20)")
            con.execute("CREATE TABLE t1 (id INT, b INT)")
            con.execute("INSERT INTO t1 VALUES (1, 1), (2, 2)")
            con.execute("CREATE TABLE t2 (id INT, b INT)")
            con.execute("INSERT INTO t2 VALUES (1, 99), (2, 88)")
            con.execute("CREATE TABLE struct_t (st STRUCT(a INT, b INT))")
            con.execute("INSERT INTO struct_t VALUES ({'a': 1, 'b': 10}), ({'a': 2, 'b': 20})")

            blocked_cases = (
                "SELECT s.a FROM (SELECT s.*, 99 AS a FROM t AS s) AS s WHERE s.a = 1",
                "SELECT s.a FROM (SELECT *, 99 AS a FROM t AS s) AS s WHERE s.a = 1",
                'SELECT s.a FROM (SELECT s.*, 99 AS "A" FROM t AS s) AS s WHERE s.a = 1',
                "SELECT s.b FROM (SELECT t1.*, t2.b FROM t1 JOIN t2 ON t1.id = t2.id) AS s WHERE s.b = 1",
                "SELECT s.a FROM (SELECT * EXCLUDE (a), 99 AS a FROM t AS s) AS s WHERE s.a = 99",
                "SELECT s.a FROM (SELECT * REPLACE (99 AS a) FROM t AS s) AS s WHERE s.a = 99",
                "SELECT s.a FROM (SELECT st.* FROM struct_t AS s) AS s WHERE s.a = 1",
            )
            for sql in blocked_cases:
                with self.subTest(sql=sql):
                    orig_rows = con.execute(sql).fetchall()
                    pushed = pushdown_predicates(parse_one(sql, read="duckdb"), dialect="duckdb")
                    merged = merge_subqueries(parse_one(sql, read="duckdb"))
                    self.assertEqual(con.execute(pushed.sql("duckdb")).fetchall(), orig_rows)
                    self.assertEqual(con.execute(merged.sql("duckdb")).fetchall(), orig_rows)
                    inner = pushed.find(exp.Subquery)
                    self.assertIsNotNone(inner)
                    assert inner is not None
                    self.assertIsNone(inner.this.args.get("where"))

            # Postgres / Spark / BigQuery dotted & parenthesized struct stars also block pushdown
            for dialect, sql in (
                ("spark", "SELECT s.a FROM (SELECT s.st.* FROM struct_t AS s) AS s WHERE s.a = 1"),
                (
                    "postgres",
                    "SELECT s.a FROM (SELECT (s.st).* FROM struct_t AS s) AS s WHERE s.a = 1",
                ),
            ):
                with self.subTest(dialect=dialect, sql=sql):
                    pushed = pushdown_predicates(parse_one(sql, read=dialect), dialect=dialect)
                    inner = pushed.find(exp.Subquery)
                    assert inner is not None
                    self.assertIsNone(inner.this.args.get("where"))

            # Standalone merge_subqueries must not drop alias `s` on unexpanded inner SELECT *
            bare_star_aliased = "SELECT s.a FROM (SELECT * FROM t) AS s WHERE s.a = 1"
            merged_bare = merge_subqueries(parse_one(bare_star_aliased, read="duckdb"))
            self.assertEqual(
                con.execute(merged_bare.sql("duckdb")).fetchall(),
                con.execute(bare_star_aliased).fetchall(),
            )

            # Positive controls: bare star and non-overlapping sibling alias still push down
            for sql in (
                "SELECT s.a FROM (SELECT * FROM t AS s) AS s WHERE s.a = 1",
                "SELECT s.a FROM (SELECT s.*, 99 AS b FROM t AS s) AS s WHERE s.a = 1",
            ):
                with self.subTest(positive_control=sql):
                    orig_rows = con.execute(sql).fetchall()
                    pushed = pushdown_predicates(parse_one(sql, read="duckdb"), dialect="duckdb")
                    self.assertEqual(con.execute(pushed.sql("duckdb")).fetchall(), orig_rows)
                    inner = pushed.find(exp.Subquery)
                    self.assertIsNotNone(inner)
                    assert inner is not None
                    self.assertIsNotNone(inner.this.args.get("where"))

    def test_fromless_select_subquery_and_cte_live_sqlite_and_duckdb(self) -> None:
        cases = (
            "SELECT s.a FROM (SELECT 1 AS a) AS s WHERE s.a = 2",
            "SELECT s.a FROM (SELECT 1 AS a) AS s WHERE s.a = 1",
            "SELECT x.a, s.a FROM x JOIN (SELECT 1 AS a) AS s ON x.a = s.a AND s.a = 2",
            "SELECT x.a, s.a FROM x RIGHT JOIN (SELECT 1 AS a) AS s ON x.a = s.a WHERE s.a = 2",
            "WITH s AS (SELECT 1 AS a) SELECT s.a FROM s WHERE s.a = 2",
            "SELECT s.a FROM (SELECT 1 AS a) AS s WHERE s.a = 2 OR s.a = 3",
            "SELECT s.cnt FROM (SELECT COUNT(1) AS cnt) AS s WHERE s.cnt > 0",
        )
        schema = {"x": {"a": "INT"}}

        with sqlite3.connect(":memory:") as scon, duckdb.connect(":memory:") as dcon:
            scon.executescript("CREATE TABLE x (a INT); INSERT INTO x VALUES (1), (2);")
            dcon.execute("CREATE TABLE x (a INT); INSERT INTO x VALUES (1), (2);")

            for sql in cases:
                with self.subTest(sql=sql):
                    opt_sq = optimize(
                        parse_one(sql, read="sqlite"), schema=schema, dialect="sqlite"
                    )
                    opt_dk = optimize(
                        parse_one(sql, read="duckdb"), schema=schema, dialect="duckdb"
                    )

                    for select in opt_sq.find_all(exp.Select):
                        if select.args.get("from_") is None:
                            self.assertIsNone(select.args.get("where"))
                            self.assertIsNone(select.args.get("having"))

                    self.assertEqual(
                        scon.execute(opt_sq.sql("sqlite")).fetchall(),
                        scon.execute(sql).fetchall(),
                    )
                    self.assertEqual(
                        dcon.execute(opt_dk.sql("duckdb")).fetchall(),
                        dcon.execute(sql).fetchall(),
                    )

    def test_subquery_predicates_not_pushed_into_join_on_and_live_execution(self) -> None:
        blocked_cases = (
            "SELECT x.a, y.b FROM x JOIN y ON x.a = y.a WHERE NOT EXISTS (SELECT 1 FROM z WHERE z.c = y.b OR z.c = 99)",
            "SELECT x.a, y.b FROM x JOIN y ON x.a = y.a WHERE EXISTS (SELECT 1 FROM z WHERE z.c = y.b)",
            "SELECT x.a, y.b FROM x JOIN y ON x.a = y.a WHERE y.b IN (SELECT z.c FROM z)",
            "SELECT x.a, y.b FROM x JOIN y ON x.a = y.a WHERE y.b NOT IN (SELECT z.c FROM z)",
            "SELECT x.a, y.b FROM x JOIN y ON x.a = y.a WHERE y.b > (SELECT MAX(z.c) FROM z WHERE z.k = y.k)",
            "SELECT x.a, y.b FROM x JOIN y ON x.a = y.a WHERE y.b = (SELECT MAX(z.c) FROM z)",
            "SELECT x.a, y.b FROM x JOIN y ON x.a = y.a WHERE NOT (y.b = (SELECT MAX(z.c) FROM z))",
            "SELECT x.a, y.b FROM x JOIN y ON x.a = y.a WHERE (x.a = 1 AND y.b > (SELECT MAX(z.c) FROM z)) OR (x.a = 2 AND y.b < (SELECT MIN(z.c) FROM z))",
        )
        with duckdb.connect(":memory:") as dcon, sqlite3.connect(":memory:") as scon:
            setup = (
                "CREATE TABLE x (a INT);"
                "INSERT INTO x VALUES (1), (2), (3);"
                "CREATE TABLE y (a INT, b INT, k INT);"
                "INSERT INTO y VALUES (1, 10, 1), (2, 20, 2), (3, 30, 3);"
                "CREATE TABLE z (c INT, k INT);"
                "INSERT INTO z VALUES (10, 1), (15, 2);"
            )
            dcon.execute(setup)
            scon.executescript(setup)

            for sql in blocked_cases:
                with self.subTest(sql=sql):
                    pushed = pushdown_predicates(parse_one(sql, read="duckdb"), dialect="duckdb")
                    join = pushed.find(exp.Join)
                    self.assertIsNotNone(join)
                    assert join is not None
                    join_on = join.args.get("on")
                    self.assertIsNotNone(join_on)
                    assert join_on is not None
                    self.assertIsNone(join_on.find(exp.Select, exp.Exists))
                    # Ensure DNF never duplicates subqueries
                    self.assertEqual(
                        len(list(pushed.find_all(exp.Select))),
                        len(list(parse_one(sql, read="duckdb").find_all(exp.Select))),
                    )
                    self.assertEqual(
                        sorted(dcon.execute(pushed.sql("duckdb")).fetchall()),
                        sorted(dcon.execute(sql).fetchall()),
                    )
                    self.assertEqual(
                        sorted(scon.execute(pushed.sql("sqlite")).fetchall()),
                        sorted(scon.execute(sql).fetchall()),
                    )

        # Quantified ANY/ALL, VALUES, and non-whitelisted subquery expressions stay out of JOIN ON
        for sql in (
            "SELECT x.a, y.b FROM x JOIN y ON x.a = y.a WHERE y.b > ANY(SELECT z.c FROM z)",
            "SELECT x.a, y.b FROM x JOIN y ON x.a = y.a WHERE y.b > ALL(SELECT z.c FROM z)",
            "SELECT x.a, y.b FROM x JOIN y ON x.a = y.a WHERE y.b = 10 AND EXISTS (VALUES (1))",
            "SELECT x.a, y.b FROM x JOIN y ON x.a = y.a WHERE y.b > (VALUES (1))",
            "SELECT x.a, y.b, w.k FROM x JOIN y ON x.a = y.a JOIN w ON w.a = y.a WHERE y.b > (VALUES (w.k))",
            "SELECT x.a, y.b FROM x JOIN y ON x.a = y.a WHERE y.b > (SELECT MAX(z.c) FROM z) OR y.b < 0",
            "SELECT x.a, y.b FROM x JOIN y ON x.a = y.a WHERE y.b IS NOT DISTINCT FROM (SELECT MAX(z.c) FROM z)",
            "SELECT x.a, y.b FROM x JOIN y ON x.a = y.a WHERE y.b LIKE (SELECT MAX(z.s) FROM z)",
            "SELECT x.a, y.b FROM x JOIN y ON x.a = y.a WHERE CASE WHEN y.b > 0 THEN (SELECT MAX(z.c) FROM z) ELSE 0 END > 1",
            "SELECT x.a, y.b FROM x JOIN y ON x.a = y.a WHERE COALESCE(y.b, (SELECT MAX(z.c) FROM z)) > 0",
            "SELECT x.a, y.b FROM x JOIN y ON x.a = y.a WHERE y.b > (SELECT 1 UNION SELECT 2)",
        ):
            with self.subTest(non_whitelisted_subquery=sql):
                pushed = pushdown_predicates(parse_one(sql))
                for join in pushed.find_all(exp.Join):
                    join_on = join.args.get("on")
                    if join_on is not None:
                        self.assertIsNone(join_on.find(exp.Select, exp.Exists, exp.Values))

        # Direct nodes_for_predicate rejects NOT (y.b > (SELECT ...)) (pre-simplify)
        not_gt_tree = parse_one(
            "SELECT x.a, y.b FROM x JOIN y ON x.a = y.a WHERE NOT (y.b > (SELECT MAX(z.c) FROM z))"
        )
        not_gt_scope = build_scope(not_gt_tree)
        assert not_gt_scope is not None
        not_gt_pred = not_gt_tree.args["where"].this
        self.assertEqual(
            nodes_for_predicate(
                not_gt_pred, not_gt_scope.selected_sources, not_gt_scope.ref_count()
            ),
            {},
        )

        # Positive controls: non-subquery predicate and TPC-DS Q54 uncorrelated scalar range still push
        plain = "SELECT x.a, y.b FROM x JOIN y ON x.a = y.a WHERE y.b = 10"
        pushed_plain = pushdown_predicates(parse_one(plain))
        join_plain = pushed_plain.find(exp.Join)
        assert join_plain is not None
        self.assertIn("y.b = 10", join_plain.args["on"].sql())

        q54_shape = (
            "SELECT x.a, y.b FROM x JOIN y ON x.a = y.a "
            "WHERE y.b <= (SELECT DISTINCT z.c + 3 FROM z WHERE z.k = 1)"
        )
        pushed_q54 = pushdown_predicates(parse_one(q54_shape))
        join_q54 = pushed_q54.find(exp.Join)
        assert join_q54 is not None
        self.assertIsNotNone(join_q54.args["on"].find(exp.Select))

    def test_correlated_cte_and_derived_table_inside_subquery_live_duckdb_and_sqlite(self) -> None:
        setup = (
            "CREATE TABLE x (a INT);"
            "INSERT INTO x VALUES (1), (2), (3);"
            "CREATE TABLE y (a INT, b INT);"
            "INSERT INTO y VALUES (1, 10), (2, 20), (3, 30);"
            "CREATE TABLE w (a INT, k INT);"
            "INSERT INTO w VALUES (1, 1), (2, 2), (3, 3);"
            "CREATE TABLE z (c INT, k INT);"
            "INSERT INTO z VALUES (5, 1), (25, 2), (15, 3);"
        )
        queries = (
            (
                "SELECT x.a, y.b, w.k FROM x JOIN y ON x.a = y.a JOIN w ON w.a = y.a "
                "WHERE y.b > (WITH c AS (SELECT MAX(z.c) AS m FROM z WHERE z.k = w.k) SELECT c.m FROM c)"
            ),
            (
                "SELECT x.a, y.b, w.k FROM x JOIN y ON x.a = y.a JOIN w ON w.a = y.a "
                "WHERE y.b > (SELECT d.m FROM (SELECT MAX(z.c) AS m FROM z WHERE z.k = w.k) AS d)"
            ),
            (
                "SELECT x.a, y.b, w.k FROM x JOIN y ON x.a = y.a JOIN w ON w.a = y.a "
                "WHERE y.b > (SELECT w.m FROM (SELECT MAX(z.c) AS m FROM z WHERE z.k = w.k) AS w)"
            ),
            (
                "SELECT x.a, y.b, w.k FROM x JOIN y ON x.a = y.a JOIN w ON w.a = y.a "
                "WHERE y.b > (SELECT v.c FROM (VALUES (w.k * 10)) AS v(c))"
            ),
        )
        schema = {
            "x": {"a": "INT"},
            "y": {"a": "INT", "b": "INT"},
            "w": {"a": "INT", "k": "INT"},
            "z": {"c": "INT", "k": "INT"},
        }
        with duckdb.connect(":memory:") as dcon, sqlite3.connect(":memory:") as scon:
            dcon.execute(setup)
            scon.executescript(setup)

            for sql in queries:
                with self.subTest(sql=sql):
                    pushed_dk = pushdown_predicates(parse_one(sql, read="duckdb"), dialect="duckdb")
                    for join in pushed_dk.find_all(exp.Join):
                        join_on = join.args.get("on")
                        if join_on is not None:
                            self.assertIsNone(join_on.find(exp.Select, exp.Values))
                    self.assertEqual(
                        sorted(dcon.execute(pushed_dk.sql("duckdb")).fetchall()),
                        sorted(dcon.execute(sql).fetchall()),
                    )

                    # SQLite doesn't support `AS v(c)` column alias syntax on VALUES; run SQLite
                    # live on the first 3 queries (CTE, derived table, alias-shadowed derived table)
                    if "VALUES" not in sql:
                        pushed_sq = pushdown_predicates(
                            parse_one(sql, read="sqlite"), dialect="sqlite"
                        )
                        orig_sq = sorted(scon.execute(sql).fetchall())
                        self.assertEqual(
                            sorted(scon.execute(pushed_sq.sql("sqlite")).fetchall()), orig_sq
                        )
                        if ") AS w)" not in sql:
                            opt_sq = optimize(
                                parse_one(sql, read="sqlite"), schema=schema, dialect="sqlite"
                            )
                            self.assertEqual(
                                sorted(scon.execute(opt_sq.sql("sqlite")).fetchall()), orig_sq
                            )

    def test_materialized_cte_optimization_fence_live_duckdb_and_sqlite(self) -> None:
        schema = {
            "nums": {"a": "INT"},
            "strs": {"s": "VARCHAR", "is_num": "INT"},
            "x": {"a": "INT"},
        }
        duckdb_cases = (
            "WITH safe_rows AS MATERIALIZED (SELECT nums.a FROM nums WHERE nums.a <> 0) SELECT safe_rows.a FROM safe_rows WHERE 10 / safe_rows.a > 2",
            "WITH safe_rows AS MATERIALIZED ((SELECT nums.a FROM nums WHERE nums.a <> 0)) SELECT safe_rows.a FROM safe_rows WHERE 10 / safe_rows.a > 2",
            "WITH safe_rows AS MATERIALIZED (SELECT strs.s FROM strs WHERE strs.is_num = 1) SELECT safe_rows.s FROM safe_rows WHERE CAST(safe_rows.s AS INT) > 5",
            "WITH safe_rows AS MATERIALIZED (SELECT nums.a FROM nums WHERE nums.a <> 0), mid AS (SELECT safe_rows.a FROM safe_rows) SELECT mid.a FROM mid WHERE 10 / mid.a > 2",
            "WITH safe_rows AS MATERIALIZED (SELECT nums.a FROM nums WHERE nums.a <> 0) SELECT safe_rows.a FROM x RIGHT JOIN safe_rows ON x.a = safe_rows.a WHERE 10 / safe_rows.a > 2",
            "WITH safe_rows AS MATERIALIZED (SELECT nums.a FROM nums WHERE nums.a <> 0) SELECT x.a, safe_rows.a FROM x JOIN safe_rows ON x.a = safe_rows.a WHERE 10 / safe_rows.a > 2",
            "WITH safe_rows AS MATERIALIZED (SELECT nums.a FROM nums WHERE nums.a <> 0) SELECT sr.a FROM safe_rows AS sr WHERE 10 / sr.a > 2",
        )

        with duckdb.connect(":memory:") as dcon, sqlite3.connect(":memory:") as scon:
            dcon.execute(
                "CREATE TABLE nums (a INT); INSERT INTO nums VALUES (0), (1), (2), (5);"
                "CREATE TABLE strs (s VARCHAR, is_num INT); INSERT INTO strs VALUES ('abc', 0), ('10', 1), ('2', 1);"
                "CREATE TABLE x (a INT); INSERT INTO x VALUES (0), (1), (2);"
            )
            scon.executescript(
                "CREATE TABLE nums (a INT); INSERT INTO nums VALUES (0), (1), (2), (5);"
            )

            for sql in duckdb_cases:
                with self.subTest(sql=sql):
                    orig_rows = sorted(dcon.execute(sql).fetchall())
                    pushed = pushdown_predicates(parse_one(sql, read="duckdb"), dialect="duckdb")
                    merged = merge_subqueries(parse_one(sql, read="duckdb"))
                    opt = optimize(parse_one(sql, read="duckdb"), schema=schema, dialect="duckdb")

                    # Fence CTE must remain materialized and must not absorb outer predicate
                    for transformed in (pushed, merged, opt):
                        cte = transformed.find(exp.CTE)
                        self.assertIsNotNone(cte)
                        assert cte is not None
                        self.assertIs(cte.args.get("materialized"), True)
                        self.assertIsNone(cte.this.find(exp.Div, exp.Cast))
                        self.assertEqual(
                            sorted(dcon.execute(transformed.sql("duckdb")).fetchall()),
                            orig_rows,
                        )

            # Live SQLite 3.53.1 MATERIALIZED CTE fence check
            sqlite_sql = (
                "WITH safe_rows AS MATERIALIZED (SELECT nums.a FROM nums WHERE nums.a <> 0) "
                "SELECT safe_rows.a FROM safe_rows WHERE 10 / safe_rows.a > 2"
            )
            opt_sq = optimize(parse_one(sqlite_sql, read="sqlite"), schema=schema, dialect="sqlite")
            self.assertIn("AS MATERIALIZED", opt_sq.sql("sqlite"))
            self.assertEqual(
                sorted(scon.execute(opt_sq.sql("sqlite")).fetchall()),
                sorted(scon.execute(sqlite_sql).fetchall()),
            )

            # Positive controls: plain CTE and NOT MATERIALIZED CTE still push down & merge
            for sql in (
                "WITH c AS (SELECT nums.a FROM nums) SELECT c.a FROM c WHERE c.a = 2",
                "WITH c AS NOT MATERIALIZED (SELECT nums.a FROM nums) SELECT c.a FROM c WHERE c.a = 2",
            ):
                with self.subTest(positive_control=sql):
                    pushed = pushdown_predicates(parse_one(sql, read="duckdb"), dialect="duckdb")
                    cte = pushed.find(exp.CTE)
                    assert cte is not None
                    self.assertIsNotNone(cte.this.args.get("where"))

                    opt = optimize(parse_one(sql, read="duckdb"), schema=schema, dialect="duckdb")
                    self.assertIsNone(opt.find(exp.CTE))
                    self.assertEqual(
                        dcon.execute(opt.sql("duckdb")).fetchall(),
                        dcon.execute(sql).fetchall(),
                    )
