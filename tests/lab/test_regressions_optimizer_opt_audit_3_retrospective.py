from __future__ import annotations

import sqlite3
import unittest

import duckdb

from sqlglot import exp, parse_one
from sqlglot.optimizer import optimize
from sqlglot.optimizer.annotate_types import annotate_types
from sqlglot.optimizer.helpers import has_unqualified_column
from sqlglot.optimizer.pushdown_predicates import pushdown_predicates
from sqlglot.optimizer.qualify import qualify
from sqlglot.optimizer.unnest_subqueries import unnest_subqueries


class TestOptAudit3Retrospective(unittest.TestCase):
    def setUp(self) -> None:
        self.dcon = duckdb.connect()
        self.scon = sqlite3.connect(":memory:")

        ddl = (
            "CREATE TABLE x (a INT);"
            "CREATE TABLE y (a INT, b INT);"
            "CREATE TABLE w (a INT, k INT);"
            "CREATE TABLE z (c INT);"
            "INSERT INTO x VALUES (1), (2), (3);"
            "INSERT INTO y VALUES (1, 10), (2, 2), (3, 20);"
            "INSERT INTO w VALUES (1, 2), (2, 1), (3, 3);"
            "INSERT INTO z VALUES (1), (5), (15);"
        )
        self.dcon.execute(ddl)
        self.scon.executescript(ddl)
        self.schema = {
            "x": {"a": "INT"},
            "y": {"a": "INT", "b": "INT"},
            "w": {"a": "INT", "k": "INT"},
            "z": {"c": "INT"},
        }

    def tearDown(self) -> None:
        self.dcon.close()
        self.scon.close()

    def _assert_first_join_has_no_subquery(self, tree: exp.Expr) -> None:
        joins = list(tree.find_all(exp.Join))
        self.assertGreaterEqual(len(joins), 2)
        self.assertIsNone(
            joins[0].args["on"].find(exp.Subquery),
            f"Unexpected pushdown into first join ON: {tree.sql()}",
        )

    def test_bug1_set_operation_order_limit_offset_subqueries_and_unqualified_refs(self) -> None:
        # 1A (live DuckDB 2.0.1): Correlated subquery inside SetOperation ORDER BY modifier
        # must NOT be pushed into `JOIN y ON` before `JOIN w`.
        sql_1a_live = (
            "SELECT x.a, y.b, w.k FROM x JOIN y ON x.a = y.a JOIN w ON w.a = y.a "
            "WHERE y.b > ("
            "SELECT d.m FROM ("
            "SELECT z.c AS m FROM z UNION ALL SELECT z.c AS m FROM z "
            "ORDER BY (SELECT w.k) LIMIT 1"
            ") AS d)"
        )
        expected_1a = self.dcon.execute(sql_1a_live).fetchall()
        pp_1a = pushdown_predicates(parse_one(sql_1a_live, read="duckdb"), dialect="duckdb")
        self._assert_first_join_has_no_subquery(pp_1a)
        self.assertEqual(self.dcon.execute(pp_1a.sql("duckdb")).fetchall(), expected_1a)

        # Also verify qualify + pushdown_predicates preserves exact DuckDB execution
        q_pp_1a = pushdown_predicates(
            qualify(parse_one(sql_1a_live, read="duckdb"), schema=self.schema, dialect="duckdb"),
            dialect="duckdb",
        )
        self._assert_first_join_has_no_subquery(q_pp_1a)
        self.assertEqual(self.dcon.execute(q_pp_1a.sql("duckdb")).fetchall(), expected_1a)

        # 1A/1B AST guards: SetOperation LIMIT/OFFSET subqueries and unqualified ORDER BY/LIMIT
        # external columns must all block premature pushdown into `JOIN y ON` across dialects.
        for sql in (
            (
                "SELECT x.a, y.b, w.k FROM x JOIN y ON x.a = y.a JOIN w ON w.a = y.a "
                "WHERE y.b > ("
                "SELECT d.m FROM ("
                "SELECT z.c AS m FROM z UNION ALL SELECT z.c AS m FROM z "
                "ORDER BY k LIMIT 1"
                ") AS d)"
            ),
            (
                "SELECT x.a, y.b, w.k FROM x JOIN y ON x.a = y.a JOIN w ON w.a = y.a "
                "WHERE y.b > ("
                "SELECT d.m FROM ("
                "SELECT z.c AS m FROM z UNION ALL SELECT z.c AS m FROM z "
                "LIMIT (SELECT w.k)"
                ") AS d LIMIT 1)"
            ),
            (
                "SELECT x.a, y.b, w.k FROM x JOIN y ON x.a = y.a JOIN w ON w.a = y.a "
                "WHERE y.b > ("
                "SELECT d.m FROM ("
                "SELECT z.c AS m FROM z UNION ALL SELECT z.c AS m FROM z "
                "LIMIT 1 OFFSET (SELECT w.k - 1)"
                ") AS d)"
            ),
            (
                "SELECT x.a, y.b, w.k FROM x JOIN y ON x.a = y.a JOIN w ON w.a = y.a "
                "WHERE y.b > ("
                "SELECT d.m FROM ("
                "SELECT z.c AS m FROM z UNION ALL SELECT z.c AS m FROM z LIMIT k"
                ") AS d LIMIT 1)"
            ),
        ):
            for dialect in ("duckdb", "sqlite"):
                with self.subTest(dialect=dialect, sql=sql):
                    pp = pushdown_predicates(parse_one(sql, read=dialect), dialect=dialect)
                    self._assert_first_join_has_no_subquery(pp)

        # Positive control: uncorrelated SetOperation referencing only its own output `m`
        # or an uncorrelated ORDER BY subquery still pushes into `JOIN y`.
        for pos_sql in (
            (
                "SELECT x.a, y.b, w.k FROM x JOIN y ON x.a = y.a JOIN w ON w.a = y.a "
                "WHERE y.b > ("
                "SELECT d.m FROM ("
                "SELECT z.c AS m FROM z UNION ALL SELECT z.c AS m FROM z "
                "ORDER BY m LIMIT 1"
                ") AS d)"
            ),
            (
                "SELECT x.a, y.b, w.k FROM x JOIN y ON x.a = y.a JOIN w ON w.a = y.a "
                "WHERE y.b > ("
                "SELECT d.m FROM ("
                "SELECT z.c AS m FROM z UNION ALL SELECT z.c AS m FROM z "
                "ORDER BY (SELECT MAX(z.c) FROM z) LIMIT 1"
                ") AS d)"
            ),
        ):
            pp_pos = pushdown_predicates(parse_one(pos_sql, read="duckdb"), dialect="duckdb")
            joins_pos = list(pp_pos.find_all(exp.Join))
            self.assertIsNotNone(joins_pos[0].args["on"].find(exp.Subquery))
            self.assertEqual(
                self.dcon.execute(pp_pos.sql("duckdb")).fetchall(),
                self.dcon.execute(pos_sql).fetchall(),
            )

    def test_bug2_non_implicit_lateral_derived_table_outer_correlation_sqlite_vs_duckdb(
        self,
    ) -> None:
        # In SQLite / Postgres / ANSI SQL, a non-LATERAL derived table cannot see preceding
        # sibling `z AS w`, so `w.k` binds to outer `w` and MUST NOT push into `JOIN y`.
        sql_sqlite = (
            "SELECT x.a, y.b, w.k FROM x JOIN y ON x.a = y.a JOIN w ON w.a = y.a "
            "WHERE y.b > (SELECT d.m FROM z AS w JOIN (SELECT w.k AS m) AS d ON 1 = 1)"
        )
        pp_sqlite = pushdown_predicates(parse_one(sql_sqlite, read="sqlite"), dialect="sqlite")
        self._assert_first_join_has_no_subquery(pp_sqlite)
        expected_sqlite = self.scon.execute(sql_sqlite).fetchall()
        self.assertEqual(self.scon.execute(pp_sqlite.sql("sqlite")).fetchall(), expected_sqlite)

        opt_sqlite = optimize(
            parse_one(sql_sqlite, read="sqlite"), schema=self.schema, dialect="sqlite"
        ).sql("sqlite")
        self.assertEqual(
            self.scon.execute(opt_sqlite).fetchall(),
            expected_sqlite,
            f"opt_sqlite={opt_sqlite}",
        )

        # Also verify Postgres and default dialect do not push before `JOIN w`.
        for dialect in ("postgres", None):
            pp_other = pushdown_predicates(parse_one(sql_sqlite, read=dialect), dialect=dialect)
            self._assert_first_join_has_no_subquery(pp_other)

        # Positive control 1: DuckDB implicit lateral derived table referencing preceding sibling
        # `z AS u` IS local to the subquery and still pushes into `JOIN y`.
        sql_duck_lat = (
            "SELECT x.a, y.b, w.k FROM x JOIN y ON x.a = y.a JOIN w ON w.a = y.a "
            "WHERE y.b > (SELECT MAX(d.m) FROM z AS u JOIN (SELECT u.c + 1 AS m) AS d ON TRUE)"
        )
        pp_duck_lat = pushdown_predicates(parse_one(sql_duck_lat, read="duckdb"), dialect="duckdb")
        self.assertIsNotNone(list(pp_duck_lat.find_all(exp.Join))[0].args["on"].find(exp.Subquery))
        self.assertEqual(
            self.dcon.execute(pp_duck_lat.sql("duckdb")).fetchall(),
            self.dcon.execute(sql_duck_lat).fetchall(),
        )

        # Positive control 2: Postgres explicit CROSS JOIN LATERAL referencing preceding sibling
        # IS local to the subquery and still pushes into `JOIN y`.
        sql_pg_lat = (
            "SELECT x.a, y.b, w.k FROM x JOIN y ON x.a = y.a JOIN w ON w.a = y.a "
            "WHERE y.b > (SELECT MAX(d.m) FROM z AS u CROSS JOIN LATERAL (SELECT u.c + 1 AS m) AS d)"
        )
        pp_pg_lat = pushdown_predicates(parse_one(sql_pg_lat, read="postgres"), dialect="postgres")
        self.assertIsNotNone(list(pp_pg_lat.find_all(exp.Join))[0].args["on"].find(exp.Subquery))

        # DuckDB RIGHT JOIN / FULL JOIN derived-table RHS CANNOT see LHS `z AS w`, so `w.k`
        # binds to outer `w` and MUST NOT be masked or pushed before `JOIN w`.
        for join_kw in ("RIGHT JOIN", "FULL JOIN"):
            sql_duck_outer = (
                "SELECT x.a, y.b, w.k FROM x JOIN y ON x.a = y.a JOIN w ON w.a = y.a "
                f"WHERE y.b > (SELECT MAX(d.m) FROM z AS w {join_kw} (SELECT w.k AS m) AS d ON FALSE)"
            )
            with self.subTest(join_kw=join_kw):
                expected_duck = sorted(self.dcon.execute(sql_duck_outer).fetchall())
                pp_duck = pushdown_predicates(
                    parse_one(sql_duck_outer, read="duckdb"), dialect="duckdb"
                )
                self._assert_first_join_has_no_subquery(pp_duck)
                self.assertEqual(
                    sorted(self.dcon.execute(pp_duck.sql("duckdb")).fetchall()),
                    expected_duck,
                )
                opt_duck = optimize(
                    parse_one(sql_duck_outer, read="duckdb"), schema=self.schema, dialect="duckdb"
                ).sql("duckdb")
                self.assertEqual(
                    sorted(self.dcon.execute(opt_duck).fetchall()),
                    expected_duck,
                    f"opt_duck={opt_duck}",
                )

    def test_bug1b_has_unqualified_correlated_column_in_set_operation_modifiers(self) -> None:
        # `has_unqualified_column` must detect unqualified columns inside SetOperation
        # ORDER BY / LIMIT / OFFSET subqueries.
        for pred_sql in (
            "y.b > (SELECT d.m FROM (SELECT z.c AS m FROM z UNION ALL SELECT z.c AS m FROM z ORDER BY (SELECT k) LIMIT 1) AS d)",
            "y.b > (SELECT d.m FROM (SELECT z.c AS m FROM z UNION ALL SELECT z.c AS m FROM z LIMIT (SELECT k)) AS d LIMIT 1)",
        ):
            with self.subTest(pred_sql=pred_sql):
                self.assertTrue(has_unqualified_column(parse_one(pred_sql)))

        # Positive control: qualified column inside SetOperation ORDER BY subquery returns False.
        self.assertFalse(
            has_unqualified_column(
                parse_one(
                    "y.b > (SELECT d.m FROM (SELECT z.c AS m FROM z UNION ALL SELECT z.c AS m FROM z ORDER BY (SELECT MAX(z.c) FROM z) LIMIT 1) AS d)"
                )
            )
        )

        # Live DuckDB 2.0.1 comma-join `pushdown_predicates`: must NOT rewrite `, y` into
        # `JOIN y ON y.b = 10` when following `JOIN w ON ...` has an unqualified column `a`
        # inside a SetOperation ORDER BY subquery (would cause Ambiguous reference to "a").
        con_ambig = duckdb.connect()
        try:
            con_ambig.execute(
                "CREATE TABLE x (a INT);"
                "CREATE TABLE y (b INT);"
                "CREATE TABLE w (a INT, b INT, k INT);"
                "CREATE TABLE z (c INT);"
                "INSERT INTO x VALUES (1), (2);"
                "INSERT INTO y VALUES (10), (20);"
                "INSERT INTO w VALUES (1, 10, 100), (2, 20, 1);"
                "INSERT INTO z VALUES (1), (5);"
            )
            sql_comma = (
                "SELECT x.a, y.b, w.k "
                "FROM x, y "
                "JOIN w ON w.b = y.b AND w.k > ("
                "SELECT d.m FROM ("
                "SELECT z.c AS m FROM z UNION ALL SELECT z.c AS m FROM z "
                "ORDER BY (SELECT a) LIMIT 1"
                ") AS d) "
                "WHERE y.b = 10"
            )
            expected_comma = sorted(con_ambig.execute(sql_comma).fetchall())
            pp_comma = pushdown_predicates(
                parse_one(sql_comma, read="duckdb"), dialect="duckdb"
            ).sql("duckdb")
            self.assertEqual(
                sorted(con_ambig.execute(pp_comma).fetchall()),
                expected_comma,
                f"pp_comma={pp_comma}",
            )
        finally:
            con_ambig.close()

        # Live DuckDB 2.0.1 + Postgres AST `unnest_subqueries`: must NOT hoist correlated
        # SetOperation ORDER BY subquery referencing unqualified `k` into a non-lateral CROSS JOIN.
        sql_unnest = (
            "SELECT x.a, y.b, w.k FROM x JOIN y ON x.a = y.a JOIN w ON w.a = y.a "
            "WHERE y.b > ("
            "SELECT MAX(d.m) FROM ("
            "SELECT z.c AS m FROM z UNION ALL SELECT z.c AS m FROM z "
            "ORDER BY (SELECT k) LIMIT 1"
            ") AS d)"
        )
        expected_unnest = sorted(self.dcon.execute(sql_unnest).fetchall())
        unnested_duck = unnest_subqueries(parse_one(sql_unnest, read="duckdb")).sql("duckdb")
        self.assertNotIn("CROSS JOIN", unnested_duck)
        self.assertEqual(
            sorted(self.dcon.execute(unnested_duck).fetchall()),
            expected_unnest,
            f"unnested_duck={unnested_duck}",
        )
        unnested_pg = unnest_subqueries(parse_one(sql_unnest, read="postgres")).sql("postgres")
        self.assertNotIn("CROSS JOIN", unnested_pg)

    def test_bug3_having_qualify_and_tvf_unqualified_correlation_in_cte_and_derived_table(
        self,
    ) -> None:
        # 3A: HAVING referencing unqualified outer column `k` inside derived table & CTE
        having_cases = [
            (
                "SELECT x.a, y.b, w.k FROM x JOIN y ON x.a = y.a JOIN w ON w.a = y.a "
                "WHERE y.b > (SELECT d.m FROM (SELECT MAX(z.c) AS m FROM z HAVING MAX(z.c) > k) AS d)"
            ),
            (
                "SELECT x.a, y.b, w.k FROM x JOIN y ON x.a = y.a JOIN w ON w.a = y.a "
                "WHERE y.b > (WITH c AS (SELECT MAX(z.c) AS m FROM z HAVING MAX(z.c) > k) SELECT c.m FROM c)"
            ),
        ]
        for sql in having_cases:
            for engine, con in (("duckdb", self.dcon), ("sqlite", self.scon)):
                with self.subTest(case="3A", engine=engine, sql=sql):
                    pp = pushdown_predicates(parse_one(sql, read=engine), dialect=engine)
                    self._assert_first_join_has_no_subquery(pp)
                    expected = con.execute(sql).fetchall()
                    self.assertEqual(con.execute(pp.sql(engine)).fetchall(), expected)

                    opt = optimize(
                        parse_one(sql, read=engine), schema=self.schema, dialect=engine
                    ).sql(engine)
                    self.assertEqual(con.execute(opt).fetchall(), expected, f"opt={opt}")

        # 3B: QUALIFY referencing unqualified outer column `k` inside derived table (DuckDB)
        sql_qualify = (
            "SELECT x.a, y.b, w.k FROM x JOIN y ON x.a = y.a JOIN w ON w.a = y.a "
            "WHERE y.b > (SELECT d.c FROM (SELECT z.c FROM z QUALIFY ROW_NUMBER() OVER (ORDER BY z.c) = k) AS d)"
        )
        pp_q = pushdown_predicates(parse_one(sql_qualify, read="duckdb"), dialect="duckdb")
        self._assert_first_join_has_no_subquery(pp_q)
        expected_q = self.dcon.execute(sql_qualify).fetchall()
        self.assertEqual(self.dcon.execute(pp_q.sql("duckdb")).fetchall(), expected_q)
        opt_q = optimize(
            parse_one(sql_qualify, read="duckdb"), schema=self.schema, dialect="duckdb"
        ).sql("duckdb")
        self.assertEqual(self.dcon.execute(opt_q).fetchall(), expected_q, f"opt_q={opt_q}")

        # 3C: TVF in CTE / derived table (both GenerateSeries `range(1, k + 1)` and generic TVF `my_tvf(k)`)
        sql_tvf_duck = (
            "SELECT x.a, y.b, w.k FROM x JOIN y ON x.a = y.a JOIN w ON w.a = y.a "
            "WHERE y.b > (WITH c AS (SELECT MAX(r.range) AS m FROM range(1, k + 1) AS r) SELECT c.m FROM c)"
        )
        pp_tvf = pushdown_predicates(parse_one(sql_tvf_duck, read="duckdb"), dialect="duckdb")
        self._assert_first_join_has_no_subquery(pp_tvf)
        expected_tvf = self.dcon.execute(sql_tvf_duck).fetchall()
        self.assertEqual(self.dcon.execute(pp_tvf.sql("duckdb")).fetchall(), expected_tvf)

        # Full optimize() when TVF column list is explicit (`AS r(range)`)
        sql_tvf_typed = (
            "SELECT x.a, y.b, w.k FROM x JOIN y ON x.a = y.a JOIN w ON w.a = y.a "
            "WHERE y.b > (WITH c AS (SELECT MAX(r.range) AS m FROM range(1, k + 1) AS r(range)) SELECT c.m FROM c)"
        )
        opt_tvf = optimize(
            parse_one(sql_tvf_typed, read="duckdb"), schema=self.schema, dialect="duckdb"
        ).sql("duckdb")
        self.assertEqual(self.dcon.execute(opt_tvf).fetchall(), expected_tvf, f"opt_tvf={opt_tvf}")

        # Generic non-GenerateSeries TVF in CTE & derived table: both pushdown_predicates AND
        # has_unqualified_column must detect `k` as an unqualified correlated ref.
        for tvf_pred_sql in (
            "y.b > (WITH c AS (SELECT MAX(r.v) AS m FROM my_tvf(k) AS r) SELECT c.m FROM c)",
            "y.b > (SELECT d.m FROM (SELECT MAX(r.v) AS m FROM my_tvf(k) AS r) AS d)",
            "y.b > (SELECT d.m FROM (SELECT MAX(z.c) AS m FROM z HAVING MAX(z.c) > k) AS d)",
        ):
            self.assertTrue(
                has_unqualified_column(parse_one(tvf_pred_sql)),
                f"has_unqualified_column missed: {tvf_pred_sql}",
            )
            full_sql = (
                "SELECT x.a, y.b, w.k FROM x JOIN y ON x.a = y.a JOIN w ON w.a = y.a "
                f"WHERE {tvf_pred_sql}"
            )
            self._assert_first_join_has_no_subquery(pushdown_predicates(parse_one(full_sql)))

        # Positive control: uncorrelated HAVING / QUALIFY / TVF inside derived table still pushes.
        for pos_sql in (
            (
                "SELECT x.a, y.b, w.k FROM x JOIN y ON x.a = y.a JOIN w ON w.a = y.a "
                "WHERE y.b > (SELECT d.m FROM (SELECT MAX(z.c) AS m FROM z HAVING MAX(z.c) > 0) AS d)"
            ),
            (
                "SELECT x.a, y.b, w.k FROM x JOIN y ON x.a = y.a JOIN w ON w.a = y.a "
                "WHERE y.b > (SELECT d.c FROM (SELECT z.c FROM z QUALIFY ROW_NUMBER() OVER (ORDER BY z.c) = 1) AS d)"
            ),
            (
                "SELECT x.a, y.b, w.k FROM x JOIN y ON x.a = y.a JOIN w ON w.a = y.a "
                "WHERE y.b > (WITH c AS (SELECT MAX(r.range) AS m FROM range(1, 5) AS r) SELECT c.m FROM c)"
            ),
        ):
            pp_pos = pushdown_predicates(parse_one(pos_sql, read="duckdb"), dialect="duckdb")
            self.assertIsNotNone(list(pp_pos.find_all(exp.Join))[0].args["on"].find(exp.Subquery))
            self.assertEqual(
                self.dcon.execute(pp_pos.sql("duckdb")).fetchall(),
                self.dcon.execute(pos_sql).fetchall(),
            )

    def test_bug4_semi_anti_join_on_subquery_not_hijacked_to_dot_struct_live_duckdb(self) -> None:
        # 4A: `t.s` is VARCHAR -> rewriting `s.a` to `t.s.a` crashes DuckDB with Binder Error.
        con_str = duckdb.connect()
        try:
            con_str.execute(
                "CREATE TABLE t (a INT, b INT, s VARCHAR);"
                "CREATE TABLE s (a INT, d INT);"
                "CREATE TABLE u (a INT, c INT);"
                "INSERT INTO t VALUES (1, 10, 'foo'), (2, 20, 'bar'), (3, 30, 'baz');"
                "INSERT INTO s VALUES (1, 100), (2, 200), (3, 300);"
                "INSERT INTO u VALUES (1, 100), (2, 3), (3, 999);"
            )
            schema_str = {
                "t": {"a": "INT", "b": "INT", "s": "VARCHAR"},
                "s": {"a": "INT", "d": "INT"},
                "u": {"a": "INT", "c": "INT"},
            }
            for sql in (
                "SELECT t.a FROM t SEMI JOIN s ON t.a = s.a AND s.d IN (SELECT u.c FROM u WHERE u.a = s.a)",
                "SELECT t.a FROM t ANTI JOIN s ON t.a = s.a AND EXISTS (SELECT 1 FROM u WHERE u.a = s.a AND u.c = 3)",
                "SELECT t.a FROM t SEMI JOIN s ON t.a = s.a AND s.d IN ("
                "SELECT u.c FROM u WHERE EXISTS (SELECT 1 FROM u AS u2 WHERE u2.a = s.a AND u2.c = u.c)"
                ")",
            ):
                with self.subTest(variant="VARCHAR", sql=sql):
                    opt_sql = optimize(
                        parse_one(sql, read="duckdb"), schema=schema_str, dialect="duckdb"
                    ).sql("duckdb")
                    self.assertNotIn('"t"."s"."a"', opt_sql)
                    self.assertEqual(
                        sorted(con_str.execute(opt_sql).fetchall()),
                        sorted(con_str.execute(sql).fetchall()),
                        f"opt_sql={opt_sql}",
                    )
                    # Verify annotate_types types correlated `s.a` as INT (not VARCHAR from `t.s`)
                    annotated = annotate_types(
                        qualify(parse_one(sql, read="duckdb"), schema=schema_str, dialect="duckdb"),
                        schema=schema_str,
                        dialect="duckdb",
                    )
                    sa_cols = [
                        c
                        for c in annotated.find_all(exp.Column)
                        if c.table == "s" and c.name == "a"
                    ]
                    self.assertGreaterEqual(len(sa_cols), 2)
                    for col in sa_cols:
                        self.assertTrue(
                            col.is_type(exp.DType.INT), f"wrong type for {col}: {col.type}"
                        )
        finally:
            con_str.close()

        # 4B: `t.s` is STRUCT<a INT> with DIFFERENT values than `s.a` -> silent WRONG_RESULT
        # if `s.a` inside SEMI/ANTI JOIN ON subquery is hijacked to `t.s.a`!
        con_struct = duckdb.connect()
        try:
            con_struct.execute(
                "CREATE TABLE t (a INT, b INT, s STRUCT(a INT));"
                "CREATE TABLE s (a INT, d INT);"
                "CREATE TABLE u (a INT, c INT);"
                "INSERT INTO t VALUES (1, 10, {'a': 999}), (2, 20, {'a': 999}), (3, 30, {'a': 1});"
                "INSERT INTO s VALUES (1, 100), (2, 200), (3, 300);"
                "INSERT INTO u VALUES (1, 100), (2, 3), (999, 200);"
            )
            schema_struct = {
                "t": {"a": "INT", "b": "INT", "s": "STRUCT<a INT>"},
                "s": {"a": "INT", "d": "INT"},
                "u": {"a": "INT", "c": "INT"},
            }
            for sql in (
                "SELECT t.a FROM t SEMI JOIN s ON t.a = s.a AND s.d IN (SELECT u.c FROM u WHERE u.a = s.a)",
                "SELECT t.a FROM t ANTI JOIN s ON t.a = s.a AND EXISTS (SELECT 1 FROM u WHERE u.a = s.a AND u.c = 3)",
            ):
                with self.subTest(variant="STRUCT", sql=sql):
                    opt_sql = optimize(
                        parse_one(sql, read="duckdb"), schema=schema_struct, dialect="duckdb"
                    ).sql("duckdb")
                    self.assertNotIn('"t"."s"."a"', opt_sql)
                    self.assertEqual(
                        sorted(con_struct.execute(opt_sql).fetchall()),
                        sorted(con_struct.execute(sql).fetchall()),
                        f"opt_sql={opt_sql}",
                    )

            # Positive control 4C: outside SEMI/ANTI JOIN ON (in WHERE), `s` is NOT in scope as a
            # table, so `s.a` MUST still resolve to struct column `"t"."s"."a"`.
            sql_where_struct = (
                "SELECT t.a FROM t SEMI JOIN s ON t.a = s.a "
                "WHERE EXISTS (SELECT 1 FROM u WHERE u.a = s.a)"
            )
            opt_where = optimize(
                parse_one(sql_where_struct, read="duckdb"), schema=schema_struct, dialect="duckdb"
            ).sql("duckdb")
            self.assertIn('"t"."s"."a"', opt_where)
            self.assertEqual(
                sorted(con_struct.execute(opt_where).fetchall()),
                sorted(con_struct.execute(sql_where_struct).fetchall()),
            )
        finally:
            con_struct.close()

        # 4D: 3-part struct access `s.st.x` on SEMI JOIN RHS `s` AND inner table `u` having a
        # column `s` must both resolve cleanly to RHS join table `s`.
        con_extra = duckdb.connect()
        try:
            con_extra.execute(
                "CREATE TABLE t (a INT, s VARCHAR);"
                "CREATE TABLE s (a INT, st STRUCT(x INT));"
                "CREATE TABLE u (a INT, c INT, s VARCHAR);"
                "INSERT INTO t VALUES (1, 'foo'), (2, 'bar');"
                "INSERT INTO s VALUES (1, {'x': 10}), (2, {'x': 20});"
                "INSERT INTO u VALUES (1, 10, 'u1'), (2, 99, 'u2');"
            )
            schema_extra = {
                "t": {"a": "INT", "s": "VARCHAR"},
                "s": {"a": "INT", "st": "STRUCT<x INT>"},
                "u": {"a": "INT", "c": "INT", "s": "VARCHAR"},
            }
            sql_extra = (
                "SELECT t.a FROM t SEMI JOIN s ON t.a = s.a "
                "AND EXISTS (SELECT 1 FROM u WHERE u.a = s.a AND u.c = s.st.x)"
            )
            opt_extra = optimize(
                parse_one(sql_extra, read="duckdb"), schema=schema_extra, dialect="duckdb"
            ).sql("duckdb")
            self.assertNotIn('"t"."s"', opt_extra)
            self.assertEqual(
                sorted(con_extra.execute(opt_extra).fetchall()),
                sorted(con_extra.execute(sql_extra).fetchall()),
                f"opt_extra={opt_extra}",
            )
        finally:
            con_extra.close()


if __name__ == "__main__":
    unittest.main()
