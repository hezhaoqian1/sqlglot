from __future__ import annotations

import sqlite3
import unittest

import duckdb

from sqlglot import exp, parse_one
from sqlglot.errors import OptimizeError
from sqlglot.optimizer import optimize
from sqlglot.optimizer.annotate_types import annotate_types
from sqlglot.optimizer.pushdown_predicates import pushdown_predicates
from sqlglot.optimizer.qualify import qualify
from sqlglot.optimizer.scope import build_scope
from sqlglot.optimizer.simplify import Simplifier, simplify


class TestOptAudit4Retrospective(unittest.TestCase):
    maxDiff = None

    def setUp(self) -> None:
        self.duck = duckdb.connect()
        self.duck.execute(
            """
            CREATE TABLE x (a INT, c INT);
            INSERT INTO x VALUES (1, 100), (2, 100);

            CREATE TABLE y (a INT, b INT);
            INSERT INTO y VALUES (1, 50), (2, 200);

            CREATE TABLE z (c INT);
            INSERT INTO z VALUES (1), (5), (15);

            CREATE TABLE z1 (c INT);
            INSERT INTO z1 VALUES (1);

            CREATE TABLE z_other (k INT);
            INSERT INTO z_other VALUES (1);

            CREATE TABLE nn (a INT NOT NULL, b INT NOT NULL);
            INSERT INTO nn VALUES (5, 1), (5, 2), (3, 3);

            CREATE TABLE t (x INT);
            INSERT INTO t VALUES (1), (2), (3);
            """
        )

        self.sqlite = sqlite3.connect(":memory:")
        self.sqlite.executescript(
            """
            CREATE TABLE x (a INT, c INT);
            INSERT INTO x VALUES (1, 100), (2, 100);

            CREATE TABLE y (a INT, b INT);
            INSERT INTO y VALUES (1, 50), (2, 200);

            CREATE TABLE z (c INT);
            INSERT INTO z VALUES (1);

            CREATE TABLE t (x INT);
            INSERT INTO t VALUES (1), (2), (3);
            """
        )

    def tearDown(self) -> None:
        self.duck.close()
        self.sqlite.close()

    # ------------------------------------------------------------------
    # Bug #1: Unqualified descendant column & TableColumn inside non-lateral /
    # RIGHT/FULL JOIN derived table must not bind to invisible sibling `z`.
    # ------------------------------------------------------------------
    def test_bug1_unqualified_derived_table_column_and_table_col_visibility(self) -> None:
        schema = {
            "x": {"a": "INT", "c": "INT"},
            "y": {"a": "INT", "b": "INT"},
            "z": {"c": "INT"},
            "z1": {"c": "INT"},
            "z_other": {"k": "INT"},
        }

        # Repro 1A (SQLite 3.53.1 + Postgres): non-lateral derived table must bind `c` to outer `x.c`, NOT sibling `z`.
        sql_1a = (
            "SELECT x.a, y.b FROM x JOIN y ON x.a = y.a "
            "WHERE y.b > (SELECT d.m FROM z JOIN (SELECT c AS m) AS d ON 1 = 1)"
        )
        expected_sqlite = self.sqlite.execute(sql_1a).fetchall()
        self.assertEqual(expected_sqlite, [(2, 200)])

        q_sqlite = qualify(parse_one(sql_1a, read="sqlite"), schema=schema, dialect="sqlite").sql(
            "sqlite"
        )
        opt_sqlite = optimize(
            parse_one(sql_1a, read="sqlite"), schema=schema, dialect="sqlite"
        ).sql("sqlite")
        self.assertEqual(self.sqlite.execute(q_sqlite).fetchall(), expected_sqlite)
        self.assertEqual(self.sqlite.execute(opt_sqlite).fetchall(), expected_sqlite)

        q_pg = qualify(parse_one(sql_1a, read="postgres"), schema=schema, dialect="postgres")
        self.assertIn('"x"."c"', q_pg.sql("postgres"))
        self.assertNotIn('"z"."c"', q_pg.sql("postgres"))

        # Unknown-schema invisible sibling must not trigger missing-schema error for non-lateral derived table.
        q_unknown_sib = qualify(
            parse_one(sql_1a, read="sqlite"),
            schema={"x": {"a": "INT", "c": "INT"}, "y": {"a": "INT", "b": "INT"}},
            dialect="sqlite",
            allow_partial_qualification=True,
        )
        self.assertIn('"x"."c"', q_unknown_sib.sql("sqlite"))

        # Postgres TABLES_REFERENCEABLE_AS_COLUMNS: unqualified `z` inside non-lateral derived table
        # must resolve to outer column `x.z`, NOT be rewritten to TableColumn(z) for invisible sibling `z`.
        pg_tcol_schema = {
            "x": {"a": "INT", "z": "INT"},
            "z": {"c": "INT"},
        }
        sql_pg_tcol = (
            "SELECT x.a FROM x WHERE x.a = (SELECT d.m FROM z JOIN (SELECT z AS m) AS d ON TRUE)"
        )
        q_pg_tcol = qualify(
            parse_one(sql_pg_tcol, read="postgres"), schema=pg_tcol_schema, dialect="postgres"
        )
        self.assertEqual(list(q_pg_tcol.find_all(exp.TableColumn)), [])
        self.assertIn('"x"."z"', q_pg_tcol.sql("postgres"))

        # Repro 1B (DuckDB 2.0.1): RIGHT JOIN and FULL JOIN derived table cannot see LHS sibling.
        for join_kw in ("RIGHT JOIN", "FULL JOIN"):
            # Case 1B-i: LHS sibling `z1` ALSO has column `c` — must qualify to outer `x.c`, never `z1.c`.
            sql_1b_clash = (
                "SELECT x.a, y.b FROM x JOIN y ON x.a = y.a "
                f"WHERE y.b > (SELECT MAX(d.m) FROM z1 {join_kw} (SELECT c AS m) AS d ON FALSE)"
            )
            with self.subTest(case="1B-clash", join_kw=join_kw):
                q_duck = qualify(
                    parse_one(sql_1b_clash, read="duckdb"), schema=schema, dialect="duckdb"
                ).sql("duckdb")
                opt_duck = optimize(
                    parse_one(sql_1b_clash, read="duckdb"), schema=schema, dialect="duckdb"
                ).sql("duckdb")
                self.assertIn('"x"."c"', q_duck)
                self.assertNotIn('"z1"."c"', q_duck)
                self.assertEqual(self.duck.execute(q_duck).fetchall(), [(2, 200)])
                self.assertEqual(self.duck.execute(opt_duck).fetchall(), [(2, 200)])

            # Case 1B-ii: LHS sibling `z_other(k)` has no `c` — live DuckDB parity on raw, qualify, optimize.
            sql_1b_live = (
                "SELECT x.a, y.b FROM x JOIN y ON x.a = y.a "
                f"WHERE y.b > (SELECT MAX(d.m) FROM z_other {join_kw} (SELECT c AS m) AS d ON FALSE)"
            )
            with self.subTest(case="1B-live", join_kw=join_kw):
                expected_duck = self.duck.execute(sql_1b_live).fetchall()
                self.assertEqual(expected_duck, [(2, 200)])
                q_live = qualify(
                    parse_one(sql_1b_live, read="duckdb"), schema=schema, dialect="duckdb"
                ).sql("duckdb")
                opt_live = optimize(
                    parse_one(sql_1b_live, read="duckdb"), schema=schema, dialect="duckdb"
                ).sql("duckdb")
                self.assertEqual(self.duck.execute(q_live).fetchall(), expected_duck)
                self.assertEqual(self.duck.execute(opt_live).fetchall(), expected_duck)

        # Positive control (DuckDB implicit lateral): preceding INNER JOIN sibling `z1` IS visible
        # for unqualified `c`, and later sibling `z` (also having `c`) does NOT cause ambiguity.
        sql_pos = (
            "SELECT d.m FROM z1 JOIN (SELECT c + 1 AS m) AS d ON TRUE JOIN z ON TRUE ORDER BY d.m"
        )
        expected_pos = self.duck.execute(sql_pos).fetchall()
        q_pos = qualify(parse_one(sql_pos, read="duckdb"), schema=schema, dialect="duckdb").sql(
            "duckdb"
        )
        self.assertIn('"z1"."c"', q_pos)
        self.assertEqual(self.duck.execute(q_pos).fetchall(), expected_pos)

    # ------------------------------------------------------------------
    # Bug #2: Nested RIGHT/FULL JOIN RHS preserves siblings inside the same RHS subtree
    # ------------------------------------------------------------------
    def test_bug2_nested_right_and_full_join_rhs_preceding_sources(self) -> None:
        schema = {
            "x": {"a": "INT", "c": "INT"},
            "y": {"a": "INT", "b": "INT"},
            "z": {"c": "INT"},
        }

        # Repro 2A (DuckDB 2.0.1): sibling `z AS u` inside RIGHT/FULL JOIN RHS IS visible to `d`.
        for join_kw in ("RIGHT JOIN", "FULL JOIN"):
            sql_2a = (
                f"SELECT d.m FROM x AS a1 {join_kw} "
                "(z AS u JOIN (SELECT u.c + 1 AS m) AS d ON TRUE) ON FALSE "
                "ORDER BY d.m NULLS LAST"
            )
            with self.subTest(case="2A", join_kw=join_kw):
                expected = self.duck.execute(sql_2a).fetchall()
                q_sql = qualify(
                    parse_one(sql_2a, read="duckdb"), schema=schema, dialect="duckdb"
                ).sql("duckdb")
                self.assertEqual(self.duck.execute(q_sql).fetchall(), expected)

        # Invisible outer LHS `a1` inside RIGHT JOIN RHS is STILL rejected by validate_qualify_columns.
        with self.assertRaises(OptimizeError):
            qualify(
                parse_one(
                    "SELECT d.m FROM x AS a1 RIGHT JOIN (z AS u JOIN (SELECT a1.a + 1 AS m) AS d ON TRUE) ON FALSE",
                    read="duckdb",
                ),
                schema=schema,
                dialect="duckdb",
            )

        # Repro 2B (DuckDB 2.0.1): outer `x AS u` vs inner `z AS u` inside RIGHT JOIN RHS.
        # `u.c` must resolve to inner `z AS u` (local to the subquery, NOT outer `x AS u`).
        sql_2b = (
            "SELECT u.a, y.b FROM x AS u JOIN y ON u.a = y.a "
            "WHERE y.b > (SELECT MAX(d.m) FROM z AS a1 RIGHT JOIN "
            "(z AS u JOIN (SELECT u.c + 1 AS m) AS d ON TRUE) ON FALSE) "
            "ORDER BY u.a"
        )
        expected_2b = self.duck.execute(sql_2b).fetchall()
        q_2b = qualify(parse_one(sql_2b, read="duckdb"), schema=schema, dialect="duckdb")
        pp_2b = pushdown_predicates(q_2b.copy(), dialect="duckdb")
        self.assertEqual(self.duck.execute(q_2b.sql("duckdb")).fetchall(), expected_2b)
        self.assertEqual(self.duck.execute(pp_2b.sql("duckdb")).fetchall(), expected_2b)
        # Inner subquery is uncorrelated (local to `z AS u`), so pushdown_predicates pushes it into JOIN y ON.
        self.assertIsNotNone(list(pp_2b.find_all(exp.Join))[0].args["on"].find(exp.Subquery))

        # CTE reference inside RIGHT JOIN RHS is also preserved as a visible sibling.
        sql_cte_rhs = (
            "WITH my_cte AS (SELECT c FROM z) "
            "SELECT d.m FROM x AS a1 RIGHT JOIN "
            "(my_cte AS u JOIN (SELECT u.c + 1 AS m) AS d ON TRUE) ON FALSE "
            "ORDER BY d.m NULLS LAST"
        )
        expected_cte = self.duck.execute(sql_cte_rhs).fetchall()
        q_cte = qualify(parse_one(sql_cte_rhs, read="duckdb"), schema=schema, dialect="duckdb").sql(
            "duckdb"
        )
        self.assertEqual(self.duck.execute(q_cte).fetchall(), expected_cte)

        # Outer RIGHT JOIN containing middle INNER JOIN containing inner RIGHT JOIN:
        # `a` (outer RIGHT LHS) and `c` (inner RIGHT LHS) are hidden, while `b` (middle INNER LHS) stays visible.
        doubly_nested = parse_one(
            "SELECT d.m FROM x AS a RIGHT JOIN "
            "(y AS b JOIN (z AS c RIGHT JOIN (SELECT b.b AS m) AS d ON FALSE) ON TRUE) ON FALSE",
            read="duckdb",
        )
        self.assertEqual(
            self.duck.execute(doubly_nested.sql("duckdb")).fetchall(),
            [(row[0],) for row in self.duck.execute("SELECT b FROM y").fetchall()],
        )
        root_scope = build_scope(doubly_nested)
        assert root_scope is not None
        d_scope = root_scope.derived_table_scopes[0]
        self.assertEqual(d_scope._preceding_sources, frozenset({"b"}))

        # Triply nested RIGHT JOIN: every preceding source (`a`, `b`, `c`) is on a RIGHT JOIN LHS and hidden.
        triply_nested = parse_one(
            "SELECT d.m FROM x AS a RIGHT JOIN "
            "(y AS b RIGHT JOIN (z AS c RIGHT JOIN (SELECT 1 AS m) AS d ON FALSE) ON TRUE) ON FALSE",
            read="duckdb",
        )
        root_scope_triple = build_scope(triply_nested)
        assert root_scope_triple is not None
        self.assertEqual(root_scope_triple.derived_table_scopes[0]._preceding_sources, frozenset())

        # Outer RIGHT JOIN containing middle RIGHT JOIN containing INNER JOIN: only innermost sibling `c` is visible.
        nested_inner = parse_one(
            "SELECT d.m FROM x AS a RIGHT JOIN "
            "(y AS b RIGHT JOIN (z AS c JOIN (SELECT c.c AS m) AS d ON TRUE) ON FALSE) ON FALSE",
            read="duckdb",
        )
        root_scope2 = build_scope(nested_inner)
        assert root_scope2 is not None
        d_scope2 = root_scope2.derived_table_scopes[0]
        self.assertEqual(d_scope2._preceding_sources, frozenset({"c"}))

    def test_bug2b_duckdb_top_level_implicit_lateral_union_cte_and_nested_derived(self) -> None:
        schema = {
            "x": {"a": "INT", "c": "INT"},
            "y": {"a": "INT", "b": "INT"},
            "z": {"c": "INT"},
        }

        # Live DuckDB 2.0.1 repros 1A, 1B, 1C + shadowed inner `y AS a1` positive control.
        for label, sql in (
            (
                "1A_union_qualified",
                "SELECT d.m FROM x AS a1 JOIN (SELECT a1.a AS m UNION ALL SELECT a1.c AS m) AS d ON TRUE ORDER BY d.m",
            ),
            (
                "1B_union_unqualified",
                "SELECT d.m FROM x AS a1 JOIN (SELECT a AS m UNION ALL SELECT c AS m) AS d ON TRUE ORDER BY d.m",
            ),
            (
                "1C_nested_derived_qualified",
                "SELECT d.m FROM x AS a1 JOIN (SELECT d2.m FROM (SELECT a1.a AS m) AS d2) AS d ON TRUE ORDER BY d.m",
            ),
            (
                "1C_nested_derived_unqualified",
                "SELECT d.m FROM x AS a1 JOIN (SELECT d2.m FROM (SELECT a AS m) AS d2) AS d ON TRUE ORDER BY d.m",
            ),
            (
                "1C_local_cte_qualified",
                "SELECT d.m FROM x AS a1 JOIN (WITH cte AS (SELECT a1.a AS m) SELECT cte.m FROM cte) AS d ON TRUE ORDER BY d.m",
            ),
            (
                "1C_local_cte_unqualified",
                "SELECT d.m FROM x AS a1 JOIN (WITH cte AS (SELECT a AS m) SELECT cte.m FROM cte) AS d ON TRUE ORDER BY d.m",
            ),
            (
                "shadowed_inner_a1_resolves_to_y",
                "SELECT d.m FROM x AS a1 JOIN (SELECT d2.m FROM y AS a1 JOIN (SELECT a1.b AS m) AS d2 ON TRUE) AS d ON TRUE ORDER BY d.m",
            ),
            (
                "nested_right_join_rhs_with_union",
                "SELECT d.m FROM x AS a1 RIGHT JOIN (z AS u JOIN (SELECT u.c AS m UNION ALL SELECT u.c + 1 AS m) AS d ON TRUE) ON FALSE ORDER BY d.m NULLS LAST",
            ),
            (
                "later_sibling_reuses_outer_alias",
                "SELECT d.m FROM x AS a1 JOIN (SELECT d2.m FROM (SELECT a1.a AS m) AS d2, y AS a1) AS d ON TRUE ORDER BY d.m",
            ),
            (
                "right_join_lhs_reuses_outer_alias_for_outer_col",
                "SELECT d.m FROM x AS a1 JOIN (SELECT d2.m FROM y AS a1 RIGHT JOIN (SELECT a1.c AS m) AS d2 ON FALSE) AS d ON TRUE ORDER BY d.m",
            ),
            (
                "lateral_subquery_later_sibling_reuses_outer_alias",
                "SELECT d.m FROM x AS a1 JOIN (SELECT d2.m FROM LATERAL (SELECT a1.a AS m) AS d2, y AS a1) AS d ON TRUE ORDER BY d.m",
            ),
            (
                "lateral_subquery_preceding_sibling_shadows_outer_alias",
                "SELECT d.m FROM x AS a1 JOIN (SELECT d2.m FROM y AS a1, LATERAL (SELECT a1.b AS m) AS d2) AS d ON TRUE ORDER BY d.m",
            ),
            (
                "semi_join_on_subquery_binds_inner_rhs_alias",
                "SELECT d.m FROM x AS a1 JOIN (SELECT z.c AS m FROM z SEMI JOIN y AS a1 ON EXISTS (SELECT 1 WHERE a1.b = z.c)) AS d ON TRUE ORDER BY d.m",
            ),
            (
                "anti_join_on_subquery_binds_inner_rhs_alias",
                "SELECT d.m FROM x AS a1 JOIN (SELECT z.c AS m FROM z ANTI JOIN y AS a1 ON EXISTS (SELECT 1 WHERE a1.b = z.c)) AS d ON TRUE ORDER BY d.m",
            ),
            (
                "semi_join_where_subquery_escapes_to_outer_alias",
                "SELECT d.m FROM x AS a1 JOIN (SELECT z.c AS m FROM z SEMI JOIN y AS a1 ON a1.a = z.c WHERE EXISTS (SELECT 1 WHERE a1.c = z.c)) AS d ON TRUE ORDER BY d.m",
            ),
        ):
            with self.subTest(label=label):
                expected = self.duck.execute(sql).fetchall()
                q_sql = qualify(parse_one(sql, read="duckdb"), schema=schema, dialect="duckdb").sql(
                    "duckdb"
                )
                self.assertEqual(self.duck.execute(q_sql).fetchall(), expected, q_sql)

        # Negative controls: nonexistent columns and invisible RIGHT JOIN / shadowed refs MUST raise OptimizeError.
        for label, bad_sql in (
            (
                "nonexistent_in_union",
                "SELECT d.m FROM x AS a1 JOIN (SELECT a1.nonexistent AS m UNION ALL SELECT a1.c AS m) AS d ON TRUE",
            ),
            (
                "nonexistent_in_nested_derived",
                "SELECT d.m FROM x AS a1 JOIN (SELECT d2.m FROM (SELECT a1.nonexistent AS m) AS d2) AS d ON TRUE",
            ),
            (
                "nonexistent_in_local_cte",
                "SELECT d.m FROM x AS a1 JOIN (WITH cte AS (SELECT a1.nonexistent AS m) SELECT cte.m FROM cte) AS d ON TRUE",
            ),
            (
                "invisible_lhs_in_right_join_union",
                "SELECT d.m FROM x AS a1 RIGHT JOIN (SELECT a1.a AS m UNION ALL SELECT a1.c AS m) AS d ON FALSE",
            ),
            (
                "later_sibling_reuses_outer_alias_rejects_inner_only_col",
                "SELECT d.m FROM x AS a1 JOIN (SELECT d2.m FROM (SELECT a1.b AS m) AS d2, y AS a1) AS d ON TRUE",
            ),
            (
                "later_sibling_reuses_outer_alias_rejects_nonexistent_col",
                "SELECT d.m FROM x AS a1 JOIN (SELECT d2.m FROM (SELECT a1.nonexistent AS m) AS d2, y AS a1) AS d ON TRUE",
            ),
            (
                "right_join_lhs_reuses_outer_alias_rejects_inner_only_col",
                "SELECT d.m FROM x AS a1 JOIN (SELECT d2.m FROM y AS a1 RIGHT JOIN (SELECT a1.b AS m) AS d2 ON FALSE) AS d ON TRUE",
            ),
            (
                "right_join_lhs_reuses_outer_alias_rejects_nonexistent_col",
                "SELECT d.m FROM x AS a1 JOIN (SELECT d2.m FROM y AS a1 RIGHT JOIN (SELECT a1.nonexistent AS m) AS d2 ON FALSE) AS d ON TRUE",
            ),
            (
                "lateral_subquery_later_sibling_rejects_inner_only_col",
                "SELECT d.m FROM x AS a1 JOIN (SELECT d2.m FROM LATERAL (SELECT a1.b AS m) AS d2, y AS a1) AS d ON TRUE",
            ),
            (
                "semi_join_where_subquery_rejects_inner_rhs_only_col",
                "SELECT d.m FROM x AS a1 JOIN (SELECT z.c AS m FROM z SEMI JOIN y AS a1 ON a1.a = z.c WHERE EXISTS (SELECT 1 WHERE a1.b = z.c)) AS d ON TRUE",
            ),
            # SQLGlot intentionally enforces standard SQL lexical shadowing (unlike DuckDB's column-name fallthrough).
            (
                "shadowed_preceding_inner_rejects_outer_only_col",
                "SELECT d.m FROM x AS a1 JOIN (SELECT d2.m FROM y AS a1 JOIN (SELECT a1.c AS m) AS d2 ON TRUE) AS d ON TRUE",
            ),
            (
                "shadowed_preceding_inner_rejects_nonexistent_col",
                "SELECT d.m FROM x AS a1 JOIN (SELECT d2.m FROM y AS a1 JOIN (SELECT a1.nonexistent AS m) AS d2 ON TRUE) AS d ON TRUE",
            ),
            (
                "non_lateral_postgres_rejects_union_lateral_ref",
                "SELECT d.m FROM x AS a1 JOIN (SELECT a1.a AS m UNION ALL SELECT a1.c AS m) AS d ON TRUE",
            ),
        ):
            dialect = "postgres" if "postgres" in label else "duckdb"
            with self.subTest(negative=label):
                with self.assertRaises(OptimizeError):
                    qualify(parse_one(bad_sql, read=dialect), schema=schema, dialect=dialect)

    # ------------------------------------------------------------------
    # Bug #3: propagate_constants must not substitute columns inside Window / AggFunc
    # ------------------------------------------------------------------
    def test_bug3_propagate_constants_skips_window_and_agg_funcs(self) -> None:
        schema = {"nn": {"a": "INT", "b": "INT"}}

        def _simplify_with_nonnull(sql: str) -> str:
            expr = qualify(parse_one(sql, read="duckdb"), schema=schema, dialect="duckdb")
            expr = annotate_types(expr, schema=schema, dialect="duckdb")
            for col in expr.find_all(exp.Column):
                if col.table == "nn":
                    col.meta["nonnull"] = True
            return simplify(expr, constant_propagation=True, dialect="duckdb").sql("duckdb")

        for sql in (
            "SELECT nn.a, nn.b, (nn.a = 5 AND COUNT(*) OVER (PARTITION BY nn.a) = 2) AS cond FROM nn ORDER BY nn.a, nn.b",
            "SELECT nn.a, nn.b, (nn.a = 5 AND SUM(nn.a) OVER () = 13) AS cond FROM nn ORDER BY nn.a, nn.b",
            "SELECT nn.a, SUM(nn.a) AS s FROM nn GROUP BY nn.a HAVING nn.a = 5 AND SUM(nn.a) = 10 ORDER BY nn.a",
            "SELECT nn.a, (nn.a = 5 AND COUNT(*) FILTER (WHERE nn.a = 3) OVER () = 1) AS cond FROM nn ORDER BY nn.a, nn.b",
        ):
            with self.subTest(sql=sql):
                expected = self.duck.execute(sql).fetchall()
                simp_sql = _simplify_with_nonnull(sql)
                self.assertEqual(self.duck.execute(simp_sql).fetchall(), expected, simp_sql)

        # Positive control: non-window, non-aggregate row-level propagation STILL works.
        pos_sql = "SELECT nn.a FROM nn WHERE nn.a = 5 AND nn.a + 1 = 6"
        simp_pos = _simplify_with_nonnull(pos_sql)
        self.assertNotIn("+", simp_pos)
        self.assertEqual(
            self.duck.execute(simp_pos).fetchall(),
            self.duck.execute(pos_sql).fetchall(),
        )

    # ------------------------------------------------------------------
    # Bug #4: _simplify_binary must not drop ungrouped AggFunc / SRF in exp.If = NULL
    # ------------------------------------------------------------------
    def test_bug4_simplify_binary_if_null_preserves_row_cardinality_funcs(self) -> None:
        schema = {"t": {"x": "INT"}}

        # Ungrouped aggregate in CASE WHEN COUNT(*) = NULL on empty WHERE FALSE (1 row vs 0 rows!)
        sql_agg = "SELECT CASE WHEN COUNT(*) = NULL THEN 1 ELSE 0 END AS r FROM t WHERE FALSE"
        expected_duck = self.duck.execute(sql_agg).fetchall()
        expected_sqlite = self.sqlite.execute(sql_agg).fetchall()
        self.assertEqual(expected_duck, [(0,)])
        self.assertEqual(expected_sqlite, [(0,)])

        opt_duck = optimize(parse_one(sql_agg, read="duckdb"), schema=schema, dialect="duckdb").sql(
            "duckdb"
        )
        opt_sqlite = optimize(
            parse_one(sql_agg, read="sqlite"), schema=schema, dialect="sqlite"
        ).sql("sqlite")
        self.assertEqual(self.duck.execute(opt_duck).fetchall(), expected_duck, opt_duck)
        self.assertEqual(self.sqlite.execute(opt_sqlite).fetchall(), expected_sqlite, opt_sqlite)

        # Symmetric NULL = COUNT(*) and expression COUNT(*) + 1 = NULL
        for sql_sym in (
            "SELECT CASE WHEN NULL = COUNT(*) THEN 1 ELSE 0 END AS r FROM t WHERE FALSE",
            "SELECT CASE WHEN COUNT(*) + 1 = NULL THEN 1 ELSE 0 END AS r FROM t WHERE FALSE",
        ):
            with self.subTest(sql=sql_sym):
                exp_res = self.duck.execute(sql_sym).fetchall()
                opt_res = optimize(
                    parse_one(sql_sym, read="duckdb"), schema=schema, dialect="duckdb"
                ).sql("duckdb")
                self.assertEqual(self.duck.execute(opt_res).fetchall(), exp_res, opt_res)

        # Set-returning function UNNEST in CASE WHEN UNNEST([1, 2, 3]) = NULL (3 rows vs 1 row!)
        sql_srf = "SELECT CASE WHEN UNNEST([1, 2, 3]) = NULL THEN 1 ELSE 0 END AS r"
        expected_srf = self.duck.execute(sql_srf).fetchall()
        self.assertEqual(expected_srf, [(0,), (0,), (0,)])
        opt_srf = optimize(parse_one(sql_srf, read="duckdb"), schema=schema, dialect="duckdb").sql(
            "duckdb"
        )
        self.assertEqual(self.duck.execute(opt_srf).fetchall(), expected_srf, opt_srf)

        # Positive control: plain column `x = NULL` inside CASE WHEN still simplifies cleanly.
        sql_plain = "SELECT CASE WHEN x = NULL THEN 1 ELSE 0 END AS r FROM t"
        simp_plain = simplify(
            annotate_types(parse_one(sql_plain, read="duckdb"), schema=schema, dialect="duckdb"),
            dialect="duckdb",
        ).sql("duckdb")
        self.assertEqual(simp_plain, "SELECT 0 AS r FROM t")

    # ------------------------------------------------------------------
    # Bug #5: simplify_concat must not merge string literals across Postgres
    # overloaded `||` for JSONB, JSON, TSVECTOR, BYTEA/VARBINARY, BIT/VARBIT
    # ------------------------------------------------------------------
    def test_bug5_simplify_concat_dpipe_overloaded_non_string_types(self) -> None:
        for sql, expected_sql in (
            (
                """SELECT CAST('{"a": 1}' AS JSONB) || '{"b": 2}' || '{"c": 3}'""",
                """SELECT CAST('{"a": 1}' AS JSONB) || '{"b": 2}' || '{"c": 3}'""",
            ),
            (
                """SELECT (CAST('{"a": 1}' AS JSONB)) || '{"b": 2}' || '{"c": 3}'""",
                """SELECT CAST('{"a": 1}' AS JSONB) || '{"b": 2}' || '{"c": 3}'""",
            ),
            (
                """SELECT CAST('{"a": 1}' AS JSON) || '{"b": 2}' || '{"c": 3}'""",
                """SELECT CAST('{"a": 1}' AS JSON) || '{"b": 2}' || '{"c": 3}'""",
            ),
            (
                """SELECT CAST('a' AS TSVECTOR) || 'b' || 'c'""",
                """SELECT CAST('a' AS TSVECTOR) || 'b' || 'c'""",
            ),
            (
                r"""SELECT CAST('\x01' AS BYTEA) || '\x02' || '\x03'""",
                r"""SELECT CAST('\x01' AS BYTEA) || '\x02' || '\x03'""",
            ),
            (
                """SELECT CAST('10' AS BIT(2)) || '01' || '11'""",
                """SELECT CAST('10' AS BIT(2)) || '01' || '11'""",
            ),
            (
                """SELECT CAST('10' AS VARBIT) || '01' || '11'""",
                """SELECT CAST('10' AS VARBIT) || '01' || '11'""",
            ),
            (
                """SELECT (ARRAY['x']) || 'a' || 'b'""",
                """SELECT ARRAY['x'] || 'a' || 'b'""",
            ),
        ):
            with self.subTest(sql=sql):
                parsed = parse_one(sql, read="postgres")
                # Check both unannotated and annotated ASTs (and PERF-9 fast vs slow dispatch).
                for expr in (parsed.copy(), annotate_types(parsed.copy(), dialect="postgres")):
                    fast_sql = simplify(expr.copy(), dialect="postgres").sql("postgres")
                    slow_sql = (
                        _SlowSimplifier(dialect="postgres").simplify(expr.copy()).sql("postgres")
                    )
                    self.assertEqual(fast_sql, slow_sql)
                    self.assertEqual(fast_sql, expected_sql)

        # Positive controls: TEXT, INT, DATE, BOOLEAN, UNKNOWN, unannotated columns STILL simplify.
        for sql, expected_sql in (
            ("SELECT CAST('x' AS TEXT) || 'a' || 'b'", "SELECT CAST('x' AS TEXT) || 'ab'"),
            ("SELECT CAST(1 AS INT) || 'a' || 'b'", "SELECT CAST(1 AS INT) || 'ab'"),
            (
                "SELECT CAST('2024-01-01' AS DATE) || 'a' || 'b'",
                "SELECT CAST('2024-01-01' AS DATE) || 'ab'",
            ),
            ("SELECT CAST(TRUE AS BOOLEAN) || 'a' || 'b'", "SELECT CAST(TRUE AS BOOLEAN) || 'ab'"),
            ("SELECT col || 'a' || 'b' FROM tbl", "SELECT col || 'ab' FROM tbl"),
        ):
            with self.subTest(positive=sql):
                expr = annotate_types(parse_one(sql, read="postgres"), dialect="postgres")
                fast_sql = simplify(expr.copy(), dialect="postgres").sql("postgres")
                slow_sql = _SlowSimplifier(dialect="postgres").simplify(expr.copy()).sql("postgres")
                self.assertEqual(fast_sql, slow_sql)
                self.assertEqual(fast_sql, expected_sql)


class _SlowSimplifier(Simplifier):
    pass


if __name__ == "__main__":
    unittest.main()
