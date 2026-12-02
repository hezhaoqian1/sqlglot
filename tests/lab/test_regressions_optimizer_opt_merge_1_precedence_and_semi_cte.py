from __future__ import annotations

import sqlite3
import unittest

import duckdb

import sqlglot
from sqlglot import exp
from sqlglot.optimizer import optimize
from sqlglot.optimizer.eliminate_ctes import eliminate_ctes
from sqlglot.optimizer.merge_subqueries import merge_subqueries
from sqlglot.optimizer.pushdown_predicates import pushdown_predicates


class TestOptMerge1PrecedenceAndSemiCte(unittest.TestCase):
    def setUp(self) -> None:
        self.con = duckdb.connect()
        self.con.execute("CREATE TABLE t_str AS SELECT 'ab' AS a, 'cd' AS b, 'UT' AS z1, 'C' AS z2")
        self.con.execute(
            "CREATE TABLE t_arr AS SELECT [1, 2] AS arr1, [3, 4] AS arr2, "
            "[[1, 2]] AS n1, [[3, 4]] AS n2"
        )
        self.con.execute(
            "CREATE TABLE t_ts AS SELECT TIMESTAMP '2024-01-01 12:00:00' AS ts, "
            "'UT' AS z1, 'C' AS z2"
        )
        self.con.execute(
            "CREATE TABLE t AS SELECT 1 AS a, 10 AS b UNION ALL SELECT 2, 20 UNION ALL SELECT 3, 30"
        )
        self.con.execute(
            "CREATE TABLE v AS SELECT 1 AS a, 100 AS b, 999 AS c UNION ALL SELECT 2, 200, 888"
        )
        self.con.execute("CREATE TABLE w AS SELECT 1 AS a, 1000 AS b")
        self.con.execute("CREATE TABLE x AS SELECT 1 AS a, 10 AS b UNION ALL SELECT 2, 99")
        self.con.execute(
            "CREATE TABLE v_raw AS SELECT 1 AS a, 100 AS b, 999 AS c UNION ALL SELECT 2, 200, 888"
        )
        # Physical table named `c` with disjoint data to catch silent wrong-table reads if WITH c is dropped.
        self.con.execute("CREATE TABLE c AS SELECT 999 AS a")

        self.schema: dict[str, dict[str, str]] = {
            "t_str": {"a": "TEXT", "b": "TEXT", "z1": "TEXT", "z2": "TEXT"},
            "t_arr": {
                "arr1": "ARRAY<INT>",
                "arr2": "ARRAY<INT>",
                "n1": "ARRAY<ARRAY<INT>>",
                "n2": "ARRAY<ARRAY<INT>>",
            },
            "t_ts": {"ts": "TIMESTAMP", "z1": "TEXT", "z2": "TEXT"},
            "t": {"a": "INT", "b": "INT"},
            "v": {"a": "INT", "b": "INT", "c": "INT"},
            "w": {"a": "INT", "b": "INT"},
            "x": {"a": "INT", "b": "INT"},
            "v_raw": {"a": "INT", "b": "INT", "c": "INT"},
            "c": {"a": "INT"},
        }

    def tearDown(self) -> None:
        self.con.close()

    def _assert_duckdb_equiv(self, sql: str, *, check_reopt: bool = True) -> str:
        orig_rows = sorted(self.con.execute(sql).fetchall(), key=str)
        opt_expr = optimize(
            sqlglot.parse_one(sql, read="duckdb"), schema=self.schema, dialect="duckdb"
        )
        opt_sql = opt_expr.sql(dialect="duckdb")
        opt_rows = sorted(self.con.execute(opt_sql).fetchall(), key=str)
        self.assertEqual(opt_rows, orig_rows, f"orig={sql}\nopt={opt_sql}")

        if check_reopt:
            reopt_sql = optimize(
                sqlglot.parse_one(opt_sql, read="duckdb"), schema=self.schema, dialect="duckdb"
            ).sql(dialect="duckdb")
            reopt_rows = sorted(self.con.execute(reopt_sql).fetchall(), key=str)
            self.assertEqual(reopt_rows, orig_rows, f"orig={sql}\nreopt={reopt_sql}")
        return opt_sql

    def test_item1_bracket_and_at_time_zone_parenthesization_live_duckdb(self) -> None:
        # Previously: t_str.a || t_str.b[1] -> 'abc' instead of 'a' (silent wrong result)
        opt_str = self._assert_duckdb_equiv(
            "SELECT d.s[1] AS ch FROM (SELECT a || b AS s FROM t_str) AS d"
        )
        self.assertIn('("t_str"."a" || "t_str"."b")[1]', opt_str)

        # Previously: t_arr.arr1 || t_arr.arr2[1] -> Binder Error on DuckDB
        opt_arr = self._assert_duckdb_equiv(
            "SELECT d.arr[1] AS first_elem FROM (SELECT arr1 || arr2 AS arr FROM t_arr) AS d"
        )
        self.assertIn('("t_arr"."arr1" || "t_arr"."arr2")[1]', opt_arr)

        # Nested array concatenation + bracket indexing
        opt_nested = self._assert_duckdb_equiv(
            "SELECT d.arr[1] AS first_elem FROM (SELECT n1 || n2 AS arr FROM t_arr) AS d"
        )
        self.assertIn('("t_arr"."n1" || "t_arr"."n2")[1]', opt_nested)

        # Previously: pushdown_predicates emitted WHERE t_str.a || t_str.b[1] = 'a' (0 rows instead of 1)
        opt_pushdown = self._assert_duckdb_equiv(
            "SELECT d.s FROM (SELECT a || b AS s FROM t_str) AS d WHERE d.s[1] = 'a'"
        )
        self.assertIn('("t_str"."a" || "t_str"."b")[1]', opt_pushdown)

        # AT TIME ZONE on both `this` and `zone` in projection and pushed-down WHERE
        self._assert_duckdb_equiv(
            "SELECT d.ts AT TIME ZONE 'UTC' AS tz "
            "FROM (SELECT t_ts.ts + INTERVAL '1' DAY AS ts FROM t_ts) AS d"
        )
        self._assert_duckdb_equiv(
            "SELECT TIMESTAMP '2024-01-01 12:00:00' AT TIME ZONE d.z AS tz "
            "FROM (SELECT z1 || z2 AS z FROM t_ts) AS d"
        )
        self._assert_duckdb_equiv(
            "SELECT d.ts FROM (SELECT t_ts.ts + INTERVAL '1' DAY AS ts FROM t_ts) AS d "
            "WHERE d.ts AT TIME ZONE 'UTC' > TIMESTAMPTZ '2024-01-01 00:00:00+00'"
        )
        self._assert_duckdb_equiv(
            "SELECT d.z FROM (SELECT z1 || z2 AS z FROM t_ts) AS d "
            "WHERE TIMESTAMP '2024-01-01 12:00:00' AT TIME ZONE d.z "
            "> TIMESTAMPTZ '2024-01-01 00:00:00+00'"
        )

    def test_item1_base_tsql_oracle_postgres_and_positive_controls(self) -> None:
        # Base / TSQL / Oracle AST & SQL roundtrip for AtTimeZone (both this and zone)
        atz_this_ms = merge_subqueries(
            sqlglot.parse_one(
                "SELECT d.ts AT TIME ZONE 'UTC' AS tz "
                "FROM (SELECT t.ts + INTERVAL '1' DAY AS ts FROM t_ts AS t) AS d"
            )
        )
        self.assertEqual(
            atz_this_ms.sql(),
            "SELECT (t.ts + INTERVAL '1' DAY) AT TIME ZONE 'UTC' AS tz FROM t_ts AS t",
        )
        self.assertIsInstance(sqlglot.parse_one(atz_this_ms.sql()).selects[0].this, exp.AtTimeZone)

        atz_zone_ms = merge_subqueries(
            sqlglot.parse_one(
                "SELECT TIMESTAMP '2024-01-01 12:00:00' AT TIME ZONE d.z AS tz "
                "FROM (SELECT t.z1 || t.z2 AS z FROM t_ts AS t) AS d"
            )
        )
        self.assertEqual(
            atz_zone_ms.sql(),
            "SELECT CAST('2024-01-01 12:00:00' AS TIMESTAMP) AT TIME ZONE (t.z1 || t.z2) "
            "AS tz FROM t_ts AS t",
        )
        self.assertIsInstance(sqlglot.parse_one(atz_zone_ms.sql()).selects[0].this, exp.AtTimeZone)

        # pushdown_predicates standalone for Bracket, AtTimeZone (this & zone), and nested AtTimeZone
        pp_bracket = pushdown_predicates(
            sqlglot.parse_one(
                "SELECT d.s FROM (SELECT t.a || t.b AS s FROM t_str AS t) AS d WHERE d.s[1] = 'a'"
            )
        )
        self.assertEqual(
            pp_bracket.sql(),
            "SELECT d.s FROM (SELECT t.a || t.b AS s FROM t_str AS t "
            "WHERE (t.a || t.b)[1] = 'a') AS d WHERE TRUE",
        )

        pp_atz_this = pushdown_predicates(
            sqlglot.parse_one(
                "SELECT d.ts FROM (SELECT t.ts + INTERVAL '1' DAY AS ts FROM t_ts AS t) AS d "
                "WHERE d.ts AT TIME ZONE 'UTC' > TIMESTAMP '2024-01-01 00:00:00'"
            )
        )
        self.assertIn("(t.ts + INTERVAL '1' DAY) AT TIME ZONE 'UTC'", pp_atz_this.sql())

        pp_atz_zone = pushdown_predicates(
            sqlglot.parse_one(
                "SELECT d.z FROM (SELECT t.z1 || t.z2 AS z FROM t_ts AS t) AS d "
                "WHERE TIMESTAMP '2024-01-01 12:00:00' AT TIME ZONE d.z "
                "> TIMESTAMP '2024-01-01 00:00:00'"
            )
        )
        self.assertIn("AT TIME ZONE (t.z1 || t.z2)", pp_atz_zone.sql())

        # Postgres JSONExtract (`->` is Binary & Func) inside Bracket must be parenthesized
        pg_json_bracket = merge_subqueries(
            sqlglot.parse_one(
                "SELECT d.v[1] FROM (SELECT t.doc -> 'a' AS v FROM t_j AS t) AS d",
                read="postgres",
            )
        )
        self.assertEqual(pg_json_bracket.sql("postgres"), "SELECT (t.doc -> 'a')[1] FROM t_j AS t")

        # Unary expressions inside Bracket and AtTimeZone must be parenthesized in both passes
        ms_unary_bracket = merge_subqueries(
            sqlglot.parse_one("SELECT d.s[1] AS ch FROM (SELECT -t.x AS s FROM t AS t) AS d")
        )
        self.assertEqual(ms_unary_bracket.sql(), "SELECT (-t.x)[1] AS ch FROM t AS t")

        pp_unary_bracket = pushdown_predicates(
            sqlglot.parse_one(
                "SELECT d.s FROM (SELECT -t.x AS s FROM t AS t) AS d WHERE d.s[1] = 0"
            )
        )
        self.assertIn("WHERE (-t.x)[1] = 0", pp_unary_bracket.sql())

        ms_unary_atz = merge_subqueries(
            sqlglot.parse_one(
                "SELECT d.ts AT TIME ZONE 'UTC' AS tz FROM (SELECT -t.ts AS ts FROM t_ts AS t) AS d"
            )
        )
        self.assertEqual(
            ms_unary_atz.sql(), "SELECT (-t.ts) AT TIME ZONE 'UTC' AS tz FROM t_ts AS t"
        )

        pp_unary_atz = pushdown_predicates(
            sqlglot.parse_one(
                "SELECT d.ts FROM (SELECT -t.ts AS ts FROM t_ts AS t) AS d "
                "WHERE d.ts AT TIME ZONE 'UTC' > TIMESTAMP '2024-01-01 00:00:00'"
            )
        )
        self.assertIn("(-t.ts) AT TIME ZONE 'UTC'", pp_unary_atz.sql())

        # Positive controls: simple columns and bracket index expressions are NOT needlessly wrapped
        ms_plain_col = merge_subqueries(
            sqlglot.parse_one("SELECT d.s[1] AS ch FROM (SELECT t.a AS s FROM t_str AS t) AS d")
        )
        self.assertEqual(ms_plain_col.sql(), "SELECT t.a[1] AS ch FROM t_str AS t")

        ms_idx_expr = merge_subqueries(
            sqlglot.parse_one(
                "SELECT d.s[d.i] AS ch FROM (SELECT t.a AS s, t.x + 1 AS i FROM t AS t) AS d"
            )
        )
        self.assertEqual(ms_idx_expr.sql(), "SELECT t.a[t.x + 1] AS ch FROM t AS t")

        pp_idx_expr = pushdown_predicates(
            sqlglot.parse_one(
                "SELECT d.s FROM (SELECT t.a AS s, t.x + 1 AS i FROM t AS t) AS d "
                "WHERE d.s[d.i] = 'a'"
            )
        )
        self.assertIn("WHERE t.a[t.x + 1] = 'a'", pp_idx_expr.sql())

        # SQLite live sanity check for unary/binary parenthesization in pushed-down WHERE
        scon = sqlite3.connect(":memory:")
        try:
            scon.execute("CREATE TABLE s (a TEXT, b TEXT)")
            scon.execute("INSERT INTO s VALUES ('ab', 'cd')")
            sq_sql = "SELECT d.x FROM (SELECT a || b AS x FROM s) AS d WHERE d.x || 'e' = 'abcde'"
            sq_opt = optimize(
                sqlglot.parse_one(sq_sql, read="sqlite"),
                schema={"s": {"a": "TEXT", "b": "TEXT"}},
                dialect="sqlite",
            ).sql("sqlite")
            self.assertEqual(scon.execute(sq_opt).fetchall(), scon.execute(sq_sql).fetchall())
        finally:
            scon.close()

    def test_item2_merge_ctes_and_eliminate_ctes_semi_anti_join_refs(self) -> None:
        # Previously: merge_ctes popped WITH c, silently reading physical table `c` (wrong result!)
        # or crashing with Catalog Error when no physical table `c` existed.
        opt_semi = self._assert_duckdb_equiv(
            "WITH c AS (SELECT a FROM v) SELECT c.a FROM c SEMI JOIN c AS c2 ON c.a = c2.a"
        )
        self.assertIn('WITH "c" AS', opt_semi)

        opt_anti = self._assert_duckdb_equiv(
            "WITH c AS (SELECT a FROM v) SELECT c.a FROM c ANTI JOIN c AS c2 ON c.a = c2.a"
        )
        self.assertIn('WITH "c" AS', opt_anti)

        # Two SEMI JOIN references to the same CTE must also retain WITH c
        opt_two_semis = self._assert_duckdb_equiv(
            "WITH c AS (SELECT a FROM v) "
            "SELECT t.a FROM t SEMI JOIN c AS c1 ON t.a = c1.a SEMI JOIN c AS c2 ON t.a = c2.a"
        )
        self.assertIn('WITH "c" AS', opt_two_semis)

        # Cross-scope: one SEMI JOIN ref + one subquery FROM ref must retain WITH c
        opt_cross = self._assert_duckdb_equiv(
            "WITH c AS (SELECT a FROM v) "
            "SELECT t.a FROM t SEMI JOIN c ON t.a = c.a "
            "WHERE EXISTS (SELECT 1 FROM c AS c2 WHERE c2.a = t.a)"
        )
        self.assertIn('WITH "c" AS', opt_cross)

        # Single SEMI JOIN CTE (no WHERE/JOIN) can be merged cleanly without breaking ORDER BY
        self._assert_duckdb_equiv(
            "WITH c AS (SELECT v.a + 1 AS a FROM v) SELECT t.a FROM t SEMI JOIN c ON t.a = c.a"
        )
        self._assert_duckdb_equiv(
            "WITH c AS (SELECT v.a, v.b FROM v ORDER BY v.b) "
            "SELECT t.a FROM t SEMI JOIN c ON t.a = c.a"
        )
        # Standalone merge_subqueries must NOT hoist inner ORDER BY out of a SEMI JOIN RHS
        ms_semi_order = merge_subqueries(
            sqlglot.parse_one(
                "SELECT t.a FROM t SEMI JOIN (SELECT v.a, v.b FROM v ORDER BY v.b) AS d "
                "ON t.a = d.a",
                read="duckdb",
            )
        ).sql("duckdb")
        self.assertNotIn("ORDER BY", ms_semi_order)
        self.assertEqual(
            sorted(self.con.execute(ms_semi_order).fetchall()),
            sorted(
                self.con.execute(
                    "SELECT t.a FROM t SEMI JOIN (SELECT v.a, v.b FROM v ORDER BY v.b) AS d "
                    "ON t.a = d.a"
                ).fetchall()
            ),
        )

        # Correlated outer alias matching SEMI JOIN CTE / derived table alias must not corrupt WHERE
        self._assert_duckdb_equiv(
            "WITH c AS (SELECT v.a, v.b FROM v) "
            "SELECT x.a, ("
            "  SELECT t.a FROM t SEMI JOIN c AS x ON t.a = x.a WHERE t.b = x.b LIMIT 1"
            ") AS sub_a FROM x ORDER BY x.a"
        )
        self._assert_duckdb_equiv(
            "WITH c AS (SELECT x.a, x.b FROM x) "
            "SELECT x.a, ("
            "  SELECT t.a FROM t SEMI JOIN c AS x ON t.a = x.a WHERE t.b = x.b LIMIT 1"
            ") AS sub_a FROM x ORDER BY x.a"
        )
        self._assert_duckdb_equiv(
            "SELECT x.a, ("
            "  SELECT t.a FROM t SEMI JOIN (SELECT v.a, v.b FROM v) AS x "
            "  ON t.a = x.a WHERE t.b = x.b LIMIT 1"
            ") AS sub_a FROM x ORDER BY x.a"
        )

        # eliminate_ctes: dead CTE referencing live CTE via SEMI/ANTI JOIN decrements ref_count
        elim_direct = eliminate_ctes(
            sqlglot.parse_one(
                "WITH live AS (SELECT a FROM v), "
                "dead AS (SELECT t.a FROM t SEMI JOIN live ON t.a = live.a) "
                "SELECT a FROM t",
                read="duckdb",
            )
        ).sql("duckdb")
        self.assertEqual(elim_direct, "SELECT a FROM t")

        elim_anti_subq = eliminate_ctes(
            sqlglot.parse_one(
                "WITH live AS (SELECT a FROM v), "
                "dead AS (SELECT a FROM (SELECT t.a FROM t ANTI JOIN live ON t.a = live.a) AS s) "
                "SELECT a FROM t",
                read="duckdb",
            )
        ).sql("duckdb")
        self.assertEqual(elim_anti_subq, "SELECT a FROM t")

        elim_nested_kept = eliminate_ctes(
            sqlglot.parse_one(
                "WITH live AS (SELECT a FROM v), "
                "dead AS (WITH inner_c AS (SELECT t.a FROM t SEMI JOIN live ON t.a = live.a) "
                "SELECT a FROM inner_c) "
                "SELECT a FROM live",
                read="duckdb",
            )
        ).sql("duckdb")
        self.assertEqual(elim_nested_kept, "WITH live AS (SELECT a FROM v) SELECT a FROM live")

        # Cascading dead CTE -> nested CTE -> SEMI JOIN live where root does not reference live
        elim_nested_dead = eliminate_ctes(
            sqlglot.parse_one(
                "WITH live AS (SELECT a FROM v), "
                "dead AS (WITH inner_c AS (SELECT t.a FROM t SEMI JOIN live ON t.a = live.a) "
                "SELECT a FROM inner_c) "
                "SELECT a FROM t",
                read="duckdb",
            )
        ).sql("duckdb")
        self.assertEqual(elim_nested_dead, "SELECT a FROM t")

        # Positive control: live CTE referenced ONLY via SEMI JOIN in root query is retained
        elim_live_semi = eliminate_ctes(
            sqlglot.parse_one(
                "WITH live AS (SELECT a FROM v) SELECT t.a FROM t SEMI JOIN live ON t.a = live.a",
                read="duckdb",
            )
        ).sql("duckdb")
        self.assertIn("WITH live AS", elim_live_semi)

    def test_item3_rename_inner_semi_anti_join_aliases(self) -> None:
        # Inner SEMI JOIN v conflicting with outer JOIN v must rename inner SEMI JOIN to v_2
        opt_semi = self._assert_duckdb_equiv(
            "SELECT d.a, v.b FROM (SELECT t.a FROM t SEMI JOIN v ON t.a = v.a) AS d "
            "JOIN v ON d.a = v.a"
        )
        self.assertIn('SEMI JOIN "v" AS "v_2"', opt_semi)
        self.assertIn('JOIN "v" AS "v"', opt_semi)

        # Inner ANTI JOIN v conflicting with outer JOIN v
        opt_anti = self._assert_duckdb_equiv(
            "SELECT d.a, v.b FROM (SELECT t.a FROM t ANTI JOIN v ON t.a = v.a) AS d "
            "JOIN v ON d.a = v.a"
        )
        self.assertIn('ANTI JOIN "v" AS "v_2"', opt_anti)

        # Previously crashed DuckDB: outer CTE `v` merged into `v_raw` corrupted inner SEMI JOIN `w AS v`
        opt_cte_v = self._assert_duckdb_equiv(
            "WITH v AS (SELECT a, b, c FROM v_raw) "
            "SELECT d.a, v.c "
            "FROM (SELECT t.a FROM t SEMI JOIN w AS v ON t.a = v.a) AS d "
            "JOIN v ON d.a = v.a"
        )
        self.assertIn('SEMI JOIN "w" AS "v_2"', opt_cte_v)

        # Previously crashed on re-optimize (`OptimizeError: Unknown column: c`) due to duplicate alias `v`
        opt_diff_tbl = self._assert_duckdb_equiv(
            "SELECT d.a, c "
            "FROM (SELECT t.a FROM t SEMI JOIN w AS v ON t.a = v.a) AS d "
            "JOIN v ON d.a = v.a"
        )
        self.assertIn('SEMI JOIN "w" AS "v_2"', opt_diff_tbl)

        # Correlated EXISTS subquery inside inner SEMI JOIN ON must have its `v.a` renamed to `v_2.a`
        opt_exists = self._assert_duckdb_equiv(
            "SELECT d.a, v.b "
            "FROM ("
            "  SELECT t.a FROM t SEMI JOIN v "
            "  ON t.a = v.a AND EXISTS (SELECT 1 FROM w WHERE w.a = v.a)"
            ") AS d "
            "JOIN v ON d.a = v.a"
        )
        self.assertIn('SEMI JOIN "v" AS "v_2"', opt_exists)
        self.assertIn('"v_2"."a" = "w"."a"', opt_exists)

        # Whole-row TableColumn(v) inside inner SEMI JOIN ON (direct and inside correlated EXISTS)
        opt_tc = self._assert_duckdb_equiv(
            "SELECT d.a, v.b "
            "FROM (SELECT t.a FROM t SEMI JOIN v ON t.a = v.a AND CAST(v AS TEXT) != '') AS d "
            "JOIN v ON d.a = v.a"
        )
        self.assertIn('CAST("v_2" AS TEXT)', opt_tc)

        opt_tc_subq = self._assert_duckdb_equiv(
            "SELECT d.a, v.b "
            "FROM ("
            "  SELECT t.a FROM t SEMI JOIN v "
            "  ON t.a = v.a AND EXISTS (SELECT 1 FROM w WHERE CAST(v AS TEXT) != '')"
            ") AS d "
            "JOIN v ON d.a = v.a"
        )
        self.assertIn('CAST("v_2" AS TEXT)', opt_tc_subq)

        # Reverse direction: outer SEMI JOIN v + inner FROM v still renames inner v -> v_2
        opt_rev = self._assert_duckdb_equiv(
            "SELECT d.a FROM (SELECT v.a FROM v) AS d SEMI JOIN v ON d.a = v.a"
        )
        self.assertIn('FROM "v" AS "v_2" SEMI JOIN "v" AS "v"', opt_rev)

        # Positive control: non-conflicting inner SEMI JOIN w is NOT needlessly renamed
        opt_no_conflict = self._assert_duckdb_equiv(
            "SELECT d.a, v.b FROM (SELECT t.a FROM t SEMI JOIN w ON t.a = w.a) AS d "
            "JOIN v ON d.a = v.a"
        )
        self.assertIn('SEMI JOIN "w" AS "w"', opt_no_conflict)

    def test_item3_semi_shadowed_outer_correlation_not_captured_live_duckdb(self) -> None:
        # Outer z AS v has (1, 10), (2, 99); table v has (1, 100), (2, 200); table w has (1, 1000).
        # Counterexample #1: inner SEMI JOIN w AS v + WHERE t.b = v.b correlates to outer z AS v;
        # merging into sibling JOIN v would capture v.b and return [(1, None), (2, None)].
        sql_capture_join = (
            "SELECT v.a, ("
            "  SELECT d.a FROM ("
            "    SELECT t.a FROM t SEMI JOIN w AS v ON t.a = v.a WHERE t.b = v.b"
            "  ) AS d JOIN v ON d.a = v.a LIMIT 1"
            ") AS sub_a FROM x AS v ORDER BY v.a"
        )
        self.assertEqual(self.con.execute(sql_capture_join).fetchall(), [(1, 1), (2, None)])
        self._assert_duckdb_equiv(sql_capture_join)
        ms_capture_join = merge_subqueries(sqlglot.parse_one(sql_capture_join, read="duckdb")).sql(
            "duckdb"
        )
        self.assertEqual(self.con.execute(ms_capture_join).fetchall(), [(1, 1), (2, None)])

        # Nested subquery inside inner WHERE referencing outer v.b while inner has SEMI JOIN w AS v
        sql_inner_subq_where = (
            "SELECT v.a, ("
            "  SELECT d.a FROM ("
            "    SELECT t.a FROM t SEMI JOIN w AS v ON t.a = v.a "
            "    WHERE EXISTS (SELECT 1 FROM x WHERE x.a = t.a AND x.b = v.b)"
            "  ) AS d JOIN v ON d.a = v.a LIMIT 1"
            ") AS sub_a FROM x AS v ORDER BY v.a"
        )
        self.assertEqual(self.con.execute(sql_inner_subq_where).fetchall(), [(1, 1), (2, None)])
        self._assert_duckdb_equiv(sql_inner_subq_where)
        ms_inner_subq = merge_subqueries(
            sqlglot.parse_one(sql_inner_subq_where, read="duckdb")
        ).sql("duckdb")
        self.assertEqual(self.con.execute(ms_inner_subq).fetchall(), [(1, 1), (2, None)])

        # Counterexample #2: nested EXISTS (SELECT 1 FROM v WHERE v.b = d.vb) must not capture
        # projected outer v.b AS vb from inner SEMI JOIN w AS v (table v has b=100,200 != 10,99).
        for exists_tail in ("", " LIMIT 1"):
            sql_capture_exists = (
                "SELECT v.a, ("
                "  SELECT d.a FROM ("
                "    SELECT t.a, v.b AS vb FROM t SEMI JOIN w AS v ON t.a = v.a"
                "  ) AS d "
                f"  WHERE EXISTS (SELECT 1 FROM v WHERE v.b = d.vb{exists_tail}) LIMIT 1"
                ") AS sub_a FROM x AS v ORDER BY v.a"
            )
            self.assertEqual(
                self.con.execute(sql_capture_exists).fetchall(), [(1, None), (2, None)]
            )
            self._assert_duckdb_equiv(sql_capture_exists)
            ms_capture_exists = merge_subqueries(
                sqlglot.parse_one(sql_capture_exists, read="duckdb")
            ).sql("duckdb")
            self.assertEqual(self.con.execute(ms_capture_exists).fetchall(), [(1, None), (2, None)])


if __name__ == "__main__":
    unittest.main()
