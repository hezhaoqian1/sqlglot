from __future__ import annotations

import unittest

import duckdb

from sqlglot import exp, parse_one
from sqlglot.optimizer import optimize
from sqlglot.optimizer.pushdown_predicates import (
    nodes_for_predicate,
    pushdown_predicates,
    replace_aliases,
)
from sqlglot.optimizer.scope import build_scope


class TestOptPerf10PushdownCache(unittest.TestCase):
    def setUp(self) -> None:
        self.con = duckdb.connect()
        self.con.execute(
            """
            CREATE TABLE x (a INT, b INT, c INT);
            INSERT INTO x VALUES (1, 10, 100), (2, 20, 200), (3, 30, 300);
            CREATE TABLE y (a INT, d INT);
            INSERT INTO y VALUES (1, 5), (2, 6);
            """
        )
        self.schema = {
            "x": {"a": "INT", "b": "INT", "c": "INT"},
            "y": {"a": "INT", "d": "INT"},
        }

    def tearDown(self) -> None:
        self.con.close()

    def test_nondeterministic_and_deterministic_refs_on_same_cached_select(self) -> None:
        # First predicate targets deterministic `a` (pushed); second targets RANDOM() `r` (stays outer).
        sql = (
            "SELECT v.a, v.r FROM "
            "(SELECT x.a AS a, x.b AS b, RANDOM() AS r FROM x AS x) AS v "
            "WHERE v.a > 1 AND v.r >= 0 AND v.b < 30"
        )
        out = pushdown_predicates(parse_one(sql, read="duckdb"), dialect="duckdb").sql("duckdb")
        self.assertIn("WHERE x.a > 1 AND x.b < 30", out)
        self.assertIn("v.r >= 0", out)
        # Ensure RANDOM() was NOT copied into the inner WHERE clause
        inner_where = out.split(") AS v")[0]
        self.assertEqual(inner_where.count("RANDOM()"), 1)

    def test_duplicate_case_folded_aliases_and_nondet_bucket(self) -> None:
        # Second duplicate lowercase alias is nondeterministic; bucket check must catch it.
        sql = "SELECT v.k FROM (SELECT x.a AS k, RANDOM() AS K FROM x AS x) AS v WHERE v.k = 1"
        out = pushdown_predicates(parse_one(sql, read="duckdb"), dialect="duckdb").sql("duckdb")
        self.assertNotIn("RANDOM() = 1", out)

    def test_multiple_predicates_pushed_into_scalar_aggregate_having(self) -> None:
        sql = (
            "SELECT v.s, v.cnt FROM "
            "(SELECT SUM(x.b) AS s, COUNT(*) AS cnt FROM x AS x) AS v "
            "WHERE v.s > 10 AND v.cnt >= 2"
        )
        expected = self.con.execute(sql).fetchall()
        out = pushdown_predicates(parse_one(sql, read="duckdb"), dialect="duckdb").sql("duckdb")
        self.assertIn("HAVING COUNT(*) >= 2 AND SUM(x.b) > 10", out)
        self.assertEqual(self.con.execute(out).fetchall(), expected)

    def test_star_table_match_mismatch_and_invalid_star_args(self) -> None:
        # Single matching table.* allows passthrough for unshadowed col `c`, blocks shadowed `a`.
        sql_match = "SELECT x.a, x.c FROM (SELECT x.*, x.b AS a FROM x AS x) AS x WHERE x.a > 10 AND x.c > 100"
        expected = self.con.execute(sql_match).fetchall()
        out_match = pushdown_predicates(parse_one(sql_match, read="duckdb"), dialect="duckdb").sql(
            "duckdb"
        )
        self.assertEqual(self.con.execute(out_match).fetchall(), expected)

        # Two different table stars prevent pushdown.
        sql_two_stars = (
            "SELECT v.c FROM (SELECT x.*, y.* FROM x AS x JOIN y AS y ON x.a = y.a) AS v "
            "WHERE v.c > 100 AND v.d > 5"
        )
        out_two = pushdown_predicates(
            parse_one(sql_two_stars, read="duckdb"), dialect="duckdb"
        ).sql("duckdb")
        self.assertIn("WHERE v.c > 100 AND v.d > 5", out_two)

        # Star with EXCEPT prevents pushdown.
        sql_except = "SELECT v.b FROM (SELECT * EXCLUDE (c) FROM x AS x) AS v WHERE v.b > 10"
        out_except = pushdown_predicates(
            parse_one(sql_except, read="duckdb"), dialect="duckdb"
        ).sql("duckdb")
        self.assertIn("WHERE v.b > 10", out_except)

    def test_dnf_pushdown_and_join_tables_reuse_and_wide_view(self) -> None:
        dnf_sql = (
            "SELECT v.a, v.b FROM (SELECT x.a AS a, x.b AS b FROM x AS x) AS v "
            "WHERE (v.a = 1 AND v.b = 10) OR (v.a = 2 AND v.b = 20) ORDER BY v.a"
        )
        expected = self.con.execute(dnf_sql).fetchall()
        opt_dnf = optimize(
            parse_one(dnf_sql, read="duckdb"), schema=self.schema, dialect="duckdb"
        ).sql("duckdb")
        self.assertEqual(self.con.execute(opt_dnf).fetchall(), expected)

        join_sql = (
            "SELECT x.a, y.d FROM x AS x JOIN y AS y ON x.a = y.a "
            "WHERE y.d > 5 AND x.a + y.d > 6 ORDER BY x.a"
        )
        expected_j = self.con.execute(join_sql).fetchall()
        out_j = pushdown_predicates(parse_one(join_sql, read="duckdb"), dialect="duckdb").sql(
            "duckdb"
        )
        self.assertEqual(self.con.execute(out_j).fetchall(), expected_j)

        # Wide view: 40 projections, 20 pushed predicates with arithmetic precedence parens.
        projs = ", ".join(f"x.a + {i} AS c{i}" for i in range(40))
        preds = " AND ".join(f"v.c{i} * 2 >= {2 * (i + 1)}" for i in range(20))
        wide_sql = f"SELECT v.c0 FROM (SELECT {projs} FROM x AS x) AS v WHERE {preds} ORDER BY v.c0"
        expected_w = self.con.execute(wide_sql).fetchall()
        out_w = pushdown_predicates(parse_one(wide_sql, read="duckdb"), dialect="duckdb").sql(
            "duckdb"
        )
        self.assertIn("(x.a + 0) * 2 >= 2", out_w)
        self.assertEqual(self.con.execute(out_w).fetchall(), expected_w)

    def test_public_helpers_backward_compatible_without_cache(self) -> None:
        expr = parse_one("SELECT v.a FROM (SELECT x.a + 1 AS a FROM x AS x) AS v WHERE v.a > 2")
        root = build_scope(expr)
        assert root is not None
        where = expr.args["where"].this
        nodes = nodes_for_predicate(where, root.selected_sources, root.ref_count())
        self.assertIn("v", nodes)
        inner_select = nodes["v"]
        assert isinstance(inner_select, exp.Select)
        replaced = replace_aliases(inner_select, where, table="v")
        self.assertEqual(replaced.sql(), "(x.a + 1) > 2")

    def test_empty_quoted_alias_blocks_nondeterministic_pushdown(self) -> None:
        sql = 'SELECT x."" FROM (SELECT RANDOM() AS "" FROM x AS x) AS x WHERE x."" > 0'
        out = pushdown_predicates(parse_one(sql, read="sqlite"), dialect="sqlite").sql("sqlite")
        self.assertEqual(out, sql)


if __name__ == "__main__":
    unittest.main()
