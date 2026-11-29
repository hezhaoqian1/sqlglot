import unittest

import duckdb

import sqlglot
from sqlglot.optimizer import optimize
from sqlglot.optimizer.pushdown_projections import pushdown_projections
from sqlglot.optimizer.qualify_columns import qualify_columns


class TestB9CorrelatedUdtfAndTvfLiveDuckDB(unittest.TestCase):
    con: duckdb.DuckDBPyConnection

    SCHEMA = {
        "a": {"k": "INT", "av": "INT"},
        "b": {"bv": "INT"},
        "b2": {"k": "INT", "bv": "INT"},
        "o": {"v": "INT"},
    }

    @classmethod
    def setUpClass(cls) -> None:
        cls.con = duckdb.connect()
        cls.con.execute(
            "CREATE TABLE a (k INT, av INT); INSERT INTO a VALUES (2, 10);"
            "CREATE TABLE b (bv INT); INSERT INTO b VALUES (20);"
            "CREATE TABLE b2 (k INT, bv INT); INSERT INTO b2 VALUES (3, 20);"
            "CREATE TABLE o (v INT); INSERT INTO o VALUES (42);"
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls.con.close()

    def _assert_optimize_duckdb_equiv(
        self, sql: str, expected_rows: list[tuple[object, ...]]
    ) -> str:
        orig_rows = sorted(self.con.execute(sql).fetchall(), key=str)
        self.assertEqual(orig_rows, sorted(expected_rows, key=str))
        opt_sql = optimize(
            sqlglot.parse_one(sql, read="duckdb"), schema=self.SCHEMA, dialect="duckdb"
        ).sql("duckdb")
        opt_rows = sorted(self.con.execute(opt_sql).fetchall(), key=str)
        self.assertEqual(
            opt_rows,
            orig_rows,
            f"optimize() mismatch!\nORIG: {sql}\nOPT : {opt_sql}",
        )
        return opt_sql

    def test_udtf_nested_self_and_forward_sibling_isolation_live_duckdb(self) -> None:
        # Nested subquery inside UNNEST must not self-bind `v` to `u.v`; must bind to outer `o.v`.
        opt1 = self._assert_optimize_duckdb_equiv(
            "SELECT o.v, ("
            "SELECT u.v FROM (SELECT 1 AS a) AS t, UNNEST((SELECT [v])) AS u(v)"
            ") AS res FROM o",
            [(42, 42)],
        )
        self.assertNotIn('"u"."v"]', opt1)

        # LATERAL subquery must not forward-bind `v` to later sibling `later`; must bind to outer `o.v`.
        opt2 = self._assert_optimize_duckdb_equiv(
            "SELECT o.v, ("
            "SELECT u.x FROM (SELECT 1 AS a) AS t, "
            "LATERAL (SELECT v AS x) AS u, "
            "(SELECT 99 AS v) AS later"
            ") AS res FROM o",
            [(42, 42)],
        )
        self.assertNotIn('"later"."v"', opt2)

        # Positive control: preceding source `t` IS visible to LATERAL and beats later sibling.
        self._assert_optimize_duckdb_equiv(
            "SELECT u.x, later.v FROM (SELECT 10 AS v) AS t, "
            "LATERAL (SELECT v AS x) AS u, "
            "(SELECT 99 AS v) AS later",
            [(10, 99)],
        )

        # Postgres/BigQuery TABLES_REFERENCEABLE_AS_COLUMNS must not capture a following
        # sibling table name (`later`) as a TableColumn inside LATERAL.
        pg_sql = (
            "SELECT o.later, ("
            "SELECT u.x FROM (SELECT 1 AS a) AS t, "
            "LATERAL (SELECT later AS x) AS u, "
            "(SELECT 99 AS v) AS later"
            ") AS res FROM o"
        )
        pg_qualified = qualify_columns(
            sqlglot.parse_one(pg_sql, read="postgres"),
            schema={"o": {"later": "INT"}},
            dialect="postgres",
        ).sql("postgres")
        self.assertIn("LATERAL (SELECT o.later AS x)", pg_qualified)

    def test_generate_series_and_range_tvf_column_tracking_live_duckdb(self) -> None:
        # RANGE(k) referencing a non-DISTINCT CTE must qualify `k` to `c.k` so pushdown_projections
        # does not prune `c.k` and crash DuckDB.
        opt_range = self._assert_optimize_duckdb_equiv(
            "WITH c AS (SELECT a.k, a.av FROM a LIMIT 10) "
            "SELECT c.av, r.k FROM c, RANGE(k) AS r(k)",
            [(10, 0), (10, 1)],
        )
        self.assertIn('RANGE(0, "c"."k")', opt_range)

        # GENERATE_SERIES(1, k) referencing a CTE
        opt_gs = self._assert_optimize_duckdb_equiv(
            "WITH c AS (SELECT a.k, a.av FROM a LIMIT 10) "
            "SELECT c.av, r.k FROM c, GENERATE_SERIES(1, k) AS r(k)",
            [(10, 1), (10, 2)],
        )
        self.assertIn('GENERATE_SERIES(1, "c"."k")', opt_gs)

        # Correlated FROM RANGE(k) AS r(k) inside scalar subquery must NOT self-bind to `r.k`.
        opt_corr = self._assert_optimize_duckdb_equiv(
            "WITH c AS (SELECT a.k, a.av FROM a LIMIT 10) "
            "SELECT c.av, (SELECT SUM(r.k) FROM RANGE(k) AS r(k)) AS s FROM c",
            [(10, 1)],
        )
        self.assertIn('RANGE(0, "c"."k")', opt_corr)

        # Join-group precedence: `b2` in the same join group beats earlier comma source `a`.
        opt_group = self._assert_optimize_duckdb_equiv(
            "SELECT a.k, b2.k, r.v FROM a, b2 JOIN RANGE(k) AS r(v) ON TRUE",
            [(2, 3, 0), (2, 3, 1), (2, 3, 2)],
        )
        self.assertIn('RANGE(0, "b2"."k")', opt_group)

        # Fallback to earlier comma source `a` when current join group `b` lacks `k`.
        opt_fallback = self._assert_optimize_duckdb_equiv(
            "SELECT a.k, r.v FROM a, b JOIN RANGE(k) AS r(v) ON TRUE",
            [(2, 0), (2, 1)],
        )
        self.assertIn('RANGE(0, "a"."k")', opt_fallback)

        # Nested scalar subquery inside RANGE((SELECT k))
        opt_nested = self._assert_optimize_duckdb_equiv(
            "WITH c AS (SELECT a.k, a.av FROM a LIMIT 10) "
            "SELECT c.av, r.k FROM c, RANGE((SELECT k)) AS r(k)",
            [(10, 0), (10, 1)],
        )
        self.assertIn('"c"."k"', opt_nested)

        # Must NEVER bind RANGE(k) to itself (`r.k`) or a forward sibling (`a.k`).
        bad_q = qualify_columns(
            sqlglot.parse_one("SELECT b.bv, r.k, a.k FROM b, RANGE(k) AS r(k), a", read="duckdb"),
            schema=self.SCHEMA,
            dialect="duckdb",
        ).sql("duckdb")
        self.assertIn("RANGE(0, k)", bad_q)
        self.assertNotIn("RANGE(0, r.k)", bad_q)
        self.assertNotIn("RANGE(0, a.k)", bad_q)

        # Generic table-valued functions like foo(bar) keep non-GenerateSeries behavior unchanged.
        tvf_q = qualify_columns(
            sqlglot.parse_one("SELECT t.c1 FROM foo(bar) AS t(c1, c2)"),
            schema={"a": {"bar": "INT"}},
        ).sql()
        self.assertIn("FOO(bar)", tvf_q)

    def test_parenthesized_join_tvf_scoping_live_duckdb(self) -> None:
        # Parenthesized FROM join with no top-level joins must resolve inner `a.k` (not outer `b2.k`).
        opt_inner = self._assert_optimize_duckdb_equiv(
            "SELECT b2.k, (SELECT SUM(r.v) FROM (a JOIN RANGE(k) AS r(v) ON TRUE)) AS s FROM b2",
            [(3, 1)],
        )
        self.assertIn('RANGE(0, "a"."k")', opt_inner)

        self._assert_optimize_duckdb_equiv(
            "SELECT a.k, r.v FROM (a JOIN RANGE(k) AS r(v) ON TRUE)",
            [(2, 0), (2, 1)],
        )

        # Forward siblings after parenthesized FROM join or inside the same parens must NOT leak.
        opt_after = self._assert_optimize_duckdb_equiv(
            "SELECT a.k, ("
            "SELECT SUM(r.v) FROM (b JOIN RANGE(k) AS r(v) ON TRUE) JOIN b2 ON TRUE"
            ") AS s FROM a",
            [(2, 1)],
        )
        self.assertNotIn('"b2"."k"', opt_after)

        opt_sibling = self._assert_optimize_duckdb_equiv(
            "SELECT a.k, ("
            "SELECT SUM(r.v) FROM (b JOIN RANGE(k) AS r(v) ON TRUE JOIN b2 ON TRUE) "
            "JOIN b AS b3 ON TRUE"
            ") AS s FROM a",
            [(2, 1)],
        )
        self.assertNotIn('"b2"."k"', opt_sibling)

        # Earlier comma source `a` beats nothing inside parens while later `b2` inside parens is hidden.
        self._assert_optimize_duckdb_equiv(
            "SELECT a.k, b2.k, r.v FROM a, (b JOIN RANGE(k) AS r(v) ON TRUE JOIN b2 ON TRUE)",
            [(2, 3, 0), (2, 3, 1)],
        )
        self._assert_optimize_duckdb_equiv(
            "SELECT a.k, b2.k, r.v "
            "FROM (a JOIN b ON TRUE), (b AS b_mid JOIN RANGE(k) AS r(v) ON TRUE JOIN b2 ON TRUE)",
            [(2, 3, 0), (2, 3, 1)],
        )

    def test_duplicate_alias_udtf_preserves_preceding_source_in_pushdown_projections(self) -> None:
        sql = "SELECT u.id, v FROM (SELECT 1 AS id, [10, 20] AS arr) AS u, UNNEST(u.arr) AS u(v)"
        orig_rows = sorted(self.con.execute(sql).fetchall(), key=str)
        self.assertEqual(orig_rows, [(1, 10), (1, 20)])

        pruned_sql = pushdown_projections(sqlglot.parse_one(sql, read="duckdb")).sql("duckdb")
        self.assertIn("1 AS id", pruned_sql)
        pruned_rows = sorted(self.con.execute(pruned_sql).fetchall(), key=str)
        self.assertEqual(pruned_rows, orig_rows)


if __name__ == "__main__":
    unittest.main()
