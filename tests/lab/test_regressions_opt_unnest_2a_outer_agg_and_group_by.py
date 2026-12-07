import sqlite3
import unittest

import duckdb
import sqlglot
from sqlglot import exp
from sqlglot.optimizer import optimize
from sqlglot.optimizer.unnest_subqueries import unnest_subqueries


class TestOptUnnest2aOuterAggAndGroupBy(unittest.TestCase):
    def setUp(self) -> None:
        self.duck = duckdb.connect(":memory:")
        self.duck.execute(
            """
            CREATE TABLE x (id INT, k INT, a INT);
            INSERT INTO x VALUES (1, 1, 10), (2, 1, 20), (3, 2, 30), (4, 3, -5);
            CREATE TABLE y (k INT, sub_k INT, v INT);
            INSERT INTO y VALUES (1, 10, 100), (1, 20, 200), (2, 10, 300);
            CREATE TABLE z (k INT, w INT);
            INSERT INTO z VALUES (1, 1000);
            """
        )
        self.schema = {
            "x": {"id": "INT", "k": "INT", "a": "INT"},
            "y": {"k": "INT", "sub_k": "INT", "v": "INT"},
            "z": {"k": "INT", "w": "INT"},
        }

    def tearDown(self) -> None:
        self.duck.close()

    def _assert_duckdb_equiv(self, sql: str) -> str:
        expected = sorted(self.duck.execute(sql).fetchall(), key=str)
        opt_sql = optimize(
            sqlglot.parse_one(sql, read="duckdb"), schema=self.schema, dialect="duckdb"
        ).sql("duckdb")
        actual = sorted(self.duck.execute(opt_sql).fetchall(), key=str)
        self.assertEqual(actual, expected, f"Mismatch for:\n  orig={sql}\n  opt ={opt_sql}")
        return opt_sql

    def test_exists_outer_bound_aggregates_not_folded_to_true_duckdb(self) -> None:
        # Outer-bound aggregates belong to the outer query, not the EXISTS subquery:
        # when y has no matching rows, EXISTS evaluates to FALSE, never TRUE.
        cases = [
            "SELECT x.k FROM x GROUP BY x.k HAVING EXISTS (SELECT SUM(x.a) FROM y WHERE y.k = x.k)",
            "SELECT x.k, EXISTS (SELECT SUM(x.a) FROM y WHERE y.k = x.k) AS ex FROM x GROUP BY x.k ORDER BY x.k",
            "SELECT x.k FROM x GROUP BY x.k HAVING EXISTS (SELECT SUM(x.a) FROM y WHERE y.v > 999)",
            "SELECT x.k FROM x GROUP BY x.k HAVING EXISTS (SELECT COUNT(x.a) FROM y WHERE y.k = x.k)",
            "SELECT x.k FROM x GROUP BY x.k HAVING EXISTS (SELECT COUNT(DISTINCT x.a) FROM y WHERE y.k = x.k)",
            "SELECT x.k FROM x GROUP BY x.k HAVING EXISTS (SELECT COUNT(*) FILTER (WHERE x.a > 0) FROM y WHERE y.k = x.k)",
            "SELECT x.k FROM x GROUP BY x.k HAVING EXISTS (SELECT COUNT(*) FILTER (WHERE x.k > 0) FROM y WHERE y.k = x.k)",
            "SELECT x.k FROM x GROUP BY x.k HAVING EXISTS (SELECT SUM(1) FILTER (WHERE x.a > 0) FROM y WHERE y.k = x.k)",
            "SELECT x.k FROM x GROUP BY x.k HAVING EXISTS (SELECT ARRAY_AGG(x.a) FILTER (WHERE x.a > 0) FROM y WHERE y.k = x.k)",
            "SELECT x.k FROM x GROUP BY x.k HAVING EXISTS (SELECT STRING_AGG(CAST(x.a AS TEXT), ',' ORDER BY x.a) FROM y WHERE y.k = x.k)",
            "SELECT x.k FROM x GROUP BY x.k HAVING EXISTS (SELECT PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY x.a) FROM y WHERE y.k = x.k)",
            "SELECT x.k FROM x GROUP BY x.k HAVING EXISTS (SELECT PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY x.a) FILTER (WHERE x.a > 0) FROM y WHERE y.k = x.k)",
            "SELECT x.k FROM x GROUP BY x.k HAVING EXISTS (SELECT 1 FROM y WHERE y.k = x.k ORDER BY SUM(x.a))",
            "SELECT x.k FROM x GROUP BY x.k HAVING EXISTS (SELECT DISTINCT ON (SUM(x.a)) 1 FROM y WHERE y.k = x.k)",
            "SELECT x.k FROM x GROUP BY x.k HAVING EXISTS (SELECT MAX(SUM(x.a)) OVER () FROM y WHERE y.k = x.k)",
            "SELECT x.k FROM x GROUP BY x.k HAVING EXISTS (SELECT COUNT(*) OVER w FROM y WHERE y.k = x.k WINDOW w AS (PARTITION BY SUM(x.a)))",
            "SELECT x.k FROM x GROUP BY x.k HAVING EXISTS (SELECT SUM(LIST_TRANSFORM([x.a], LAMBDA el : el + 1)[1]) FROM y WHERE y.k = x.k)",
            "SELECT x.k FROM x GROUP BY x.k HAVING EXISTS (SELECT SUM(x.a) FROM y WHERE y.k = x.k GROUP BY ALL)",
            "SELECT x.k FROM x GROUP BY x.k HAVING EXISTS (SELECT SUM(x.a) + y.v FROM y WHERE y.k = x.k GROUP BY ALL)",
            "SELECT x.k FROM x GROUP BY x.k HAVING EXISTS (SELECT SUM(x.k), 1 FROM y WHERE y.v > 999 GROUP BY ALL)",
            "SELECT x.k FROM x GROUP BY x.k HAVING EXISTS (SELECT SUM(y.v), EXISTS (SELECT 1 FROM z WHERE z.k = y.k) FROM y WHERE y.k = x.k GROUP BY ALL)",
            "SELECT x.k FROM x GROUP BY x.k HAVING EXISTS (SELECT SUM(y.v), 1 = ANY (SELECT z.k FROM z WHERE z.k = y.k) FROM y WHERE y.k = x.k GROUP BY ALL)",
            "SELECT x.k FROM x GROUP BY x.k HAVING EXISTS (SELECT SUM(y.v), ARRAY(SELECT z.k FROM z WHERE z.k = y.k) FROM y WHERE y.k = x.k GROUP BY ALL)",
        ]
        for sql in cases:
            with self.subTest(sql=sql):
                opt_sql = self._assert_duckdb_equiv(sql)
                self.assertIn("EXISTS", opt_sql)

    def test_exists_outer_bound_aggregates_sqlite(self) -> None:
        scon = sqlite3.connect(":memory:")
        try:
            scon.executescript(
                """
                CREATE TABLE x (k INT, a INT);
                INSERT INTO x VALUES (1, 10), (2, 20), (3, -5);
                CREATE TABLE y (k INT, v INT);
                INSERT INTO y VALUES (1, 100), (2, 200);
                """
            )
            sq_schema = {"x": {"k": "INT", "a": "INT"}, "y": {"k": "INT", "v": "INT"}}
            for sql in (
                "SELECT x.k FROM x GROUP BY x.k HAVING EXISTS (SELECT SUM(x.a) FROM y WHERE y.k = x.k)",
                "SELECT x.k FROM x GROUP BY x.k HAVING EXISTS (SELECT COUNT(*) FILTER (WHERE x.a > 0) FROM y WHERE y.k = x.k)",
                "SELECT x.k, EXISTS (SELECT SUM(x.a) FROM y WHERE y.k = x.k) AS ex FROM x GROUP BY x.k ORDER BY x.k",
                "SELECT x.k FROM x GROUP BY x.k HAVING EXISTS (SELECT x.a AS a FROM y WHERE y.k = x.k ORDER BY SUM(a))",
                "SELECT x.k FROM x GROUP BY x.k HAVING EXISTS (SELECT 1 AS a FROM y WHERE y.k = x.k ORDER BY SUM(a))",
            ):
                with self.subTest(sqlite=sql):
                    expected = sorted(scon.execute(sql).fetchall())
                    opt_sql = optimize(
                        sqlglot.parse_one(sql, read="sqlite"), schema=sq_schema, dialect="sqlite"
                    ).sql("sqlite")
                    self.assertIn("EXISTS", opt_sql)
                    self.assertEqual(sorted(scon.execute(opt_sql).fetchall()), expected, opt_sql)
        finally:
            scon.close()

    def test_exists_invalid_subquery_or_nested_agg_not_masked(self) -> None:
        # Subquery, unwrapped query, unqualified ORDER BY/DISTINCT ON alias, or nested
        # aggregate inside EXISTS must not be silently folded to TRUE, masking engine errors.
        for sql in (
            "SELECT x.k FROM x GROUP BY x.k HAVING EXISTS (SELECT SUM((SELECT x.a)) FROM y WHERE y.k = x.k)",
            "SELECT x.k FROM x GROUP BY x.k HAVING EXISTS (SELECT COUNT(*) FILTER (WHERE EXISTS (SELECT 1 FROM z WHERE z.k = x.a)) FROM y WHERE y.k = x.k)",
            "SELECT x.k FROM x GROUP BY x.k HAVING EXISTS (SELECT SUM(CASE WHEN EXISTS (SELECT 1 FROM z WHERE z.k = x.a) THEN 1 ELSE 0 END) FROM y WHERE y.k = x.k)",
            "SELECT x.k FROM x GROUP BY x.k HAVING EXISTS (SELECT x.a AS a FROM y WHERE y.k = x.k ORDER BY SUM(a))",
            "SELECT x.k FROM x GROUP BY x.k HAVING EXISTS (SELECT DISTINCT ON (SUM(a)) x.a AS a FROM y WHERE y.k = x.k)",
            "SELECT x.k FROM x GROUP BY x.k HAVING EXISTS (SELECT MAX(SUM(x.a)) FROM y WHERE y.k = x.k)",
            "SELECT x.k FROM x GROUP BY x.k HAVING EXISTS (SELECT SUM(x.a + COUNT(*)) FROM y WHERE y.k = x.k)",
            "SELECT x.k FROM x GROUP BY x.k HAVING EXISTS (SELECT MAX(SUM(y.v)) FROM y WHERE y.k = x.k)",
            "SELECT x.k FROM x GROUP BY x.k HAVING EXISTS (SELECT SUM(COUNT(*)) FROM y WHERE y.k = x.k)",
            "SELECT x.k FROM x GROUP BY x.k HAVING EXISTS (SELECT COUNT(*) FILTER (WHERE SUM(y.v) > 0) FROM y WHERE y.k = x.k)",
        ):
            with self.subTest(sql=sql):
                with self.assertRaises(duckdb.BinderException):
                    self.duck.execute(sql)
                opt_sql = optimize(
                    sqlglot.parse_one(sql, read="duckdb"), schema=self.schema, dialect="duckdb"
                ).sql("duckdb")
                self.assertIn("EXISTS", opt_sql)
                with self.assertRaises(duckdb.BinderException):
                    self.duck.execute(opt_sql)

        # BigQuery-style ANY_VALUE(1 HAVING MAX x.a) binds to outer x.a via HavingMax wrapper.
        bq_sql = (
            "SELECT x.k FROM x GROUP BY x.k "
            "HAVING EXISTS (SELECT ANY_VALUE(1 HAVING MAX x.a) FROM y WHERE y.k = x.k)"
        )
        bq_opt = optimize(
            sqlglot.parse_one(bq_sql, read="bigquery"), schema=self.schema, dialect="bigquery"
        ).sql("bigquery")
        self.assertIn("EXISTS", bq_opt)

    def test_exists_inner_bound_aggregates_still_fold_controls(self) -> None:
        # Controls: aggregates referencing inner columns or constants still fold EXISTS to TRUE.
        for sql in (
            "SELECT x.k FROM x GROUP BY x.k HAVING EXISTS (SELECT COUNT(*) FROM y WHERE y.k = x.k)",
            "SELECT x.k FROM x GROUP BY x.k HAVING EXISTS (SELECT SUM(y.v) FROM y WHERE y.k = x.k)",
            "SELECT x.k FROM x GROUP BY x.k HAVING EXISTS (SELECT SUM(1) FROM y WHERE y.k = x.k)",
            "SELECT x.k FROM x GROUP BY x.k HAVING EXISTS (SELECT SUM(x.k + y.v) FROM y WHERE y.k = x.k)",
            "SELECT x.k FROM x GROUP BY x.k HAVING EXISTS (SELECT COUNT(*) FILTER (WHERE y.v > 0 AND x.k > 0) FROM y WHERE y.k = x.k)",
            "SELECT x.k FROM x GROUP BY x.k HAVING EXISTS (SELECT SUM(y.v) FILTER (WHERE x.k > 0) FROM y WHERE y.k = x.k)",
            "SELECT x.k FROM x GROUP BY x.k HAVING EXISTS (SELECT SUM(x.a) + MAX(y.v) FROM y WHERE y.k = x.k)",
            "SELECT x.k FROM x GROUP BY x.k HAVING EXISTS (SELECT SUM(y.v) FROM y WHERE y.k = x.k GROUP BY ALL)",
            "SELECT x.k FROM x GROUP BY x.k HAVING EXISTS (SELECT COUNT(*) OVER w FROM y WHERE y.k = x.k WINDOW w AS (PARTITION BY SUM(y.v)))",
            "SELECT x.k FROM x GROUP BY x.k HAVING EXISTS (SELECT MAX(SUM(y.v)) OVER () FROM y WHERE y.k = x.k)",
            "SELECT x.k FROM x GROUP BY x.k HAVING EXISTS (SELECT 1 FROM y WHERE y.k = x.k ORDER BY SUM(y.v))",
        ):
            with self.subTest(control=sql):
                opt_sql = self._assert_duckdb_equiv(sql)
                self.assertIn("HAVING TRUE", opt_sql)

    def test_correlated_scalar_subquery_extra_group_by_not_fanned_out(self) -> None:
        # A correlated scalar subquery whose GROUP BY contains any key outside the
        # correlated EQ join keys can produce >1 row per outer key; decorrelating it
        # into a LEFT JOIN silently duplicates outer rows instead of preserving scalar
        # cardinality semantics.
        for sql in (
            "SELECT x.id, (SELECT MAX(y.v) FROM y WHERE y.k = x.k GROUP BY y.sub_k) AS m FROM x WHERE x.k = 1",
            "SELECT x.id FROM x WHERE (SELECT MAX(y.v) FROM y WHERE y.k = x.k GROUP BY y.sub_k) > 50",
            "SELECT x.id, (SELECT MAX(y.v) FROM y WHERE y.k = x.k GROUP BY y.k, y.sub_k) AS m FROM x WHERE x.k = 1",
            "SELECT x.id, (SELECT y.sub_k FROM y WHERE y.k = x.k GROUP BY y.sub_k) AS m FROM x WHERE x.k = 1",
            "SELECT x.id, (SELECT MAX(y.v) FROM y WHERE ABS(y.k) = x.k GROUP BY y.k) AS m FROM x WHERE x.k = 1",
        ):
            with self.subTest(fanout=sql):
                opt_expr = optimize(
                    sqlglot.parse_one(sql, read="duckdb"), schema=self.schema, dialect="duckdb"
                )
                self.assertIsNone(opt_expr.find(exp.Join), opt_expr.sql("duckdb"))
                if "ABS(" not in sql:
                    with self.assertRaises(duckdb.InvalidInputException):
                        self.duck.execute(sql).fetchall()
                    with self.assertRaises(duckdb.InvalidInputException):
                        self.duck.execute(opt_expr.sql("duckdb")).fetchall()

        # Non-error live DuckDB case: extra GROUP BY with HAVING filtering to <= 1 group
        # still matches exact results and avoids unsafe join decorrelation.
        safe_extra = (
            "SELECT x.id, (SELECT MAX(y.v) FROM y WHERE y.k = x.k "
            "GROUP BY y.sub_k HAVING MAX(y.v) > 150) AS m FROM x ORDER BY x.id"
        )
        opt_safe_extra = self._assert_duckdb_equiv(safe_extra)
        self.assertNotIn("LEFT JOIN", opt_safe_extra)

        # Standalone unnest_subqueries with positional GROUP BY 1 (including when WHERE has
        # a matching literal `1 = x.k`) must stay correlated and never emit GROUP BY 1 over MAX(...).
        for pos_sql in (
            "SELECT x.id, (SELECT MAX(y.v) AS m FROM y WHERE y.k = x.k GROUP BY 1) AS m FROM x",
            "SELECT x.id, (SELECT y.sub_k AS m FROM y WHERE 1 = x.k GROUP BY 1) AS m FROM x",
        ):
            with self.subTest(standalone_pos=pos_sql):
                self.assertIsNone(unnest_subqueries(sqlglot.parse_one(pos_sql)).find(exp.Join))

        # Full optimize() with positional literal join keys (`WHERE 1 = x.k`, `WHERE 99 = x.k`)
        # must remain executable and match DuckDB results instead of crashing with BinderException.
        for lit_key_sql in (
            "SELECT x.id, (SELECT 100 FROM y WHERE 1 = x.k GROUP BY 1) AS m FROM x ORDER BY x.id",
            "SELECT x.id, (SELECT 'foo' FROM y WHERE 1 = x.k GROUP BY 1) AS m FROM x ORDER BY x.id",
            "SELECT x.id, (SELECT MAX(y.v) FROM y WHERE 1 = x.k) AS m FROM x ORDER BY x.id",
            "SELECT x.id FROM x WHERE EXISTS (SELECT 1 FROM y WHERE 99 = x.k) ORDER BY x.id",
        ):
            with self.subTest(positional_literal_key=lit_key_sql):
                self._assert_duckdb_equiv(lit_key_sql)

        # Programmatic empty exp.Group(expressions=[]) must not be treated as a plain explicit group.
        empty_grp = sqlglot.parse_one(
            "SELECT x.id, (SELECT COUNT(*) AS c FROM y WHERE y.k = x.k) AS c FROM x"
        )
        sub_sel = empty_grp.find(exp.Subquery)
        assert sub_sel is not None
        sub_sel.this.set("group", exp.Group(expressions=[]))
        self.assertIsNone(unnest_subqueries(empty_grp).find(exp.Join))

    def test_correlated_scalar_subquery_matching_group_by_controls(self) -> None:
        # Controls: when GROUP BY keys are a subset of correlated EQ join keys, decorrelating
        # into LEFT JOIN produces at most 1 row per outer key and preserves exact results.
        for sql in (
            "SELECT x.id, (SELECT MAX(y.v) FROM y WHERE y.k = x.k GROUP BY y.k) AS m FROM x ORDER BY x.id",
            "SELECT x.id, (SELECT MAX(y.v) FROM y WHERE y.k = x.k GROUP BY y.k HAVING MAX(y.v) > 250) AS m FROM x ORDER BY x.id",
            "SELECT x.id, (SELECT COUNT(*) FROM y WHERE y.k = x.k GROUP BY y.k) AS c FROM x ORDER BY x.id",
            "SELECT x.id, (SELECT MAX(y.v) FROM y WHERE y.k = x.k AND y.v = x.a GROUP BY y.k) AS m FROM x ORDER BY x.id",
        ):
            with self.subTest(control=sql):
                opt_sql = self._assert_duckdb_equiv(sql)
                self.assertIn("LEFT JOIN", opt_sql)


if __name__ == "__main__":
    unittest.main()
