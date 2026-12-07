import sqlite3
import unittest

import duckdb

import sqlglot
from sqlglot.optimizer import optimize
from sqlglot.optimizer.eliminate_subqueries import eliminate_subqueries
from sqlglot.optimizer.merge_subqueries import merge_subqueries
from sqlglot.optimizer.optimize_joins import optimize_joins


class TestAudit19OptimizerNaturalCteMerge(unittest.TestCase):
    def setUp(self) -> None:
        self.con = duckdb.connect()
        self.con.execute("CREATE TABLE x (a INT, b INT)")
        self.con.execute("INSERT INTO x VALUES (1, 10), (2, 20)")
        self.con.execute("CREATE TABLE t (a INT, b INT)")
        self.con.execute("INSERT INTO t VALUES (1, 100), (3, 300)")
        self.con.execute("CREATE TABLE y (b INT)")
        self.con.execute("INSERT INTO y VALUES (10), (30)")
        self.con.execute("CREATE TABLE z (c INT)")
        self.con.execute("INSERT INTO z VALUES (100), (200)")

        self.sq = sqlite3.connect(":memory:")
        self.sq.execute("CREATE TABLE x (a INT, b INT)")
        self.sq.execute("INSERT INTO x VALUES (1, 10), (2, 20)")
        self.sq.execute("CREATE TABLE z (c INT)")
        self.sq.execute("INSERT INTO z VALUES (100), (200)")

    def tearDown(self) -> None:
        self.con.close()
        self.sq.close()

    def test_eliminate_subqueries_case_insensitive_cte_collision_live_duckdb(self) -> None:
        # Case A (P0 SILENT WRONG RESULT in DuckDB 2.0.1):
        # Derived table "T" hoisted into CTE "T" shadows base table `t` (aliased as t_alias)!
        # Original returns [(1, 1)]; buggy CTE "T" causes `JOIN "t"` to self-join CTE "T"
        # and silently return [(1, 1), (2, 2)]!
        sql_shadow = (
            'SELECT "T".a, t_alias.a AS t_a '
            'FROM (SELECT DISTINCT x.a AS a FROM x) AS "T" '
            'JOIN t AS t_alias ON "T".a = t_alias.a ORDER BY "T".a'
        )
        expected = self.con.execute(sql_shadow).fetchall()
        self.assertEqual(expected, [(1, 1)])

        opt_shadow = optimize(
            sql_shadow,
            schema={"x": {"a": "INT", "b": "INT"}, "t": {"a": "INT", "b": "INT"}},
            dialect="duckdb",
        ).sql("duckdb")
        self.assertEqual(self.con.execute(opt_shadow).fetchall(), expected)

        # Direct eliminate_subqueries() on DuckDB also must not shadow base table `t`
        elim_shadow = eliminate_subqueries(sqlglot.parse_one(sql_shadow, read="duckdb")).sql(
            "duckdb"
        )
        self.assertEqual(self.con.execute(elim_shadow).fetchall(), expected)

        # Case B (Duplicate CTE name crash in DuckDB 2.0.1):
        # Two derived tables in separate CTEs named "T" and "t" hoisted to root WITH clause
        sql_dup = (
            'WITH a AS (SELECT "T".a FROM (SELECT DISTINCT x.a AS a FROM x) AS "T"), '
            'b AS (SELECT "t".a, "t".b FROM (SELECT DISTINCT t.a AS a, t.b AS b FROM t) AS "t") '
            "SELECT a.a, b.b FROM a JOIN b ON a.a = b.a ORDER BY a.a"
        )
        expected_dup = self.con.execute(sql_dup).fetchall()
        self.assertEqual(expected_dup, [(1, 100)])

        opt_dup = optimize(
            sql_dup,
            schema={"x": {"a": "INT", "b": "INT"}, "t": {"a": "INT", "b": "INT"}},
            dialect="duckdb",
        ).sql("duckdb")
        self.assertEqual(self.con.execute(opt_dup).fetchall(), expected_dup)

        elim_dup = eliminate_subqueries(sqlglot.parse_one(sql_dup, read="duckdb")).sql("duckdb")
        self.assertEqual(self.con.execute(elim_dup).fetchall(), expected_dup)

        # Case C: Direct eliminate_subqueries() unquoted T vs t (breaks Postgres/Snowflake/Oracle too)
        direct_out = eliminate_subqueries(
            sqlglot.parse_one(
                "SELECT T.a, t_alias.b FROM (SELECT 1 AS a) AS T JOIN t AS t_alias ON T.a = t_alias.a"
            )
        ).sql()
        self.assertIn("WITH T_2 AS", direct_out)
        self.assertIn("FROM T_2 AS T", direct_out)

    def test_optimize_joins_natural_join_no_illegal_on_true_live_db(self) -> None:
        # Case A (Live SQLite 3.53.1): Full optimize() with complete schema & NO common columns
        sql_no_common = "SELECT x.a, z.c FROM x NATURAL JOIN z ORDER BY x.a, z.c"
        expected_a = self.sq.execute(sql_no_common).fetchall()
        self.assertEqual(expected_a, [(1, 100), (1, 200), (2, 100), (2, 200)])

        opt_a = optimize(
            sql_no_common,
            schema={"x": {"a": "INT"}, "z": {"c": "INT"}},
            dialect="sqlite",
        ).sql("sqlite")
        self.assertNotIn("ON TRUE", opt_a)
        self.assertEqual(self.sq.execute(opt_a).fetchall(), expected_a)

        # Case B (Live DuckDB 2.0.1): Full optimize() without schema on NATURAL LEFT JOIN
        sql_nat_left = "SELECT x.a, y.b FROM x NATURAL LEFT JOIN y ORDER BY x.a"
        expected_b = self.con.execute(sql_nat_left).fetchall()
        self.assertEqual(expected_b, [(1, 10), (2, None)])

        opt_b = optimize(sql_nat_left, dialect="duckdb").sql("duckdb")
        self.assertNotIn("ON TRUE", opt_b)
        self.assertEqual(self.con.execute(opt_b).fetchall(), expected_b)

        # Case C: Direct optimize_joins() strips optional INNER/OUTER without injecting ON TRUE
        for query, expected_sql in (
            ("SELECT * FROM x NATURAL INNER JOIN y", "SELECT * FROM x NATURAL JOIN y"),
            ("SELECT * FROM x NATURAL LEFT OUTER JOIN y", "SELECT * FROM x NATURAL LEFT JOIN y"),
            ("SELECT * FROM x NATURAL FULL OUTER JOIN y", "SELECT * FROM x NATURAL FULL JOIN y"),
        ):
            self.assertEqual(optimize_joins(sqlglot.parse_one(query)).sql(), expected_sql)

    def test_merge_subqueries_empty_quoted_alias_live_sqlite(self) -> None:
        # Case A: Simple column aliased as "" (live SQLite 3.53.1)
        sql_a = 'SELECT q."" FROM (SELECT x.a AS "" FROM x) AS q ORDER BY 1'
        expected_a = self.sq.execute(sql_a).fetchall()
        self.assertEqual(expected_a, [(1,), (2,)])

        direct_a = merge_subqueries(sqlglot.parse_one(sql_a)).sql()
        self.assertNotIn('q.""', direct_a)
        self.assertIn('AS ""', direct_a)

        opt_a = optimize(sql_a, schema={"x": {"a": "INT"}}, dialect="sqlite").sql("sqlite")
        self.assertNotIn('"q".""', opt_a)
        self.assertEqual(self.sq.execute(opt_a).fetchall(), expected_a)

        # Case B: Expression aliased as "" must preserve AS ""
        sql_b = 'SELECT q."" FROM (SELECT x.a + 1 AS "" FROM x) AS q ORDER BY 1'
        expected_b = self.sq.execute(sql_b).fetchall()
        self.assertEqual(expected_b, [(2,), (3,)])

        direct_b = merge_subqueries(sqlglot.parse_one(sql_b)).sql()
        self.assertNotIn('q.""', direct_b)
        self.assertIn('AS ""', direct_b)

        opt_b = optimize(sql_b, schema={"x": {"a": "INT"}}, dialect="sqlite").sql("sqlite")
        self.assertNotIn('"q".""', opt_b)
        self.assertEqual(self.sq.execute(opt_b).fetchall(), expected_b)

        # Case C: CTE / table alias column list with empty quoted column AS q("")
        sql_c = 'WITH q("") AS (SELECT x.a FROM x) SELECT q."" FROM q ORDER BY 1'
        expected_c = self.sq.execute(sql_c).fetchall()
        self.assertEqual(expected_c, [(1,), (2,)])

        opt_c = optimize(sql_c, schema={"x": {"a": "INT"}}, dialect="sqlite").sql("sqlite")
        self.assertNotIn('"q".""', opt_c)
        self.assertEqual(self.sq.execute(opt_c).fetchall(), expected_c)

        # Case D: Duplicate empty quoted aliases must NOT merge ambiguously
        sql_d = 'SELECT q."" FROM (SELECT x.a AS "", x.b AS "" FROM x) AS q'
        direct_d = merge_subqueries(sqlglot.parse_one(sql_d)).sql()
        self.assertIn("FROM (SELECT x.a AS", direct_d)

        # Case E: Unnamed window / volatile projections referenced by ordinal ORDER BY must NOT merge
        sql_win = (
            "SELECT q.a FROM (SELECT x.a, ROW_NUMBER() OVER (ORDER BY x.a) FROM x ORDER BY 2) "
            "AS q WHERE q.a = 2"
        )
        self.assertIn("FROM (SELECT", merge_subqueries(sqlglot.parse_one(sql_win)).sql())

        sql_vol = "SELECT q.a FROM (SELECT x.a, RANDOM() FROM x ORDER BY 2, 2) AS q"
        self.assertIn("FROM (SELECT", merge_subqueries(sqlglot.parse_one(sql_vol)).sql())


if __name__ == "__main__":
    unittest.main()
