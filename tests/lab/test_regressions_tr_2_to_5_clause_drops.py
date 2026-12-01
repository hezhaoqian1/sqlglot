from __future__ import annotations

import sqlite3
import unittest

import duckdb

import sqlglot
from sqlglot import ErrorLevel
from sqlglot.errors import UnsupportedError


class TestRegressionsTR2To5ClauseDrops(unittest.TestCase):
    def setUp(self) -> None:
        self.duck = duckdb.connect()
        self.sqlite = sqlite3.connect(":memory:")
        for conn in (self.duck, self.sqlite):
            conn.execute("CREATE TABLE t (a INT, b INT, c INT)")
            conn.execute(
                "INSERT INTO t VALUES "
                "(1, 10, 1), (1, 30, 1), (1, 20, 1), "
                "(2, 15, 1), (2, 5, 1), (3, 2, 1)"
            )
            conn.execute("CREATE TABLE t_ties (a INT)")
            conn.execute("INSERT INTO t_ties VALUES (1), (2), (2), (2), (3), (4)")
            conn.execute("CREATE TABLE t1 (id INT, a INT, b INT)")
            conn.execute("INSERT INTO t1 VALUES (1, 10, 300), (2, 20, 200), (3, 30, 100)")
            conn.execute("CREATE TABLE t2 (id INT, a INT, b INT)")
            conn.execute("INSERT INTO t2 VALUES (1, 300, 1), (2, 100, 2), (3, 200, 3)")

    def tearDown(self) -> None:
        self.duck.close()
        self.sqlite.close()

    def test_tr2_eliminate_qualify_preserves_distinct_order_limit_offset_live(self) -> None:
        # 2a. QUALIFY + DISTINCT must apply DISTINCT AFTER QUALIFY
        q_dist = (
            "SELECT DISTINCT a FROM t QUALIFY ROW_NUMBER() OVER (ORDER BY b DESC) <= 4 ORDER BY a"
        )
        duck_rows = self.duck.execute(q_dist).fetchall()
        sqlite_sql = sqlglot.transpile(q_dist, read="duckdb", write="sqlite")[0]
        sqlite_rows = self.sqlite.execute(sqlite_sql).fetchall()
        self.assertEqual(duck_rows, [(1,), (2,)])
        self.assertEqual(sqlite_rows, duck_rows, sqlite_sql)

        # 2b. QUALIFY + ORDER BY + LIMIT must apply LIMIT AFTER QUALIFY
        q_lim = (
            "SELECT a, b FROM t "
            "QUALIFY ROW_NUMBER() OVER (PARTITION BY a ORDER BY b DESC) = 1 "
            "ORDER BY a LIMIT 2"
        )
        duck_lim = self.duck.execute(q_lim).fetchall()
        sqlite_lim_sql = sqlglot.transpile(q_lim, read="duckdb", write="sqlite")[0]
        sqlite_lim = self.sqlite.execute(sqlite_lim_sql).fetchall()
        self.assertEqual(duck_lim, [(1, 30), (2, 15)])
        self.assertEqual(sqlite_lim, duck_lim, sqlite_lim_sql)

        # 2c. QUALIFY + ORDER BY + LIMIT + OFFSET must apply OFFSET AFTER QUALIFY
        q_off = (
            "SELECT a, b FROM t "
            "QUALIFY ROW_NUMBER() OVER (PARTITION BY a ORDER BY b DESC) = 1 "
            "ORDER BY a LIMIT 2 OFFSET 1"
        )
        duck_off = self.duck.execute(q_off).fetchall()
        sqlite_off_sql = sqlglot.transpile(q_off, read="duckdb", write="sqlite")[0]
        sqlite_off = self.sqlite.execute(sqlite_off_sql).fetchall()
        self.assertEqual(duck_off, [(2, 15), (3, 2)])
        self.assertEqual(sqlite_off, duck_off, sqlite_off_sql)

        # 2d. QUALIFY + ORDER BY non-projected column & qualified table column
        q_ord_nonproj = (
            "SELECT t.a FROM t "
            "QUALIFY ROW_NUMBER() OVER (PARTITION BY t.a ORDER BY t.b DESC) = 1 "
            "ORDER BY t.b DESC LIMIT 2"
        )
        duck_np = self.duck.execute(q_ord_nonproj).fetchall()
        sqlite_np_sql = sqlglot.transpile(q_ord_nonproj, read="duckdb", write="sqlite")[0]
        sqlite_np = self.sqlite.execute(sqlite_np_sql).fetchall()
        self.assertEqual(duck_np, [(1,), (2,)])
        self.assertEqual(sqlite_np, duck_np, sqlite_np_sql)

        # Postgres / MySQL / Spark / Presto also receive outer DISTINCT / LIMIT / OFFSET
        for tgt in ("postgres", "mysql", "spark", "presto"):
            out = sqlglot.transpile(q_off, read="duckdb", write=tgt)[0]
            self.assertIn("WHERE _w = 1", out, tgt)
            self.assertGreater(out.index("LIMIT 2"), out.index("WHERE _w = 1"), f"{tgt}: {out}")

    def test_tr3_eliminate_distinct_on_preserves_limit_offset_and_order_live(self) -> None:
        # 3a. DISTINCT ON + ORDER BY + LIMIT must apply LIMIT AFTER deduplication
        q_lim = "SELECT DISTINCT ON (a) a, b FROM t WHERE c > 0 ORDER BY a, b DESC LIMIT 2"
        duck_lim = self.duck.execute(q_lim).fetchall()
        sqlite_lim_sql = sqlglot.transpile(q_lim, read="postgres", write="sqlite")[0]
        sqlite_lim = self.sqlite.execute(sqlite_lim_sql).fetchall()
        self.assertEqual(duck_lim, [(1, 30), (2, 15)])
        self.assertEqual(sqlite_lim, duck_lim, sqlite_lim_sql)

        # 3b. DISTINCT ON + ORDER BY + LIMIT + OFFSET must apply OFFSET AFTER deduplication
        q_off = "SELECT DISTINCT ON (a) a, b FROM t WHERE c > 0 ORDER BY a, b DESC LIMIT 2 OFFSET 1"
        duck_off = self.duck.execute(q_off).fetchall()
        sqlite_off_sql = sqlglot.transpile(q_off, read="postgres", write="sqlite")[0]
        sqlite_off = self.sqlite.execute(sqlite_off_sql).fetchall()
        self.assertEqual(duck_off, [(2, 15), (3, 2)])
        self.assertEqual(sqlite_off, duck_off, sqlite_off_sql)

        # 3c. DISTINCT ON + ORDER BY non-projected column + LIMIT
        q_nonproj = "SELECT DISTINCT ON (a) a FROM t ORDER BY a, b DESC LIMIT 2"
        duck_np = self.duck.execute(q_nonproj).fetchall()
        sqlite_np_sql = sqlglot.transpile(q_nonproj, read="postgres", write="sqlite")[0]
        sqlite_np = self.sqlite.execute(sqlite_np_sql).fetchall()
        self.assertEqual(duck_np, [(1,), (2,)])
        self.assertEqual(sqlite_np, duck_np, sqlite_np_sql)

    def test_tr2_tr3_retarget_outer_order_join_shadow_alias_and_star_live(self) -> None:
        # 1) JOIN name collision: t1.a projected, ORDER BY t2.a DESC must NOT sort by t1.a
        q_join = (
            "SELECT t1.a, t2.b FROM t1 JOIN t2 ON t1.id = t2.id "
            "QUALIFY ROW_NUMBER() OVER (ORDER BY t1.a) <= 3 ORDER BY t2.a DESC"
        )
        duck_join = self.duck.execute(q_join).fetchall()
        sqlite_join_sql = sqlglot.transpile(q_join, read="duckdb", write="sqlite")[0]
        self.assertEqual(duck_join, [(10, 1), (30, 3), (20, 2)])
        self.assertEqual(
            self.sqlite.execute(sqlite_join_sql).fetchall(), duck_join, sqlite_join_sql
        )

        # 2) Alias shadow: SELECT b AS a ... ORDER BY t1.a DESC must sort by table column t1.a
        q_shadow_qualify = (
            "SELECT b AS a FROM t1 QUALIFY ROW_NUMBER() OVER (ORDER BY b) <= 3 ORDER BY t1.a DESC"
        )
        duck_sq = self.duck.execute(q_shadow_qualify).fetchall()
        sqlite_sq_sql = sqlglot.transpile(q_shadow_qualify, read="duckdb", write="sqlite")[0]
        self.assertEqual(duck_sq, [(100,), (200,), (300,)])
        self.assertEqual(self.sqlite.execute(sqlite_sq_sql).fetchall(), duck_sq, sqlite_sq_sql)

        q_shadow_don = "SELECT DISTINCT ON (t1.a) b AS a FROM t1 ORDER BY t1.a DESC LIMIT 2"
        duck_sd = self.duck.execute(q_shadow_don).fetchall()
        sqlite_sd_sql = sqlglot.transpile(q_shadow_don, read="postgres", write="sqlite")[0]
        self.assertEqual(duck_sd, [(100,), (200,)])
        self.assertEqual(self.sqlite.execute(sqlite_sd_sql).fetchall(), duck_sd, sqlite_sd_sql)

        # 3) Compound ORDER BY referencing SELECT alias (x + 1) must stay on outer query
        q_alias_qualify = (
            "SELECT a AS x FROM t1 QUALIFY ROW_NUMBER() OVER (ORDER BY a) <= 3 ORDER BY x + 1 DESC"
        )
        duck_aq = self.duck.execute(q_alias_qualify).fetchall()
        sqlite_aq_sql = sqlglot.transpile(q_alias_qualify, read="duckdb", write="sqlite")[0]
        self.assertEqual(duck_aq, [(30,), (20,), (10,)])
        self.assertEqual(self.sqlite.execute(sqlite_aq_sql).fetchall(), duck_aq, sqlite_aq_sql)

        q_alias_don = "SELECT DISTINCT ON (a) a AS x FROM t1 ORDER BY a, x + 1 DESC LIMIT 2"
        duck_ad = self.duck.execute(q_alias_don).fetchall()
        sqlite_ad_sql = sqlglot.transpile(q_alias_don, read="postgres", write="sqlite")[0]
        self.assertEqual(duck_ad, [(10,), (20,)])
        self.assertEqual(self.sqlite.execute(sqlite_ad_sql).fetchall(), duck_ad, sqlite_ad_sql)

        # 4) JOIN + qualified star + ORDER BY qualified column from first table
        q_star = (
            "SELECT t1.a, t2.* FROM t1 JOIN t2 ON t1.id = t2.id "
            "QUALIFY ROW_NUMBER() OVER (ORDER BY t1.a) <= 3 ORDER BY t1.b DESC"
        )
        duck_star = self.duck.execute(q_star).fetchall()
        sqlite_star_sql = sqlglot.transpile(q_star, read="duckdb", write="sqlite")[0]
        # Verify SQLite executes cleanly and preserves exact sort order (t1.b DESC -> id 1, 2, 3)
        sqlite_star = self.sqlite.execute(sqlite_star_sql).fetchall()
        self.assertEqual([r[0] for r in sqlite_star], [r[0] for r in duck_star], sqlite_star_sql)

        # 5) Binary SELECT alias inside higher-precedence ORDER BY: (a + b) * 2 vs a + b * 2
        # Row (1, 10, 1): (10+1)*2=22, 10+1*2=12; Row (1, 1, 7): (1+7)*2=16, 1+7*2=15
        # Correct winner by (a+b)*2 DESC is x=11 (not x=8, which a+b*2 DESC would pick!).
        for conn in (self.duck, self.sqlite):
            conn.execute("CREATE TABLE t_prec (id INT, a INT, b INT)")
            conn.execute("INSERT INTO t_prec VALUES (1, 10, 1), (1, 1, 7), (2, 2, 3)")
        q_prec = (
            "SELECT DISTINCT ON (id) id, a + b AS x FROM t_prec ORDER BY id, x * 2 DESC LIMIT 2"
        )
        duck_prec = self.duck.execute(q_prec).fetchall()
        sqlite_prec_sql = sqlglot.transpile(q_prec, read="postgres", write="sqlite")[0]
        self.assertEqual(duck_prec, [(1, 11), (2, 5)])
        self.assertEqual(
            self.sqlite.execute(sqlite_prec_sql).fetchall(), duck_prec, sqlite_prec_sql
        )

        # 6) Mixed alias + base column in QUALIFY ORDER BY (x * b)
        q_mixed = "SELECT a + 1 AS x FROM t1 QUALIFY ROW_NUMBER() OVER (ORDER BY a) <= 3 ORDER BY x * b DESC"
        duck_mixed = self.duck.execute(q_mixed).fetchall()
        sqlite_mixed_sql = sqlglot.transpile(q_mixed, read="duckdb", write="sqlite")[0]
        self.assertEqual(
            self.sqlite.execute(sqlite_mixed_sql).fetchall(), duck_mixed, sqlite_mixed_sql
        )

    def test_tr4_fetch_limit_preserves_or_warns_on_percent_and_with_ties(self) -> None:
        # 4a. FETCH FIRST 50 PERCENT ROWS ONLY -> DuckDB preserves LIMIT 50 PERCENT (live verified!)
        pct_sql = "SELECT a FROM t_ties ORDER BY a FETCH FIRST 50 PERCENT ROWS ONLY"
        duck_pct = sqlglot.transpile(pct_sql, read="postgres", write="duckdb")[0]
        self.assertEqual(duck_pct, "SELECT a FROM t_ties ORDER BY a LIMIT 50 PERCENT")
        self.assertEqual(self.duck.execute(duck_pct).fetchall(), [(1,), (2,), (2,)])

        # Unsupported targets must NOT silently drop PERCENT (raise under ErrorLevel.RAISE)
        for tgt in ("sqlite", "bigquery", "mysql", "spark", "redshift"):
            with self.assertRaises(UnsupportedError, msg=f"{tgt} silently dropped PERCENT"):
                sqlglot.transpile(
                    pct_sql, read="postgres", write=tgt, unsupported_level=ErrorLevel.RAISE
                )

        # 4b. FETCH FIRST 2 ROWS WITH TIES -> targets without LIMIT WITH TIES must warn/raise
        ties_sql = "SELECT a FROM t_ties ORDER BY a FETCH FIRST 2 ROWS WITH TIES"
        for tgt in ("duckdb", "sqlite", "bigquery", "mysql", "spark", "redshift"):
            with self.assertRaises(UnsupportedError, msg=f"{tgt} silently dropped WITH TIES"):
                sqlglot.transpile(
                    ties_sql, read="postgres", write=tgt, unsupported_level=ErrorLevel.RAISE
                )

        # 4c. Reverse direction: DuckDB LIMIT PERCENT / WITH TIES -> Oracle preserves both!
        self.assertEqual(
            sqlglot.transpile(
                "SELECT a FROM t_ties ORDER BY a LIMIT 50 PERCENT", read="duckdb", write="oracle"
            )[0],
            "SELECT a FROM t_ties ORDER BY a FETCH FIRST 50 PERCENT ROWS ONLY",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT a FROM t_ties ORDER BY a LIMIT 2 WITH TIES",
                read="clickhouse",
                write="oracle",
            )[0],
            "SELECT a FROM t_ties ORDER BY a FETCH FIRST 2 ROWS WITH TIES",
        )

        # 4d. T-SQL OFFSET + LIMIT PERCENT cannot preserve PERCENT in FETCH -> must warn/raise
        with self.assertRaises(UnsupportedError):
            sqlglot.transpile(
                "SELECT a FROM t_ties ORDER BY a LIMIT 50 PERCENT OFFSET 1",
                read="duckdb",
                write="tsql",
                unsupported_level=ErrorLevel.RAISE,
            )

        # copy=False immutability on FETCH -> DuckDB / Oracle
        tree = sqlglot.parse_one(pct_sql, read="postgres")
        before = repr(tree)
        tree.sql("duckdb", copy=False)
        self.assertEqual(repr(tree), before)

    def test_tr5_merge_when_not_matched_by_source_warns_when_unsupported(self) -> None:
        sql = (
            "MERGE INTO t1 USING t2 ON t1.a = t2.a "
            "WHEN NOT MATCHED BY SOURCE AND t1.b > 0 THEN DELETE"
        )
        # Snowflake sets MATCHED_BY_SOURCE = False -> must NOT silently drop BY SOURCE
        with self.assertRaises(UnsupportedError):
            sqlglot.transpile(
                sql, read="bigquery", write="snowflake", unsupported_level=ErrorLevel.RAISE
            )
        with self.assertLogs("sqlglot", level="WARNING") as cm:
            sqlglot.transpile(sql, read="bigquery", write="snowflake")
        self.assertTrue(any("BY SOURCE" in m for m in cm.output))

        # BigQuery / T-SQL / Postgres preserve BY SOURCE without warning
        for tgt in ("bigquery", "tsql", "postgres"):
            out = sqlglot.transpile(
                sql, read="bigquery", write=tgt, unsupported_level=ErrorLevel.RAISE
            )[0]
            self.assertIn("BY SOURCE", out, tgt)


if __name__ == "__main__":
    unittest.main()
