import sqlite3
import unittest

import duckdb

from sqlglot import parse_one
from sqlglot.optimizer import optimize
from sqlglot.optimizer.qualify import qualify


class TestAUD48HavingQualifyOrderAliasBinding(unittest.TestCase):
    def test_duckdb_live_having_qualify_order_alias_vs_outer_binding(self):
        con = duckdb.connect()
        try:
            con.execute("CREATE TABLE a (id INT, v INT, w INT)")
            con.execute("INSERT INTO a VALUES (1, 10, 10), (2, -10, -10)")
            con.execute("CREATE TABLE b (id INT, y INT)")
            con.execute("INSERT INTO b VALUES (1, 1), (2, 2)")
            con.execute("CREATE TABLE b_v (id INT, y INT, v INT)")
            con.execute("INSERT INTO b_v VALUES (1, 1, -10), (2, 2, -10)")

            schema = {
                "a": {"id": "INT", "v": "INT", "w": "INT"},
                "b": {"id": "INT", "y": "INT"},
                "b_v": {"id": "INT", "y": "INT", "v": "INT"},
            }

            queries = [
                # 1. HAVING inside AggFunc / FILTER / WithinGroup: outer `a.v` beats SELECT alias `b.id AS v`
                "SELECT a.id, (SELECT d.v FROM (SELECT b.id AS v FROM b GROUP BY b.id HAVING SUM(v * b.y) < 0 LIMIT 1) AS d) FROM a ORDER BY a.id",
                "SELECT a.id, (SELECT d.v FROM (SELECT b.id AS v FROM b GROUP BY b.id HAVING SUM(v) > 0 LIMIT 1) AS d) FROM a ORDER BY a.id",
                "SELECT a.id, (SELECT d.v FROM (SELECT b.id AS v FROM b GROUP BY b.id HAVING SUM(v) + v < 0 LIMIT 1) AS d) FROM a ORDER BY a.id",
                "SELECT a.id, (SELECT d.v FROM (SELECT b.id AS v FROM b GROUP BY b.id HAVING SUM(b.y) FILTER (WHERE v < 0) > 0 LIMIT 1) AS d) FROM a ORDER BY a.id",
                "SELECT a.id, (SELECT d.v FROM (SELECT b.id AS v FROM b GROUP BY b.id HAVING COUNT(*) FILTER (WHERE v < 0) > 0 LIMIT 1) AS d) FROM a ORDER BY a.id",
                "SELECT a.id, (SELECT d.v FROM (SELECT b.id AS v FROM b GROUP BY b.id HAVING PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY v * b.y) < 0 LIMIT 1) AS d) FROM a ORDER BY a.id",
                "SELECT a.id, (SELECT d.v FROM (SELECT b.id AS v FROM b GROUP BY b.id HAVING PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY v) < 0 LIMIT 1) AS d) FROM a ORDER BY a.id",
                # Shadowed outer table alias `a`: must leave `v` unqualified rather than expanding to `a.id`
                "SELECT a.id, (SELECT d.v FROM (SELECT a.id AS v FROM b AS a GROUP BY a.id HAVING SUM(v * a.y) < 0 LIMIT 1) AS d) FROM a ORDER BY a.id",
                # HAVING outside AggFunc: SELECT alias `v` still beats outer `a.v`
                "SELECT a.id, (SELECT d.v FROM (SELECT b.id AS v FROM b GROUP BY b.id HAVING v < 0 LIMIT 1) AS d) FROM a ORDER BY a.id",
                "SELECT a.id, (SELECT d.v FROM (SELECT b.id AS v FROM b GROUP BY b.id HAVING v + SUM(b.y) < 0 LIMIT 1) AS d) FROM a ORDER BY a.id",
                # CTE with LIMIT: pushdown_projections must keep `a_cte.v` referenced in HAVING
                "WITH a_cte AS (SELECT a.id, a.v FROM a LIMIT 10) SELECT a_cte.id, (SELECT d.id FROM (SELECT b.id FROM b GROUP BY b.id HAVING SUM(v * b.y) < 0 LIMIT 1) AS d) FROM a_cte ORDER BY a_cte.id",
                "WITH a_cte AS (SELECT a.id, a.v FROM a LIMIT 10) SELECT a_cte.id, (SELECT d.v FROM (SELECT b.id AS v FROM b GROUP BY b.id HAVING SUM(v * b.y) < 0 LIMIT 1) AS d) FROM a_cte ORDER BY a_cte.id",
                # 2. QUALIFY: outer `a.v` beats SELECT alias `b.id AS v`
                "SELECT a.id, (SELECT d.v FROM (SELECT b.id AS v FROM b QUALIFY ROW_NUMBER() OVER (ORDER BY v * b.y) = 1) AS d) FROM a ORDER BY a.id",
                "SELECT a.id, (SELECT d.v FROM (SELECT b.id AS v FROM b QUALIFY SUM(v) OVER () < 0 LIMIT 1) AS d) FROM a ORDER BY a.id",
                "SELECT a.id, (SELECT d.v FROM (SELECT b.id AS v FROM b QUALIFY ROW_NUMBER() OVER (ORDER BY b.id) = 1 AND v < 0) AS d) FROM a ORDER BY a.id",
                # Shadowed outer table alias `a` in QUALIFY
                "SELECT a.id, (SELECT d.v FROM (SELECT a.id AS v FROM b AS a QUALIFY ROW_NUMBER() OVER (ORDER BY v * a.y) = 1) AS d) FROM a ORDER BY a.id",
                # CTE with LIMIT: pushdown_projections must keep `a_cte.v` referenced in QUALIFY
                "WITH a_cte AS (SELECT a.id, a.v FROM a LIMIT 10) SELECT a_cte.id, (SELECT d.id FROM (SELECT b.id FROM b QUALIFY SUM(v) OVER () < 0 LIMIT 1) AS d) FROM a_cte ORDER BY a_cte.id",
                "WITH a_cte AS (SELECT a.id, a.v FROM a LIMIT 10) SELECT a_cte.id, (SELECT d.v FROM (SELECT b.id AS v FROM b QUALIFY ROW_NUMBER() OVER (ORDER BY v * b.y) = 1) AS d) FROM a_cte ORDER BY a_cte.id",
                # Non-correlated QUALIFY still expands SELECT alias `v`
                "SELECT b.id AS v FROM b QUALIFY ROW_NUMBER() OVER (ORDER BY -v * b.y) = 1",
                # 3. ORDER BY containing Window / WithinGroup ORDER BY: SELECT alias beats outer `a.v`, local `b_v.v` beats alias
                "SELECT a.id, (SELECT d.v FROM (SELECT b.id AS v FROM b ORDER BY ROW_NUMBER() OVER (ORDER BY v * b.y) LIMIT 1) AS d) FROM a ORDER BY a.id",
                "SELECT b.id AS v FROM b ORDER BY ROW_NUMBER() OVER (ORDER BY -v * b.y)",
                "SELECT a.id, (SELECT d.v FROM (SELECT b.id AS v FROM b GROUP BY b.id ORDER BY PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY v * b.y) LIMIT 1) AS d) FROM a ORDER BY a.id",
                "SELECT a.id, (SELECT d.v FROM ((SELECT b.id AS v FROM b) ORDER BY ROW_NUMBER() OVER (ORDER BY v * b.y) LIMIT 1) AS d) FROM a ORDER BY a.id",
                "SELECT b_v.id AS v FROM b_v ORDER BY ROW_NUMBER() OVER (ORDER BY v * b_v.y) LIMIT 1",
                # Unaliased outer column `w` inside ORDER BY Window must still bind to outer `a_cte.w`
                "WITH a_cte AS (SELECT a.id, a.w FROM a LIMIT 10) SELECT a_cte.id, (SELECT d.v FROM (SELECT b.id AS v FROM b ORDER BY ROW_NUMBER() OVER (ORDER BY w * b.y) LIMIT 1) AS d) FROM a_cte ORDER BY a_cte.id",
                # Renamed derived-table outputs (`AS s(k)`) referenced inside ORDER BY Window / AggFunc
                "SELECT s.k FROM (SELECT b.id AS v FROM b ORDER BY ROW_NUMBER() OVER (ORDER BY -v * b.y)) AS s(k)",
                "SELECT s.k FROM (SELECT b.id AS v FROM b GROUP BY b.id ORDER BY SUM(-v * b.y)) AS s(k)",
                # Outer query SELECT alias colliding with child HAVING / ORDER BY correlated ref
                "WITH a_cte AS (SELECT a.id, a.v FROM a LIMIT 10) SELECT a_cte.id AS v, (SELECT b.id FROM b GROUP BY b.id HAVING SUM(v * b.y) < 0 LIMIT 1) FROM a_cte ORDER BY a_cte.id",
                "WITH a_cte AS (SELECT a.id, a.v FROM a LIMIT 10) SELECT a_cte.id AS v, (SELECT b.id FROM b ORDER BY v * b.y LIMIT 1) FROM a_cte ORDER BY a_cte.id",
                # 4. Shadowed outer table/CTE aliases in HAVING / QUALIFY (both without and with SELECT alias collision)
                "WITH a_cte AS (SELECT a.id, a.w FROM a LIMIT 10) SELECT a_cte.id, (SELECT d.id FROM (SELECT a_cte.id FROM b AS a_cte GROUP BY a_cte.id HAVING SUM(w * a_cte.y) < 0 LIMIT 1) AS d) FROM a_cte ORDER BY a_cte.id",
                "WITH a_cte AS (SELECT a.id, a.w FROM a LIMIT 10) SELECT a_cte.id, (SELECT d.id FROM (SELECT a_cte.id FROM b AS a_cte QUALIFY ROW_NUMBER() OVER (ORDER BY w * a_cte.y) = 1) AS d) FROM a_cte ORDER BY a_cte.id",
                "SELECT a.id, (SELECT d.id FROM (SELECT a.id FROM b AS a GROUP BY a.id HAVING SUM(w * a.y) < 0 LIMIT 1) AS d) FROM a ORDER BY a.id",
                "SELECT a.id, (SELECT d.id FROM (SELECT a.id FROM b AS a QUALIFY ROW_NUMBER() OVER (ORDER BY w * a.y) = 1) AS d) FROM a ORDER BY a.id",
                "WITH a_cte AS (SELECT a.id, a.v FROM a LIMIT 10) SELECT a_cte.id, (SELECT d.v FROM (SELECT a_cte.id AS v FROM b AS a_cte QUALIFY ROW_NUMBER() OVER (ORDER BY v * a_cte.y) = 1) AS d) FROM a_cte ORDER BY a_cte.id",
                "WITH a_cte AS (SELECT a.id, a.v FROM a LIMIT 10) SELECT a_cte.id, (SELECT d.v FROM (SELECT a_cte.id AS v FROM b AS a_cte GROUP BY a_cte.id HAVING SUM(v * a_cte.y) < 0 LIMIT 1) AS d) FROM a_cte ORDER BY a_cte.id",
                # 5. Unqualifiable outer-only HAVING aggregates referencing outer CTE LIMIT column: pushdown_projections must keep `a_cte.v`
                "WITH a_cte AS (SELECT a.id, a.v FROM a LIMIT 10) SELECT a_cte.id, (SELECT d.v FROM (SELECT b.id AS v FROM b GROUP BY b.id HAVING SUM(v) > 0 LIMIT 1) AS d) FROM a_cte ORDER BY a_cte.id",
                "WITH a_cte AS (SELECT a.id, a.v FROM a LIMIT 10) SELECT a_cte.id, (SELECT d.v FROM (SELECT b.id AS v FROM b GROUP BY b.id HAVING COUNT(*) FILTER (WHERE v < 0) > 0 LIMIT 1) AS d) FROM a_cte ORDER BY a_cte.id",
                "WITH a_cte AS (SELECT a.id, a.v FROM a LIMIT 10) SELECT a_cte.id, (SELECT d.v FROM (SELECT b.id AS v FROM b GROUP BY b.id HAVING PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY v) < 0 LIMIT 1) AS d) FROM a_cte ORDER BY a_cte.id",
                "WITH a_cte AS (SELECT a.id, a.v FROM a LIMIT 10) SELECT a_cte.id, (SELECT d.v FROM (SELECT b.id AS v FROM b GROUP BY b.id HAVING COUNT(DISTINCT v) > 0 AND SUM(v) < 0 LIMIT 1) AS d) FROM a_cte ORDER BY a_cte.id",
                "WITH a_cte AS (SELECT a.id, a.v FROM a LIMIT 10) SELECT a_cte.id, (SELECT b.id AS v FROM b GROUP BY b.id HAVING SUM(v) > 0 LIMIT 1) FROM a_cte ORDER BY a_cte.id",
                "WITH a_cte AS (SELECT a.id, a.v FROM a LIMIT 10) SELECT a_cte.id FROM a_cte WHERE EXISTS (SELECT b.id AS v FROM b GROUP BY b.id HAVING COUNT(*) FILTER (WHERE v < 0) > 0) ORDER BY a_cte.id",
            ]

            for sql in queries:
                raw = con.execute(sql).fetchall()
                with self.subTest(sql=sql):
                    qual = qualify(
                        parse_one(sql, read="duckdb"), schema=schema, dialect="duckdb"
                    ).sql("duckdb")
                    opt = optimize(
                        parse_one(sql, read="duckdb"), schema=schema, dialect="duckdb"
                    ).sql("duckdb")
                    self.assertEqual(raw, con.execute(qual).fetchall(), msg=f"QUAL: {qual}")
                    self.assertEqual(raw, con.execute(opt).fetchall(), msg=f"OPT: {opt}")
        finally:
            con.close()

    def test_sqlite_live_order_by_window_and_having_alias_binding(self):
        con = sqlite3.connect(":memory:")
        try:
            con.executescript(
                """
                CREATE TABLE a (id INT, v INT, w INT);
                INSERT INTO a VALUES (1, 10, 10), (2, -10, -10);
                CREATE TABLE b (id INT, y INT);
                INSERT INTO b VALUES (1, 1), (2, 2);
                CREATE TABLE b_v (id INT, y INT, v INT);
                INSERT INTO b_v VALUES (1, 1, -10), (2, 2, -10);
                """
            )
            schema = {
                "a": {"id": "INT", "v": "INT", "w": "INT"},
                "b": {"id": "INT", "y": "INT"},
                "b_v": {"id": "INT", "y": "INT", "v": "INT"},
            }

            queries = [
                # SQLite ORDER BY Window ORDER BY: SELECT alias beats outer `a.v`, local `b_v.v` beats alias
                "SELECT a.id, (SELECT d.v FROM (SELECT b.id AS v FROM b ORDER BY ROW_NUMBER() OVER (ORDER BY v * b.y) LIMIT 1) AS d) FROM a ORDER BY a.id",
                "SELECT b.id AS v FROM b ORDER BY ROW_NUMBER() OVER (ORDER BY -v * b.y)",
                "SELECT b_v.id AS v FROM b_v ORDER BY ROW_NUMBER() OVER (ORDER BY v * b_v.y) LIMIT 1",
                # SQLite HAVING: SELECT alias beats outer `a.v` even inside SUM(v)
                "SELECT a.id, (SELECT d.v FROM (SELECT b.id AS v FROM b GROUP BY b.id HAVING SUM(v) < 0 LIMIT 1) AS d) FROM a ORDER BY a.id",
                # CTE with LIMIT: pushdown_projections must keep outer `a_cte.w` referenced in HAVING & ORDER BY Window
                "WITH a_cte AS (SELECT a.id, a.w FROM a LIMIT 10) SELECT a_cte.id, (SELECT d.id FROM (SELECT b.id FROM b GROUP BY b.id HAVING SUM(w * b.y) < 0 LIMIT 1) AS d) FROM a_cte ORDER BY a_cte.id",
                "WITH a_cte AS (SELECT a.id, a.w FROM a LIMIT 10) SELECT a_cte.id, (SELECT d.id FROM (SELECT a_cte.id FROM b AS a_cte GROUP BY a_cte.id HAVING SUM(w * a_cte.y) < 0 LIMIT 1) AS d) FROM a_cte ORDER BY a_cte.id",
                "WITH a_cte AS (SELECT a.id, a.w FROM a LIMIT 10) SELECT a_cte.id, (SELECT d.v FROM (SELECT b.id AS v FROM b ORDER BY ROW_NUMBER() OVER (ORDER BY w * b.y) LIMIT 1) AS d) FROM a_cte ORDER BY a_cte.id",
            ]

            for sql in queries:
                raw = con.execute(sql).fetchall()
                with self.subTest(sql=sql):
                    qual = qualify(
                        parse_one(sql, read="sqlite"), schema=schema, dialect="sqlite"
                    ).sql("sqlite")
                    opt = optimize(
                        parse_one(sql, read="sqlite"), schema=schema, dialect="sqlite"
                    ).sql("sqlite")
                    self.assertEqual(raw, con.execute(qual).fetchall(), msg=f"QUAL: {qual}")
                    self.assertEqual(raw, con.execute(opt).fetchall(), msg=f"OPT: {opt}")
        finally:
            con.close()
