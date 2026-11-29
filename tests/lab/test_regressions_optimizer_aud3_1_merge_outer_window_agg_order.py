import sqlite3
import unittest

import duckdb

from sqlglot import parse_one
from sqlglot.optimizer import optimize


class TestAUD31MergeOuterWindowAndOrderSensitiveAgg(unittest.TestCase):
    def test_duckdb_live_outer_windows_and_order_sensitive_aggs(self):
        con = duckdb.connect()
        try:
            con.execute("CREATE TABLE a (id INT, g INT, x INT, name VARCHAR)")
            con.execute(
                "INSERT INTO a VALUES (1, 1, 10, 'a'), (2, 1, 20, 'b'), (3, 2, 30, 'c'), (4, 2, 40, 'd')"
            )
            schema = {"a": {"id": "INT", "g": "INT", "x": "INT", "name": "VARCHAR"}}

            queries = [
                # Outer windowed aggregates & analytic functions
                "SELECT s.id, COUNT(*) OVER () AS cnt FROM (SELECT id FROM a ORDER BY id DESC) AS s LIMIT 1",
                "SELECT s.id, LAG(s.id) OVER () AS prev_id FROM (SELECT id FROM a ORDER BY id DESC) AS s",
                "SELECT s.id, FIRST_VALUE(s.id) OVER () AS fv FROM (SELECT id FROM a ORDER BY id DESC) AS s",
                "SELECT s.id, SUM(s.x) OVER (ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS rs FROM (SELECT id, x FROM a ORDER BY id DESC) AS s",
                # Outer ROW_NUMBER in SELECT, tie-breaking ORDER BY, outer ORDER BY, DISTINCT, QUALIFY, and named WINDOW
                "SELECT s.id, ROW_NUMBER() OVER () AS rn FROM (SELECT id FROM a ORDER BY id DESC) AS s",
                "SELECT s.id, ROW_NUMBER() OVER (ORDER BY s.g) AS rn FROM (SELECT id, g FROM a ORDER BY id DESC) AS s",
                "SELECT s.id, ROW_NUMBER() OVER () AS rn FROM (SELECT id FROM a ORDER BY id DESC) AS s ORDER BY s.id ASC",
                "SELECT DISTINCT s.id, ROW_NUMBER() OVER () AS rn FROM (SELECT id FROM a ORDER BY id DESC) AS s ORDER BY s.id",
                "SELECT s.id FROM (SELECT id FROM a ORDER BY id DESC) AS s QUALIFY ROW_NUMBER() OVER () = 1",
                "SELECT s.id FROM (SELECT id FROM a ORDER BY id DESC) AS s ORDER BY ROW_NUMBER() OVER () DESC",
                "SELECT s.id, ROW_NUMBER() OVER w AS rn FROM (SELECT id FROM a ORDER BY id DESC) AS s WINDOW w AS ()",
                # Order-sensitive aggregates (ungrouped & grouped)
                "SELECT STRING_AGG(s.name, ',') FROM (SELECT name FROM a ORDER BY id DESC) AS s",
                "SELECT ARRAY_AGG(s.id) FROM (SELECT id FROM a ORDER BY id DESC) AS s",
                "SELECT LIST(s.id) FROM (SELECT id FROM a ORDER BY id DESC) AS s",
                "SELECT FIRST(s.id) FROM (SELECT id FROM a ORDER BY id DESC) AS s",
                "SELECT LAST(s.id) FROM (SELECT id FROM a ORDER BY id DESC) AS s",
                "SELECT s.g, ARRAY_AGG(s.id) FROM (SELECT g, id FROM a ORDER BY id DESC) AS s GROUP BY s.g ORDER BY s.g",
                # Dialect-specific Anonymous aggregates (ungrouped, grouped, CTE, HAVING)
                "SELECT ARBITRARY(s.id) FROM (SELECT id FROM a ORDER BY id DESC) AS s",
                "SELECT JSON_GROUP_ARRAY(s.id) FROM (SELECT id FROM a ORDER BY id DESC) AS s",
                "WITH c AS (SELECT id FROM a ORDER BY id DESC) SELECT JSON_GROUP_ARRAY(c.id) FROM c",
                "SELECT JSON_GROUP_OBJECT(s.g, s.id) FROM (SELECT g, id FROM a ORDER BY id DESC) AS s",
                "SELECT s.g, ARBITRARY(s.id) FROM (SELECT g, id FROM a ORDER BY id DESC) AS s GROUP BY s.g ORDER BY s.g",
                "SELECT s.g, JSON_GROUP_ARRAY(s.id) FROM (SELECT g, id FROM a ORDER BY id DESC) AS s GROUP BY s.g ORDER BY s.g",
                "SELECT s.g, JSON_GROUP_OBJECT(s.g, s.id) FROM (SELECT g, id FROM a ORDER BY id DESC) AS s GROUP BY s.g ORDER BY s.g",
                "SELECT 1 FROM (SELECT id FROM a ORDER BY id DESC) AS s HAVING ARBITRARY(s.id) = 4",
                # Outer DISTINCT ON with partial outer ORDER BY (tie-breaking depends on inner ORDER BY)
                "SELECT DISTINCT ON (s.g) s.g, s.id FROM (SELECT g, id FROM a ORDER BY id DESC) AS s ORDER BY s.g",
            ]

            for sql in queries:
                optimized = optimize(
                    parse_one(sql, read="duckdb"), schema=schema, dialect="duckdb"
                ).sql("duckdb")
                with self.subTest(sql=sql):
                    self.assertEqual(
                        con.execute(sql).fetchall(),
                        con.execute(optimized).fetchall(),
                        msg=f"OPT: {optimized}",
                    )

            # Positive control: order-insensitive aggregate still merges and drops dead ORDER BY
            sum_sql = "SELECT SUM(s.x) FROM (SELECT x, id FROM a ORDER BY id DESC) AS s"
            sum_opt = optimize(
                parse_one(sum_sql, read="duckdb"), schema=schema, dialect="duckdb"
            ).sql("duckdb")
            self.assertNotIn("ORDER BY", sum_opt)
            self.assertEqual(con.execute(sum_sql).fetchall(), con.execute(sum_opt).fetchall())
        finally:
            con.close()

    def test_sqlite_live_outer_windows_and_group_concat(self):
        con = sqlite3.connect(":memory:")
        try:
            con.execute("CREATE TABLE a (id INT, g INT, x INT, name TEXT)")
            con.executemany(
                "INSERT INTO a VALUES (?, ?, ?, ?)",
                [(1, 1, 10, "a"), (2, 1, 20, "b"), (3, 2, 30, "c"), (4, 2, 40, "d")],
            )
            schema = {"a": {"id": "INT", "g": "INT", "x": "INT", "name": "TEXT"}}

            queries = [
                "SELECT s.id, COUNT(*) OVER () AS cnt FROM (SELECT id FROM a ORDER BY id DESC) AS s LIMIT 1",
                "SELECT s.id, LAG(s.id) OVER () AS prev_id FROM (SELECT id FROM a ORDER BY id DESC) AS s",
                "SELECT s.id, ROW_NUMBER() OVER () AS rn FROM (SELECT id FROM a ORDER BY id DESC) AS s",
                "SELECT s.id, ROW_NUMBER() OVER () AS rn FROM (SELECT id FROM a ORDER BY id DESC) AS s ORDER BY s.id ASC",
                "SELECT s.id FROM (SELECT id FROM a ORDER BY id DESC) AS s ORDER BY ROW_NUMBER() OVER () DESC",
                "SELECT GROUP_CONCAT(s.name) FROM (SELECT name FROM a ORDER BY id DESC) AS s",
                "SELECT s.g, GROUP_CONCAT(s.name) FROM (SELECT g, name FROM a ORDER BY id DESC) AS s GROUP BY s.g ORDER BY s.g",
                "SELECT JSON_GROUP_ARRAY(s.id) FROM (SELECT id FROM a ORDER BY id DESC) AS s",
                "SELECT JSON(JSONB_GROUP_ARRAY(s.id)) FROM (SELECT id FROM a ORDER BY id DESC) AS s",
                "SELECT s.g, JSON(JSONB_GROUP_ARRAY(s.id)) FROM (SELECT g, id FROM a ORDER BY id DESC) AS s GROUP BY s.g ORDER BY s.g",
                "SELECT JSON(JSONB_GROUP_OBJECT(s.g, s.id)) FROM (SELECT g, id FROM a ORDER BY id DESC) AS s",
                "SELECT s.g, JSON(JSONB_GROUP_OBJECT(s.g, s.id)) FROM (SELECT g, id FROM a ORDER BY id DESC) AS s GROUP BY s.g ORDER BY s.g",
            ]

            for sql in queries:
                optimized = optimize(
                    parse_one(sql, read="sqlite"), schema=schema, dialect="sqlite"
                ).sql("sqlite")
                with self.subTest(sql=sql):
                    self.assertEqual(
                        con.execute(sql).fetchall(),
                        con.execute(optimized).fetchall(),
                        msg=f"OPT: {optimized}",
                    )
        finally:
            con.close()
