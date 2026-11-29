import unittest

import duckdb

from sqlglot import parse_one
from sqlglot.optimizer import optimize


class TestAUD35CorrelatedColumnToDot(unittest.TestCase):
    def test_duckdb_live_multilevel_correlated_refs_not_rewritten_as_dots(self):
        con = duckdb.connect()
        try:
            con.execute("CREATE TABLE gp (id INT)")
            con.execute("INSERT INTO gp VALUES (1), (2)")
            con.execute("CREATE TABLE a (id INT, val INT, st STRUCT(f INT))")
            con.execute("INSERT INTO a VALUES (1, 10, {'f': 10}), (2, 20, {'f': 20})")
            con.execute("CREATE TABLE b (id INT, x INT, st STRUCT(f INT))")
            con.execute("INSERT INTO b VALUES (1, 100, {'f': 7}), (2, 200, {'f': 8})")
            con.execute("CREATE TABLE c (id INT)")
            con.execute("INSERT INTO c VALUES (1)")
            con.execute("CREATE TABLE st (id INT)")
            con.execute("INSERT INTO st VALUES (7)")
            con.execute(
                "CREATE TABLE t1 (gp INT, a INT, b INT, v INT, c STRUCT(f INT), d STRUCT(f INT))"
            )
            con.execute(
                "INSERT INTO t1 VALUES"
                " (1, 1, 1, 999, {'f': 42}, {'f': 1}),"
                " (1, 10, 1, 999, {'f': 42}, {'f': 2})"
            )
            con.execute("CREATE TABLE t2 (a STRUCT(f INT), b STRUCT(f INT), v INT)")
            con.execute("INSERT INTO t2 VALUES ({'f': 42}, {'f': 99}, 1)")

            schema = {
                "gp": {"id": "INT"},
                "a": {"id": "INT", "val": "INT", "st": "STRUCT<f INT>"},
                "b": {"id": "INT", "x": "INT", "st": "STRUCT<f INT>"},
                "c": {"id": "INT"},
                "st": {"id": "INT"},
                "t1": {
                    "gp": "INT",
                    "a": "INT",
                    "b": "INT",
                    "v": "INT",
                    "c": "STRUCT<f INT>",
                    "d": "STRUCT<f INT>",
                },
                "t2": {"a": "STRUCT<f INT>", "b": "STRUCT<f INT>", "v": "INT"},
            }

            queries = [
                # LATERAL -> EXISTS referencing grandparent `a.id` while inner `t1` has col `a`
                "SELECT a.id, l.x FROM a CROSS JOIN LATERAL (SELECT b.x FROM b WHERE EXISTS (SELECT 1 FROM t1 WHERE t1.a = a.id)) AS l",
                # Nested scalar subquery -> EXISTS referencing grandparent `a.id`
                "SELECT a.id, (SELECT MAX(b.x) FROM b WHERE EXISTS (SELECT 1 FROM t1 WHERE t1.a = a.id)) AS mx FROM a",
                # 3-level nested EXISTS referencing great-grandparent `a.id`
                "SELECT a.id FROM a WHERE EXISTS (SELECT 1 FROM b WHERE EXISTS (SELECT 1 FROM t1 WHERE t1.a = a.id))",
                # Nested EXISTS with both b.id = a.id and inner t1.a = a.id
                "SELECT a.id FROM a WHERE EXISTS (SELECT 1 FROM b WHERE b.id = a.id AND EXISTS (SELECT 1 FROM t1 WHERE t1.a = a.id))",
                # 1-level & 2-level 3-part correlated struct `a.st.f` while inner `t1` has col `a`
                "SELECT a.id FROM a WHERE EXISTS (SELECT 1 FROM t1 WHERE t1.a = a.st.f)",
                "SELECT a.id FROM a WHERE EXISTS (SELECT 1 FROM b WHERE EXISTS (SELECT 1 FROM t1 WHERE t1.a = a.st.f))",
                # UNION ALL inside EXISTS referencing outer `a.id` while branch `t1` has col `a`
                "SELECT a.id FROM a WHERE EXISTS (SELECT 1 FROM b WHERE b.id = 999 UNION ALL SELECT 1 FROM t1 WHERE t1.a = a.id)",
                # LATERAL inside EXISTS referencing grandparent `gp.id` while `t1` has col `gp`
                "SELECT gp.id FROM gp WHERE EXISTS (SELECT 1 FROM a CROSS JOIN LATERAL (SELECT t1.v FROM t1 WHERE t1.gp = gp.id) AS l)",
                # Nested LATERAL inside LATERAL referencing outer `a.id` and `b.id`
                "SELECT a.id, l1.v FROM a CROSS JOIN LATERAL (SELECT l2.v FROM b CROSS JOIN LATERAL (SELECT t1.v FROM t1 WHERE t1.a = a.id AND t1.b = b.id) AS l2) AS l1",
                # Derived table inside LATERAL referencing outer `a.id`
                "SELECT a.id, l.v FROM a CROSS JOIN LATERAL (SELECT d.v FROM (SELECT t1.v FROM t1 WHERE t1.a = a.id) AS d) AS l",
                # SEMI JOIN ON EXISTS referencing semi-join table `b.id` while `t1` has col `b`
                "SELECT a.id FROM a SEMI JOIN b ON a.id = b.id AND EXISTS (SELECT 1 FROM t1 WHERE t1.b = b.id)",
                # SEMI JOIN ON EXISTS referencing 3-part `b.st.f` while inner table is named `st`
                "SELECT a.id FROM a SEMI JOIN b ON a.id = b.id AND EXISTS (SELECT 1 FROM st WHERE st.id = b.st.f)",
                # Comma join + JOIN ON EXISTS referencing earlier comma-group table `a.id`
                "SELECT a.id FROM a, b JOIN c ON b.id = c.id AND EXISTS (SELECT 1 FROM t1 WHERE t1.a = a.id)",
                # Positive controls: non-visible outer names still resolve to inner struct columns
                "SELECT a.id, l.v FROM a CROSS JOIN LATERAL (SELECT c.f AS v FROM t1) AS l CROSS JOIN c",
                "SELECT a.id, l.v FROM a SEMI JOIN b ON a.id = b.id CROSS JOIN LATERAL (SELECT b.f AS v FROM t2) AS l",
                "SELECT a.id FROM a WHERE EXISTS (SELECT 1 FROM (SELECT d.f AS f FROM t1) AS d WHERE d.f = a.id)",
                "SELECT a.id FROM a JOIN b ON a.id = b.id AND EXISTS (SELECT 1 FROM t1 WHERE c.f = 42) JOIN c ON c.id = a.id",
                "WITH a AS (SELECT 1 AS x) SELECT b.id FROM b WHERE EXISTS (SELECT 1 FROM t2 WHERE a.f = 42)",
                # Positive controls: inner struct column whose name collides with a visible outer
                # table lacking that field still resolves to the inner struct column
                "SELECT a.id FROM a WHERE EXISTS (SELECT 1 FROM t2 WHERE a.f = 42)",
                "SELECT a.id FROM a WHERE EXISTS (SELECT 1 FROM b WHERE EXISTS (SELECT 1 FROM t2 WHERE a.f = 42))",
                "SELECT a.id, l.v FROM a CROSS JOIN LATERAL (SELECT a.f AS v FROM t2) AS l",
                "SELECT a.id FROM a WHERE EXISTS (SELECT 1 FROM (SELECT a.f AS f FROM t2) AS d WHERE d.f = 42)",
                "WITH a AS (SELECT 1 AS x) SELECT a.x FROM a WHERE EXISTS (SELECT 1 FROM t2 WHERE a.f = 42)",
                # Positive control: inner table shadowing outer table name `a`
                "SELECT a.id FROM a WHERE EXISTS (SELECT 1 FROM a WHERE a.st.f = 10)",
            ]

            for sql in queries:
                opt = optimize(parse_one(sql, read="duckdb"), schema=schema, dialect="duckdb").sql(
                    "duckdb"
                )
                with self.subTest(sql=sql):
                    self.assertEqual(
                        sorted(con.execute(sql).fetchall()),
                        sorted(con.execute(opt).fetchall()),
                        msg=f"OPT: {opt}",
                    )
        finally:
            con.close()
