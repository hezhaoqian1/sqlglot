import unittest

import duckdb

from sqlglot import parse_one
from sqlglot.optimizer import optimize
from sqlglot.optimizer.qualify import qualify


class TestAUD42CommaJoinOnStruct(unittest.TestCase):
    def test_duckdb_live_comma_join_and_later_join_on_struct_resolution(self):
        con = duckdb.connect()
        try:
            con.execute("CREATE TABLE a (id INT)")
            con.execute("INSERT INTO a VALUES (1), (2)")
            con.execute("CREATE TABLE a_sub (id INT, sub STRUCT(f INT))")
            con.execute("INSERT INTO a_sub VALUES (1, {'f': 999}), (2, {'f': 888})")
            con.execute("CREATE TABLE c (id INT)")
            con.execute("INSERT INTO c VALUES (1), (2)")
            con.execute("CREATE TABLE sub (id INT)")
            con.execute("INSERT INTO sub VALUES (1), (2)")
            con.execute("CREATE TABLE d (id INT, a STRUCT(id INT, z INT, sub STRUCT(f INT)))")
            con.execute(
                "INSERT INTO d VALUES"
                " (1, {'id': 1, 'z': 5, 'sub': {'f': 100}}),"
                " (2, {'id': 2, 'z': 7, 'sub': {'f': 200}})"
            )
            con.execute("CREATE TABLE d_high (id INT, a STRUCT(id INT, z INT))")
            con.execute(
                "INSERT INTO d_high VALUES (1, {'id': 10, 'z': 5}), (2, {'id': 20, 'z': 7})"
            )
            con.execute("CREATE TABLE d_scalar (id INT, a INT)")
            con.execute("INSERT INTO d_scalar VALUES (1, 10), (2, 20)")
            con.execute("CREATE TABLE b (id INT, a STRUCT(id INT, z INT))")
            con.execute("INSERT INTO b VALUES (1, {'id': 10, 'z': 5}), (2, {'id': 20, 'z': 7})")
            con.execute("CREATE TABLE t1 (a INT)")
            con.execute("INSERT INTO t1 VALUES (1), (100)")
            con.execute("CREATE TABLE e (a INT, s STRUCT(id INT, z INT))")
            con.execute("INSERT INTO e VALUES (1, {'id': 1, 'z': 5}), (2, {'id': 9, 'z': 6})")
            con.execute("CREATE TABLE f (id INT, s STRUCT(id INT, z INT))")
            con.execute("INSERT INTO f VALUES (1, {'id': 1, 'z': 5}), (2, {'id': 9, 'z': 6})")
            con.execute("CREATE TABLE d_arr (id INT, arr INT[], sarr STRUCT(id INT, z INT)[])")
            con.execute("INSERT INTO d_arr VALUES (1, [1, 2], [{'id': 1, 'z': 5}])")

            schema = {
                "a": {"id": "INT"},
                "a_sub": {"id": "INT", "sub": "STRUCT<f INT>"},
                "c": {"id": "INT"},
                "sub": {"id": "INT"},
                "d": {"id": "INT", "a": "STRUCT<id INT, z INT, sub STRUCT<f INT>>"},
                "d_high": {"id": "INT", "a": "STRUCT<id INT, z INT>"},
                "d_scalar": {"id": "INT", "a": "INT"},
                "b": {"id": "INT", "a": "STRUCT<id INT, z INT>"},
                "t1": {"a": "INT"},
                "e": {"a": "INT", "s": "STRUCT<id INT, z INT>"},
                "f": {"id": "INT", "s": "STRUCT<id INT, z INT>"},
                "d_arr": {
                    "id": "INT",
                    "arr": "ARRAY<INT>",
                    "sarr": "ARRAY<STRUCT<id INT, z INT>>",
                },
            }

            queries = [
                # 1. EXISTS inside JOIN ON after comma join: `a.id` must resolve to inner struct `b.a.id`, not out-of-group comma table `a`
                "WITH a AS (SELECT id + 900 AS id FROM c) SELECT c.id, d.id FROM a, c JOIN d ON d.id = c.id AND EXISTS (SELECT 1 FROM b WHERE b.id = d.id AND a.id = 10) ORDER BY c.id, d.id",
                "WITH a AS (SELECT id + 900 AS id FROM c) SELECT c.id, d.id FROM a, c JOIN d ON d.id = c.id AND EXISTS (SELECT 1 FROM b WHERE b.id = d.id AND a.z = 5) ORDER BY c.id, d.id",
                # 2. Direct JOIN ON after comma join: `a.id`, `a.z`, and 3-part `a.sub.f` must resolve to in-group struct `d.a.*`
                "SELECT c.id FROM a, c JOIN d ON d.id = c.id AND a.id = 1 ORDER BY c.id",
                "SELECT c.id FROM a, c JOIN d ON d.id = c.id AND a.z = 5 ORDER BY c.id",
                "SELECT c.id FROM a, c JOIN d ON d.id = c.id AND a.sub.f = 100 ORDER BY c.id",
                # 3. 3-part `a.sub.f` when table `sub` is ALSO in `scope_sources` and out-of-group/later-join `a` has column `sub`
                "SELECT sub.id FROM a_sub AS a, sub JOIN d ON d.id = sub.id AND a.sub.f = 100 ORDER BY sub.id",
                "SELECT sub.id FROM a_sub AS a, sub JOIN d ON d.id = sub.id AND a.sub.f = 999 ORDER BY sub.id",
                "SELECT sub.id FROM sub JOIN d ON d.id = sub.id AND a.sub.f = 100 JOIN a_sub AS a ON a.id = sub.id ORDER BY sub.id",
                "SELECT sub.id FROM a_sub AS a, sub JOIN d ON d.id = sub.id AND EXISTS (SELECT 1 FROM t1 WHERE t1.a = a.sub.f) ORDER BY sub.id",
                # 4. EXISTS inside JOIN ON after comma join referencing outer in-group struct `d.a.id` (inner `t1` has scalar `a INT`)
                "WITH a_cte AS (SELECT id + 900 AS id FROM c) SELECT c.id FROM a_cte AS a, c JOIN d ON c.id = d.id AND EXISTS (SELECT 1 FROM t1 WHERE t1.a + 900 = a.id) ORDER BY c.id",
                "WITH a_cte AS (SELECT id + 900 AS id FROM c) SELECT c.id FROM a_cte AS a, c JOIN d ON c.id = d.id AND EXISTS (SELECT 1 FROM t1 WHERE t1.a = a.id) ORDER BY c.id",
                # 5. Direct JOIN ON before a later JOIN `a`: `a.id` and `a.z` must resolve to `d_high.a.*`, not later join table `a`
                "SELECT c.id FROM c JOIN d_high ON d_high.id = c.id AND a.id = 10 JOIN a ON a.id = c.id ORDER BY c.id",
                "SELECT c.id FROM c JOIN d_high ON d_high.id = c.id AND a.z = 5 JOIN a ON a.id = c.id ORDER BY c.id",
                # 6. Derived tables / CTEs / column-alias lists / nested CTEs projecting STRUCT `AS a` from scalar base table
                "SELECT c.id FROM a, c JOIN (SELECT d_scalar.id, {'id': 10, 'z': 5} AS a FROM d_scalar) AS ds ON ds.id = c.id AND a.id = 10 ORDER BY c.id",
                "SELECT c.id FROM a, c JOIN (SELECT d_scalar.id, {'id': 10, 'z': 5} AS a FROM d_scalar) AS ds ON ds.id = c.id AND a.z = 5 ORDER BY c.id",
                "WITH ds AS (SELECT d_scalar.id, {'id': 10, 'z': 5} AS a FROM d_scalar) SELECT c.id FROM a, c JOIN ds ON ds.id = c.id AND a.id = 10 ORDER BY c.id",
                "SELECT c.id FROM a, c JOIN (SELECT d_scalar.id, STRUCT_PACK(id := 10, z := 5) AS a FROM d_scalar) AS ds ON ds.id = c.id AND a.id = 10 ORDER BY c.id",
                "SELECT c.id FROM a, c JOIN (SELECT d_scalar.id, {'id': 10} FROM d_scalar) AS ds(id, a) ON ds.id = c.id AND a.id = 10 ORDER BY c.id",
                "WITH c1 AS (SELECT d_scalar.id, {'id': 10} AS a FROM d_scalar), c2 AS (SELECT c1.id, c1.a FROM c1) SELECT c.id FROM a, c JOIN c2 ON c2.id = c.id AND a.id = 10 ORDER BY c.id",
                # 7. Derived tables / CTEs / UNION ALL / VALUES / column-alias lists projecting SCALAR `AS a` must NOT hijack comma table `a`
                "SELECT c.id FROM a, c JOIN d_scalar ON d_scalar.id = c.id AND a.id = 1 ORDER BY c.id",
                "SELECT a.id FROM a, c JOIN d_scalar ON d_scalar.id = c.id AND EXISTS (SELECT 1 FROM t1 WHERE t1.a = a.id) ORDER BY a.id",
                "SELECT c.id FROM a, c JOIN (SELECT c2.id, 10 AS a FROM c AS c2) AS ds ON ds.id = c.id AND a.id = 1 ORDER BY c.id",
                "SELECT c.id FROM a, c JOIN (SELECT b.id, b.id AS a FROM b) AS ds ON ds.id = c.id AND a.id = 1 ORDER BY c.id",
                "SELECT c.id FROM a, c JOIN (SELECT b.id, b.id + 1 AS a FROM b) AS ds ON ds.id = c.id AND a.id = 1 ORDER BY c.id",
                "WITH ds AS (SELECT c2.id, 10 AS a FROM c AS c2) SELECT a.id FROM a, c JOIN ds ON ds.id = c.id AND EXISTS (SELECT 1 FROM t1 WHERE t1.a = a.id) ORDER BY a.id",
                "SELECT a.id FROM a, c JOIN (SELECT b.id, b.id AS a FROM b) AS ds ON ds.id = c.id AND EXISTS (SELECT 1 FROM t1 WHERE t1.a = a.id) ORDER BY a.id",
                "SELECT a.id FROM a, c JOIN d_scalar ON d_scalar.id = c.id AND EXISTS (SELECT 1 FROM (SELECT b.id AS a FROM b) AS t WHERE t.a = a.id) ORDER BY a.id",
                "WITH ds AS (SELECT d_scalar.id, d_scalar.a FROM d_scalar UNION ALL SELECT d_scalar.id, d_scalar.a FROM d_scalar) SELECT c.id FROM a, c JOIN ds ON ds.id = c.id AND a.id = 1 ORDER BY c.id",
                "SELECT a.id FROM a, c JOIN d_scalar ON d_scalar.id = c.id AND EXISTS (SELECT 1 FROM (SELECT t1.a FROM t1 UNION ALL SELECT t1.a FROM t1) AS t WHERE t.a = a.id) ORDER BY a.id",
                "SELECT c.id FROM a, c JOIN (SELECT b.id, b.id FROM b) AS ds(id, a) ON ds.id = c.id AND a.id = 1 ORDER BY c.id",
                "WITH c1 AS (SELECT b.id, b.id AS a FROM b), c2 AS (SELECT c1.id, c1.a FROM c1) SELECT c.id FROM a, c JOIN c2 ON c2.id = c.id AND a.id = 1 ORDER BY c.id",
                "SELECT c.id FROM a, c JOIN (VALUES (1, 10), (2, 20)) AS ds(id, a) ON ds.id = c.id AND a.id = 1 ORDER BY c.id",
                # 8. LATERAL sources (named outputs, column alias list, correlated scalar & struct refs)
                "SELECT c.id FROM a, c JOIN LATERAL (SELECT c.id AS id, 10 AS a) AS ds ON ds.id = c.id AND a.id = 1 ORDER BY c.id",
                "SELECT c.id FROM a, c JOIN LATERAL (SELECT c.id, 10) AS ds(id, a) ON ds.id = c.id AND a.id = 1 ORDER BY c.id",
                "SELECT c.id FROM a, c JOIN LATERAL (SELECT c.id AS id, c.id AS a) AS ds ON ds.id = c.id AND a.id = 1 ORDER BY c.id",
                "SELECT f.id FROM a, f JOIN LATERAL (SELECT f.id AS id, f.s AS a) AS ds ON ds.id = f.id AND a.z = 5 ORDER BY f.id",
                # 9. UNNEST & LATERAL UNNEST sources (array literals & table array columns, scalar vs struct elements)
                "SELECT c.id FROM a, c JOIN UNNEST([1, 2]) AS ds(a) ON ds.a = c.id AND a.id = 1 ORDER BY c.id",
                "SELECT c.id FROM a, c JOIN UNNEST([{'id': 1, 'z': 5}]) AS ds(a) ON ds.a.id = c.id AND a.z = 5 ORDER BY c.id",
                "SELECT d_arr.id FROM a, d_arr JOIN UNNEST(d_arr.arr) AS ds(a) ON ds.a = d_arr.id AND a.id = 1 ORDER BY d_arr.id",
                "SELECT d_arr.id FROM a, d_arr JOIN UNNEST(d_arr.sarr) AS ds(a) ON ds.a.id = d_arr.id AND a.z = 5 ORDER BY d_arr.id",
                "SELECT d_arr.id FROM a, d_arr JOIN LATERAL UNNEST(d_arr.arr) AS ds(a) ON ds.a = d_arr.id AND a.id = 1 ORDER BY d_arr.id",
                "SELECT d_arr.id FROM a, d_arr JOIN LATERAL UNNEST(d_arr.sarr) AS ds(a) ON ds.a.id = d_arr.id AND a.z = 5 ORDER BY d_arr.id",
                # 10. Scalar subquery projections (scalar, struct, UNION ALL, arithmetic expression)
                "SELECT c.id FROM a, c JOIN (SELECT b.id, (SELECT 10) AS a FROM b) AS ds ON ds.id = c.id AND a.id = 1 ORDER BY c.id",
                "SELECT c.id FROM a, c JOIN (SELECT c2.id, (SELECT b.a FROM b WHERE b.id = 1 LIMIT 1) AS a FROM c AS c2) AS ds ON ds.id = c.id AND a.z = 5 ORDER BY c.id",
                "SELECT c.id FROM a, c JOIN (SELECT b.id, ((SELECT 10) UNION ALL (SELECT 20) LIMIT 1) AS a FROM b) AS ds ON ds.id = c.id AND a.id = 1 ORDER BY c.id",
                "SELECT c.id FROM a, c JOIN (SELECT b.id, (SELECT 10) + 1 AS a FROM b) AS ds ON ds.id = c.id AND a.id = 1 ORDER BY c.id",
                # 11. SetOperation with NULL literal arm (NULL + INT, NULL + STRUCT, nested NULL + INT, standalone NULL, recursive CTE)
                "WITH ds AS (SELECT c.id, NULL AS a FROM c UNION ALL SELECT d_scalar.id, d_scalar.a FROM d_scalar) SELECT c.id FROM a, c JOIN ds ON ds.id = c.id AND a.id = 1 ORDER BY c.id",
                "WITH ds AS (SELECT c.id, NULL AS a FROM c UNION ALL SELECT b.id, b.a FROM b) SELECT c.id FROM a, c JOIN ds ON ds.id = c.id AND a.z = 5 ORDER BY c.id",
                "WITH ds AS ((SELECT c.id, NULL AS a FROM c UNION ALL SELECT c.id, NULL AS a FROM c) UNION ALL SELECT d_scalar.id, d_scalar.a FROM d_scalar) SELECT c.id FROM a, c JOIN ds ON ds.id = c.id AND a.id = 1 ORDER BY c.id",
                "WITH ds AS (SELECT c.id, NULL AS a FROM c) SELECT c.id FROM a, c JOIN ds ON ds.id = c.id AND a.id = 1 ORDER BY c.id",
                "WITH RECURSIVE r(id, a) AS (SELECT 1 AS id, 10 AS a UNION ALL SELECT r.id + 1, r.a FROM r WHERE r.id < 2) SELECT c.id FROM a, c JOIN r AS ds ON ds.id = c.id AND a.id = 1 ORDER BY c.id",
                # 12. CTE DAG re-visits (same CTE referenced multiple times via UNION ALL, BY NAME, CASE, COALESCE, self-join)
                "WITH c1 AS (SELECT d_scalar.id, d_scalar.a FROM d_scalar), ds AS (SELECT c1.id, c1.a FROM c1 UNION ALL SELECT c1.id, c1.a FROM c1) SELECT c.id FROM a, c JOIN ds ON ds.id = c.id AND a.id = 1 ORDER BY c.id",
                "WITH c1 AS (SELECT d_scalar.id, d_scalar.a FROM d_scalar), ds AS (SELECT c1.id, c1.a FROM c1 UNION ALL BY NAME SELECT c1.id, c1.a FROM c1) SELECT c.id FROM a, c JOIN ds ON ds.id = c.id AND a.id = 1 ORDER BY c.id",
                "WITH c1 AS (SELECT b.id, b.id AS a FROM b) SELECT c.id FROM a, c JOIN (SELECT c1.id, CASE WHEN c1.id = 1 THEN c1.a ELSE c1.a END AS a FROM c1) AS ds ON ds.id = c.id AND a.id = 1 ORDER BY c.id",
                "WITH c1 AS (SELECT b.id, b.id AS a FROM b) SELECT c.id FROM a, c JOIN (SELECT c1.id, COALESCE(c1.a, c1.a) AS a FROM c1) AS ds ON ds.id = c.id AND a.id = 1 ORDER BY c.id",
                "WITH c1 AS (SELECT b.id, b.id AS a FROM b) SELECT c.id FROM a, c JOIN (SELECT c1.id, CASE WHEN c1.id = 1 THEN c1.a ELSE c2.a END AS a FROM c1 JOIN c1 AS c2 ON c1.id = c2.id) AS ds ON ds.id = c.id AND a.id = 1 ORDER BY c.id",
            ]

            # Table/CTE-reference column alias lists (`AS ds(a, s)`): verify `qualify()` directly
            # (downstream `isolate_table_selects` / `merge_subqueries` separately drop `TableAlias.columns`).
            qualify_only_queries = [
                "SELECT c.id FROM a, c JOIN b AS ds(a, s) ON ds.a = c.id AND a.id = 1 ORDER BY c.id",
                "SELECT c.id FROM a, c JOIN e AS ds(x, a) ON ds.x = c.id AND a.z = 5 ORDER BY c.id",
                "SELECT c.id FROM a, c JOIN b AS ds(x) ON ds.x = c.id AND a.z = 5 ORDER BY c.id",
                "WITH cte AS (SELECT b.id, b.a FROM b) SELECT c.id FROM a, c JOIN cte AS ds(a, s) ON ds.a = c.id AND a.id = 1 ORDER BY c.id",
                "WITH cte AS (SELECT e.a, e.s FROM e) SELECT c.id FROM a, c JOIN cte AS ds(x, a) ON ds.x = c.id AND a.z = 5 ORDER BY c.id",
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

            for sql in qualify_only_queries:
                raw = con.execute(sql).fetchall()
                with self.subTest(qualify_only_sql=sql):
                    qual = qualify(
                        parse_one(sql, read="duckdb"), schema=schema, dialect="duckdb"
                    ).sql("duckdb")
                    self.assertEqual(raw, con.execute(qual).fetchall(), msg=f"QUAL: {qual}")
        finally:
            con.close()
