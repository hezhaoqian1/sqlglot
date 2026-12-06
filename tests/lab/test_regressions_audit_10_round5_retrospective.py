import unittest

import duckdb

import sqlglot
from sqlglot import exp


class TestAuditFix10Round5Retrospective(unittest.TestCase):
    def setUp(self) -> None:
        self.duck = duckdb.connect(":memory:")
        self.duck.execute("CREATE TABLE arr_t (x INT, y INT)")
        self.duck.execute("INSERT INTO arr_t VALUES (10, 2), (NULL, 1), (20, 0), (30, -1)")

    def tearDown(self) -> None:
        self.duck.close()

    def test_presto_delete_schema_self_correlated_and_udtf_alias_collision(self) -> None:
        # 1. Schema-qualified DELETE must retain db1. qualifier inside subqueries
        s1 = "DELETE FROM db1.t AS a WHERE EXISTS (SELECT 1 FROM db2.t WHERE db2.t.id = a.id)"
        e1 = sqlglot.parse_one(s1, read="postgres")
        before1 = repr(e1)
        trino1 = e1.sql("trino", copy=False)
        self.assertEqual(
            trino1,
            "DELETE FROM db1.t WHERE EXISTS(SELECT 1 FROM db2.t WHERE db2.t.id = db1.t.id)",
        )
        self.assertEqual(repr(e1), before1)

        # Live DuckDB parity: db1.t must delete ONLY matching id=1, not wipe entire db1.t
        self.duck.execute("CREATE SCHEMA db1")
        self.duck.execute("CREATE SCHEMA db2")
        self.duck.execute("CREATE TABLE db1.t (id INT, ver INT)")
        self.duck.execute("CREATE TABLE db2.t (id INT)")
        self.duck.execute("INSERT INTO db1.t VALUES (1, 1), (2, 1), (3, 1)")
        self.duck.execute("INSERT INTO db2.t VALUES (1)")
        self.duck.execute(trino1)
        self.assertEqual(
            self.duck.execute("SELECT id FROM db1.t ORDER BY id").fetchall(),
            [(2,), (3,)],
        )

        # 2. Catalog + schema-qualified DELETE retains cat.db1.t.id
        s_cat = (
            "DELETE FROM cat.db1.t AS a "
            "WHERE EXISTS (SELECT 1 FROM cat.db2.t WHERE cat.db2.t.id = a.id)"
        )
        self.assertEqual(
            sqlglot.transpile(s_cat, read="postgres", write="trino")[0],
            "DELETE FROM cat.db1.t "
            "WHERE EXISTS(SELECT 1 FROM cat.db2.t WHERE cat.db2.t.id = cat.db1.t.id)",
        )

        # 3. Self-correlated DELETE deduplication must alias inner table to avoid t.ver > t.ver
        s2 = "DELETE FROM t AS a WHERE EXISTS (SELECT 1 FROM t WHERE t.id = a.id AND t.ver > a.ver)"
        e2 = sqlglot.parse_one(s2, read="postgres")
        before2 = repr(e2)
        trino2 = e2.sql("trino", copy=False)
        self.assertEqual(
            trino2,
            "DELETE FROM t WHERE EXISTS(SELECT 1 FROM t AS _t WHERE _t.id = t.id AND _t.ver > t.ver)",
        )
        self.assertEqual(repr(e2), before2)

        # Live DuckDB parity on self-correlated DELETE deduplication
        self.duck.execute("CREATE TABLE t (id INT, ver INT)")
        self.duck.execute("INSERT INTO t VALUES (1, 1), (1, 2), (2, 1)")
        self.duck.execute(trino2)
        self.assertEqual(
            self.duck.execute("SELECT id, ver FROM t ORDER BY id, ver").fetchall(),
            [(1, 2), (2, 1)],
        )

        # 4. Schema-qualified self-correlated DELETE deduplication
        s2_db = (
            "DELETE FROM db1.t AS a "
            "WHERE EXISTS (SELECT 1 FROM db1.t WHERE db1.t.id = a.id AND db1.t.ver > a.ver)"
        )
        trino2_db = sqlglot.transpile(s2_db, read="postgres", write="trino")[0]
        self.assertEqual(
            trino2_db,
            "DELETE FROM db1.t "
            "WHERE EXISTS(SELECT 1 FROM db1.t AS _t WHERE _t.id = db1.t.id AND _t.ver > db1.t.ver)",
        )
        self.duck.execute("DELETE FROM db1.t")
        self.duck.execute("INSERT INTO db1.t VALUES (1, 1), (1, 2), (2, 1)")
        self.duck.execute(trino2_db)
        self.assertEqual(
            self.duck.execute("SELECT id, ver FROM db1.t ORDER BY id, ver").fetchall(),
            [(1, 2), (2, 1)],
        )

        # 5. Nested subquery referencing renamed inner self-table AND outer DELETE target
        s_nested = (
            "DELETE FROM t AS a WHERE EXISTS ("
            "SELECT 1 FROM t WHERE EXISTS (SELECT 1 FROM s WHERE s.x = t.ver AND s.y = a.ver))"
        )
        trino_nested = sqlglot.transpile(s_nested, read="postgres", write="trino")[0]
        self.assertEqual(
            trino_nested,
            "DELETE FROM t WHERE EXISTS("
            "SELECT 1 FROM t AS _t WHERE EXISTS(SELECT 1 FROM s WHERE s.x = _t.ver AND s.y = t.ver))",
        )
        self.duck.execute("DELETE FROM t")
        self.duck.execute("CREATE TABLE s (x INT, y INT)")
        self.duck.execute("INSERT INTO t VALUES (1, 10), (2, 20)")
        self.duck.execute("INSERT INTO s VALUES (20, 10)")
        self.duck.execute(trino_nested)
        self.assertEqual(
            self.duck.execute("SELECT id, ver FROM t ORDER BY id").fetchall(),
            [(2, 20)],
        )

        # 6. UDTF alias colliding with outer DELETE alias: UNNEST(a.arr) AS a(v)
        s3 = "DELETE FROM t AS a WHERE EXISTS (SELECT 1 FROM UNNEST(a.arr) AS a(v) WHERE a.v = 1)"
        self.assertEqual(
            sqlglot.transpile(s3, read="postgres", write="trino")[0],
            "DELETE FROM t WHERE EXISTS(SELECT 1 FROM UNNEST(t.arr) AS a(v) WHERE a.v = 1)",
        )

        # 7. Negative control: preceding FROM u AS a DOES shadow outer a inside UNNEST(a.arr)
        s4 = (
            "DELETE FROM t AS a WHERE EXISTS ("
            "SELECT 1 FROM u AS a CROSS JOIN UNNEST(a.arr) AS x(v) WHERE x.v = 1)"
        )
        self.assertEqual(
            sqlglot.transpile(s4, read="postgres", write="trino")[0],
            "DELETE FROM t WHERE EXISTS("
            "SELECT 1 FROM u AS a CROSS JOIN UNNEST(a.arr) AS x(v) WHERE x.v = 1)",
        )

        # 8. Aliased inner table colliding with unqualified outer DELETE target: FROM other AS t
        s5 = "DELETE FROM t AS a WHERE EXISTS (SELECT 1 FROM other AS t WHERE t.id = a.id)"
        self.assertEqual(
            sqlglot.transpile(s5, read="postgres", write="trino")[0],
            "DELETE FROM t WHERE EXISTS(SELECT 1 FROM other AS _t WHERE _t.id = t.id)",
        )

        # 9. Schema-qualified inner rename must NOT be shadowed by different-schema db2.t
        s6 = (
            "DELETE FROM db1.t AS a WHERE EXISTS ("
            "SELECT 1 FROM db1.t WHERE db1.t.id = a.id "
            "AND EXISTS (SELECT 1 FROM db2.t WHERE db1.t.ver = db2.t.id))"
        )
        trino6 = sqlglot.transpile(s6, read="postgres", write="trino")[0]
        self.assertEqual(
            trino6,
            "DELETE FROM db1.t WHERE EXISTS("
            "SELECT 1 FROM db1.t AS _t WHERE _t.id = db1.t.id "
            "AND EXISTS(SELECT 1 FROM db2.t WHERE _t.ver = db2.t.id))",
        )
        self.duck.execute("DELETE FROM db1.t")
        self.duck.execute("DELETE FROM db2.t")
        self.duck.execute("INSERT INTO db1.t VALUES (1, 10), (1, 20), (2, 10)")
        self.duck.execute("INSERT INTO db2.t VALUES (20)")
        self.duck.execute(trino6)
        self.assertEqual(
            self.duck.execute("SELECT id, ver FROM db1.t ORDER BY id, ver").fetchall(),
            [(2, 10)],
        )

        # 10. Non-Query LATERAL containing a scalar subquery referencing outer DELETE alias
        s7 = (
            "DELETE FROM t AS a WHERE EXISTS ("
            "SELECT 1 FROM LATERAL UNNEST((SELECT a.arr FROM s)) AS x(v) WHERE x.v = 1)"
        )
        self.assertEqual(
            sqlglot.transpile(s7, read="postgres", write="trino")[0],
            "DELETE FROM t WHERE EXISTS("
            "SELECT 1 FROM LATERAL UNNEST((SELECT t.arr FROM s)) AS x(v) WHERE x.v = 1)",
        )

    def test_duckdb_ignore_nulls_withingroup_filter_and_percentile_immutability(self) -> None:
        # 1. ARRAY_AGG(x) WITHIN GROUP (ORDER BY y) IGNORE NULLS must NOT drop IGNORE NULLS
        s1 = "SELECT ARRAY_AGG(x) WITHIN GROUP (ORDER BY y) IGNORE NULLS FROM arr_t"
        e1 = sqlglot.parse_one(s1, read="postgres")
        before1 = repr(e1)
        duck1 = e1.sql("duckdb", copy=False)
        self.assertEqual(
            duck1,
            "SELECT ARRAY_AGG(x ORDER BY y) FILTER(WHERE x IS NOT NULL) FROM arr_t",
        )
        self.assertEqual(repr(e1), before1)
        self.assertEqual(self.duck.execute(duck1).fetchall(), [([30, 20, 10],)])

        # 2. ARRAY_AGG(x) FILTER (WHERE y > 0) IGNORE NULLS must NOT drop IGNORE NULLS
        s2 = "SELECT ARRAY_AGG(x) FILTER (WHERE y > 0) IGNORE NULLS FROM arr_t"
        e2 = sqlglot.parse_one(s2, read="postgres")
        before2 = repr(e2)
        duck2 = e2.sql("duckdb", copy=False)
        self.assertEqual(
            duck2,
            "SELECT ARRAY_AGG(x) FILTER(WHERE y > 0 AND NOT x IS NULL) FROM arr_t",
        )
        self.assertEqual(repr(e2), before2)
        self.assertEqual(self.duck.execute(duck2).fetchall(), [([10],)])

        # 3. ARRAY_AGG(x) WITHIN GROUP (ORDER BY y) FILTER (WHERE y >= 0) IGNORE NULLS
        s3 = "SELECT ARRAY_AGG(x) WITHIN GROUP (ORDER BY y) FILTER (WHERE y >= 0) IGNORE NULLS FROM arr_t"
        e3 = sqlglot.parse_one(s3, read="postgres")
        before3 = repr(e3)
        duck3 = e3.sql("duckdb", copy=False)
        self.assertEqual(
            duck3,
            "SELECT ARRAY_AGG(x ORDER BY y) FILTER(WHERE y >= 0 AND NOT x IS NULL) FROM arr_t",
        )
        self.assertEqual(repr(e3), before3)
        self.assertEqual(self.duck.execute(duck3).fetchall(), [([20, 10],)])

        # 4. Programmatic WithinGroup(IgnoreNulls(ArrayAgg)) standalone & inside Filter
        wg = exp.WithinGroup(
            this=exp.IgnoreNulls(this=exp.ArrayAgg(this=exp.column("x"))),
            expression=exp.Order(expressions=[exp.Ordered(this=exp.column("y"))]),
        )
        q4 = exp.select(wg).from_("arr_t")
        before4 = repr(q4)
        duck4 = q4.sql("duckdb", copy=False)
        self.assertEqual(
            duck4,
            "SELECT ARRAY_AGG(x ORDER BY y) FILTER(WHERE x IS NOT NULL) FROM arr_t",
        )
        self.assertEqual(repr(q4), before4)
        self.assertEqual(self.duck.execute(duck4).fetchall(), [([30, 20, 10],)])

        q4_filter = exp.select(
            exp.Filter(this=wg.copy(), expression=exp.Where(this=exp.condition("y >= 0")))
        ).from_("arr_t")
        before4f = repr(q4_filter)
        duck4f = q4_filter.sql("duckdb", copy=False)
        self.assertEqual(
            duck4f,
            "SELECT ARRAY_AGG(x ORDER BY y) FILTER(WHERE y >= 0 AND NOT x IS NULL) FROM arr_t",
        )
        self.assertEqual(repr(q4_filter), before4f)
        self.assertEqual(self.duck.execute(duck4f).fetchall(), [([20, 10],)])

        # 4b. Programmatic Filter(IgnoreNulls(WithinGroup(ArrayAgg)))
        wg_plain = exp.WithinGroup(
            this=exp.ArrayAgg(this=exp.column("x")),
            expression=exp.Order(expressions=[exp.Ordered(this=exp.column("y"))]),
        )
        q4b = exp.select(
            exp.Filter(
                this=exp.IgnoreNulls(this=wg_plain),
                expression=exp.Where(this=exp.condition("y >= 0")),
            )
        ).from_("arr_t")
        before4b = repr(q4b)
        duck4b = q4b.sql("duckdb", copy=False)
        self.assertEqual(
            duck4b,
            "SELECT ARRAY_AGG(x ORDER BY y) FILTER(WHERE y >= 0 AND NOT x IS NULL) FROM arr_t",
        )
        self.assertEqual(repr(q4b), before4b)
        self.assertEqual(self.duck.execute(duck4b).fetchall(), [([20, 10],)])

        # 5. PERCENTILE_CONT WITHIN GROUP must not mutate AST under copy=False
        s5 = "SELECT PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY x) FROM arr_t"
        e5 = sqlglot.parse_one(s5, read="postgres")
        before5 = repr(e5)
        expected5 = "SELECT QUANTILE_CONT(x, 0.5 ORDER BY x) FROM arr_t"
        self.assertEqual(e5.sql("duckdb", copy=False), expected5)
        self.assertEqual(e5.sql("duckdb", copy=False), expected5)
        self.assertEqual(e5.sql("postgres"), s5)
        self.assertEqual(repr(e5), before5)
        self.assertEqual(self.duck.execute(expected5).fetchall(), [(20.0,)])

    def test_parser_preserves_newline_dot_comments_after_complex_lhs(self) -> None:
        cases = [
            "SELECT (a)\n/* keep */ .b",
            "SELECT arr[1]\n/* keep */ .b",
            "SELECT f()\n/* keep */ .b",
            "SELECT a.f()\n/* keep */ .b",
            "SELECT a.b.f()\n/* keep */ .c",
        ]
        for sql in cases:
            with self.subTest(sql=sql):
                out = sqlglot.parse_one(sql).sql()
                self.assertIn("/* keep */", out)

    def test_tsql_drop_view_copy_false_immutability(self) -> None:
        tree = sqlglot.parse_one("DROP VIEW a.b.c, a.b.d", read="tsql")
        before = repr(tree)
        self.assertEqual(tree.sql("tsql", copy=False), "DROP VIEW b.c, b.d")
        self.assertEqual(tree.sql("tsql", copy=False), "DROP VIEW b.c, b.d")
        self.assertEqual(tree.sql("postgres"), "DROP VIEW a.b.c, a.b.d")
        self.assertEqual(repr(tree), before)


if __name__ == "__main__":
    unittest.main()
