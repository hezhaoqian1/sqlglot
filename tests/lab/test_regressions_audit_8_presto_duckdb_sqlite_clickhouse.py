import sqlite3
import unittest

import duckdb

import sqlglot
from sqlglot import exp, parse_one
from sqlglot.optimizer.eliminate_subqueries import eliminate_subqueries


class TestAuditFix8PrestoDuckdbSqliteClickhouse(unittest.TestCase):
    def setUp(self) -> None:
        self.dcon = duckdb.connect()
        self.scon = sqlite3.connect(":memory:")

    def tearDown(self) -> None:
        self.dcon.close()
        self.scon.close()

    def test_bug1_presto_delete_sql_preserves_subquery_qualifiers_and_immutability(self) -> None:
        # 1. Correlated EXISTS subquery MUST rewrite outer alias `a.id` -> `t.id` while keeping
        #    inner table qualifier `s.id` intact (previously emitted `WHERE id = id`, wiping all of `t`!)
        sql_corr = "DELETE FROM t AS a WHERE EXISTS (SELECT 1 FROM s WHERE s.id = a.id)"
        trino_sql = sqlglot.transpile(sql_corr, read="postgres", write="trino")[0]
        self.assertEqual(
            trino_sql,
            "DELETE FROM t WHERE EXISTS(SELECT 1 FROM s WHERE s.id = t.id)",
        )

        # Verify live in DuckDB 2.0.1 & SQLite 3.53.1 that the generated DELETE deletes ONLY
        # matching row 1 and keeps unmatched row 2!
        for con in (self.dcon, self.scon):
            con.execute("CREATE TABLE t(id INT)")
            con.execute("INSERT INTO t VALUES (1), (2)")
            con.execute("CREATE TABLE s(id INT)")
            con.execute("INSERT INTO s VALUES (1)")
            con.execute(trino_sql)
            self.assertEqual(con.execute("SELECT id FROM t ORDER BY id").fetchall(), [(2,)])

        # 2. Multi-table JOIN inside IN subquery MUST keep `s.k = u.k` qualifiers intact
        sql_join = "DELETE FROM t AS a WHERE a.x IN (SELECT s.x FROM s JOIN u ON s.k = u.k)"
        self.assertEqual(
            sqlglot.transpile(sql_join, read="postgres", write="trino")[0],
            "DELETE FROM t WHERE x IN (SELECT s.x FROM s JOIN u ON s.k = u.k)",
        )

        # 3. Inner table aliasing `AS a` shadows outer `DELETE FROM t AS a` — must NOT rewrite inner `a.id`
        sql_shadow = "DELETE FROM t AS a WHERE EXISTS (SELECT 1 FROM s AS a WHERE a.id = 1)"
        self.assertEqual(
            sqlglot.transpile(sql_shadow, read="postgres", write="trino")[0],
            "DELETE FROM t WHERE EXISTS(SELECT 1 FROM s AS a WHERE a.id = 1)",
        )

        # 3b. Correlated alias inside subquery CTE, derived table, and UNNEST UDTF must be rewritten
        self.assertEqual(
            sqlglot.transpile(
                "DELETE FROM t AS a WHERE EXISTS (WITH b AS (SELECT 1 FROM s WHERE s.id = a.id) SELECT * FROM b)",
                read="postgres",
                write="trino",
            )[0],
            "DELETE FROM t WHERE EXISTS(WITH b AS (SELECT 1 FROM s WHERE s.id = t.id) SELECT * FROM b)",
        )
        self.assertEqual(
            sqlglot.transpile(
                "DELETE FROM t AS a WHERE EXISTS (SELECT 1 FROM (SELECT s.id FROM s WHERE s.id = a.id) AS d)",
                read="postgres",
                write="trino",
            )[0],
            "DELETE FROM t WHERE EXISTS(SELECT 1 FROM (SELECT s.id FROM s WHERE s.id = t.id) AS d)",
        )
        self.assertEqual(
            sqlglot.transpile(
                "DELETE FROM t AS a WHERE EXISTS (SELECT 1 FROM UNNEST(a.arr) AS u(v) WHERE v = 1)",
                read="postgres",
                write="trino",
            )[0],
            "DELETE FROM t WHERE EXISTS(SELECT 1 FROM UNNEST(t.arr) AS u(v) WHERE v = 1)",
        )

        # 4. copy=False immutability on PrestoGenerator.delete_sql and create_sql
        del_tree = parse_one("DELETE FROM t AS a WHERE a.x = 1", read="postgres")
        del_before = repr(del_tree)
        self.assertEqual(del_tree.sql("presto", copy=False), "DELETE FROM t WHERE x = 1")
        self.assertEqual(repr(del_tree), del_before)
        self.assertEqual(del_tree.sql("postgres"), "DELETE FROM t AS a WHERE a.x = 1")

        view_tree = parse_one("CREATE VIEW v (c1, c2) AS SELECT 1, 2", read="postgres")
        view_before = repr(view_tree)
        self.assertEqual(view_tree.sql("presto", copy=False), "CREATE VIEW v AS SELECT 1, 2")
        self.assertEqual(repr(view_tree), view_before)

    def test_bug3_eliminate_subqueries_preserves_clickhouse_scalar_and_lambda_with(self) -> None:
        # 1. ClickHouse scalar expression WITH + derived table must preserve `1 AS x`
        q1 = "WITH 1 AS x SELECT x, a FROM (SELECT a FROM t) AS d"
        opt1 = eliminate_subqueries(parse_one(q1, read="clickhouse")).sql("clickhouse")
        self.assertEqual(opt1, "WITH 1 AS x, d AS (SELECT a FROM t) SELECT x, a FROM d AS d")

        # 2. ClickHouse scalar expression WITH + regular CTE must preserve `1 AS x`
        q2 = "WITH 1 AS x, c AS (SELECT 1 AS a) SELECT x, a FROM c"
        opt2 = eliminate_subqueries(parse_one(q2, read="clickhouse")).sql("clickhouse")
        self.assertEqual(opt2, "WITH 1 AS x, c AS (SELECT 1 AS a) SELECT x, a FROM c")

        # 3. Derived table sharing the same alias `x` as scalar `WITH 1 AS x` must NOT collide
        q3 = "WITH 1 AS x SELECT x, x.a FROM (SELECT a FROM t) AS x"
        opt3 = eliminate_subqueries(parse_one(q3, read="clickhouse")).sql("clickhouse")
        self.assertIn("1 AS x", opt3)
        self.assertIn("x_2 AS (SELECT a FROM t)", opt3)

        # 4. ClickHouse array & string expression WITH clauses + derived table must be preserved
        q4 = "WITH ['c'] AS field_names, '2024-01-01' AS dt SELECT field_names, dt, d.a FROM (SELECT a FROM t) AS d"
        opt4 = eliminate_subqueries(parse_one(q4, read="clickhouse")).sql("clickhouse")
        self.assertIn("['c'] AS field_names", opt4)
        self.assertIn("'2024-01-01' AS dt", opt4)
        self.assertIn("d AS (SELECT a FROM t)", opt4)

    def test_bug4_arrayagg_null_filter_distinct_ignore_nulls_and_immutability_live_duckdb(
        self,
    ) -> None:
        self.dcon.execute(
            "CREATE TABLE arr_t(x INT, y INT); "
            "INSERT INTO arr_t VALUES (1, 1), (1, 2), (NULL, 1), (2, -1);"
        )

        # 1. ARRAY_AGG(DISTINCT x) FILTER (WHERE y > 0) from Spark -> DuckDB/Postgres/Trino
        #    Previously emitted invalid `FILTER(WHERE y > 0 AND NOT DISTINCT x IS NULL)`!
        q_distinct = "SELECT ARRAY_AGG(DISTINCT x) FILTER (WHERE y > 0) FROM arr_t"
        duck_distinct = sqlglot.transpile(q_distinct, read="spark", write="duckdb")[0]
        self.assertEqual(
            duck_distinct,
            "SELECT ARRAY_AGG(DISTINCT x) FILTER(WHERE y > 0 AND NOT x IS NULL) FROM arr_t",
        )
        self.assertEqual(self.dcon.execute(duck_distinct).fetchall(), [([1],)])

        # 2. ARRAY_AGG(x IGNORE NULLS) FILTER (WHERE y > 0) -> DuckDB must enforce IGNORE NULLS
        #    and merge into the single FILTER clause (no dropped IGNORE NULLS, no double FILTER!)
        for src_dialect in ("bigquery", "snowflake", "duckdb", "postgres"):
            with self.subTest(ignore_nulls_src=src_dialect):
                q_ign = "SELECT ARRAY_AGG(x IGNORE NULLS) FILTER (WHERE y > 0) FROM arr_t"
                duck_ign = sqlglot.transpile(q_ign, read=src_dialect, write="duckdb")[0]
                self.assertEqual(duck_ign.count("FILTER("), 1)
                self.assertIn("NOT x IS NULL", duck_ign)
                self.assertEqual(self.dcon.execute(duck_ign).fetchall(), [([1, 1],)])

        # 3. Programmatic Filter(this=IgnoreNulls(this=ArrayAgg(this=x))) -> single FILTER, no crash
        prog_tree = parse_one("SELECT 1 FROM arr_t")
        prog_agg = exp.Filter(
            this=exp.IgnoreNulls(this=exp.ArrayAgg(this=exp.column("x"))),
            expression=exp.Where(this=exp.column("y") > 0),
        )
        prog_tree.set("expressions", [prog_agg])
        prog_before = repr(prog_tree)
        duck_prog = prog_tree.sql("duckdb", copy=False)
        self.assertEqual(duck_prog.count("FILTER("), 1)
        self.assertEqual(repr(prog_tree), prog_before)
        self.assertEqual(self.dcon.execute(duck_prog).fetchall(), [([1, 1],)])

        # 4. copy=False double-call idempotency on ArrayAgg + Filter and WithinGroup
        t_filter = parse_one("SELECT ARRAY_AGG(x) FILTER (WHERE y > 0) FROM arr_t", read="spark")
        before_filter = repr(t_filter)
        first = t_filter.sql("duckdb", copy=False)
        second = t_filter.sql("duckdb", copy=False)
        self.assertEqual(first, second)
        self.assertEqual(
            first, "SELECT ARRAY_AGG(x) FILTER(WHERE y > 0 AND NOT x IS NULL) FROM arr_t"
        )
        self.assertEqual(repr(t_filter), before_filter)

        t_wg = parse_one(
            "SELECT ARRAY_AGG(x) WITHIN GROUP (ORDER BY y) FROM arr_t", read="snowflake"
        )
        before_wg = repr(t_wg)
        _ = t_wg.sql("duckdb", copy=False)
        self.assertEqual(repr(t_wg), before_wg)

        # 5. ARRAY_AGG(x IGNORE NULLS) WITHIN GROUP (ORDER BY y) (standalone & with FILTER)
        q_wg_ign = "SELECT ARRAY_AGG(x IGNORE NULLS) WITHIN GROUP (ORDER BY y) FROM arr_t"
        duck_wg_ign = sqlglot.transpile(q_wg_ign, read="postgres", write="duckdb")[0]
        self.assertEqual(
            duck_wg_ign,
            "SELECT ARRAY_AGG(x ORDER BY y) FILTER(WHERE x IS NOT NULL) FROM arr_t",
        )
        self.assertEqual(self.dcon.execute(duck_wg_ign).fetchall(), [([2, 1, 1],)])

        q_wg_ign_flt = (
            "SELECT ARRAY_AGG(x IGNORE NULLS) WITHIN GROUP (ORDER BY y) FILTER (WHERE y > 0) "
            "FROM arr_t"
        )
        duck_wg_ign_flt = sqlglot.transpile(q_wg_ign_flt, read="postgres", write="duckdb")[0]
        self.assertEqual(duck_wg_ign_flt.count("FILTER("), 1)
        self.assertIn("NOT x IS NULL", duck_wg_ign_flt)
        self.assertEqual(self.dcon.execute(duck_wg_ign_flt).fetchall(), [([1, 1],)])

    def test_bug5_sqlite_transform_create_case_insensitive_pk_and_immutability(self) -> None:
        # 1. Case-mismatched PRIMARY KEY (ID) vs column `id` must NOT raise KeyError: 'ID'
        sql_case = "CREATE TABLE t (id INT, PRIMARY KEY (ID))"
        sqlite_case = sqlglot.transpile(sql_case, read="postgres", write="sqlite")[0]
        self.assertEqual(sqlite_case, "CREATE TABLE t (id INTEGER PRIMARY KEY)")
        self.scon.execute(sqlite_case)

        # 2. Unknown PK column name must NOT raise KeyError
        sql_unknown = "CREATE TABLE t2 (id INT, PRIMARY KEY (missing_col))"
        self.assertIn(
            "PRIMARY KEY", sqlglot.transpile(sql_unknown, read="postgres", write="sqlite")[0]
        )

        # 3. Table-level PRIMARY KEY with options must NOT be stripped/inlined without its options
        pk_opts_tree = parse_one("CREATE TABLE t3 (id INT, PRIMARY KEY (id))", read="sqlite")
        pk_node = pk_opts_tree.find(exp.PrimaryKey)
        assert pk_node is not None
        pk_node.set("options", [exp.var("ON CONFLICT REPLACE")])
        sqlite_conflict = pk_opts_tree.sql("sqlite", copy=False)
        self.assertIn("PRIMARY KEY (id)", sqlite_conflict)
        self.assertIn("ON CONFLICT REPLACE", sqlite_conflict)

        # 4. copy=False immutability on SQLite CREATE TABLE primary key inlining
        tree = parse_one("CREATE TABLE t4 (id INT, PRIMARY KEY (id))", read="postgres")
        before = repr(tree)
        self.assertEqual(tree.sql("sqlite", copy=False), "CREATE TABLE t4 (id INTEGER PRIMARY KEY)")
        self.assertEqual(repr(tree), before)
        self.assertEqual(tree.sql("postgres"), "CREATE TABLE t4 (id INT, PRIMARY KEY (id))")


if __name__ == "__main__":
    unittest.main()
