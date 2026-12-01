from __future__ import annotations

import sqlite3
import unittest

import duckdb

import sqlglot
from sqlglot import transforms
from sqlglot.optimizer.annotate_types import annotate_types
from sqlglot.optimizer.canonicalize import canonicalize


class TestRegressionsTR5CtesPartitionsBools(unittest.TestCase):
    def setUp(self) -> None:
        self.duck = duckdb.connect()
        self.sqlite = sqlite3.connect(":memory:")

    def tearDown(self) -> None:
        self.duck.close()
        self.sqlite.close()

    def test_1_partitioned_by_order_constraints_transforms_and_ctas(self) -> None:
        # 1. Preserve PARTITIONED BY (p2, p1) directory order from both Spark and Presto (previously scrambled to p1, p2)
        for src_sql, src_dialect in (
            ("CREATE TABLE t (a INT, p1 STRING, p2 STRING) PARTITIONED BY (p2, p1)", "spark"),
            (
                "CREATE TABLE t (a INT, p1 VARCHAR, p2 VARCHAR) WITH (PARTITIONED_BY=ARRAY['p2', 'p1'])",
                "presto",
            ),
        ):
            with self.subTest(src_dialect=src_dialect):
                self.assertEqual(
                    sqlglot.transpile(src_sql, read=src_dialect, write="hive")[0],
                    "CREATE TABLE t (a INT) PARTITIONED BY (p2 STRING, p1 STRING)",
                )

        # 2. Table-level CONSTRAINT sharing a partition column name must NOT be moved into PARTITIONED BY
        hive_constraint = sqlglot.transpile(
            "CREATE TABLE t (id INT, p1 STRING, CONSTRAINT p1 PRIMARY KEY (id)) PARTITIONED BY (p1)",
            read="spark",
            write="hive",
        )[0]
        self.assertIn("CONSTRAINT p1 PRIMARY KEY (id)", hive_constraint)
        self.assertIn("PARTITIONED BY (p1 STRING)", hive_constraint)

        # 3. Iceberg/Spark partition transforms must NOT be wiped to `PARTITIONED BY ()`
        hive_iceberg = sqlglot.transpile(
            "CREATE TABLE t (id INT, ts TIMESTAMP) USING ICEBERG PARTITIONED BY (MONTHS(ts))",
            read="spark",
            write="hive",
        )[0]
        self.assertIn("PARTITIONED BY (MONTHS(ts))", hive_iceberg)
        self.assertNotIn("PARTITIONED BY ()", hive_iceberg)

        # 4. move_partitioned_by_to_schema_columns must NOT corrupt exp.Table on CTAS
        ctas_ast = sqlglot.parse_one(
            "CREATE TABLE t PARTITIONED BY (p INT) AS SELECT 1 AS a, 2 AS p",
            read="hive",
        )
        before_ctas = repr(ctas_ast)
        ctas_spark = ctas_ast.sql("spark", copy=False)
        self.assertEqual(repr(ctas_ast), before_ctas)
        self.assertIn("CREATE TABLE t", ctas_spark)
        self.assertIn("PARTITIONED BY (p INT)", ctas_spark)

        # 5. move_partitioned_by_to_schema_columns must NOT duplicate columns already in schema
        dup_spark = sqlglot.transpile(
            "CREATE TABLE t (a INT, p INT) PARTITIONED BY (p INT)",
            read="hive",
            write="spark",
        )[0]
        self.assertEqual(dup_spark, "CREATE TABLE t (a INT, p INT) PARTITIONED BY (p)")

        # 6. copy=False non-mutation on both partition transforms
        for sql_in, read_d, write_d in (
            (
                "CREATE TABLE t (a INT, p1 STRING, p2 STRING) PARTITIONED BY (p2, p1)",
                "spark",
                "hive",
            ),
            ("CREATE TABLE t (a INT) PARTITIONED BY (p INT)", "hive", "spark"),
        ):
            with self.subTest(sql_in=sql_in):
                tree = sqlglot.parse_one(sql_in, read=read_d)
                before = repr(tree)
                out1 = tree.sql(write_d, copy=False)
                out2 = tree.sql(write_d, copy=False)
                self.assertEqual(out2, out1)
                self.assertEqual(repr(tree), before)

    def test_2_move_ctes_to_top_level_collisions_hive_setops_and_tsql_double_with(self) -> None:
        setup = (
            "CREATE TABLE a_2 (x INT); INSERT INTO a_2 VALUES (999); "
            "CREATE TABLE base_a (x INT); INSERT INTO base_a VALUES (999);"
        )
        self.duck.execute(setup)
        self.sqlite.executescript(setup)

        # 1. Duplicate CTE names, sibling `<alias>_2` collisions, and outer base-table shadowing
        for q, expected in (
            (
                "SELECT s1.x, s2.x FROM (WITH a AS (SELECT 1 AS x) SELECT a.x FROM a) AS s1 "
                "JOIN (WITH a AS (SELECT 2 AS x) SELECT a.x FROM a) AS s2 ON 1 = 1",
                [(1, 2)],
            ),
            # Sibling CTE named `a_2` must NOT be clobbered when renaming colliding `a`
            (
                "WITH a AS (SELECT 1 AS x) "
                "SELECT * FROM ("
                "  WITH a AS (SELECT 2 AS x), a_2 AS (SELECT 3 AS x) "
                "  SELECT a.x AS x1, a_2.x AS x2 FROM a JOIN a_2 ON 1 = 1"
                ") AS s",
                [(2, 3)],
            ),
            # Base table `a_2` must NOT be hijacked by synthetic rename of colliding `a`
            (
                "WITH a AS (SELECT 1 AS x) "
                "SELECT * FROM ("
                "  WITH a AS (SELECT 2 AS x) "
                "  SELECT a.x AS x1, a_2.x AS x2 FROM a JOIN a_2 ON 1 = 1"
                ") AS s",
                [(2, 999)],
            ),
            # Hoisting inner CTE `base_a` must NOT hijack outer base table `base_a`
            (
                "SELECT base_a.x AS orig_x, s.x AS cte_x FROM base_a "
                "JOIN (WITH base_a AS (SELECT 1 AS x) SELECT x FROM base_a) AS s ON 1 = 1",
                [(999, 1)],
            ),
            # Inner CTE `a` shadows outer `a` while reading outer `a` in its own definition
            (
                "WITH a AS (SELECT 1 AS x) "
                "SELECT * FROM (WITH a AS (SELECT x + 10 AS x FROM a) SELECT a.x FROM a) AS s",
                [(11,)],
            ),
            # Nested shadowing CTE inside outer CTE `a`
            (
                "WITH a AS (WITH a AS (SELECT 1 AS x) SELECT x + 1 AS x FROM a) SELECT * FROM a",
                [(2,)],
            ),
            # Chained CTE `b` referencing colliding CTE `a` inside same inner WITH
            (
                "WITH a AS (SELECT 1 AS x) "
                "SELECT * FROM (WITH a AS (SELECT 10 AS x), b AS (SELECT a.x + 5 AS y FROM a) SELECT y FROM b) AS s",
                [(15,)],
            ),
            # Recursive colliding CTE must self-reference its renamed CTE name
            (
                "WITH a AS (SELECT 100 AS x) "
                "SELECT * FROM ("
                "  WITH RECURSIVE a AS (SELECT 1 AS x UNION ALL SELECT x + 1 FROM a WHERE x < 3) "
                "  SELECT x FROM a"
                ") AS s ORDER BY x",
                [(1,), (2,), (3,)],
            ),
        ):
            with self.subTest(q=q):
                rw = transforms.move_ctes_to_top_level(sqlglot.parse_one(q, read="postgres").copy())
                duck_res = self.duck.execute(rw.sql("duckdb")).fetchall()
                sqlite_res = self.sqlite.execute(rw.sql("sqlite")).fetchall()
                self.assertEqual(duck_res, expected, rw.sql("duckdb"))
                self.assertEqual(sqlite_res, expected, rw.sql("sqlite"))

        # 2. Direct call on Select inside an outer CTE must NOT crash with ValueError
        nested_in_cte = sqlglot.parse_one(
            "WITH outer_c AS ("
            "  SELECT * FROM (WITH x AS (SELECT 1) SELECT * FROM x) AS s1 "
            "  JOIN (WITH y AS (SELECT 2) SELECT * FROM y) AS s2 ON 1 = 1"
            ") SELECT * FROM outer_c",
            read="postgres",
        )
        inner_select = nested_in_cte.args["with_"].expressions[0].this
        hoisted = transforms.move_ctes_to_top_level(inner_select)
        self.assertEqual([c.alias for c in hoisted.args["with_"].expressions], ["x", "y"])

        # 3. Hive must hoist nested CTEs inside UNION / INTERSECT / EXCEPT (SetOperation was dead)
        for set_op in ("UNION ALL", "UNION", "INTERSECT", "EXCEPT"):
            with self.subTest(set_op=set_op):
                hive_q = sqlglot.transpile(
                    f"SELECT * FROM (WITH a AS (SELECT 1 AS x) SELECT * FROM a) AS s {set_op} SELECT 2 AS x",
                    read="postgres",
                    write="hive",
                )[0]
                self.assertTrue(hive_q.startswith("WITH a AS (SELECT 1 AS x)"), hive_q)
                self.assertEqual(hive_q.count("WITH "), 1, hive_q)

        # 4. T-SQL UNION ALL + GENERATE_DATE_ARRAY must emit a single top-level WITH (no double WITH)
        for q_tsql in (
            "WITH a AS (SELECT CAST('2020-01-01' AS DATE) AS d) "
            "SELECT d FROM a UNION ALL "
            "SELECT * FROM UNNEST(GENERATE_DATE_ARRAY(DATE '2020-01-02', DATE '2020-01-03', INTERVAL 1 DAY))",
            "WITH a AS (SELECT CAST('2020-01-01' AS DATE) AS d) "
            "SELECT d FROM a UNION ALL "
            "SELECT * FROM UNNEST(GENERATE_DATE_ARRAY(DATE '2020-01-02', DATE '2020-01-03', INTERVAL 1 DAY)) LIMIT 2",
        ):
            with self.subTest(q_tsql=q_tsql):
                out = sqlglot.transpile(q_tsql, read="bigquery", write="tsql")[0]
                self.assertTrue(out.startswith("WITH "), out)
                self.assertEqual(out.count("WITH "), 1, out)

    def test_3_ensure_bools_parens_join_on_and_qualify(self) -> None:
        # Parenthesized predicates, JOIN ON, and QUALIFY must become explicit `<> 0` in T-SQL
        for q, expected in (
            (
                "SELECT * FROM t WHERE (flag) AND ((active))",
                "SELECT * FROM t WHERE (flag <> 0) AND ((active <> 0))",
            ),
            (
                "SELECT * FROM t WHERE NOT (flag)",
                "SELECT * FROM t WHERE NOT (flag <> 0)",
            ),
            (
                "SELECT CASE WHEN (flag) THEN 1 ELSE 0 END FROM t",
                "SELECT CASE WHEN (flag <> 0) THEN 1 ELSE 0 END FROM t",
            ),
            (
                "SELECT * FROM t JOIN u ON t.flag WHERE t.id = 1",
                "SELECT * FROM t JOIN u ON t.flag <> 0 WHERE t.id = 1",
            ),
            (
                "SELECT * FROM t JOIN u ON (t.flag) WHERE t.id = 1",
                "SELECT * FROM t JOIN u ON (t.flag <> 0) WHERE t.id = 1",
            ),
            (
                "SELECT a FROM t QUALIFY flag",
                "SELECT a FROM (SELECT a AS a, flag AS flag FROM t) AS _t WHERE flag <> 0",
            ),
            (
                "SELECT a FROM t QUALIFY (flag)",
                "SELECT a FROM (SELECT a AS a, flag AS flag FROM t) AS _t WHERE (flag <> 0)",
            ),
        ):
            with self.subTest(q=q):
                self.assertEqual(sqlglot.transpile(q, read="duckdb", write="tsql")[0], expected)

        # Scalar subquery `(SELECT 1)` must NOT be unwrapped by `_unwrap_parens`
        subq_out = sqlglot.transpile(
            "SELECT * FROM t WHERE (SELECT 1)", read="duckdb", write="tsql"
        )[0]
        self.assertEqual(subq_out, "SELECT * FROM t WHERE (SELECT 1)")

        # Optimizer canonicalize also handles JOIN ON and parenthesized integer predicates (once annotated)
        canon = canonicalize(
            annotate_types(sqlglot.parse_one("SELECT * FROM t JOIN u ON 1 WHERE (1)"))
        )
        self.assertEqual(canon.sql(), "SELECT * FROM t JOIN u ON 1 <> 0 WHERE (1 <> 0)")


if __name__ == "__main__":
    unittest.main()
