from __future__ import annotations

import sqlite3
import unittest

import duckdb

import sqlglot
from sqlglot import exp, transforms


class TestRegressionsTR1SilentWrongResults(unittest.TestCase):
    def setUp(self) -> None:
        self.duck = duckdb.connect()
        self.sqlite = sqlite3.connect(":memory:")

    def tearDown(self) -> None:
        self.duck.close()
        self.sqlite.close()

    def test_1_epoch_cast_to_ts_preserves_epoch_column(self) -> None:
        # Column named `epoch` must NOT be replaced with '1970-01-01 00:00:00'
        for q, expected in (
            (
                "SELECT CAST(epoch AS TIMESTAMP) FROM events",
                "SELECT CAST(epoch AS TIMESTAMP) FROM events",
            ),
            (
                "SELECT CAST(e.epoch AS DATE) FROM events AS e",
                "SELECT CAST(e.epoch AS DATE) FROM events AS e",
            ),
            (
                "SELECT TRY_CAST(epoch AS TIMESTAMP) FROM events",
                "SELECT TRY_CAST(epoch AS TIMESTAMP) FROM events",
            ),
            # String literal 'epoch' still transforms to '1970-01-01 00:00:00'
            (
                "SELECT CAST('epoch' AS TIMESTAMP)",
                "SELECT CAST('1970-01-01 00:00:00' AS TIMESTAMP)",
            ),
        ):
            with self.subTest(q=q):
                self.assertEqual(sqlglot.transpile(q, read="postgres", write="trino")[0], expected)

        # copy=False AST non-mutation check
        tree = sqlglot.parse_one("SELECT CAST('epoch' AS TIMESTAMP)", read="postgres")
        before = repr(tree)
        self.assertEqual(
            tree.sql("trino", copy=False), "SELECT CAST('1970-01-01 00:00:00' AS TIMESTAMP)"
        )
        self.assertEqual(repr(tree), before)

    def test_2_any_to_exists_avoids_lambda_variable_capture(self) -> None:
        # Column named `x` previously collided with hardcoded lambda arg `x` -> `x -> x = x`!
        self.assertEqual(
            sqlglot.transpile(
                "SELECT * FROM tbl WHERE x = ANY(tbl.arr)", read="postgres", write="spark"
            )[0],
            "SELECT * FROM tbl WHERE EXISTS(tbl.arr, x_2 -> x = x_2)",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT * FROM tbl WHERE X > ANY(tbl.arr)", read="postgres", write="spark"
            )[0],
            "SELECT * FROM tbl WHERE EXISTS(tbl.arr, x_2 -> X > x_2)",
        )
        # When `x` is not referenced on the other side, keeps canonical `x`
        self.assertEqual(
            sqlglot.transpile(
                "SELECT * FROM tbl WHERE 5 > ANY(tbl.x)", read="postgres", write="spark"
            )[0],
            "SELECT * FROM tbl WHERE EXISTS(tbl.x, x -> 5 > x)",
        )
        # Table/struct qualifier `x.y` must also avoid shadowing by lambda arg `x`
        self.assertEqual(
            sqlglot.transpile(
                "SELECT * FROM tbl AS x WHERE x.y = ANY(x.arr)", read="postgres", write="spark"
            )[0],
            "SELECT * FROM tbl AS x WHERE EXISTS(x.arr, x_2 -> x.y = x_2)",
        )

        # ANY(VALUES ...) and empty exp.Any(this=None) must not produce invalid EXISTS() or crash
        self.assertEqual(
            sqlglot.transpile(
                "SELECT * FROM tbl WHERE 5 = ANY(VALUES (1), (2))", read="postgres", write="spark"
            )[0],
            "SELECT * FROM tbl WHERE 5 = ANY (VALUES (1), (2))",
        )
        empty_any_select = exp.select("*").from_("tbl").where(exp.column("a").eq(exp.Any()))
        self.assertIs(transforms.any_to_exists(empty_any_select), empty_any_select)

        # Live DuckDB parity: Spark -> DuckDB LIST_BOOL_OR/EXISTS equivalent
        self.duck.execute(
            "CREATE TEMP TABLE tbl (x INT, arr INT[]); "
            "INSERT INTO tbl VALUES (5, [1, 2, 3]), (5, [1, 5, 3]), (10, [20, 30])"
        )
        for pg_sql, expected in (
            ("SELECT x FROM tbl WHERE x = ANY(tbl.arr)", [(5,)]),
            ("SELECT x FROM tbl WHERE x > ANY(tbl.arr)", [(5,), (5,)]),
        ):
            with self.subTest(pg_sql=pg_sql):
                spark_sql = sqlglot.transpile(pg_sql, read="postgres", write="spark")[0]
                self.assertNotIn("x -> x", spark_sql)
                duck_orig = self.duck.execute(pg_sql).fetchall()
                duck_rt = self.duck.execute(
                    sqlglot.transpile(spark_sql, read="spark", write="duckdb")[0]
                ).fetchall()
                self.assertEqual(duck_orig, expected)
                self.assertEqual(duck_rt, expected)

    def test_3_percentiles_within_group_empty_order_and_copy_false(self) -> None:
        # Empty Order in WithinGroup must not crash or steal Ordered from PercentileCont subquery
        wg = exp.WithinGroup(
            this=exp.PercentileCont(
                this=exp.Subquery(this=sqlglot.parse_one("SELECT q FROM t ORDER BY id LIMIT 1"))
            ),
            expression=exp.Order(expressions=[]),
        )
        self.assertIs(transforms.remove_within_group_for_percentiles(wg), wg)

        # copy=False non-mutation on both add_within_group and remove_within_group
        spark_tree = sqlglot.parse_one("SELECT PERCENTILE_CONT(x, 0.5) FROM t", read="spark")
        before = repr(spark_tree)
        out1 = spark_tree.sql("postgres", copy=False)
        out2 = spark_tree.sql("postgres", copy=False)
        self.assertEqual(out1, "SELECT PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY x) FROM t")
        self.assertEqual(out2, out1)
        self.assertEqual(repr(spark_tree), before)

        pg_tree = sqlglot.parse_one(
            "SELECT PERCENTILE_CONT(0.25) WITHIN GROUP (ORDER BY x) FROM t", read="postgres"
        )
        before_pg = repr(pg_tree)
        self.assertEqual(
            pg_tree.sql("presto", copy=False), "SELECT APPROX_PERCENTILE(x, 0.25) FROM t"
        )
        self.assertEqual(
            pg_tree.sql("presto", copy=False), "SELECT APPROX_PERCENTILE(x, 0.25) FROM t"
        )
        self.assertEqual(repr(pg_tree), before_pg)

    def test_4_unqualify_unnest_recursive_cte_ctas_and_preprocess_isolation(self) -> None:
        # unqualify_unnest must not strip `u.` inside unrelated subqueries
        q = (
            "SELECT u.x, (SELECT u.id FROM real_tbl AS u JOIN other_tbl AS o ON u.id = o.id) "
            "FROM UNNEST(ARRAY[1, 2]) AS u(x)"
        )
        bq = sqlglot.transpile(q, read="trino", write="bigquery")[0]
        self.assertIn("SELECT u.id FROM real_tbl AS u JOIN other_tbl AS o ON u.id = o.id", bq)

        # add_recursive_cte_column_names skips SELECT * and avoids _c_0 collisions
        rec_star = sqlglot.transpile(
            "WITH RECURSIVE r AS (SELECT * FROM base_tbl UNION ALL SELECT * FROM r WHERE FALSE) SELECT * FROM r",
            read="postgres",
            write="presto",
        )[0]
        self.assertNotIn('r("*")', rec_star)

        rec_collide = sqlglot.transpile(
            "WITH RECURSIVE r AS (SELECT a + b, x AS _c_0 FROM t UNION ALL SELECT 1, 2 FROM r WHERE FALSE) SELECT * FROM r",
            read="postgres",
            write="presto",
        )[0]
        self.assertIn("r(_c_1, _c_0)", rec_collide)

        # ctas_with_tmp_tables_to_create_tmp_view preserves OR REPLACE and IF NOT EXISTS
        self.assertEqual(
            sqlglot.transpile(
                "CREATE OR REPLACE TEMPORARY TABLE t AS SELECT 1 AS a",
                read="snowflake",
                write="spark",
            )[0],
            "CREATE OR REPLACE TEMPORARY VIEW t AS SELECT 1 AS a",
        )
        self.assertEqual(
            sqlglot.transpile(
                "CREATE TEMPORARY TABLE IF NOT EXISTS t AS SELECT 1 AS a",
                read="snowflake",
                write="hive",
            )[0],
            "CREATE TEMPORARY VIEW IF NOT EXISTS t AS SELECT 1 AS a",
        )

        # preprocess() isolates UnsupportedError so later transforms (any_to_exists) still execute
        out = sqlglot.transpile(
            "SELECT * FROM t CROSS JOIN UNNEST(t.arr) WHERE 5 > ANY(t.arr2)",
            read="postgres",
            write="spark",
        )[0]
        self.assertIn("EXISTS(t.arr2, x -> 5 > x)", out)

    def test_5_oracle_concat_coalesce_and_concatws_copy_false(self) -> None:
        # Oracle CONCAT('a', NULL) returns 'a', not NULL, across DuckDB, SQLite, Postgres, BigQuery, Snowflake, MySQL
        for target in ("duckdb", "sqlite", "postgres", "bigquery", "snowflake", "mysql"):
            with self.subTest(target=target):
                out = sqlglot.transpile("SELECT CONCAT('a', NULL)", read="oracle", write=target)[0]
                if target == "duckdb":
                    self.assertEqual(self.duck.execute(out).fetchone()[0], "a", out)
                elif target == "sqlite":
                    self.assertEqual(self.sqlite.execute(out).fetchone()[0], "a", out)
                elif target in ("bigquery", "snowflake", "mysql"):
                    self.assertIn("COALESCE(NULL, '')", out)
                else:
                    self.assertEqual(out, "SELECT CONCAT('a', NULL)")

        # Generator.concatws_sql must NOT mutate expression.args["coalesce"] under copy=False
        tree = sqlglot.parse_one("SELECT CONCAT_WS(',', a, b)", read="bigquery")
        tree.expressions[0].set("coalesce", False)
        before = repr(tree)
        out1 = tree.sql("duckdb", copy=False)
        out2 = tree.sql("duckdb", copy=False)
        self.assertIn("CASE WHEN", out1)
        self.assertEqual(out2, out1)
        self.assertEqual(repr(tree), before)
        # Empty ConcatWs(coalesce=False) must not crash in DuckDB or base Generator
        self.assertEqual(exp.ConcatWs(expressions=[], coalesce=False).sql("duckdb"), "CONCAT_WS()")
        self.assertEqual(
            exp.ConcatWs(expressions=[], coalesce=False).sql("postgres"), "CONCAT_WS()"
        )


if __name__ == "__main__":
    unittest.main()
