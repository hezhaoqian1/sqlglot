import unittest

import duckdb

import sqlglot
from sqlglot import exp


class TestArrDt2bArrayDistinctContains(unittest.TestCase):
    def setUp(self) -> None:
        self.duck = duckdb.connect(":memory:")

    def tearDown(self) -> None:
        self.duck.close()

    def test_array_distinct_preserves_null_for_spark_presto_snowflake_and_duckdb(self) -> None:
        # Spark / Databricks / Presto / Trino -> Snowflake must NOT wrap in ARRAY_COMPACT!
        for read, sql in (
            ("spark", "SELECT ARRAY_DISTINCT(ARRAY(1, NULL, 1, 2))"),
            ("databricks", "SELECT ARRAY_DISTINCT(ARRAY(1, NULL, 1, 2))"),
            ("presto", "SELECT ARRAY_DISTINCT(ARRAY[1, NULL, 1, 2])"),
            ("trino", "SELECT ARRAY_DISTINCT(ARRAY[1, NULL, 1, 2])"),
        ):
            with self.subTest(read=read, write="snowflake"):
                self.assertEqual(
                    sqlglot.transpile(sql, read=read, write="snowflake")[0],
                    "SELECT ARRAY_DISTINCT([1, NULL, 1, 2])",
                )

        # DuckDB LIST_DISTINCT explicitly drops NULLs (check_null=False) -> Snowflake STILL compacts
        self.assertEqual(
            sqlglot.transpile(
                "SELECT LIST_DISTINCT([1, NULL, 1, 2])", read="duckdb", write="snowflake"
            )[0],
            "SELECT ARRAY_DISTINCT(ARRAY_COMPACT([1, NULL, 1, 2]))",
        )

        # Spark / Presto -> DuckDB preserves a single NULL element (verified live in DuckDB 2.0.1!)
        for read, sql in (
            ("spark", "SELECT ARRAY_DISTINCT(ARRAY(1, NULL, 1, 2))"),
            ("presto", "SELECT ARRAY_DISTINCT(ARRAY[1, NULL, 1, 2])"),
        ):
            out = sqlglot.transpile(sql, read=read, write="duckdb")[0]
            with self.subTest(read=read, write="duckdb", out=out):
                self.assertEqual(self.duck.execute(out).fetchall(), [([1, 2, None],)])

        # Without NULLs, Spark / Presto -> DuckDB returns no extra NULL
        out_no_null = sqlglot.transpile(
            "SELECT ARRAY_DISTINCT(ARRAY(1, 2, 1))", read="spark", write="duckdb"
        )[0]
        self.assertEqual(self.duck.execute(out_no_null).fetchall(), [([1, 2],)])

        # NULL array itself still returns NULL
        out_null_arr = sqlglot.transpile(
            "SELECT ARRAY_DISTINCT(CAST(NULL AS ARRAY<INT>))", read="spark", write="duckdb"
        )[0]
        self.assertEqual(self.duck.execute(out_null_arr).fetchall(), [(None,)])

        # copy=False immutability on BOTH DuckDB and Snowflake ArrayDistinct
        expr_spark = sqlglot.parse_one("SELECT ARRAY_DISTINCT(col) FROM t", read="spark")
        ad = expr_spark.find(exp.ArrayDistinct)
        assert ad is not None
        ad_arg = ad.this
        self.assertEqual(expr_spark.sql("duckdb", copy=False), expr_spark.sql("duckdb", copy=False))
        self.assertIs(ad_arg.parent, ad)

        expr_duck = sqlglot.parse_one("SELECT LIST_DISTINCT(col) FROM t", read="duckdb")
        ad_d = expr_duck.find(exp.ArrayDistinct)
        assert ad_d is not None
        ad_d_arg = ad_d.this
        self.assertEqual(
            expr_duck.sql("snowflake", copy=False), expr_duck.sql("snowflake", copy=False)
        )
        self.assertIs(ad_d_arg.parent, ad_d)

    def test_postgres_array_contains_precedence_null_array_and_copy_false(self) -> None:
        # 1. Precedence: a OR b / NOT a / BETWEEN / IN must be parenthesized before IS NULL and = ANY
        self.assertEqual(
            sqlglot.transpile(
                "SELECT LIST_CONTAINS([TRUE, FALSE], a OR b)", read="duckdb", write="postgres"
            )[0],
            "SELECT CASE WHEN (a OR b) IS NULL THEN NULL"
            " ELSE COALESCE((a OR b) = ANY(ARRAY[TRUE, FALSE]), FALSE) END",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT LIST_CONTAINS([TRUE, FALSE], NOT a)", read="duckdb", write="postgres"
            )[0],
            "SELECT CASE WHEN (NOT a) IS NULL THEN NULL"
            " ELSE COALESCE((NOT a) = ANY(ARRAY[TRUE, FALSE]), FALSE) END",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT LIST_CONTAINS([TRUE, FALSE], x BETWEEN 1 AND 2)",
                read="duckdb",
                write="postgres",
            )[0],
            "SELECT CASE WHEN (x BETWEEN 1 AND 2) IS NULL THEN NULL"
            " ELSE COALESCE((x BETWEEN 1 AND 2) = ANY(ARRAY[TRUE, FALSE]), FALSE) END",
        )

        # Live DuckDB execution of generated Postgres-style CASE expression (checking precedence!)
        self.duck.execute("CREATE TABLE pt (id INT, a BOOLEAN, b BOOLEAN)")
        self.duck.executemany(
            "INSERT INTO pt VALUES (?, ?, ?)",
            [(1, True, False), (2, False, False), (3, None, False), (4, True, None)],
        )
        pg_or_sql = sqlglot.transpile(
            "SELECT id, LIST_CONTAINS([TRUE, FALSE], a OR b) FROM pt ORDER BY id",
            read="duckdb",
            write="postgres",
        )[0].replace("ARRAY[TRUE, FALSE]", "[TRUE, FALSE]")
        self.assertEqual(
            self.duck.execute(pg_or_sql).fetchall(),
            [(1, True), (2, True), (3, None), (4, True)],
        )
        pg_not_sql = sqlglot.transpile(
            "SELECT id, LIST_CONTAINS([TRUE, FALSE], NOT a) FROM pt ORDER BY id",
            read="duckdb",
            write="postgres",
        )[0].replace("ARRAY[TRUE, FALSE]", "[TRUE, FALSE]")
        self.assertEqual(
            self.duck.execute(pg_not_sql).fetchall(),
            [(1, True), (2, True), (3, None), (4, True)],
        )

        # 2. NULL array / dynamic column array must return NULL (NOT FALSE!)
        self.assertEqual(
            sqlglot.transpile("SELECT ARRAY_CONTAINS(NULL, 1)", read="duckdb", write="postgres")[0],
            "SELECT CASE WHEN NULL IS NULL OR 1 IS NULL THEN NULL"
            " ELSE COALESCE(1 = ANY(NULL), FALSE) END",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT ARRAY_CONTAINS(arr, 1) FROM t", read="duckdb", write="postgres"
            )[0],
            "SELECT CASE WHEN arr IS NULL OR 1 IS NULL THEN NULL"
            " ELSE COALESCE(1 = ANY(arr), FALSE) END FROM t",
        )
        # Live DuckDB check for NULL array -> NULL (not FALSE)
        pg_null_arr = sqlglot.transpile(
            "SELECT ARRAY_CONTAINS(CAST(NULL AS INT[]), 1)", read="duckdb", write="postgres"
        )[0]
        self.assertEqual(self.duck.execute(pg_null_arr).fetchall(), [(None,)])

        # Literal array keeps exact existing pin without redundant ARRAY[...] IS NULL
        self.assertEqual(
            sqlglot.transpile(
                "SELECT LIST_CONTAINS([1, 2, NULL], 1)", read="duckdb", write="postgres"
            )[0],
            "SELECT CASE WHEN 1 IS NULL THEN NULL"
            " ELSE COALESCE(1 = ANY(ARRAY[1, 2, NULL]), FALSE) END",
        )

        # 3. Malformed AST guard & copy=False immutability
        self.assertEqual(exp.ArrayContains().sql("postgres"), "ARRAY_CONTAINS()")
        expr = sqlglot.parse_one("SELECT LIST_CONTAINS(arr, a OR b) FROM t", read="duckdb")
        ac = expr.find(exp.ArrayContains)
        assert ac is not None
        orig_arr, orig_val = ac.this, ac.expression
        s1 = expr.sql("postgres", copy=False)
        s2 = expr.sql("postgres", copy=False)
        self.assertEqual(s1, s2)
        self.assertIs(orig_arr.parent, ac)
        self.assertIs(orig_val.parent, ac)


if __name__ == "__main__":
    unittest.main()
