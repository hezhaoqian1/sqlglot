import unittest

import duckdb

import sqlglot
from sqlglot import exp


class TestArrDt2aArraySliceLastDay(unittest.TestCase):
    def setUp(self) -> None:
        self.duck = duckdb.connect(":memory:")

    def tearDown(self) -> None:
        self.duck.close()

    def test_clickhouse_array_slice_is_length_and_live_duckdb_parity(self) -> None:
        # ClickHouse arraySlice(arr, offset, length) is 1-based + length -> DuckDB (1-based inclusive)
        out_duck = sqlglot.transpile(
            "SELECT arraySlice([10, 20, 30, 40], 2, 2)",
            read="clickhouse",
            write="duckdb",
        )[0]
        self.assertEqual(out_duck, "SELECT ARRAY_SLICE([10, 20, 30, 40], 2, 3)")
        self.assertEqual(self.duck.execute(out_duck).fetchall(), [([20, 30],)])

        # ClickHouse -> Spark / Presto stays 1-based + length
        self.assertEqual(
            sqlglot.transpile("SELECT arraySlice(x, 2, 3)", read="clickhouse", write="spark")[0],
            "SELECT SLICE(x, 2, 3)",
        )
        # ClickHouse 2-arg arraySlice(x, 1) stays unchanged
        self.assertEqual(
            sqlglot.transpile("SELECT arraySlice(x, 1)", read="clickhouse", write="clickhouse")[0],
            "SELECT arraySlice(x, 1)",
        )

    def test_to_clickhouse_array_slice_from_snowflake_bigquery_duckdb(self) -> None:
        # Snowflake (0-based, exclusive end): [10,20,30,40][1:3] = [20, 30] -> CH offset 2, len 2
        self.assertEqual(
            sqlglot.transpile(
                "SELECT ARRAY_SLICE([10, 20, 30, 40], 1, 3)",
                read="snowflake",
                write="clickhouse",
            )[0],
            "SELECT arraySlice([10, 20, 30, 40], 2, 2)",
        )
        # BigQuery (0-based, inclusive end): [10,20,30,40][1..2] = [20, 30] -> CH offset 2, len 2
        self.assertEqual(
            sqlglot.transpile(
                "SELECT ARRAY_SLICE([10, 20, 30, 40], 1, 2)",
                read="bigquery",
                write="clickhouse",
            )[0],
            "SELECT arraySlice([10, 20, 30, 40], 2, 2)",
        )
        # DuckDB (1-based, inclusive end): [10,20,30,40][2..3] = [20, 30] -> CH offset 2, len 2
        self.assertEqual(
            sqlglot.transpile(
                "SELECT ARRAY_SLICE([10, 20, 30, 40], 2, 3)",
                read="duckdb",
                write="clickhouse",
            )[0],
            "SELECT arraySlice([10, 20, 30, 40], 2, 2)",
        )
        # DuckDB 0-start clamped to 1: [10,20,30,40][0..2] = [10, 20] -> CH offset 1, len 2
        self.assertEqual(
            sqlglot.transpile(
                "SELECT ARRAY_SLICE([10, 20, 30, 40], 0, 2)",
                read="duckdb",
                write="clickhouse",
            )[0],
            "SELECT arraySlice([10, 20, 30, 40], 1, 2)",
        )
        # ClickHouse round-trip & unmarked base ARRAY_SLICE stay unchanged
        self.assertEqual(
            sqlglot.transpile("SELECT arraySlice(x, 2, 3)", read="clickhouse", write="clickhouse")[
                0
            ],
            "SELECT arraySlice(x, 2, 3)",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT ARRAY_SLICE(x, 1, 3)", read="", write="clickhouse")[0],
            "SELECT arraySlice(x, 1, 3)",
        )

    def test_to_bigquery_array_slice_from_duckdb_spark_presto_clickhouse(self) -> None:
        # DuckDB (1-based inclusive) -> BigQuery (0-based inclusive)
        self.assertEqual(
            sqlglot.transpile(
                "SELECT ARRAY_SLICE([10, 20, 30, 40], 1, 2)", read="duckdb", write="bigquery"
            )[0],
            "SELECT ARRAY_SLICE([10, 20, 30, 40], 0, 1)",
        )
        # DuckDB end = 0 returns empty [] (must NOT emit -1 which selects full array in BigQuery!)
        self.assertEqual(
            sqlglot.transpile(
                "SELECT ARRAY_SLICE([10, 20, 30, 40], 1, 0)", read="duckdb", write="bigquery"
            )[0],
            "SELECT ARRAY_SLICE([10, 20, 30, 40], 1, 0)",
        )
        # DuckDB negative offsets match BigQuery negative offsets
        self.assertEqual(
            sqlglot.transpile(
                "SELECT ARRAY_SLICE([10, 20, 30, 40], -2, -1)", read="duckdb", write="bigquery"
            )[0],
            "SELECT ARRAY_SLICE([10, 20, 30, 40], -2, -1)",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT ARRAY_SLICE([10, 20, 30, 40], 2, -1)", read="duckdb", write="bigquery"
            )[0],
            "SELECT ARRAY_SLICE([10, 20, 30, 40], 1, -1)",
        )
        # Spark / Presto / ClickHouse (1-based length) -> BigQuery (0-based inclusive)
        for read, sql in (
            ("spark", "SELECT SLICE(ARRAY(10, 20, 30, 40), 2, 2)"),
            ("presto", "SELECT SLICE(ARRAY[10, 20, 30, 40], 2, 2)"),
            ("clickhouse", "SELECT arraySlice([10, 20, 30, 40], 2, 2)"),
        ):
            with self.subTest(read=read, write="bigquery"):
                self.assertEqual(
                    sqlglot.transpile(sql, read=read, write="bigquery")[0],
                    "SELECT ARRAY_SLICE([10, 20, 30, 40], 1, 2)",
                )
        # Zero-length slice -> empty [] (ARRAY_SLICE(arr, 1, 0))
        self.assertEqual(
            sqlglot.transpile(
                "SELECT SLICE(ARRAY(10, 20, 30, 40), 2, 0)", read="spark", write="bigquery"
            )[0],
            "SELECT ARRAY_SLICE([10, 20, 30, 40], 1, 0)",
        )
        # DuckDB with step is NOT silently stripped
        self.assertEqual(
            sqlglot.transpile(
                "SELECT ARRAY_SLICE([10, 20, 30, 40], 1, 4, 2)", read="duckdb", write="bigquery"
            )[0],
            "SELECT ARRAY_SLICE([10, 20, 30, 40], 1, 4, 2)",
        )
        # Dynamic DuckDB bounds -> BigQuery handles end = 0 and > 0 vs negative
        dyn_bq = sqlglot.transpile(
            "SELECT ARRAY_SLICE(arr, s, e) FROM t", read="duckdb", write="bigquery"
        )[0]
        self.assertIn("CASE WHEN e = 0 THEN", dyn_bq)
        # Dynamic CASE under bracket access must be parenthesized in BigQuery
        bracket_bq = sqlglot.transpile(
            "SELECT ARRAY_SLICE(arr, s, e)[1] FROM t", read="duckdb", write="bigquery"
        )[0]
        self.assertTrue(bracket_bq.startswith("SELECT (CASE WHEN e = 0 THEN"))

    def test_to_snowflake_array_slice_from_duckdb_spark_presto_clickhouse(self) -> None:
        # DuckDB (1-based inclusive) -> Snowflake (0-based exclusive)
        self.assertEqual(
            sqlglot.transpile(
                "SELECT ARRAY_SLICE([10, 20, 30, 40], 1, 2)", read="duckdb", write="snowflake"
            )[0],
            "SELECT ARRAY_SLICE([10, 20, 30, 40], 0, 2)",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT ARRAY_SLICE([10, 20, 30, 40], 2, 3)", read="duckdb", write="snowflake"
            )[0],
            "SELECT ARRAY_SLICE([10, 20, 30, 40], 1, 3)",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT ARRAY_SLICE([10, 20, 30, 40], 2, -1)", read="duckdb", write="snowflake"
            )[0],
            "SELECT ARRAY_SLICE([10, 20, 30, 40], 1, ARRAY_SIZE([10, 20, 30, 40]))",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT ARRAY_SLICE([10, 20, 30, 40], -3, -2)", read="duckdb", write="snowflake"
            )[0],
            "SELECT ARRAY_SLICE([10, 20, 30, 40], -3, -1)",
        )
        # Spark / Presto / ClickHouse (1-based length) -> Snowflake (0-based exclusive)
        for read, sql in (
            ("spark", "SELECT SLICE(ARRAY(10, 20, 30, 40), 2, 2)"),
            ("presto", "SELECT SLICE(ARRAY[10, 20, 30, 40], 2, 2)"),
            ("clickhouse", "SELECT arraySlice([10, 20, 30, 40], 2, 2)"),
        ):
            with self.subTest(read=read, write="snowflake"):
                self.assertEqual(
                    sqlglot.transpile(sql, read=read, write="snowflake")[0],
                    "SELECT ARRAY_SLICE([10, 20, 30, 40], 1, 3)",
                )
        # Zero-length slice -> empty [] (from == to)
        self.assertEqual(
            sqlglot.transpile(
                "SELECT SLICE(ARRAY(10, 20, 30, 40), 2, 0)", read="spark", write="snowflake"
            )[0],
            "SELECT ARRAY_SLICE([10, 20, 30, 40], 1, 1)",
        )
        # Dynamic DuckDB bounds -> Snowflake
        dyn_sf = sqlglot.transpile(
            "SELECT ARRAY_SLICE(arr, s, e) FROM t", read="duckdb", write="snowflake"
        )[0]
        self.assertIn("ARRAY_SIZE(arr)", dyn_sf)

    def test_bigquery_last_day_bare_week_maps_to_monday(self) -> None:
        # Snowflake WEEK is Monday-based; BigQuery bare WEEK is Sunday-based -> emit WEEK(MONDAY)
        self.assertEqual(
            sqlglot.transpile(
                "SELECT LAST_DAY(DATE '2024-12-15', WEEK)", read="snowflake", write="bigquery"
            )[0],
            "SELECT LAST_DAY(CAST('2024-12-15' AS DATE), WEEK(MONDAY))",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT LAST_DAY(DATE '2024-12-15', 'week')", read="snowflake", write="bigquery"
            )[0],
            "SELECT LAST_DAY(CAST('2024-12-15' AS DATE), WEEK(MONDAY))",
        )
        # BigQuery native LAST_DAY(..., WEEK) parses as WeekStart(SUNDAY) -> round-trips as WEEK
        self.assertEqual(
            sqlglot.transpile(
                "SELECT LAST_DAY(DATE '2024-12-15', WEEK)", read="bigquery", write="bigquery"
            )[0],
            "SELECT LAST_DAY(CAST('2024-12-15' AS DATE), WEEK)",
        )
        # BigQuery LAST_DAY(..., MONTH), quoted 'month', and 1-arg LAST_DAY stay valid
        self.assertEqual(
            sqlglot.transpile(
                "SELECT LAST_DAY(DATE '2024-12-15', MONTH)", read="snowflake", write="bigquery"
            )[0],
            "SELECT LAST_DAY(CAST('2024-12-15' AS DATE), MONTH)",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT LAST_DAY(DATE '2024-12-15', 'month')", read="snowflake", write="bigquery"
            )[0],
            "SELECT LAST_DAY(CAST('2024-12-15' AS DATE), MONTH)",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT LAST_DAY(DATE '2024-12-15')", read="snowflake", write="bigquery"
            )[0],
            "SELECT LAST_DAY(CAST('2024-12-15' AS DATE))",
        )

    def test_copy_false_immutability(self) -> None:
        expr_duck = sqlglot.parse_one("SELECT ARRAY_SLICE(arr, s, e) FROM t", read="duckdb")
        sl = expr_duck.find(exp.ArraySlice)
        assert sl is not None
        orig_arr, orig_s, orig_e = sl.this, sl.args["start"], sl.args["end"]
        for dialect in ("bigquery", "snowflake", "clickhouse"):
            self.assertEqual(
                expr_duck.sql(dialect=dialect, copy=False),
                expr_duck.sql(dialect=dialect, copy=False),
            )
            self.assertIs(orig_arr.parent, sl)
            self.assertIs(orig_s.parent, sl)
            self.assertIs(orig_e.parent, sl)


if __name__ == "__main__":
    unittest.main()
