import unittest

import duckdb

from sqlglot import ErrorLevel, parse_one


def _bq_slice(arr, start, end):
    if arr is None or start is None or end is None:
        return None
    n = len(arr)
    if start < 0:
        start = n + start
    if end < 0:
        end = n + end
    start = max(start, 0)
    end = min(end, n - 1)
    if start > end or start >= n or end < 0:
        return []
    return arr[start : end + 1]


class TestBQS2ArraySlice(unittest.TestCase):
    def test_bigquery_array_slice_duckdb_live(self):
        arr = [10, 20, 30, 40, 50]
        pairs = [
            (0, 0),
            (0, 2),
            (0, 4),
            (0, 10),
            (1, 3),
            (2, 2),
            (3, 1),
            (4, 4),
            (5, 6),
            (-1, -1),
            (-3, -1),
            (-5, -1),
            (-10, -1),
            (-10, -6),
            (1, -1),
            (1, -2),
            (0, -5),
            (0, -6),
            (-3, 4),
            (-3, 2),
            (-3, 1),
            (-1, 0),
        ]
        for s, e in pairs:
            with self.subTest(start=s, end=e):
                duck_sql = parse_one(
                    f"SELECT ARRAY_SLICE([10, 20, 30, 40, 50], {s}, {e})",
                    read="bigquery",
                ).sql("duckdb", unsupported_level=ErrorLevel.RAISE)
                row = duckdb.execute(duck_sql).fetchone()
                assert row is not None
                self.assertEqual(row[0], _bq_slice(arr, s, e), msg=duck_sql)

        # Dynamic column bounds + empty array + NULL propagation
        con = duckdb.connect()
        try:
            con.execute(
                "CREATE TABLE t AS SELECT * FROM "
                "(VALUES (0, [10, 20, 30, 40]), (1, [10, 20, 30, 40]), (2, CAST([] AS INT[]))) AS v(id, arr)"
            )
            duck_sql = parse_one(
                "SELECT id, ARRAY_SLICE(arr, id, id + 1) FROM t ORDER BY id",
                read="bigquery",
            ).sql("duckdb", unsupported_level=ErrorLevel.RAISE)
            self.assertEqual(
                con.execute(duck_sql).fetchall(),
                [(0, [10, 20]), (1, [20, 30]), (2, [])],
                msg=duck_sql,
            )
            null_sql = parse_one(
                "SELECT ARRAY_SLICE([10, 20, 30], CAST(NULL AS INT64), 1), "
                "ARRAY_SLICE(CAST(NULL AS ARRAY<INT64>), 0, 1)",
                read="bigquery",
            ).sql("duckdb", unsupported_level=ErrorLevel.RAISE)
            self.assertEqual(con.execute(null_sql).fetchone(), (None, None), msg=null_sql)

            # Bitwise lower-precedence bounds must be parenthesized before + 1 / - 1
            con.execute("CREATE TABLE bt AS SELECT [10, 20, 30, 40, 50] AS arr, 1 AS s, 1 AS e")
            for bq_sql, expected in (
                ("SELECT ARRAY_SLICE(arr, 0, e & 1) FROM bt", [10, 20]),
                ("SELECT ARRAY_SLICE(arr, 0, e | 2) FROM bt", [10, 20, 30, 40]),
                ("SELECT ARRAY_SLICE(arr, s | 1, 3) FROM bt", [20, 30, 40]),
            ):
                with self.subTest(bq_sql=bq_sql):
                    dk = parse_one(bq_sql, read="bigquery").sql(
                        "duckdb", unsupported_level=ErrorLevel.RAISE
                    )
                    row = con.execute(dk).fetchone()
                    assert row is not None
                    self.assertEqual(row[0], expected, msg=dk)
        finally:
            con.close()

    def test_bigquery_and_snowflake_array_slice_to_spark_presto(self):
        # BigQuery (0-based, inclusive end) -> Spark/Databricks/Presto/Trino (1-based, length)
        bq_cases = [
            ("SELECT ARRAY_SLICE([10, 20, 30, 40, 50], 1, 3)", "SLICE({arr}, 2, 3)"),
            ("SELECT ARRAY_SLICE([10, 20, 30, 40, 50], 0, 2)", "SLICE({arr}, 1, 3)"),
            ("SELECT ARRAY_SLICE([10, 20, 30, 40, 50], 2, 2)", "SLICE({arr}, 3, 1)"),
            ("SELECT ARRAY_SLICE([10, 20, 30, 40, 50], 3, 1)", "SLICE({arr}, 4, 0)"),
        ]
        for bq_sql, tmpl in bq_cases:
            tree = parse_one(bq_sql, read="bigquery")
            for target, arr_sql in (
                ("spark", "ARRAY(10, 20, 30, 40, 50)"),
                ("databricks", "ARRAY(10, 20, 30, 40, 50)"),
                ("presto", "ARRAY[10, 20, 30, 40, 50]"),
                ("trino", "ARRAY[10, 20, 30, 40, 50]"),
            ):
                with self.subTest(bq_sql=bq_sql, target=target):
                    self.assertEqual(tree.copy().sql(target), f"SELECT {tmpl.format(arr=arr_sql)}")

        # Snowflake (0-based, exclusive end) -> Spark/Databricks/Presto/Trino (1-based, length)
        sf_cases = [
            ("SELECT ARRAY_SLICE(ARRAY_CONSTRUCT(10, 20, 30, 40), 1, 3)", "SLICE({arr}, 2, 2)"),
            ("SELECT ARRAY_SLICE(ARRAY_CONSTRUCT(10, 20, 30, 40), 0, 2)", "SLICE({arr}, 1, 2)"),
            ("SELECT ARRAY_SLICE(ARRAY_CONSTRUCT(10, 20, 30, 40), 2, 2)", "SLICE({arr}, 3, 0)"),
            ("SELECT ARRAY_SLICE(ARRAY_CONSTRUCT(10, 20, 30, 40), 3, 1)", "SLICE({arr}, 4, 0)"),
        ]
        for sf_sql, tmpl in sf_cases:
            tree = parse_one(sf_sql, read="snowflake")
            for target, arr_sql in (
                ("spark", "ARRAY(10, 20, 30, 40)"),
                ("databricks", "ARRAY(10, 20, 30, 40)"),
                ("presto", "ARRAY[10, 20, 30, 40]"),
                ("trino", "ARRAY[10, 20, 30, 40]"),
            ):
                with self.subTest(sf_sql=sf_sql, target=target):
                    self.assertEqual(tree.copy().sql(target), f"SELECT {tmpl.format(arr=arr_sql)}")

    def test_bigquery_snowflake_array_slice_bidirectional(self):
        # Round-trip identity
        self.assertEqual(
            parse_one("SELECT ARRAY_SLICE(arr, 1, 3)", read="bigquery").sql("bigquery"),
            "SELECT ARRAY_SLICE(arr, 1, 3)",
        )
        self.assertEqual(
            parse_one("SELECT ARRAY_SLICE(arr, 1, 3)", read="snowflake").sql("snowflake"),
            "SELECT ARRAY_SLICE(arr, 1, 3)",
        )

        # BigQuery (inclusive end) -> Snowflake (exclusive end)
        self.assertEqual(
            parse_one("SELECT ARRAY_SLICE(arr, 1, 3)", read="bigquery").sql("snowflake"),
            "SELECT ARRAY_SLICE(arr, 1, 4)",
        )
        self.assertEqual(
            parse_one("SELECT ARRAY_SLICE(arr, 1, -1)", read="bigquery").sql("snowflake"),
            "SELECT ARRAY_SLICE(arr, 1, ARRAY_SIZE(arr))",
        )
        self.assertEqual(
            parse_one("SELECT ARRAY_SLICE(arr, 1, -2)", read="bigquery").sql("snowflake"),
            "SELECT ARRAY_SLICE(arr, 1, -1)",
        )
        self.assertEqual(
            parse_one("SELECT ARRAY_SLICE(arr, s, e)", read="bigquery").sql("snowflake"),
            "SELECT ARRAY_SLICE(arr, s, CASE WHEN e = -1 THEN ARRAY_SIZE(arr) ELSE e + 1 END)",
        )

        # Snowflake (exclusive end) -> BigQuery (inclusive end)
        self.assertEqual(
            parse_one("SELECT ARRAY_SLICE(arr, 1, 3)", read="snowflake").sql("bigquery"),
            "SELECT ARRAY_SLICE(arr, 1, 2)",
        )
        self.assertEqual(
            parse_one("SELECT ARRAY_SLICE(arr, 1, -1)", read="snowflake").sql("bigquery"),
            "SELECT ARRAY_SLICE(arr, 1, -2)",
        )
        self.assertEqual(
            parse_one("SELECT ARRAY_SLICE(arr, 0, 0)", read="snowflake").sql("bigquery"),
            "SELECT ARRAY_SLICE(arr, 1, 0)",
        )
        self.assertEqual(
            parse_one("SELECT ARRAY_SLICE(arr, s, e)", read="snowflake").sql("bigquery"),
            "SELECT CASE WHEN e = 0 THEN ARRAY_SLICE(arr, CASE WHEN s IS NULL THEN NULL ELSE 1 END, 0) ELSE ARRAY_SLICE(arr, s, e - 1) END",
        )

        # Snowflake -> DuckDB non-regression (exclusive end still uses e < 0 -> e - 1)
        self.assertEqual(
            parse_one("SELECT ARRAY_SLICE(arr, s, e)", read="snowflake").sql("duckdb"),
            "SELECT ARRAY_SLICE(arr, CASE WHEN s >= 0 THEN s + 1 ELSE s END, CASE WHEN e < 0 THEN e - 1 ELSE e END)",
        )

        # Malformed missing-start ARRAY_SLICE(arr) degrades gracefully instead of crashing
        for src in ("bigquery", "snowflake", "duckdb"):
            tree = parse_one("SELECT ARRAY_SLICE(arr)", read=src, error_level=ErrorLevel.IGNORE)
            self.assertEqual(tree.copy().sql("spark"), "SELECT SLICE(arr)")
            self.assertEqual(tree.copy().sql("presto"), "SELECT SLICE(arr)")
