import unittest

import duckdb

from sqlglot import ErrorLevel, exp, parse_one


class TestSFS2ArrayPositionAndOverlaps(unittest.TestCase):
    def setUp(self) -> None:
        self.con = duckdb.connect()

    def tearDown(self) -> None:
        self.con.close()

    def test_snowflake_array_position_duckdb_live_precedence_and_values(self):
        cases = [
            # Basic 0-based hit & NULL miss
            ("SELECT ARRAY_POSITION(20, ARRAY_CONSTRUCT(10, 20, 30))", 1),
            ("SELECT ARRAY_POSITION(10, ARRAY_CONSTRUCT(10, 20, 30))", 0),
            ("SELECT ARRAY_POSITION(99, ARRAY_CONSTRUCT(10, 20, 30))", None),
            # Precedence traps: without parens, - 1 binds looser than *, -, unary -
            ("SELECT ARRAY_POSITION(20, ARRAY_CONSTRUCT(10, 20, 30)) * 10", 10),
            ("SELECT 10 - ARRAY_POSITION(20, ARRAY_CONSTRUCT(10, 20, 30))", 9),
            ("SELECT -ARRAY_POSITION(20, ARRAY_CONSTRUCT(10, 20, 30))", -1),
            ("SELECT ARRAY_POSITION(20, ARRAY_CONSTRUCT(10, 20, 30)) + 5", 6),
            ("SELECT ARRAY_POSITION(20, ARRAY_CONSTRUCT(10, 20, 30)) = 1", True),
            # NULL propagation
            ("SELECT ARRAY_POSITION(20, CAST(NULL AS ARRAY(INT)))", None),
        ]
        for sf_sql, expected in cases:
            with self.subTest(sf_sql=sf_sql):
                duck_sql = parse_one(sf_sql, read="snowflake").sql(
                    "duckdb", unsupported_level=ErrorLevel.RAISE
                )
                row = self.con.execute(duck_sql).fetchone()
                assert row is not None
                self.assertEqual(row[0], expected, msg=f"duckdb sql: {duck_sql}")

    def test_snowflake_array_position_cross_dialect(self):
        tree = parse_one("SELECT ARRAY_POSITION(20, ARRAY_CONSTRUCT(10, 20, 30))", read="snowflake")
        # Postgres: 1-based, returns NULL on miss -> subtract 1
        self.assertEqual(
            tree.copy().sql("postgres"),
            "SELECT ARRAY_POSITION(ARRAY[10, 20, 30], 20) - 1",
        )
        # Spark/Databricks/Presto/Trino: 1-based, returns 0 on miss -> NULLIF(..., 0) - 1
        self.assertEqual(
            tree.copy().sql("spark"),
            "SELECT NULLIF(ARRAY_POSITION(ARRAY(10, 20, 30), 20), 0) - 1",
        )
        self.assertEqual(
            tree.copy().sql("databricks"),
            "SELECT NULLIF(ARRAY_POSITION(ARRAY(10, 20, 30), 20), 0) - 1",
        )
        self.assertEqual(
            tree.copy().sql("presto"),
            "SELECT NULLIF(ARRAY_POSITION(ARRAY[10, 20, 30], 20), 0) - 1",
        )
        self.assertEqual(
            tree.copy().sql("trino"),
            "SELECT NULLIF(ARRAY_POSITION(ARRAY[10, 20, 30], 20), 0) - 1",
        )

        # Precedence parenthesization across Postgres/Spark/Presto
        mul_tree = parse_one(
            "SELECT ARRAY_POSITION(20, ARRAY_CONSTRUCT(10, 20, 30)) * 10", read="snowflake"
        )
        self.assertEqual(
            mul_tree.copy().sql("postgres"),
            "SELECT (ARRAY_POSITION(ARRAY[10, 20, 30], 20) - 1) * 10",
        )
        self.assertEqual(
            mul_tree.copy().sql("spark"),
            "SELECT (NULLIF(ARRAY_POSITION(ARRAY(10, 20, 30), 20), 0) - 1) * 10",
        )
        self.assertEqual(
            mul_tree.copy().sql("presto"),
            "SELECT (NULLIF(ARRAY_POSITION(ARRAY[10, 20, 30], 20), 0) - 1) * 10",
        )

        # Positive control: native 1-based 2-arg & 3-arg ARRAY_POSITION round-trip losslessly
        self.assertEqual(
            parse_one("SELECT ARRAY_POSITION(ARRAY[10, 20, 30], 20)", read="postgres").sql(
                "postgres"
            ),
            "SELECT ARRAY_POSITION(ARRAY[10, 20, 30], 20)",
        )
        self.assertEqual(
            parse_one("SELECT ARRAY_POSITION(arr, 20, 2)", read="postgres").sql("postgres"),
            "SELECT ARRAY_POSITION(arr, 20, 2)",
        )
        self.assertEqual(
            parse_one("SELECT ARRAY_POSITION(ARRAY(10, 20, 30), 20)", read="spark").sql("spark"),
            "SELECT ARRAY_POSITION(ARRAY(10, 20, 30), 20)",
        )
        self.assertEqual(
            parse_one("SELECT ARRAY_POSITION(ARRAY[10, 20, 30], 20)", read="presto").sql("presto"),
            "SELECT ARRAY_POSITION(ARRAY[10, 20, 30], 20)",
        )
        self.assertEqual(
            parse_one("SELECT ARRAY_POSITION(arr, 20, 2)", read="presto").sql("presto"),
            "SELECT ARRAY_POSITION(arr, 20, 2)",
        )
        self.assertEqual(
            parse_one("SELECT ARRAY_POSITION(arr, 20, -1)", read="trino").sql("trino"),
            "SELECT ARRAY_POSITION(arr, 20, -1)",
        )

    def test_arrays_overlap_spark_presto_roundtrip_and_transpile(self):
        # Snowflake ARRAYS_OVERLAP -> Spark/Databricks/Presto/Trino emits ARRAYS_OVERLAP (not invalid &&)
        tree = parse_one("SELECT ARRAYS_OVERLAP(a, b)", read="snowflake")
        for target in ("spark", "spark2", "databricks", "presto", "trino", "athena"):
            with self.subTest(target=target):
                self.assertEqual(tree.copy().sql(target), "SELECT ARRAYS_OVERLAP(a, b)")

        # Spark/Presto parse ARRAYS_OVERLAP into exp.ArrayOverlaps and transpile to DuckDB/Postgres &&
        for src in ("spark", "spark2", "databricks", "presto", "trino"):
            with self.subTest(src=src):
                parsed = parse_one("SELECT ARRAYS_OVERLAP(a, b)", read=src)
                self.assertIsNotNone(parsed.find(exp.ArrayOverlaps))
                self.assertEqual(parsed.copy().sql(src), "SELECT ARRAYS_OVERLAP(a, b)")
                self.assertEqual(parsed.copy().sql("duckdb"), "SELECT a && b")
                self.assertEqual(parsed.copy().sql("postgres"), "SELECT a && b")
                self.assertEqual(parsed.copy().sql("snowflake"), "SELECT ARRAYS_OVERLAP(a, b)")

        # Live DuckDB verification of Spark/Presto ARRAYS_OVERLAP -> DuckDB &&
        for sql, expected in (
            ("SELECT ARRAYS_OVERLAP(ARRAY(1, 2), ARRAY(2, 3))", True),
            ("SELECT ARRAYS_OVERLAP(ARRAY(1, 2), ARRAY(3, 4))", False),
        ):
            dk = parse_one(sql, read="spark").sql("duckdb")
            row = self.con.execute(dk).fetchone()
            assert row is not None
            self.assertEqual(row[0], expected, msg=dk)
