import unittest

import duckdb

from sqlglot import ErrorLevel, parse_one


class TestBQS1BracketOffsetSafe(unittest.TestCase):
    def test_bigquery_dynamic_offset_and_safe_offset_duckdb_live(self):
        con = duckdb.connect()
        try:
            con.execute(
                "CREATE TABLE atbl AS "
                "SELECT * FROM (VALUES "
                "  (0, [10, 20, 30]), "
                "  (1, [10, 20, 30]), "
                "  (2, [10, 20, 30]), "
                "  (3, [10, 20, 30])"
                ") AS t(id, arr)"
            )
            cases = [
                # Dynamic OFFSET(id): 0-based -> DuckDB 1-based (id + 1)
                (
                    "SELECT id, arr[OFFSET(id)] FROM atbl WHERE id IN (0, 1, 2) ORDER BY id",
                    [(0, 10), (1, 20), (2, 30)],
                ),
                # Dynamic OFFSET(id - 1): id=1 -> offset 0 -> 10
                (
                    "SELECT id, arr[OFFSET(id - 1)] FROM atbl WHERE id IN (1, 2, 3) ORDER BY id",
                    [(1, 10), (2, 20), (3, 30)],
                ),
                # Dynamic SAFE_OFFSET(id - 2): negative offsets MUST return NULL, not wrap from end
                (
                    "SELECT id, arr[SAFE_OFFSET(id - 2)] FROM atbl ORDER BY id",
                    [(0, None), (1, None), (2, 10), (3, 20)],
                ),
                # Dynamic SAFE_OFFSET(id): out-of-bounds positive returns NULL
                (
                    "SELECT id, arr[SAFE_OFFSET(id)] FROM atbl ORDER BY id",
                    [(0, 10), (1, 20), (2, 30), (3, None)],
                ),
                # Negative literal SAFE_OFFSET must return NULL, not last element
                ("SELECT [10, 20, 30][SAFE_OFFSET(-1)]", [(None,)]),
                ("SELECT [10, 20, 30][SAFE_OFFSET(-2)]", [(None,)]),
                ("SELECT [10, 20, 30][SAFE_OFFSET(-3)]", [(None,)]),
                # Positive literal SAFE_OFFSET stays concise and exact
                ("SELECT [10, 20, 30][SAFE_OFFSET(0)]", [(10,)]),
                ("SELECT [10, 20, 30][SAFE_OFFSET(2)]", [(30,)]),
                ("SELECT [10, 20, 30][SAFE_OFFSET(5)]", [(None,)]),
                # NULL index returns NULL
                ("SELECT [10, 20, 30][SAFE_OFFSET(CAST(NULL AS INT64))]", [(None,)]),
                # Struct field access on dynamic SAFE_OFFSET (parent Dot needs parens around CASE)
                (
                    "SELECT id, [STRUCT(10 AS v), STRUCT(20 AS v)][SAFE_OFFSET(id - 1)].v "
                    "FROM atbl WHERE id IN (0, 1, 2) ORDER BY id",
                    [(0, None), (1, 10), (2, 20)],
                ),
                # Chained bracket on dynamic SAFE_OFFSET (parent Bracket needs parens around CASE)
                (
                    "SELECT id, [[1, 2], [3, 4]][SAFE_OFFSET(id - 1)][SAFE_OFFSET(0)] "
                    "FROM atbl WHERE id IN (0, 1, 2) ORDER BY id",
                    [(0, None), (1, 1), (2, 3)],
                ),
            ]
            for bq_sql, expected in cases:
                with self.subTest(bq_sql=bq_sql):
                    duck_sql = parse_one(bq_sql, read="bigquery").sql(
                        "duckdb", unsupported_level=ErrorLevel.RAISE
                    )
                    self.assertEqual(
                        con.execute(duck_sql).fetchall(),
                        expected,
                        msg=f"duckdb sql: {duck_sql}",
                    )
        finally:
            con.close()

    def test_bigquery_dynamic_offset_and_safe_offset_cross_dialect(self):
        # Dynamic OFFSET(id) adds + 1 for 1-based dialects, keeps id for 0-based dialects
        tree = parse_one("SELECT arr[OFFSET(id)] FROM atbl", read="bigquery")
        self.assertEqual(tree.copy().sql("duckdb"), "SELECT arr[id + 1] FROM atbl")
        self.assertEqual(tree.copy().sql("postgres"), "SELECT arr[id + 1] FROM atbl")
        self.assertEqual(tree.copy().sql("presto"), "SELECT arr[id + 1] FROM atbl")
        self.assertEqual(tree.copy().sql("trino"), "SELECT arr[id + 1] FROM atbl")
        self.assertEqual(tree.copy().sql("spark"), "SELECT ELEMENT_AT(arr, id + 1) FROM atbl")
        self.assertEqual(tree.copy().sql("snowflake"), "SELECT arr[id] FROM atbl")
        self.assertEqual(tree.copy().sql("bigquery"), "SELECT arr[OFFSET(id)] FROM atbl")

        # Dynamic OFFSET(id - 1) adds + 1 for 1-based dialects
        tree_minus = parse_one("SELECT arr[OFFSET(id - 1)] FROM atbl", read="bigquery")
        self.assertEqual(tree_minus.copy().sql("duckdb"), "SELECT arr[(id - 1) + 1] FROM atbl")
        self.assertEqual(tree_minus.copy().sql("postgres"), "SELECT arr[(id - 1) + 1] FROM atbl")
        self.assertEqual(tree_minus.copy().sql("presto"), "SELECT arr[(id - 1) + 1] FROM atbl")

        # Dynamic SAFE_OFFSET guards < 1 in negative-indexing targets (DuckDB/Presto/Spark)
        safe_tree = parse_one("SELECT arr[SAFE_OFFSET(id)] FROM atbl", read="bigquery")
        self.assertEqual(
            safe_tree.copy().sql("duckdb"),
            "SELECT CASE WHEN (id + 1) >= 1 THEN arr[id + 1] END FROM atbl",
        )
        self.assertEqual(
            safe_tree.copy().sql("presto"),
            "SELECT CASE WHEN (id + 1) >= 1 THEN ELEMENT_AT(arr, id + 1) END FROM atbl",
        )
        self.assertEqual(
            safe_tree.copy().sql("trino"),
            "SELECT CASE WHEN (id + 1) >= 1 THEN ELEMENT_AT(arr, id + 1) END FROM atbl",
        )
        self.assertEqual(
            safe_tree.copy().sql("spark"),
            "SELECT CASE WHEN (id + 1) >= 1 THEN TRY_ELEMENT_AT(arr, id + 1) END FROM atbl",
        )
        self.assertEqual(
            safe_tree.copy().sql("clickhouse"),
            "SELECT CASE WHEN (id + 1) >= 1 THEN arr[id + 1] END FROM atbl",
        )
        # Postgres returns NULL on <= 0 natively without wrapping
        self.assertEqual(safe_tree.copy().sql("postgres"), "SELECT arr[id + 1] FROM atbl")

        # Negative literal SAFE_OFFSET(-2) also guarded in DuckDB/Presto/Spark/ClickHouse
        neg_tree = parse_one("SELECT arr[SAFE_OFFSET(-2)] FROM atbl", read="bigquery")
        self.assertEqual(
            neg_tree.copy().sql("duckdb"),
            "SELECT CASE WHEN -1 >= 1 THEN arr[-1] END FROM atbl",
        )
        self.assertEqual(
            neg_tree.copy().sql("presto"),
            "SELECT CASE WHEN -1 >= 1 THEN ELEMENT_AT(arr, -1) END FROM atbl",
        )
        self.assertEqual(
            neg_tree.copy().sql("spark"),
            "SELECT CASE WHEN -1 >= 1 THEN TRY_ELEMENT_AT(arr, -1) END FROM atbl",
        )
        self.assertEqual(
            neg_tree.copy().sql("clickhouse"),
            "SELECT CASE WHEN -1 >= 1 THEN arr[-1] END FROM atbl",
        )
        # SAFE_OFFSET used inside another bracket's index needs no redundant outer parens
        self.assertEqual(
            parse_one("SELECT m[arr[SAFE_OFFSET(id)]] FROM atbl", read="bigquery").sql("duckdb"),
            "SELECT m[CASE WHEN (id + 1) >= 1 THEN arr[id + 1] END] FROM atbl",
        )
        # Chained/literal brackets with inner UDF named ordinal/offset must NOT double-unwrap
        self.assertEqual(
            parse_one("SELECT [1, 2][SAFE_OFFSET(ordinal(i))]", read="bigquery").sql("bigquery"),
            "SELECT [1, 2][SAFE_OFFSET(ordinal(i))]",
        )
        self.assertEqual(
            parse_one("SELECT arr[SAFE_OFFSET(0)][SAFE_OFFSET(ordinal(i))]", read="bigquery").sql(
                "bigquery"
            ),
            "SELECT arr[SAFE_OFFSET(0)][SAFE_OFFSET(ordinal(i))]",
        )

        # Positive controls:
        # 1. Literal positive SAFE_OFFSET stays concise without CASE wrapper
        self.assertEqual(
            parse_one("SELECT arr[SAFE_OFFSET(0)] FROM atbl", read="bigquery").sql("duckdb"),
            "SELECT arr[1] FROM atbl",
        )
        self.assertEqual(
            parse_one("SELECT arr[SAFE_OFFSET(1)] FROM atbl", read="bigquery").sql("presto"),
            "SELECT ELEMENT_AT(arr, 2) FROM atbl",
        )
        # 2. Presto native ELEMENT_AT(arr, -1) retains negative-from-end semantics
        self.assertEqual(
            parse_one("SELECT ELEMENT_AT(arr, -1) FROM atbl", read="presto").sql("presto"),
            "SELECT ELEMENT_AT(arr, -1) FROM atbl",
        )
        self.assertEqual(
            parse_one("SELECT ELEMENT_AT(arr, -1) FROM atbl", read="presto").sql("duckdb"),
            "SELECT arr[-1] FROM atbl",
        )
        # 3. Presto ELEMENT_AT(m, k) on untyped map/column does NOT shift k
        self.assertEqual(
            parse_one("SELECT ELEMENT_AT(m, k) FROM t", read="presto").sql("snowflake"),
            "SELECT m[k] FROM t",
        )
        # 4. BigQuery [10, 20, 30][ORDINAL(id)] -> Snowflake (0-based) shifts by -1
        self.assertEqual(
            parse_one("SELECT [10, 20, 30][ORDINAL(id)] FROM atbl", read="bigquery").sql(
                "snowflake"
            ),
            "SELECT [10, 20, 30][id + -1] FROM atbl",
        )
