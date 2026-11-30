import sqlite3
import unittest

import duckdb

from sqlglot import ErrorLevel, parse_one
from sqlglot.optimizer.annotate_types import annotate_types


class TestAUD64JSONArraySizeNonArrayNull(unittest.TestCase):
    def test_non_array_json_array_size_returns_null_live_duckdb_and_sqlite(self):
        cases = [
            ("""SELECT ARRAY_SIZE(PARSE_JSON('[1, 2, 3]'))""", (3,)),
            ("""SELECT ARRAY_SIZE(PARSE_JSON('[]'))""", (0,)),
            ("""SELECT ARRAY_SIZE(PARSE_JSON('{"a": 1}'))""", (None,)),
            ("""SELECT ARRAY_SIZE(PARSE_JSON('null'))""", (None,)),
            ("""SELECT ARRAY_SIZE(PARSE_JSON('42'))""", (None,)),
            ("""SELECT ARRAY_SIZE(PARSE_JSON('"abc"'))""", (None,)),
            ("""SELECT ARRAY_SIZE(PARSE_JSON('true'))""", (None,)),
            ("""SELECT ARRAY_SIZE(CAST(NULL AS JSON))""", (None,)),
            ("""SELECT ARRAY_SIZE(TRY_PARSE_JSON('{"a": 1}'))""", (None,)),
            ("""SELECT ARRAY_SIZE(TRY_PARSE_JSON('not json'))""", (None,)),
            ("""SELECT ARRAY_SIZE(PARSE_JSON('{"a": {"b": 1}}'):a)""", (None,)),
            ("""SELECT ARRAY_SIZE(PARSE_JSON('{"a": [10, 20]}'):a)""", (2,)),
        ]

        dcon = duckdb.connect()
        scon = sqlite3.connect(":memory:")
        try:
            for sf_sql, expected in cases:
                for engine, con in (("duckdb", dcon), ("sqlite", scon)):
                    with self.subTest(engine=engine, sf_sql=sf_sql):
                        sql = parse_one(sf_sql, read="snowflake").sql(
                            engine, unsupported_level=ErrorLevel.RAISE
                        )
                        self.assertEqual(con.execute(sql).fetchone(), expected, msg=sql)

            # Column-level mixed VARIANT values (array, empty array, object, scalar, json null, SQL NULL)
            dcon.execute("CREATE TABLE v (id INT, j JSON)")
            scon.execute("CREATE TABLE v (id INT, j TEXT)")
            rows = [
                (1, "[1, 2]"),
                (2, "[]"),
                (3, '{"a": 1}'),
                (4, "null"),
                (5, "42"),
                (6, '"abc"'),
                (7, "true"),
                (8, None),
            ]
            dcon.executemany("INSERT INTO v VALUES (?, ?)", rows)
            scon.executemany("INSERT INTO v VALUES (?, ?)", rows)

            expected_rows = [
                (1, 2),
                (2, 0),
                (3, None),
                (4, None),
                (5, None),
                (6, None),
                (7, None),
                (8, None),
            ]
            for engine, con in (("duckdb", dcon), ("sqlite", scon)):
                with self.subTest(engine=engine, kind="variant_column"):
                    tree = annotate_types(
                        parse_one(
                            "SELECT v.id, ARRAY_SIZE(v.j) FROM v ORDER BY v.id", read="snowflake"
                        ),
                        schema={"v": {"id": "INT", "j": "VARIANT"}},
                        dialect="snowflake",
                    )
                    sql = tree.sql(engine, unsupported_level=ErrorLevel.RAISE)
                    self.assertEqual(con.execute(sql).fetchall(), expected_rows, msg=sql)
        finally:
            dcon.close()
            scon.close()

    def test_postgres_presto_redshift_and_copy_false(self):
        # Postgres JSON & JSONB guard against runtime error on non-array JSON
        sf_obj = parse_one("""SELECT ARRAY_SIZE(PARSE_JSON('{"a": 1}'))""", read="snowflake")
        self.assertEqual(
            sf_obj.copy().sql("postgres"),
            """SELECT CASE WHEN JSON_TYPEOF(CAST('{"a": 1}' AS JSON)) = 'array' THEN JSON_ARRAY_LENGTH(CAST('{"a": 1}' AS JSON)) END""",
        )
        self.assertEqual(
            parse_one("SELECT ARRAY_SIZE(CAST(s AS JSONB)['items'])", read="postgres").sql(
                "postgres"
            ),
            "SELECT CASE WHEN JSONB_TYPEOF(CAST(s AS JSONB)['items']) = 'array' THEN JSONB_ARRAY_LENGTH(CAST(s AS JSONB)['items']) END",
        )
        # Presto/Trino/Athena JSON_ARRAY_LENGTH already returns NULL on non-array JSON natively
        for target in ("presto", "trino", "athena"):
            with self.subTest(target=target):
                self.assertEqual(
                    sf_obj.copy().sql(target),
                    """SELECT JSON_ARRAY_LENGTH(JSON_PARSE('{"a": 1}'))""",
                )
        # Redshift keeps GET_ARRAY_LENGTH
        self.assertEqual(
            sf_obj.copy().sql("redshift"),
            """SELECT GET_ARRAY_LENGTH(JSON_PARSE('{"a": 1}'))""",
        )
        # Non-JSON arrays stay untouched
        arr = parse_one("SELECT ARRAY_SIZE(arr) FROM t", read="snowflake")
        self.assertEqual(arr.copy().sql("duckdb"), "SELECT ARRAY_LENGTH(arr) FROM t")
        self.assertEqual(arr.copy().sql("sqlite"), "SELECT ARRAY_LENGTH(arr) FROM t")
        self.assertEqual(arr.copy().sql("postgres"), "SELECT CARDINALITY(arr) FROM t")

        # copy=False idempotency
        for target in ("duckdb", "sqlite", "postgres", "presto", "redshift"):
            with self.subTest(copy_false=target):
                tree = parse_one("""SELECT ARRAY_SIZE(PARSE_JSON('{"a": 1}'))""", read="snowflake")
                before = repr(tree)
                first = tree.sql(target, copy=False)
                second = tree.sql(target, copy=False)
                self.assertEqual(first, second)
                self.assertEqual(repr(tree), before)


if __name__ == "__main__":
    unittest.main()
