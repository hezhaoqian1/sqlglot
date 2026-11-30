import sqlite3
import unittest

import duckdb

from sqlglot import ErrorLevel, exp, parse_one
from sqlglot.optimizer.annotate_types import annotate_types


class TestSFS4aTryParseJSONAndJSONArraySize(unittest.TestCase):
    def test_sqlite_and_duckdb_live_try_parse_json_and_array_size(self):
        cases = [
            ("""SELECT TRY_PARSE_JSON('{"a": 1}')""", ('{"a":1}',)),
            ("""SELECT TRY_PARSE_JSON('not json')""", (None,)),
            ("""SELECT TRY_PARSE_JSON(NULL)""", (None,)),
            ("""SELECT ARRAY_SIZE(PARSE_JSON('[1, 2, 3]'))""", (3,)),
            ("""SELECT ARRAY_SIZE(PARSE_JSON('[]'))""", (0,)),
            ("""SELECT ARRAY_SIZE(PARSE_JSON('{"a": [10, 20]}'):a)""", (2,)),
            ("""SELECT ARRAY_SIZE(TRY_PARSE_JSON('[1, 2, 3]'))""", (3,)),
            ("""SELECT ARRAY_SIZE(TRY_PARSE_JSON('not json'))""", (None,)),
            ("""SELECT ARRAY_SIZE(CAST(NULL AS JSON))""", (None,)),
        ]

        scon = sqlite3.connect(":memory:")
        try:
            for sf_sql, expected in cases:
                with self.subTest(engine="sqlite", sf_sql=sf_sql):
                    sqlite_sql = parse_one(sf_sql, read="snowflake").sql(
                        "sqlite", unsupported_level=ErrorLevel.RAISE
                    )
                    self.assertEqual(scon.execute(sqlite_sql).fetchone(), expected, msg=sqlite_sql)

            # Annotated VARIANT column with ARRAY_SIZE -> SQLite JSON_ARRAY_LENGTH
            scon.execute("CREATE TABLE t (id INT, v TEXT)")
            scon.execute("""INSERT INTO t VALUES (1, '[10, 20]'), (2, '[]'), (3, NULL)""")
            col_tree = annotate_types(
                parse_one("SELECT t.id, ARRAY_SIZE(t.v) FROM t ORDER BY t.id", read="snowflake"),
                schema={"t": {"id": "INT", "v": "VARIANT"}},
                dialect="snowflake",
            )
            col_sql = col_tree.sql("sqlite", unsupported_level=ErrorLevel.RAISE)
            self.assertEqual(
                scon.execute(col_sql).fetchall(),
                [(1, 2), (2, 0), (3, None)],
                msg=col_sql,
            )
        finally:
            scon.close()

        dcon = duckdb.connect()
        try:
            for sf_sql, expected in cases:
                with self.subTest(engine="duckdb", sf_sql=sf_sql):
                    duck_sql = parse_one(sf_sql, read="snowflake").sql(
                        "duckdb", unsupported_level=ErrorLevel.RAISE
                    )
                    got = dcon.execute(duck_sql).fetchone()
                    if expected == ('{"a":1}',):
                        self.assertEqual(got, ('{"a": 1}',), msg=duck_sql)
                    else:
                        self.assertEqual(got, expected, msg=duck_sql)

            # Annotated VARIANT column with ARRAY_SIZE -> DuckDB JSON_ARRAY_LENGTH
            dcon.execute("CREATE TABLE t (id INT, v JSON)")
            dcon.execute("""INSERT INTO t VALUES (1, '[10, 20]'), (2, '[]'), (3, NULL)""")
            col_tree = annotate_types(
                parse_one("SELECT t.id, ARRAY_SIZE(t.v) FROM t ORDER BY t.id", read="snowflake"),
                schema={"t": {"id": "INT", "v": "VARIANT"}},
                dialect="snowflake",
            )
            col_sql = col_tree.sql("duckdb", unsupported_level=ErrorLevel.RAISE)
            self.assertEqual(
                dcon.execute(col_sql).fetchall(),
                [(1, 2), (2, 0), (3, None)],
                msg=col_sql,
            )
        finally:
            dcon.close()

    def test_cross_dialect_try_parse_json_and_json_array_size(self):
        # Snowflake TRY_PARSE_JSON(s) preserves safe=True across targets
        sf_try = parse_one("SELECT TRY_PARSE_JSON(s)", read="snowflake")
        self.assertEqual(sf_try.copy().sql("bigquery"), "SELECT SAFE.PARSE_JSON(s)")
        self.assertEqual(sf_try.copy().sql("databricks"), "SELECT TRY_PARSE_JSON(s)")
        self.assertEqual(sf_try.copy().sql("presto"), "SELECT TRY(JSON_PARSE(s))")
        self.assertEqual(sf_try.copy().sql("trino"), "SELECT TRY(JSON_PARSE(s))")
        self.assertEqual(sf_try.copy().sql("athena"), "SELECT TRY(JSON_PARSE(s))")
        self.assertEqual(
            sf_try.copy().sql("sqlite"),
            "SELECT CASE WHEN JSON_VALID(s) THEN JSON(s) ELSE NULL END",
        )
        self.assertEqual(
            sf_try.copy().sql("duckdb"),
            "SELECT CASE WHEN JSON_VALID(s) THEN CAST(s AS JSON) ELSE NULL END",
        )

        # Databricks TRY_PARSE_JSON(s) parses with safe=True and round-trips cleanly
        db_try = parse_one("SELECT TRY_PARSE_JSON(s)", read="databricks")
        self.assertEqual(db_try.copy().sql("databricks"), "SELECT TRY_PARSE_JSON(s)")
        self.assertEqual(db_try.copy().sql("snowflake"), "SELECT TRY_PARSE_JSON(s)")
        self.assertEqual(db_try.copy().sql("bigquery"), "SELECT SAFE.PARSE_JSON(s)")
        self.assertEqual(db_try.copy().sql("trino"), "SELECT TRY(JSON_PARSE(s))")

        # Regular PARSE_JSON(s) stays non-safe
        sf_plain = parse_one("SELECT PARSE_JSON(s)", read="snowflake")
        self.assertEqual(sf_plain.copy().sql("bigquery"), "SELECT PARSE_JSON(s)")
        self.assertEqual(sf_plain.copy().sql("databricks"), "SELECT PARSE_JSON(s)")
        self.assertEqual(sf_plain.copy().sql("trino"), "SELECT JSON_PARSE(s)")
        self.assertEqual(sf_plain.copy().sql("sqlite"), "SELECT s")

        # ARRAY_SIZE on JSON -> JSON_ARRAY_LENGTH / JSONB_ARRAY_LENGTH in Postgres & Presto/Trino/Athena
        sf_len = parse_one("""SELECT ARRAY_SIZE(PARSE_JSON('[1, 2, 3]'))""", read="snowflake")
        self.assertEqual(
            sf_len.copy().sql("postgres"),
            """SELECT CASE WHEN JSON_TYPEOF(CAST('[1, 2, 3]' AS JSON)) = 'array' THEN JSON_ARRAY_LENGTH(CAST('[1, 2, 3]' AS JSON)) END""",
        )
        for target in ("presto", "trino", "athena"):
            with self.subTest(target=target):
                self.assertEqual(
                    sf_len.copy().sql(target),
                    """SELECT JSON_ARRAY_LENGTH(JSON_PARSE('[1, 2, 3]'))""",
                )

        # Postgres JSONB and JSONB chains emit JSONB_ARRAY_LENGTH
        self.assertEqual(
            parse_one("SELECT ARRAY_SIZE(CAST(s AS JSONB)['items'])", read="postgres").sql(
                "postgres"
            ),
            "SELECT CASE WHEN JSONB_TYPEOF(CAST(s AS JSONB)['items']) = 'array' THEN JSONB_ARRAY_LENGTH(CAST(s AS JSONB)['items']) END",
        )
        jb_ann = annotate_types(
            parse_one("SELECT ARRAY_SIZE(t.jb) FROM t", read="snowflake"),
            schema={"t": {"jb": "JSONB"}},
            dialect="postgres",
        )
        self.assertEqual(
            jb_ann.sql("postgres"),
            "SELECT CASE WHEN JSONB_TYPEOF(t.jb) = 'array' THEN JSONB_ARRAY_LENGTH(t.jb) END FROM t",
        )

        # Positive controls: non-JSON arrays and 2-arg ARRAY_LENGTH stay unchanged
        arr = parse_one("SELECT ARRAY_SIZE(arr) FROM t", read="snowflake")
        self.assertEqual(arr.copy().sql("duckdb"), "SELECT ARRAY_LENGTH(arr) FROM t")
        self.assertEqual(arr.copy().sql("sqlite"), "SELECT ARRAY_LENGTH(arr) FROM t")
        self.assertEqual(arr.copy().sql("postgres"), "SELECT CARDINALITY(arr) FROM t")
        self.assertEqual(arr.copy().sql("trino"), "SELECT CARDINALITY(arr) FROM t")
        self.assertEqual(
            parse_one("SELECT ARRAY_LENGTH(arr, 1) FROM t", read="postgres").sql("postgres"),
            "SELECT ARRAY_LENGTH(arr, 1) FROM t",
        )

    def test_malformed_and_copy_false_idempotent(self):
        # 3-arg / 4-arg malformed from_arg_list calls must NOT trigger safe/is_literal flags
        three_arg = parse_one("SELECT PARSE_JSON(a, b, c)", error_level=ErrorLevel.IGNORE)
        self.assertEqual(three_arg.copy().sql("snowflake"), "SELECT PARSE_JSON(a)")
        self.assertEqual(three_arg.copy().sql("bigquery"), "SELECT PARSE_JSON(a, b)")
        self.assertEqual(three_arg.copy().sql("databricks"), "SELECT PARSE_JSON(a, b)")
        self.assertEqual(three_arg.copy().sql("duckdb"), "SELECT JSON(a)")
        self.assertEqual(three_arg.copy().sql("sqlite"), "SELECT a")
        self.assertEqual(three_arg.copy().sql("presto"), "SELECT JSON_PARSE(a, b)")

        four_arg = parse_one("SELECT PARSE_JSON(a, b, c, d)", error_level=ErrorLevel.IGNORE)
        self.assertEqual(four_arg.copy().sql("bigquery"), "SELECT PARSE_JSON(a, b)")
        self.assertEqual(four_arg.copy().sql("snowflake"), "SELECT PARSE_JSON(a)")

        # Already-wrapped SafeFunc / Try around ParseJSON(safe=True) must NOT double-wrap
        self.assertEqual(
            exp.SafeFunc(this=exp.ParseJSON(this=exp.column("s"), safe=True)).sql("bigquery"),
            "SAFE.PARSE_JSON(s)",
        )
        self.assertEqual(
            exp.Try(this=exp.ParseJSON(this=exp.column("s"), safe=True)).sql("presto"),
            "TRY(JSON_PARSE(s))",
        )

        for bad_sql, src in (
            ("SELECT TRY_PARSE_JSON()", "snowflake"),
            ("SELECT TRY_PARSE_JSON()", "databricks"),
            ("SELECT ARRAY_SIZE()", "snowflake"),
        ):
            bad_tree = parse_one(bad_sql, read=src, error_level=ErrorLevel.IGNORE)
            for target in (
                "duckdb",
                "sqlite",
                "postgres",
                "bigquery",
                "databricks",
                "presto",
                "trino",
                "athena",
                "snowflake",
            ):
                with self.subTest(bad_sql=bad_sql, target=target):
                    self.assertIsInstance(bad_tree.copy().sql(target), str)

        for sql in (
            "SELECT TRY_PARSE_JSON(s)",
            """SELECT ARRAY_SIZE(PARSE_JSON('[1, 2, 3]'))""",
            """SELECT ARRAY_SIZE(TRY_PARSE_JSON(s))""",
        ):
            for target in (
                "duckdb",
                "sqlite",
                "postgres",
                "bigquery",
                "databricks",
                "presto",
                "trino",
                "athena",
                "snowflake",
            ):
                with self.subTest(sql=sql, target=target):
                    tree = parse_one(sql, read="snowflake")
                    before = repr(tree)
                    first = tree.sql(target, copy=False)
                    second = tree.sql(target, copy=False)
                    self.assertEqual(first, second)
                    self.assertEqual(repr(tree), before)
                    for node in tree.walk():
                        for child in node.iter_expressions():
                            self.assertIs(child.parent, node)
