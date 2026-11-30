import sqlite3
import unittest

import duckdb

from sqlglot import ErrorLevel, UnsupportedError, parse_one
from sqlglot.optimizer.annotate_types import annotate_types


class TestBQS6JSONTypedAccessors(unittest.TestCase):
    def test_duckdb_live_string_bool_float64_int64(self):
        con = duckdb.connect()
        try:
            cases = [
                ("""SELECT STRING(PARSE_JSON('"hello"'))""", ("hello",)),
                ("""SELECT STRING(PARSE_JSON('null'))""", (None,)),
                ("""SELECT STRING(JSON_QUERY(JSON '{"a": "hi"}', '$.a'))""", ("hi",)),
                ("""SELECT 'prefix:' || STRING(PARSE_JSON('"hello"'))""", ("prefix:hello",)),
                ("""SELECT STRING(PARSE_JSON('"hello"')) = 'hello'""", (True,)),
                ("""SELECT STRING(CAST('"hello"' AS JSON))""", ("hello",)),
                ("""SELECT STRING(TO_JSON('hello'))""", ("hello",)),
                ("""SELECT BOOL(PARSE_JSON('true'))""", (True,)),
                ("""SELECT BOOL(PARSE_JSON('false'))""", (False,)),
                ("""SELECT BOOL(PARSE_JSON('null'))""", (None,)),
                ("""SELECT BOOL(JSON_QUERY(JSON '{"flag": true}', '$.flag'))""", (True,)),
                ("""SELECT FLOAT64(PARSE_JSON('9.8'))""", (9.8,)),
                ("""SELECT FLOAT64(PARSE_JSON('null'))""", (None,)),
                ("""SELECT FLOAT64(JSON_QUERY(JSON '{"v": 9.8}', '$.v'))""", (9.8,)),
                ("""SELECT INT64(PARSE_JSON('2000'))""", (2000,)),
                ("""SELECT INT64(PARSE_JSON('null'))""", (None,)),
            ]
            for bq_sql, expected in cases:
                with self.subTest(bq_sql=bq_sql):
                    duck_sql = parse_one(bq_sql, read="bigquery").sql(
                        "duckdb", unsupported_level=ErrorLevel.RAISE
                    )
                    self.assertEqual(con.execute(duck_sql).fetchone(), expected, msg=duck_sql)

            # Annotated JSON column also unquotes and preserves SQL NULL
            con.execute("""CREATE TABLE t (id INT, j JSON)""")
            con.execute("""INSERT INTO t VALUES (1, '"hello"'), (2, 'null'), (3, NULL)""")
            col_tree = annotate_types(
                parse_one("SELECT t.id, STRING(t.j) FROM t ORDER BY t.id", read="bigquery"),
                schema={"t": {"id": "INT", "j": "JSON"}},
                dialect="bigquery",
            )
            col_sql = col_tree.sql("duckdb", unsupported_level=ErrorLevel.RAISE)
            self.assertEqual(
                con.execute(col_sql).fetchall(),
                [(1, "hello"), (2, None), (3, None)],
                msg=col_sql,
            )
        finally:
            con.close()

    def test_sqlite_live_string_bool_float64_int64(self):
        con = sqlite3.connect(":memory:")
        try:
            cases = [
                ("""SELECT STRING(PARSE_JSON('"hello"'))""", ("hello",)),
                ("""SELECT STRING(PARSE_JSON('null'))""", (None,)),
                ("""SELECT STRING(JSON_QUERY(JSON '{"a": "hi"}', '$.a'))""", ("hi",)),
                ("""SELECT 'prefix:' || STRING(PARSE_JSON('"hello"'))""", ("prefix:hello",)),
                ("""SELECT STRING(PARSE_JSON('"' || 'hi' || '"'))""", ("hi",)),
                ("""SELECT STRING(CAST('"hello"' AS JSON))""", ("hello",)),
                ("""SELECT BOOL(PARSE_JSON('true'))""", (1,)),
                ("""SELECT BOOL(PARSE_JSON('false'))""", (0,)),
                ("""SELECT BOOL(PARSE_JSON('null'))""", (None,)),
                ("""SELECT BOOL(JSON_QUERY(JSON '{"flag": true}', '$.flag'))""", (1,)),
                ("""SELECT FLOAT64(PARSE_JSON('9.8'))""", (9.8,)),
                ("""SELECT FLOAT64(PARSE_JSON('null'))""", (None,)),
                ("""SELECT FLOAT64(JSON_QUERY(JSON '{"v": 9.8}', '$.v'))""", (9.8,)),
                ("""SELECT INT64(PARSE_JSON('2000'))""", (2000,)),
                ("""SELECT INT64(PARSE_JSON('null'))""", (None,)),
                ("""SELECT INT64(JSON_QUERY(JSON '{"k": null}', '$.k'))""", (None,)),
                ("""SELECT INT64(PARSE_JSON(PARSE_JSON(10 + 'null')))""", (10,)),
            ]
            for bq_sql, expected in cases:
                with self.subTest(bq_sql=bq_sql):
                    sqlite_sql = parse_one(bq_sql, read="bigquery").sql(
                        "sqlite", unsupported_level=ErrorLevel.RAISE
                    )
                    self.assertEqual(con.execute(sqlite_sql).fetchone(), expected, msg=sqlite_sql)

            # Annotated JSON column also unquotes and preserves SQL NULL
            con.execute("""CREATE TABLE t (id INT, j TEXT)""")
            con.execute("""INSERT INTO t VALUES (1, '"hello"'), (2, 'null'), (3, NULL)""")
            col_tree = annotate_types(
                parse_one("SELECT t.id, STRING(t.j) FROM t ORDER BY t.id", read="bigquery"),
                schema={"t": {"id": "INT", "j": "JSON"}},
                dialect="bigquery",
            )
            col_sql = col_tree.sql("sqlite", unsupported_level=ErrorLevel.RAISE)
            self.assertEqual(
                con.execute(col_sql).fetchall(),
                [(1, "hello"), (2, None), (3, None)],
                msg=col_sql,
            )
        finally:
            con.close()

    def test_postgres_redshift_and_other_dialects(self):
        # Postgres extracts root scalar text before casting (avoiding json->scalar cast errors)
        self.assertEqual(
            parse_one("""SELECT STRING(PARSE_JSON('"hello"'))""", read="bigquery").sql("postgres"),
            """SELECT JSON_EXTRACT_PATH_TEXT(CAST('"hello"' AS JSON), VARIADIC '{}')""",
        )
        self.assertEqual(
            parse_one("""SELECT BOOL(PARSE_JSON('true'))""", read="bigquery").sql("postgres"),
            """SELECT CAST(JSON_EXTRACT_PATH_TEXT(CAST('true' AS JSON), VARIADIC '{}') AS BOOLEAN)""",
        )
        self.assertEqual(
            parse_one("""SELECT FLOAT64(PARSE_JSON('9.8'))""", read="bigquery").sql("postgres"),
            """SELECT CAST(JSON_EXTRACT_PATH_TEXT(CAST('9.8' AS JSON), VARIADIC '{}') AS DOUBLE PRECISION)""",
        )
        self.assertEqual(
            parse_one("""SELECT INT64(PARSE_JSON('2000'))""", read="bigquery").sql("postgres"),
            """SELECT CAST(JSON_EXTRACT_PATH_TEXT(CAST('2000' AS JSON), VARIADIC '{}') AS BIGINT)""",
        )

        # Typed JSONB column in Postgres uses #>> '{}' (with parens in operator context)
        jb_str = annotate_types(
            parse_one("SELECT 'p:' || STRING(t.jb) FROM t", read="bigquery"),
            schema={"t": {"jb": "JSONB"}},
            dialect="bigquery",
        )
        self.assertEqual(jb_str.sql("postgres"), "SELECT 'p:' || (t.jb #>> '{}') FROM t")

        jb_bool = annotate_types(
            parse_one("SELECT BOOL(t.jb) FROM t", read="bigquery"),
            schema={"t": {"jb": "JSONB"}},
            dialect="bigquery",
        )
        self.assertEqual(jb_bool.sql("postgres"), "SELECT CAST(t.jb #>> '{}' AS BOOLEAN) FROM t")

        # JSONB -> extract chains in Postgres must also use #>> '{}' (not json_extract_path_text)
        jb_chain = annotate_types(
            parse_one(
                "SELECT STRING(t.jb -> 'a'), INT64(t.jb -> 'a' -> 'b') FROM t", read="postgres"
            ),
            schema={"t": {"jb": "JSONB"}},
            dialect="postgres",
        )
        self.assertEqual(
            jb_chain.sql("postgres"),
            "SELECT (t.jb -> 'a') #>> '{}', CAST((t.jb -> 'a' -> 'b') #>> '{}' AS BIGINT) FROM t",
        )
        self.assertEqual(
            parse_one("SELECT STRING(CAST(s AS JSONB) -> 'a') FROM t", read="postgres").sql(
                "postgres"
            ),
            "SELECT (CAST(s AS JSONB) -> 'a') #>> '{}' FROM t",
        )
        # Positive control: explicit CAST to JSON stops JSONB propagation
        jb_to_json = annotate_types(
            parse_one("SELECT STRING(CAST(t.jb AS JSON) -> 'a') FROM t", read="postgres"),
            schema={"t": {"jb": "JSONB"}},
            dialect="postgres",
        )
        self.assertEqual(
            jb_to_json.sql("postgres"),
            "SELECT JSON_EXTRACT_PATH_TEXT(CAST(t.jb AS JSON) -> 'a', VARIADIC '{}') FROM t",
        )

        # Parenthesized STRING(...) must not emit redundant double parentheses
        self.assertEqual(
            parse_one("""SELECT (STRING(PARSE_JSON('"hi"')))""", read="bigquery").sql("sqlite"),
            """SELECT ('"hi"' ->> '$')""",
        )
        jb_paren = annotate_types(
            parse_one("SELECT (STRING(t.jb)) FROM t", read="bigquery"),
            schema={"t": {"jb": "JSONB"}},
            dialect="bigquery",
        )
        self.assertEqual(jb_paren.sql("postgres"), "SELECT (t.jb #>> '{}') FROM t")

        # Malformed 0-arg calls under ErrorLevel.IGNORE must degrade cleanly without AttributeError
        for malformed in ("SELECT STRING()", "SELECT INT64()", "SELECT FLOAT64()", "SELECT BOOL()"):
            tree = parse_one(malformed, read="bigquery", error_level=ErrorLevel.IGNORE)
            for target in ("duckdb", "sqlite", "postgres", "redshift", "snowflake", "bigquery"):
                with self.subTest(malformed=malformed, target=target):
                    self.assertIsInstance(tree.copy().sql(target), str)

        # Redshift uses SUPER casts, NOT Postgres VARIADIC '{}'
        self.assertEqual(
            parse_one("""SELECT STRING(PARSE_JSON('"hello"'))""", read="bigquery").sql("redshift"),
            """SELECT CAST(JSON_PARSE('"hello"') AS VARCHAR)""",
        )
        self.assertEqual(
            parse_one("""SELECT BOOL(PARSE_JSON('true'))""", read="bigquery").sql("redshift"),
            """SELECT CAST(JSON_PARSE('true') AS BOOLEAN)""",
        )
        self.assertEqual(
            parse_one("""SELECT FLOAT64(PARSE_JSON('9.8'))""", read="bigquery").sql("redshift"),
            """SELECT CAST(JSON_PARSE('9.8') AS DOUBLE PRECISION)""",
        )
        self.assertEqual(
            parse_one("""SELECT INT64(PARSE_JSON('2000'))""", read="bigquery").sql("redshift"),
            """SELECT CAST(JSON_PARSE('2000') AS BIGINT)""",
        )

        # Snowflake / Databricks / Trino / Spark cast cleanly (no J_S_O_N_BOOL or FLOAT64 fallback)
        self.assertEqual(
            parse_one("""SELECT BOOL(PARSE_JSON('true'))""", read="bigquery").sql("snowflake"),
            """SELECT CAST(PARSE_JSON('true') AS BOOLEAN)""",
        )
        self.assertEqual(
            parse_one("""SELECT FLOAT64(PARSE_JSON('9.8'))""", read="bigquery").sql("snowflake"),
            """SELECT CAST(PARSE_JSON('9.8') AS DOUBLE)""",
        )
        self.assertEqual(
            parse_one("""SELECT BOOL(PARSE_JSON('true'))""", read="bigquery").sql("trino"),
            """SELECT CAST(JSON_PARSE('true') AS BOOLEAN)""",
        )
        self.assertEqual(
            parse_one("""SELECT FLOAT64(PARSE_JSON('9.8'))""", read="bigquery").sql("databricks"),
            """SELECT CAST(PARSE_JSON('9.8') AS DOUBLE)""",
        )

        # BigQuery round-trips untouched (including wide_number_mode)
        self.assertEqual(
            parse_one(
                "SELECT FLOAT64(PARSE_JSON('9.8'), wide_number_mode => 'round')", read="bigquery"
            ).sql("bigquery", unsupported_level=ErrorLevel.RAISE),
            "SELECT FLOAT64(PARSE_JSON('9.8'), wide_number_mode => 'round')",
        )
        # Non-BigQuery warns/raises on unsupported wide_number_mode argument
        for target in ("duckdb", "sqlite", "postgres", "snowflake"):
            with self.subTest(target=target):
                with self.assertRaises(UnsupportedError):
                    parse_one(
                        "SELECT FLOAT64(PARSE_JSON('9.8'), wide_number_mode => 'round')",
                        read="bigquery",
                    ).sql(target, unsupported_level=ErrorLevel.RAISE)

        # Untyped STRING(a) stays CAST (preserves BigQuery timestamp/general STRING behavior)
        self.assertEqual(
            parse_one("SELECT STRING(a)", read="bigquery").sql("duckdb"), "SELECT CAST(a AS TEXT)"
        )
        self.assertEqual(
            parse_one("SELECT STRING(a)", read="bigquery").sql("sqlite"), "SELECT CAST(a AS TEXT)"
        )
        self.assertEqual(
            parse_one("SELECT STRING(a)", read="bigquery").sql("postgres"),
            "SELECT CAST(a AS VARCHAR)",
        )

    def test_copy_false_idempotent(self):
        queries = [
            """SELECT STRING(PARSE_JSON('"hello"'))""",
            """SELECT 'p:' || STRING(JSON_QUERY(JSON '{"a": "hi"}', '$.a'))""",
            """SELECT BOOL(PARSE_JSON('true'))""",
            """SELECT FLOAT64(PARSE_JSON('9.8'))""",
            """SELECT INT64(PARSE_JSON('2000'))""",
        ]
        for sql in queries:
            for target in ("duckdb", "sqlite", "postgres", "redshift", "snowflake", "bigquery"):
                with self.subTest(sql=sql, target=target):
                    tree = parse_one(sql, read="bigquery")
                    before = repr(tree)
                    first = tree.sql(target, copy=False)
                    second = tree.sql(target, copy=False)
                    self.assertEqual(first, second)
                    self.assertEqual(repr(tree), before)
                    for node in tree.walk():
                        for child in node.iter_expressions():
                            self.assertIs(child.parent, node)
