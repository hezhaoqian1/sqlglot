import sqlite3
import unittest

import duckdb

from sqlglot import ErrorLevel, UnsupportedError, parse_one
from sqlglot.optimizer.annotate_types import annotate_types


class TestBQS5SFS3JSONTypeAndTypeof(unittest.TestCase):
    def test_duckdb_live_bigquery_and_postgres_json_type(self):
        con = duckdb.connect()
        try:
            cases = [
                ("""SELECT JSON_TYPE(PARSE_JSON('{"a": 1}'))""", ("object",)),
                ("""SELECT JSON_TYPE(PARSE_JSON('[1, 2]'))""", ("array",)),
                ("""SELECT JSON_TYPE(PARSE_JSON('"hi"'))""", ("string",)),
                ("""SELECT JSON_TYPE(PARSE_JSON('0'))""", ("number",)),
                ("""SELECT JSON_TYPE(PARSE_JSON('42'))""", ("number",)),
                ("""SELECT JSON_TYPE(PARSE_JSON('-42'))""", ("number",)),
                ("""SELECT JSON_TYPE(PARSE_JSON('3.14'))""", ("number",)),
                ("""SELECT JSON_TYPE(PARSE_JSON('99999999999999999999999999999'))""", ("number",)),
                ("""SELECT JSON_TYPE(PARSE_JSON('true'))""", ("boolean",)),
                ("""SELECT JSON_TYPE(PARSE_JSON('false'))""", ("boolean",)),
                ("""SELECT JSON_TYPE(PARSE_JSON('null'))""", ("null",)),
                ("""SELECT JSON_TYPE(JSON_QUERY(JSON '{"a": "hi"}', '$.a'))""", ("string",)),
                ("""SELECT JSON_TYPE(JSON_QUERY(JSON '{"a": 1}', '$.missing'))""", (None,)),
                ("""SELECT JSON_TYPE(CAST(NULL AS JSON))""", (None,)),
            ]
            for bq_sql, expected in cases:
                with self.subTest(bq_sql=bq_sql):
                    duck_sql = parse_one(bq_sql, read="bigquery").sql(
                        "duckdb", unsupported_level=ErrorLevel.RAISE
                    )
                    self.assertEqual(con.execute(duck_sql).fetchone(), expected, msg=duck_sql)

            # Postgres JSON_TYPEOF -> DuckDB produces identical lowercase 6-value JSON types
            pg_duck = parse_one(
                """SELECT JSON_TYPEOF(CAST('"hi"' AS JSON))""", read="postgres"
            ).sql("duckdb", unsupported_level=ErrorLevel.RAISE)
            self.assertEqual(con.execute(pg_duck).fetchone(), ("string",), msg=pg_duck)

            # Native DuckDB JSON_TYPE stays untouched (preserves 'OBJECT', 'VARCHAR', etc.)
            native_duck = parse_one("""SELECT JSON_TYPE(JSON('{"a": 1}'))""", read="duckdb").sql(
                "duckdb"
            )
            self.assertEqual(native_duck, """SELECT JSON_TYPE(JSON('{"a": 1}'))""")
            self.assertEqual(con.execute(native_duck).fetchone(), ("OBJECT",))
        finally:
            con.close()

    def test_sqlite_live_bigquery_and_postgres_json_type(self):
        con = sqlite3.connect(":memory:")
        try:
            cases = [
                ("""SELECT JSON_TYPE(PARSE_JSON('{"a": 1}'))""", ("object",)),
                ("""SELECT JSON_TYPE(PARSE_JSON('[1, 2]'))""", ("array",)),
                ("""SELECT JSON_TYPE(PARSE_JSON('"hi"'))""", ("string",)),
                ("""SELECT JSON_TYPE(PARSE_JSON('0'))""", ("number",)),
                ("""SELECT JSON_TYPE(PARSE_JSON('-42'))""", ("number",)),
                ("""SELECT JSON_TYPE(PARSE_JSON('3.14'))""", ("number",)),
                ("""SELECT JSON_TYPE(PARSE_JSON('true'))""", ("boolean",)),
                ("""SELECT JSON_TYPE(PARSE_JSON('false'))""", ("boolean",)),
                ("""SELECT JSON_TYPE(PARSE_JSON('null'))""", ("null",)),
                ("""SELECT JSON_TYPE(JSON_QUERY(JSON '{"a": "hi"}', '$.a'))""", ("string",)),
                ("""SELECT JSON_TYPE(JSON_QUERY(JSON '{"a": 1}', '$.missing'))""", (None,)),
                ("""SELECT JSON_TYPE(CAST(NULL AS JSON))""", (None,)),
            ]
            for bq_sql, expected in cases:
                with self.subTest(bq_sql=bq_sql):
                    sqlite_sql = parse_one(bq_sql, read="bigquery").sql(
                        "sqlite", unsupported_level=ErrorLevel.RAISE
                    )
                    self.assertEqual(con.execute(sqlite_sql).fetchone(), expected, msg=sqlite_sql)

            # Postgres JSON_TYPEOF -> SQLite produces identical lowercase 6-value JSON types
            pg_sqlite = parse_one(
                """SELECT JSON_TYPEOF(CAST('true' AS JSON))""", read="postgres"
            ).sql("sqlite", unsupported_level=ErrorLevel.RAISE)
            self.assertEqual(con.execute(pg_sqlite).fetchone(), ("boolean",), msg=pg_sqlite)

            # Native SQLite JSON_TYPE (1-arg and 2-arg) stays untouched
            native_1 = parse_one("""SELECT JSON_TYPE('"hi"')""", read="sqlite").sql("sqlite")
            self.assertEqual(native_1, """SELECT JSON_TYPE('"hi"')""")
            self.assertEqual(con.execute(native_1).fetchone(), ("text",))
            native_2 = parse_one("""SELECT JSON_TYPE('{"a": "hi"}', '$.a')""", read="sqlite").sql(
                "sqlite"
            )
            self.assertEqual(native_2, """SELECT JSON_TYPE('{"a": "hi"}', '$.a')""")
            self.assertEqual(con.execute(native_2).fetchone(), ("text",))
        finally:
            con.close()

    def test_duckdb_and_sqlite_live_snowflake_typeof_json(self):
        cases = [
            ("""SELECT TYPEOF(PARSE_JSON('{"a": 1}'))""", ("OBJECT",)),
            ("""SELECT TYPEOF(PARSE_JSON('[1, 2]'))""", ("ARRAY",)),
            ("""SELECT TYPEOF(PARSE_JSON('"hi"'))""", ("VARCHAR",)),
            ("""SELECT TYPEOF(PARSE_JSON('0'))""", ("INTEGER",)),
            ("""SELECT TYPEOF(PARSE_JSON('42'))""", ("INTEGER",)),
            ("""SELECT TYPEOF(PARSE_JSON('-42'))""", ("INTEGER",)),
            ("""SELECT TYPEOF(PARSE_JSON('3.14'))""", ("DOUBLE",)),
            ("""SELECT TYPEOF(PARSE_JSON('true'))""", ("BOOLEAN",)),
            ("""SELECT TYPEOF(PARSE_JSON('false'))""", ("BOOLEAN",)),
            ("""SELECT TYPEOF(PARSE_JSON('null'))""", ("NULL_VALUE",)),
            ("""SELECT TYPEOF(PARSE_JSON('{"a": 42}'):a)""", ("INTEGER",)),
            ("""SELECT TYPEOF(PARSE_JSON('{"a": "hi"}'):a)""", ("VARCHAR",)),
            ("""SELECT TYPEOF(PARSE_JSON('{"a": null}'):a)""", ("NULL_VALUE",)),
            ("""SELECT TYPEOF(CAST(NULL AS JSON))""", (None,)),
        ]

        dcon = duckdb.connect()
        try:
            for sf_sql, expected in cases:
                with self.subTest(engine="duckdb", sf_sql=sf_sql):
                    duck_sql = parse_one(sf_sql, read="snowflake").sql(
                        "duckdb", unsupported_level=ErrorLevel.RAISE
                    )
                    self.assertEqual(dcon.execute(duck_sql).fetchone(), expected, msg=duck_sql)

            # Annotated VARIANT column in Snowflake -> DuckDB
            dcon.execute("CREATE TABLE t (id INT, v JSON)")
            dcon.execute("""INSERT INTO t VALUES (1, '{"a": 1}'), (2, 'null'), (3, NULL)""")
            col_tree = annotate_types(
                parse_one("SELECT t.id, TYPEOF(t.v) FROM t ORDER BY t.id", read="snowflake"),
                schema={"t": {"id": "INT", "v": "VARIANT"}},
                dialect="snowflake",
            )
            col_sql = col_tree.sql("duckdb", unsupported_level=ErrorLevel.RAISE)
            self.assertEqual(
                dcon.execute(col_sql).fetchall(),
                [(1, "OBJECT"), (2, "NULL_VALUE"), (3, None)],
                msg=col_sql,
            )

            # Native DuckDB TYPEOF(JSON(...)) stays untouched (returns 'JSON')
            native_duck = parse_one("""SELECT TYPEOF(JSON('{"a": 1}'))""", read="duckdb").sql(
                "duckdb"
            )
            self.assertEqual(native_duck, """SELECT TYPEOF(JSON('{"a": 1}'))""")
            self.assertEqual(dcon.execute(native_duck).fetchone(), ("JSON",))
        finally:
            dcon.close()

        scon = sqlite3.connect(":memory:")
        try:
            for sf_sql, expected in cases:
                with self.subTest(engine="sqlite", sf_sql=sf_sql):
                    sqlite_sql = parse_one(sf_sql, read="snowflake").sql(
                        "sqlite", unsupported_level=ErrorLevel.RAISE
                    )
                    self.assertEqual(scon.execute(sqlite_sql).fetchone(), expected, msg=sqlite_sql)

            # Native SQLite TYPEOF(...) stays untouched (returns 'text')
            native_sqlite = parse_one("""SELECT TYPEOF('{"a": 1}')""", read="sqlite").sql("sqlite")
            self.assertEqual(native_sqlite, """SELECT TYPEOF('{"a": 1}')""")
            self.assertEqual(scon.execute(native_sqlite).fetchone(), ("text",))
        finally:
            scon.close()

    def test_cross_dialect_postgres_redshift_bigquery_snowflake_and_guards(self):
        # BigQuery JSON_TYPE -> Postgres JSON_TYPEOF, Redshift JSON_TYPEOF, Snowflake CASE TYPEOF
        bq_tree = parse_one("""SELECT JSON_TYPE(PARSE_JSON('{"a": 1}'))""", read="bigquery")
        self.assertEqual(
            bq_tree.copy().sql("postgres"),
            """SELECT JSON_TYPEOF(CAST('{"a": 1}' AS JSON))""",
        )
        self.assertEqual(
            bq_tree.copy().sql("redshift"),
            """SELECT JSON_TYPEOF(JSON_PARSE('{"a": 1}'))""",
        )
        self.assertEqual(
            bq_tree.copy().sql("snowflake"),
            """SELECT CASE TYPEOF(PARSE_JSON('{"a": 1}')) WHEN 'OBJECT' THEN 'object' WHEN 'ARRAY' THEN 'array' WHEN 'VARCHAR' THEN 'string' WHEN 'INTEGER' THEN 'number' WHEN 'DECIMAL' THEN 'number' WHEN 'DOUBLE' THEN 'number' WHEN 'FIXED' THEN 'number' WHEN 'BOOLEAN' THEN 'boolean' WHEN 'NULL_VALUE' THEN 'null' END""",
        )

        # Postgres JSON_TYPEOF / JSONB_TYPEOF round-trip and BigQuery/Redshift transpilation
        self.assertEqual(
            parse_one("SELECT JSON_TYPEOF(x)", read="postgres").sql("postgres"),
            "SELECT JSON_TYPEOF(x)",
        )
        self.assertEqual(
            parse_one("SELECT JSONB_TYPEOF(x)", read="postgres").sql("postgres"),
            "SELECT JSONB_TYPEOF(x)",
        )
        self.assertEqual(
            parse_one("SELECT JSONB_TYPEOF(x)", read="postgres").sql("bigquery"),
            "SELECT JSON_TYPE(x)",
        )
        self.assertEqual(
            parse_one("SELECT JSONB_TYPEOF(x)", read="postgres").sql("redshift"),
            "SELECT JSON_TYPEOF(x)",
        )

        # Typed JSONB and JSONB -> 'a' chains in Postgres use JSONB_TYPEOF
        jb_tree = annotate_types(
            parse_one("SELECT JSON_TYPE(t.jb), JSON_TYPE(t.jb -> 'a') FROM t", read="postgres"),
            schema={"t": {"jb": "JSONB"}},
            dialect="postgres",
        )
        self.assertEqual(
            jb_tree.sql("postgres"),
            "SELECT JSONB_TYPEOF(t.jb), JSONB_TYPEOF(t.jb -> 'a') FROM t",
        )

        # Snowflake TYPEOF(PARSE_JSON(...)) -> Postgres JSON_TYPEOF, Redshift JSON_TYPEOF, BigQuery JSON_TYPE
        sf_tree = parse_one("""SELECT TYPEOF(PARSE_JSON('{"a": 1}'))""", read="snowflake")
        self.assertEqual(
            sf_tree.copy().sql("postgres"),
            """SELECT JSON_TYPEOF(CAST('{"a": 1}' AS JSON))""",
        )
        self.assertEqual(
            sf_tree.copy().sql("redshift"),
            """SELECT JSON_TYPEOF(JSON_PARSE('{"a": 1}'))""",
        )
        self.assertEqual(
            sf_tree.copy().sql("bigquery"),
            """SELECT JSON_TYPE(PARSE_JSON('{"a": 1}'))""",
        )
        # Non-JSON TYPEOF(1) -> Postgres PG_TYPEOF(1), DuckDB TYPEOF(1), Snowflake TYPEOF(1)
        self.assertEqual(
            parse_one("SELECT TYPEOF(1)", read="snowflake").sql("postgres"),
            "SELECT PG_TYPEOF(1)",
        )
        self.assertEqual(
            parse_one("SELECT TYPEOF(1)", read="snowflake").sql("duckdb"),
            "SELECT TYPEOF(1)",
        )
        self.assertEqual(
            parse_one("SELECT TYPEOF(1)", read="snowflake").sql("snowflake"),
            "SELECT TYPEOF(1)",
        )
        # DuckDB SQL-type TYPEOF(JSON(...)) stays PG_TYPEOF in Postgres and TYPEOF in BigQuery
        duck_typeof = parse_one("""SELECT TYPEOF(JSON('{"a": 1}'))""", read="duckdb")
        self.assertEqual(
            duck_typeof.copy().sql("postgres"),
            """SELECT PG_TYPEOF(CAST('{"a": 1}' AS JSON))""",
        )
        self.assertEqual(
            duck_typeof.copy().sql("bigquery"),
            """SELECT TYPEOF(PARSE_JSON('{"a": 1}'))""",
        )

        # 2-arg JSON_TYPE(doc, path) raises UnsupportedError in Postgres/Snowflake
        two_arg = parse_one("""SELECT JSON_TYPE('{"a": 1}', '$.a')""", read="sqlite")
        for target in ("postgres", "redshift", "snowflake"):
            with self.subTest(target=target):
                with self.assertRaises(UnsupportedError):
                    two_arg.copy().sql(target, unsupported_level=ErrorLevel.RAISE)

        # Malformed 0-arg calls under ErrorLevel.IGNORE degrade cleanly without crash
        for bad_sql, src in (
            ("SELECT JSON_TYPE()", "bigquery"),
            ("SELECT JSON_TYPEOF()", "postgres"),
            ("SELECT JSONB_TYPEOF()", "postgres"),
            ("SELECT TYPEOF()", "snowflake"),
        ):
            bad_tree = parse_one(bad_sql, read=src, error_level=ErrorLevel.IGNORE)
            for target in ("duckdb", "sqlite", "postgres", "redshift", "snowflake", "bigquery"):
                with self.subTest(bad_sql=bad_sql, target=target):
                    self.assertIsInstance(bad_tree.copy().sql(target), str)

    def test_copy_false_idempotent(self):
        queries = [
            ("""SELECT JSON_TYPE(PARSE_JSON('{"a": 1}'))""", "bigquery"),
            ("""SELECT JSON_TYPEOF(CAST('{"a": 1}' AS JSON))""", "postgres"),
            ("""SELECT TYPEOF(PARSE_JSON('{"a": 1}'))""", "snowflake"),
        ]
        for sql, src in queries:
            for target in ("duckdb", "sqlite", "postgres", "redshift", "snowflake", "bigquery"):
                with self.subTest(sql=sql, src=src, target=target):
                    tree = parse_one(sql, read=src)
                    before = repr(tree)
                    first = tree.sql(target, copy=False)
                    second = tree.sql(target, copy=False)
                    self.assertEqual(first, second)
                    self.assertEqual(repr(tree), before)
                    for node in tree.walk():
                        for child in node.iter_expressions():
                            self.assertIs(child.parent, node)
