import sqlite3
import unittest

from sqlglot import ErrorLevel, parse_one


class TestBQS7SQLiteJSONValueScalarOnly(unittest.TestCase):
    def test_sqlite_live_bigquery_and_tsql_json_value_scalar_only(self):
        con = sqlite3.connect(":memory:")
        try:
            cases = [
                # Non-scalar values MUST return NULL (not serialized JSON object/array)
                ("""SELECT JSON_VALUE('{"a": {"b": 1}}', '$.a')""", "bigquery", (None,)),
                ("""SELECT JSON_VALUE('{"a": [1, 2]}', '$.a')""", "bigquery", (None,)),
                ("""SELECT JSON_EXTRACT_SCALAR('{"a": {"b": 1}}', '$.a')""", "bigquery", (None,)),
                ("""SELECT JSON_VALUE('{"a": {"b": 1}}', '$.a')""", "tsql", (None,)),
                ("""SELECT JSON_VALUE('{"a": [1, 2]}', '$.a')""", "tsql", (None,)),
                ("""SELECT JSON_VALUE(JSON '{"k": 1}')""", "bigquery", (None,)),
                ("""SELECT JSON_VALUE(JSON '[1, 2]')""", "bigquery", (None,)),
                # Scalar strings, numbers, booleans return TEXT (matching BigQuery/T-SQL)
                ("""SELECT JSON_VALUE('{"a": "hi"}', '$.a')""", "bigquery", ("hi",)),
                ("""SELECT JSON_VALUE('{"a": ""}', '$.a')""", "bigquery", ("",)),
                ("""SELECT JSON_VALUE(JSON '"scalar"')""", "bigquery", ("scalar",)),
                ("""SELECT JSON_VALUE('{"a": 42}', '$.a')""", "bigquery", ("42",)),
                ("""SELECT JSON_VALUE('{"a": -7}', '$.a')""", "tsql", ("-7",)),
                ("""SELECT JSON_VALUE('{"a": 3.14}', '$.a')""", "bigquery", ("3.14",)),
                ("""SELECT JSON_VALUE('{"a": true}', '$.a')""", "bigquery", ("true",)),
                ("""SELECT JSON_VALUE('{"a": false}', '$.a')""", "tsql", ("false",)),
                # JSON null, missing path, SQL NULL doc/path return NULL
                ("""SELECT JSON_VALUE('{"a": null}', '$.a')""", "bigquery", (None,)),
                ("""SELECT JSON_VALUE('{"a": 1}', '$.missing')""", "bigquery", (None,)),
                ("""SELECT JSON_VALUE(NULL, '$.a')""", "bigquery", (None,)),
                ("""SELECT JSON_VALUE('{"a": 1}', NULL)""", "bigquery", (None,)),
                # Quoted keys, dynamic paths, binary doc expressions, nested PARSE_JSON
                ("""SELECT JSON_VALUE('{"a.b": "ok"}', '$."a.b"')""", "bigquery", ("ok",)),
                ("""SELECT JSON_VALUE('{"a.b": [1]}', '$."a.b"')""", "bigquery", (None,)),
                ("""SELECT JSON_VALUE('{"a": "ok"}', '$.' || 'a')""", "bigquery", ("ok",)),
                ("""SELECT JSON_VALUE('{"a": ' || '42}', '$.a')""", "bigquery", ("42",)),
                (
                    """SELECT JSON_VALUE(PARSE_JSON(PARSE_JSON('{"a": ' || 'true}')), '$.a')""",
                    "bigquery",
                    ("true",),
                ),
            ]
            for src_sql, src_dialect, expected in cases:
                with self.subTest(src_dialect=src_dialect, src_sql=src_sql):
                    sqlite_sql = parse_one(src_sql, read=src_dialect).sql(
                        "sqlite", unsupported_level=ErrorLevel.RAISE
                    )
                    self.assertEqual(con.execute(sqlite_sql).fetchone(), expected, msg=sqlite_sql)

            # Real WHERE filtering on JSON_VALUE string/number/boolean must NOT lose rows
            con.execute("CREATE TABLE items (id INT, doc TEXT)")
            con.execute(
                """INSERT INTO items VALUES
                (1, '{"age": 42, "active": true, "meta": {"x": 1}}'),
                (2, '{"age": 10, "active": false, "meta": "leaf"}'),
                (3, '{"age": null, "active": true, "meta": [1, 2]}')"""
            )
            q_num = parse_one(
                "SELECT id FROM items WHERE JSON_VALUE(doc, '$.age') = '42' ORDER BY id",
                read="bigquery",
            ).sql("sqlite")
            self.assertEqual(con.execute(q_num).fetchall(), [(1,)], msg=q_num)

            q_bool = parse_one(
                "SELECT id FROM items WHERE JSON_VALUE(doc, '$.active') = 'true' ORDER BY id",
                read="tsql",
            ).sql("sqlite")
            self.assertEqual(con.execute(q_bool).fetchall(), [(1,), (3,)], msg=q_bool)

            q_scalar = parse_one(
                "SELECT id FROM items WHERE JSON_VALUE(doc, '$.meta') IS NOT NULL ORDER BY id",
                read="bigquery",
            ).sql("sqlite")
            self.assertEqual(con.execute(q_scalar).fetchall(), [(2,)], msg=q_scalar)

            # JSON subtype is stripped when feeding back into JSON_OBJECT
            val_sql = parse_one("""JSON_VALUE('{"a": 42}', '$.a')""", read="bigquery").sql("sqlite")
            self.assertEqual(
                con.execute(f"SELECT JSON_OBJECT('k', {val_sql})").fetchone(),
                ('{"k":"42"}',),
                msg=val_sql,
            )
        finally:
            con.close()

    def test_positive_controls_malformed_and_copy_false(self):
        # Non-scalar_only extractions stay untouched
        self.assertEqual(
            parse_one("SELECT x ->> '$.a'", read="sqlite").sql("sqlite"),
            "SELECT x ->> '$.a'",
        )
        self.assertEqual(
            parse_one("SELECT JSON_EXTRACT(x, '$.a')", read="sqlite").sql("sqlite"),
            "SELECT JSON_EXTRACT(x, '$.a')",
        )
        self.assertEqual(
            parse_one("SELECT JSON_EXTRACT_SCALAR(x, '$.y')").sql("sqlite"),
            "SELECT x ->> '$.y'",
        )

        # Malformed 0-arg call under ErrorLevel.IGNORE degrades cleanly
        bad_tree = parse_one("SELECT JSON_VALUE()", read="bigquery", error_level=ErrorLevel.IGNORE)
        self.assertIsInstance(bad_tree.sql("sqlite"), str)

        # copy=False idempotency & zero parent-pointer mutation
        for src_sql, src_dialect in (
            ("""SELECT JSON_VALUE('{"a": 42}', '$.a')""", "bigquery"),
            ("""SELECT JSON_VALUE('{"a": ' || '42}', '$.' || 'a')""", "bigquery"),
            ("""SELECT JSON_VALUE(doc, '$.a') FROM t""", "tsql"),
        ):
            with self.subTest(src_sql=src_sql, src_dialect=src_dialect):
                tree = parse_one(src_sql, read=src_dialect)
                before = repr(tree)
                first = tree.sql("sqlite", copy=False)
                second = tree.sql("sqlite", copy=False)
                self.assertEqual(first, second)
                self.assertEqual(repr(tree), before)
                for node in tree.walk():
                    for child in node.iter_expressions():
                        self.assertIs(child.parent, node)
