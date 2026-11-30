import sqlite3
import unittest

import duckdb

from sqlglot import ErrorLevel, UnsupportedError, parse_one
from sqlglot.optimizer.annotate_types import annotate_types


class TestSFS4bObjectAggAndJSONFormat(unittest.TestCase):
    def test_duckdb_and_sqlite_live_object_agg(self):
        dcon = duckdb.connect()
        try:
            dcon.execute("CREATE TABLE kv (g INT, k VARCHAR, v INT)")
            dcon.execute(
                "INSERT INTO kv VALUES "
                "(1, 'a', 1), (1, 'b', NULL), (1, NULL, 2), (1, 'c', 3), "
                "(2, NULL, 5), (2, 'd', NULL)"
            )
            grouped_sql = parse_one(
                "SELECT g, OBJECT_AGG(k, v) FROM kv GROUP BY g ORDER BY g",
                read="snowflake",
            ).sql("duckdb", unsupported_level=ErrorLevel.RAISE)
            self.assertEqual(
                dcon.execute(grouped_sql).fetchall(),
                [(1, '{"a":1,"c":3}'), (2, "{}")],
                msg=grouped_sql,
            )

            empty_sql = parse_one(
                "SELECT OBJECT_AGG(k, v) FROM kv WHERE 1 = 0",
                read="snowflake",
            ).sql("duckdb", unsupported_level=ErrorLevel.RAISE)
            self.assertEqual(dcon.execute(empty_sql).fetchall(), [("{}",)], msg=empty_sql)

            # JSON values & special characters in keys
            json_sql = parse_one(
                """SELECT OBJECT_AGG(k, v) FROM (VALUES ('a"b', PARSE_JSON('{"x": 1}')), (NULL, PARSE_JSON('2'))) AS t(k, v)""",
                read="snowflake",
            ).sql("duckdb", unsupported_level=ErrorLevel.RAISE)
            self.assertEqual(
                dcon.execute(json_sql).fetchone(),
                ('{"a\\"b":{"x":1}}',),
                msg=json_sql,
            )

            # Connector / predicate operands are parenthesized safely inside IS NULL
            pred_sql = parse_one(
                "SELECT OBJECT_AGG(k, v > 0 OR v = 0) FROM kv WHERE g = 1",
                read="snowflake",
            ).sql("duckdb", unsupported_level=ErrorLevel.RAISE)
            self.assertEqual(
                dcon.execute(pred_sql).fetchone(),
                ('{"a":true,"c":true}',),
                msg=pred_sql,
            )

            # Ordered OBJECT_AGG aligns key/value order and does not leak ORDER BY into FILTER
            ord_sql = parse_one(
                "SELECT OBJECT_AGG(k, v ORDER BY k DESC) FROM kv WHERE g = 1",
                read="snowflake",
            ).sql("duckdb", unsupported_level=ErrorLevel.RAISE)
            self.assertEqual(dcon.execute(ord_sql).fetchone(), ('{"c":3,"a":1}',), msg=ord_sql)

            # TYPEOF(OBJECT_AGG(k, v)) recognizes ObjectAgg as JSON -> 'OBJECT'
            typeof_sql = parse_one(
                "SELECT TYPEOF(OBJECT_AGG(k, v)) FROM kv WHERE g = 1",
                read="snowflake",
            ).sql("duckdb", unsupported_level=ErrorLevel.RAISE)
            self.assertEqual(dcon.execute(typeof_sql).fetchone(), ("OBJECT",), msg=typeof_sql)
        finally:
            dcon.close()

        scon = sqlite3.connect(":memory:")
        try:
            scon.execute("CREATE TABLE kv (g INT, k TEXT, v INT)")
            scon.execute(
                "INSERT INTO kv VALUES "
                "(1, 'a', 1), (1, 'b', NULL), (1, NULL, 2), (1, 'c', 3), "
                "(2, NULL, 5), (2, 'd', NULL)"
            )
            grouped_sql = parse_one(
                "SELECT g, OBJECT_AGG(k, v) FROM kv GROUP BY g ORDER BY g",
                read="snowflake",
            ).sql("sqlite", unsupported_level=ErrorLevel.RAISE)
            self.assertEqual(
                scon.execute(grouped_sql).fetchall(),
                [(1, '{"a":1,"c":3}'), (2, "{}")],
                msg=grouped_sql,
            )

            empty_sql = parse_one(
                "SELECT OBJECT_AGG(k, v) FROM kv WHERE 1 = 0",
                read="snowflake",
            ).sql("sqlite", unsupported_level=ErrorLevel.RAISE)
            self.assertEqual(scon.execute(empty_sql).fetchall(), [("{}",)], msg=empty_sql)

            pred_sql = parse_one(
                "SELECT OBJECT_AGG(k, v > 0 OR v = 0) FROM kv WHERE g = 1",
                read="snowflake",
            ).sql("sqlite", unsupported_level=ErrorLevel.RAISE)
            self.assertEqual(
                scon.execute(pred_sql).fetchone(),
                ('{"a":1,"c":1}',),
                msg=pred_sql,
            )

            # Ordered OBJECT_AGG in SQLite does not leak ORDER BY into FILTER
            ord_sql = parse_one(
                "SELECT OBJECT_AGG(k, v ORDER BY k DESC) FROM kv WHERE g = 1",
                read="snowflake",
            ).sql("sqlite", unsupported_level=ErrorLevel.RAISE)
            self.assertEqual(scon.execute(ord_sql).fetchone(), ('{"c":3,"a":1}',), msg=ord_sql)

            # PARSE_JSON values in SQLite OBJECT_AGG stay nested JSON objects (not escaped strings)
            json_val_sql = parse_one(
                """SELECT OBJECT_AGG(k, PARSE_JSON('{"x": 1}')) FROM kv WHERE g = 1""",
                read="snowflake",
            ).sql("sqlite", unsupported_level=ErrorLevel.RAISE)
            self.assertEqual(
                scon.execute(json_val_sql).fetchone(),
                ('{"a":{"x":1},"b":{"x":1},"c":{"x":1}}',),
                msg=json_val_sql,
            )

            # TYPEOF(OBJECT_AGG(k, v)) recognizes ObjectAgg as JSON -> 'OBJECT'
            typeof_sql = parse_one(
                "SELECT TYPEOF(OBJECT_AGG(k, v)) FROM kv WHERE g = 1",
                read="snowflake",
            ).sql("sqlite", unsupported_level=ErrorLevel.RAISE)
            self.assertEqual(scon.execute(typeof_sql).fetchone(), ("OBJECT",), msg=typeof_sql)
        finally:
            scon.close()

    def test_sqlite_object_agg_json_values_no_double_escaping(self):
        con = sqlite3.connect(":memory:")
        try:
            con.execute("CREATE TABLE jv (k TEXT, payload TEXT)")
            con.execute(
                """INSERT INTO jv VALUES
                ('obj', '{"x": 1}'),
                ('arr', '[10, 20]'),
                ('flag', 'true'),
                ('num', '42'),
                ('skipped_null', NULL),
                (NULL, '{"ignored": true}')"""
            )

            # 1) PARSE_JSON values stay native nested JSON, never double-escaped strings
            parse_sql = parse_one(
                "SELECT OBJECT_AGG(k, PARSE_JSON(payload)) FROM jv", read="snowflake"
            ).sql("sqlite", unsupported_level=ErrorLevel.RAISE)
            res = con.execute(parse_sql).fetchone()[0]
            self.assertEqual(
                res, '{"obj":{"x":1},"arr":[10,20],"flag":true,"num":42}', msg=parse_sql
            )
            self.assertEqual(
                con.execute(
                    "SELECT JSON_TYPE(?, '$.obj'), JSON_TYPE(?, '$.arr'), JSON_TYPE(?, '$.flag')",
                    (res, res, res),
                ).fetchone(),
                ("object", "array", "true"),
            )

            # 2) Ordered PARSE_JSON values preserve ordering AND avoid double-escaping
            ord_sql = parse_one(
                "SELECT OBJECT_AGG(k, PARSE_JSON(payload) ORDER BY k DESC) FROM jv",
                read="snowflake",
            ).sql("sqlite", unsupported_level=ErrorLevel.RAISE)
            self.assertEqual(
                con.execute(ord_sql).fetchone()[0],
                '{"obj":{"x":1},"num":42,"flag":true,"arr":[10,20]}',
                msg=ord_sql,
            )

            # 3) TRY_PARSE_JSON values stay nested JSON and skip invalid JSON as NULL
            con.execute("CREATE TABLE mixed (k TEXT, raw TEXT)")
            con.execute("""INSERT INTO mixed VALUES ('ok', '{"n": 2}'), ('bad', 'not json')""")
            try_sql = parse_one(
                "SELECT OBJECT_AGG(k, TRY_PARSE_JSON(raw)) FROM mixed", read="snowflake"
            ).sql("sqlite", unsupported_level=ErrorLevel.RAISE)
            self.assertEqual(con.execute(try_sql).fetchone()[0], '{"ok":{"n":2}}', msg=try_sql)

            # 4) JSON path extract values (PARSE_JSON(...):sub) stay nested JSON
            con.execute("CREATE TABLE nested (k TEXT, doc TEXT)")
            con.execute("""INSERT INTO nested VALUES ('p', '{"sub": [1, 2]}')""")
            path_sql = parse_one(
                "SELECT OBJECT_AGG(k, PARSE_JSON(doc):sub) FROM nested", read="snowflake"
            ).sql("sqlite", unsupported_level=ErrorLevel.RAISE)
            self.assertEqual(con.execute(path_sql).fetchone()[0], '{"p":[1,2]}', msg=path_sql)

            # 5) Schema-annotated VARIANT column stays nested JSON without double-escaping
            ann_tree = annotate_types(
                parse_one("SELECT OBJECT_AGG(jv.k, jv.payload) FROM jv", read="snowflake"),
                schema={"jv": {"k": "VARCHAR", "payload": "VARIANT"}},
                dialect="snowflake",
            )
            ann_sql = ann_tree.sql("sqlite", unsupported_level=ErrorLevel.RAISE)
            self.assertEqual(
                con.execute(ann_sql).fetchone()[0],
                '{"obj":{"x":1},"arr":[10,20],"flag":true,"num":42}',
                msg=ann_sql,
            )

            # 6) Positive control: untyped plain string column containing JSON text stays a string
            plain_sql = parse_one(
                "SELECT OBJECT_AGG(k, payload) FROM jv WHERE k = 'obj'", read="snowflake"
            ).sql("sqlite", unsupported_level=ErrorLevel.RAISE)
            plain_res = con.execute(plain_sql).fetchone()[0]
            self.assertEqual(
                con.execute("SELECT JSON_TYPE(?, '$.obj')", (plain_res,)).fetchone(),
                ("text",),
                msg=plain_sql,
            )
        finally:
            con.close()

    def test_sqlite_live_json_format(self):
        con = sqlite3.connect(":memory:")
        try:
            cases = [
                ("""SELECT TO_JSON(PARSE_JSON('{"a": 1}'))""", "snowflake", ('{"a":1}',)),
                ("""SELECT TO_JSON(CAST(NULL AS JSON))""", "snowflake", (None,)),
                ("""SELECT TO_JSON_STRING('hello')""", "bigquery", ('"hello"',)),
                ("""SELECT TO_JSON_STRING(42)""", "bigquery", ("42",)),
                ("""SELECT STRING(TO_JSON('hello'))""", "bigquery", ("hello",)),
                ("""SELECT JSON_FORMAT(JSON_PARSE('[1, 2]'))""", "presto", ("[1,2]",)),
            ]
            for src_sql, src_dialect, expected in cases:
                with self.subTest(src_dialect=src_dialect, src_sql=src_sql):
                    sqlite_sql = parse_one(src_sql, read=src_dialect).sql(
                        "sqlite", unsupported_level=ErrorLevel.RAISE
                    )
                    self.assertEqual(con.execute(sqlite_sql).fetchone(), expected, msg=sqlite_sql)
        finally:
            con.close()

    def test_postgres_redshift_and_guards(self):
        # Postgres OBJECT_AGG -> COALESCE(JSON_OBJECT_AGG(...) FILTER(...), CAST('{}' AS JSON))
        sf_agg = parse_one("SELECT OBJECT_AGG(k, v) FROM t", read="snowflake")
        self.assertEqual(
            sf_agg.copy().sql("postgres"),
            "SELECT COALESCE(JSON_OBJECT_AGG(k, v) FILTER(WHERE NOT k IS NULL AND NOT v IS NULL), CAST('{}' AS JSON)) FROM t",
        )
        self.assertEqual(sf_agg.copy().sql("snowflake"), "SELECT OBJECT_AGG(k, v) FROM t")
        # Redshift does not support Postgres JSON_OBJECT_AGG / FILTER
        self.assertEqual(sf_agg.copy().sql("redshift"), "SELECT OBJECT_AGG(k, v) FROM t")

        # Outer FILTER merges NOT NULL predicate instead of emitting double-FILTER or dropping NULL checks
        filtered = parse_one("SELECT OBJECT_AGG(k, v) FILTER (WHERE z > 0) FROM t")
        self.assertEqual(
            filtered.copy().sql("sqlite"),
            "SELECT JSON_GROUP_OBJECT(k, v) FILTER(WHERE z > 0 AND NOT k IS NULL AND NOT v IS NULL) FROM t",
        )
        self.assertEqual(
            filtered.copy().sql("postgres"),
            "SELECT COALESCE(JSON_OBJECT_AGG(k, v) FILTER(WHERE z > 0 AND NOT k IS NULL AND NOT v IS NULL), CAST('{}' AS JSON)) FROM t",
        )
        self.assertEqual(
            filtered.copy().sql("duckdb"),
            "SELECT COALESCE(TO_JSON(MAP(ARRAY_AGG(k) FILTER(WHERE z > 0 AND NOT k IS NULL AND NOT v IS NULL), ARRAY_AGG(v) FILTER(WHERE z > 0 AND NOT k IS NULL AND NOT v IS NULL))), CAST('{}' AS JSON)) FROM t",
        )

        # WITHIN GROUP must NOT emit invalid COALESCE(...) WITHIN GROUP or FILTER(...) WITHIN GROUP
        within = parse_one("SELECT OBJECT_AGG(k, v) WITHIN GROUP (ORDER BY k) FROM t")
        self.assertEqual(
            within.copy().sql("sqlite"),
            "SELECT JSON_GROUP_OBJECT(k, v) WITHIN GROUP (ORDER BY k) FROM t",
        )
        self.assertEqual(
            within.copy().sql("postgres"),
            "SELECT JSON_OBJECT_AGG(k, v) WITHIN GROUP (ORDER BY k NULLS FIRST) FROM t",
        )
        self.assertEqual(
            within.copy().sql("duckdb"),
            "SELECT OBJECT_AGG(k, v ORDER BY k NULLS FIRST) FROM t",
        )

        # Ordered OBJECT_AGG in Postgres does not leak ORDER BY into FILTER
        self.assertEqual(
            parse_one("SELECT OBJECT_AGG(k, v ORDER BY k DESC) FROM t", read="snowflake").sql(
                "postgres"
            ),
            "SELECT COALESCE(JSON_OBJECT_AGG(k, v ORDER BY k DESC) FILTER(WHERE NOT k IS NULL AND NOT v IS NULL), CAST('{}' AS JSON)) FROM t",
        )

        # TYPEOF(OBJECT_AGG(k, v)) in Postgres emits JSON_TYPEOF (not PG_TYPEOF)
        self.assertEqual(
            parse_one("SELECT TYPEOF(OBJECT_AGG(k, v)) FROM t", read="snowflake").sql("postgres"),
            "SELECT JSON_TYPEOF(COALESCE(JSON_OBJECT_AGG(k, v) FILTER(WHERE NOT k IS NULL AND NOT v IS NULL), CAST('{}' AS JSON))) FROM t",
        )

        # Postgres / Redshift JSONFormat
        self.assertEqual(
            parse_one("""SELECT TO_JSON(PARSE_JSON('{"a": 1}'))""", read="snowflake").sql(
                "postgres"
            ),
            """SELECT CAST(CAST('{"a": 1}' AS JSON) AS TEXT)""",
        )
        self.assertEqual(
            parse_one("""SELECT TO_JSON(PARSE_JSON('{"a": 1}'))""", read="snowflake").sql(
                "redshift"
            ),
            """SELECT JSON_SERIALIZE(JSON_PARSE('{"a": 1}'))""",
        )
        # BigQuery TO_JSON(x) (to_json=True, SQL -> JSON) must NOT invert to Redshift JSON_SERIALIZE
        self.assertEqual(
            parse_one("SELECT TO_JSON('hello')", read="bigquery").sql("redshift"),
            "SELECT JSON_FORMAT('hello')",
        )
        self.assertEqual(
            parse_one("SELECT TO_JSON_STRING(x)", read="bigquery").sql("postgres"),
            "SELECT CAST(TO_JSON(x) AS TEXT)",
        )
        self.assertEqual(
            parse_one("SELECT TO_JSON(x)", read="bigquery").sql("postgres"),
            "SELECT TO_JSON(x)",
        )
        self.assertEqual(
            parse_one("SELECT JSON_FORMAT(x)", read="presto").sql("postgres"),
            "SELECT CAST(x AS TEXT)",
        )

        # Unsupported options argument raises under ErrorLevel.RAISE
        with_opts = parse_one("SELECT TO_JSON_STRING(x, TRUE)", read="bigquery")
        for target in ("sqlite", "postgres", "redshift"):
            with self.subTest(target=target):
                with self.assertRaises(UnsupportedError):
                    with_opts.copy().sql(target, unsupported_level=ErrorLevel.RAISE)

    def test_malformed_and_copy_false_idempotent(self):
        for bad_sql, src in (
            ("SELECT OBJECT_AGG()", "snowflake"),
            ("SELECT OBJECT_AGG(k)", "snowflake"),
            ("SELECT TO_JSON()", "snowflake"),
        ):
            bad_tree = parse_one(bad_sql, read=src, error_level=ErrorLevel.IGNORE)
            for target in ("duckdb", "sqlite", "postgres", "redshift", "snowflake"):
                with self.subTest(bad_sql=bad_sql, target=target):
                    self.assertIsInstance(bad_tree.copy().sql(target), str)

        for sql, src in (
            ("SELECT OBJECT_AGG(k, v) FROM t", "snowflake"),
            ("""SELECT TO_JSON(PARSE_JSON('{"a": 1}'))""", "snowflake"),
            ("SELECT TO_JSON_STRING(x)", "bigquery"),
        ):
            for target in ("duckdb", "sqlite", "postgres", "redshift", "snowflake"):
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
