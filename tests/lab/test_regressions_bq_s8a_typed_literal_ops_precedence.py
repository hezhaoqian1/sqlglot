import unittest

import duckdb

from sqlglot import ErrorLevel, exp, parse_one
from sqlglot.optimizer.annotate_types import annotate_types


class TestBQS8aTypedLiteralOpsPrecedence(unittest.TestCase):
    def test_json_literal_dot_bracket_and_cast_parse_outside_parse_json(self):
        # JSON '{"a": [10, 20]}'.a[0] must wrap ParseJSON INSIDE Dot/Bracket, not vice versa
        tree = parse_one("""SELECT JSON '{"a": [10, 20]}'.a[0]""", read="bigquery")
        proj = tree.expressions[0]
        self.assertIsInstance(proj, exp.Bracket)
        self.assertIsInstance(proj.this, exp.Dot)
        self.assertIsInstance(proj.this.this, exp.ParseJSON)
        self.assertEqual(tree.sql("bigquery"), """SELECT JSON '{"a": [10, 20]}'.a[0]""")

        # JSON '{"a": 1}'['a'] and JSON '[10, 20]'[0] also keep ParseJSON innermost
        key_tree = parse_one("""SELECT JSON '{"a": 1}'['a']""", read="bigquery")
        self.assertIsInstance(key_tree.expressions[0], exp.Bracket)
        self.assertIsInstance(key_tree.expressions[0].this, exp.ParseJSON)

        idx_tree = parse_one("""SELECT JSON '[10, 20]'[0]""", read="bigquery")
        self.assertIsInstance(idx_tree.expressions[0], exp.Bracket)
        self.assertIsInstance(idx_tree.expressions[0].this, exp.ParseJSON)

        # JSON '{"a": 1}'::TEXT and ::JSONB cast the JSON value, not the string literal before parsing
        pg_text = parse_one("""SELECT JSON '{"a": 1}'::TEXT""", read="postgres")
        self.assertIsInstance(pg_text.expressions[0], exp.Cast)
        self.assertIsInstance(pg_text.expressions[0].this, exp.ParseJSON)
        self.assertEqual(
            pg_text.sql("postgres"), """SELECT CAST(CAST('{"a": 1}' AS JSON) AS TEXT)"""
        )

        pg_jsonb = parse_one("""SELECT JSON '{"a": 1}'::JSONB""", read="postgres")
        self.assertEqual(
            pg_jsonb.sql("postgres"), """SELECT CAST(CAST('{"a": 1}' AS JSON) AS JSONB)"""
        )

        # Trino temporal TYPE_LITERAL_PARSERS also wrap literal before postfix ::DATE cast
        trino_cast = parse_one("SELECT TIMESTAMP '2024-01-01 00:00:00'::DATE", read="trino")
        self.assertEqual(
            trino_cast.sql("trino"),
            "SELECT CAST(CAST('2024-01-01 00:00:00' AS TIMESTAMP(0)) AS DATE)",
        )

        # Type propagation through Dot and Bracket on JSON/JSONB
        ann = annotate_types(
            parse_one("""SELECT JSON '{"a": [[10, 20]]}'.a[0][1]""", read="bigquery"),
            dialect="bigquery",
        )
        self.assertTrue(ann.expressions[0].is_type(exp.DType.JSON))

        # Dot with Func RHS on JSON must NOT inherit JSON type
        dot_func = annotate_types(
            exp.Dot(
                this=exp.ParseJSON(this=exp.Literal.string('{"a": 1}')),
                expression=exp.Length(this=exp.column("x")),
            )
        )
        self.assertFalse(dot_func.is_type(exp.DType.JSON, exp.DType.JSONB))

        # Malformed empty bracket under ErrorLevel.IGNORE must not raise IndexError in annotate_types
        empty_bracket = parse_one(
            """SELECT JSON '[10, 20]'[]""", read="postgres", error_level=ErrorLevel.IGNORE
        )
        annotate_types(empty_bracket, dialect="postgres")

        # Unannotated Postgres JSONB Bracket / -> chains use #>> '{}' and JSONB_TYPEOF
        self.assertEqual(
            parse_one("""SELECT STRING(JSON '{"a": "hi"}'::JSONB['a'])""", read="postgres").sql(
                "postgres"
            ),
            """SELECT CAST(CAST('{"a": "hi"}' AS JSON) AS JSONB)['a'] #>> '{}'""",
        )
        self.assertEqual(
            parse_one("""SELECT JSON_TYPE(CAST(s AS JSONB)['a'])""", read="postgres").sql(
                "postgres"
            ),
            """SELECT JSONB_TYPEOF(CAST(s AS JSONB)['a'])""",
        )
        self.assertEqual(
            parse_one("""SELECT TYPEOF(CAST(s AS JSONB)['a'])""", read="snowflake").sql("postgres"),
            """SELECT JSONB_TYPEOF(CAST(s AS JSONB)['a'])""",
        )
        self.assertEqual(
            parse_one("""SELECT STRING((CAST(s AS JSONB) -> 'a')['b'])""", read="postgres").sql(
                "postgres"
            ),
            """SELECT (CAST(s AS JSONB) -> 'a')['b'] #>> '{}'""",
        )
        self.assertEqual(
            parse_one("""SELECT STRING((CAST(s AS JSONB)['a']) -> 'b')""", read="postgres").sql(
                "postgres"
            ),
            """SELECT ((CAST(s AS JSONB)['a']) -> 'b') #>> '{}'""",
        )
        # Negative control: explicit CAST(... AS JSON) stops JSONB propagation
        self.assertEqual(
            parse_one(
                """SELECT STRING(CAST(CAST(s AS JSONB) AS JSON)['a'])""", read="postgres"
            ).sql("postgres"),
            """SELECT JSON_EXTRACT_PATH_TEXT(CAST(CAST(s AS JSONB) AS JSON)['a'], VARIADIC '{}')""",
        )

    def test_duckdb_live_bigquery_json_literal_chaining(self):
        con = duckdb.connect()
        try:
            cases = [
                ("""SELECT JSON '{"a": [10, 20]}'.a[0]""", ("10",)),
                ("""SELECT JSON '{"a": [10, 20]}'.a[1]""", ("20",)),
                ("""SELECT JSON '[10, 20]'[0]""", ("10",)),
                ("""SELECT JSON '{"a": "hi"}'['a']""", ('"hi"',)),
                ("""SELECT INT64(JSON '{"a": [10, 20]}'.a[0])""", (10,)),
                ("""SELECT INT64(JSON '{"a": [[10, 20]]}'.a[0][1])""", (20,)),
                ("""SELECT STRING(JSON '{"a": "hi"}'.a)""", ("hi",)),
                ("""SELECT STRING(JSON '{"a": ["x", "y"]}'.a[1])""", ("y",)),
                ("""SELECT 'p:' || STRING(JSON '{"a": "hi"}'.a)""", ("p:hi",)),
                ("""SELECT STRING(JSON '{"a": null}'.a)""", (None,)),
                ("""SELECT JSON_TYPE(JSON '{"a": "hi"}'.a)""", ("string",)),
                ("""SELECT JSON_TYPE(JSON '{"a": [10, 20]}'.a[0])""", ("number",)),
                ("""SELECT BOOL(JSON '{"ok": true}'.ok)""", (True,)),
                ("""SELECT FLOAT64(JSON '{"v": 2.5}'.v)""", (2.5,)),
            ]
            for bq_sql, expected in cases:
                with self.subTest(bq_sql=bq_sql):
                    duck_sql = parse_one(bq_sql, read="bigquery").sql(
                        "duckdb", unsupported_level=ErrorLevel.RAISE
                    )
                    self.assertEqual(con.execute(duck_sql).fetchone(), expected, msg=duck_sql)

            # DuckDB JSON '{"a": 1}'::TEXT returns TEXT, not JSON
            cast_sql = parse_one("""SELECT JSON '{"a": 1}'::TEXT""", read="duckdb").sql("duckdb")
            self.assertEqual(cast_sql, """SELECT CAST(JSON('{"a": 1}') AS TEXT)""")
            self.assertEqual(
                con.execute(f"SELECT TYPEOF(({cast_sql}))").fetchone(),
                ("VARCHAR",),
                msg=cast_sql,
            )
        finally:
            con.close()

    def test_copy_false_idempotent(self):
        for sql in (
            """SELECT JSON '{"a": [10, 20]}'.a[0]""",
            """SELECT STRING(JSON '{"a": "hi"}'.a)""",
            """SELECT JSON_TYPE(JSON '{"a": [10, 20]}'.a[0])""",
        ):
            for target in ("bigquery", "duckdb"):
                with self.subTest(sql=sql, target=target):
                    tree = parse_one(sql, read="bigquery")
                    before = tree.copy()
                    first = tree.sql(target, copy=False)
                    second = tree.sql(target, copy=False)
                    self.assertEqual(first, second)
                    self.assertEqual(tree, before)
                    for node in tree.walk():
                        for child in node.iter_expressions():
                            self.assertIs(child.parent, node)
