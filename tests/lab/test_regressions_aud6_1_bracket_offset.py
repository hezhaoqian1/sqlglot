import unittest

import duckdb

from sqlglot import ErrorLevel, exp, parse_one
from sqlglot.optimizer import optimize
from sqlglot.optimizer.annotate_types import annotate_types


class TestAUD61BracketOffset(unittest.TestCase):
    def test_duckdb_optimize_bracket_offsets_live(self):
        con = duckdb.connect()
        try:
            con.execute(
                """
                CREATE TABLE t (
                    id INT,
                    arr INT[],
                    i INT,
                    doc JSON,
                    nested JSON,
                    arr_of_json JSON[],
                    s VARCHAR,
                    m MAP(INT, VARCHAR),
                    st STRUCT(a INT[], j JSON)
                )
                """
            )
            con.execute(
                """
                INSERT INTO t VALUES (
                    1,
                    [10, 20, 30],
                    1,
                    '{"a": [10, 20, 30]}'::JSON,
                    '[[10, 20], [30, 40]]'::JSON,
                    ['[10, 20]'::JSON, '[30, 40]'::JSON],
                    'hello',
                    MAP {1: 'one', 2: 'two'},
                    {'a': [10, 20], 'j': '[10, 20]'::JSON}
                )
                """
            )
            schema = {
                "t": {
                    "id": "INT",
                    "arr": "ARRAY<INT>",
                    "i": "INT",
                    "doc": "JSON",
                    "nested": "JSON",
                    "arr_of_json": "ARRAY<JSON>",
                    "s": "VARCHAR",
                    "m": "MAP<INT, VARCHAR>",
                    "st": "STRUCT<a ARRAY<INT>, j JSON>",
                }
            }
            cases = [
                ("SELECT id, doc.a[0] FROM t WHERE id = 1", [(1, "10")]),
                ("SELECT id FROM t WHERE CAST(doc.a[0] AS INT) = 10", [(1,)]),
                ("SELECT nested[0][0] FROM t", [("10",)]),
                ("SELECT nested[1][0] FROM t", [("30",)]),
                ("SELECT arr_of_json[1][0] FROM t", [("10",)]),
                ("SELECT arr_of_json[2][1] FROM t", [("40",)]),
                ("SELECT s[1] FROM t", [("h",)]),
                ("SELECT m[1] FROM t", [("one",)]),
                ("SELECT arr[1] FROM t", [(10,)]),
                ("SELECT arr[i] FROM t", [(10,)]),
                ("SELECT id FROM t WHERE arr[i] = 10", [(1,)]),
                ("SELECT arr[i + 1] FROM t", [(20,)]),
                ("SELECT [10, 20, 30][i] FROM t", [(10,)]),
                ("SELECT doc.a[i - 1] FROM t", [("10",)]),
                ("SELECT doc.a[CAST(i - 1 AS INT)] FROM t", [("10",)]),
                ("SELECT s[i] FROM t", [("h",)]),
                ("SELECT m[i] FROM t", [("one",)]),
                ("SELECT st.a[1], st.j[0] FROM t", [(10, "10")]),
            ]
            for sql, expected in cases:
                with self.subTest(sql=sql):
                    self.assertEqual(con.execute(sql).fetchall(), expected)
                    opt_sql = optimize(
                        parse_one(sql, read="duckdb"), schema=schema, dialect="duckdb"
                    ).sql("duckdb")
                    self.assertEqual(
                        con.execute(opt_sql).fetchall(),
                        expected,
                        msg=f"opt_sql: {opt_sql}",
                    )

            # Zero-schema CTE/subquery JSON inference must also preserve [0]
            zero_schema_sql = "SELECT doc[0] FROM (SELECT '[10, 20, 30]'::JSON AS doc) AS t2"
            self.assertEqual(con.execute(zero_schema_sql).fetchall(), [("10",)])
            opt_zero_sql = optimize(
                parse_one(zero_schema_sql, read="duckdb"), dialect="duckdb"
            ).sql("duckdb")
            self.assertEqual(
                con.execute(opt_zero_sql).fetchall(),
                [("10",)],
                msg=f"opt_zero_sql: {opt_zero_sql}",
            )
        finally:
            con.close()

    def test_cross_dialect_and_postgres_bracket_offsets(self):
        schema = {
            "t": {
                "arr": "ARRAY<INT>",
                "i": "INT",
                "doc": "JSON",
                "m": "MAP<INT, VARCHAR>",
            }
        }
        # 1-based DuckDB -> 1-based & 0-based targets after optimize()
        duck_opt = optimize(
            parse_one("SELECT doc.a[0], m[1], arr[1], arr[i] FROM t", read="duckdb"),
            schema=schema,
            dialect="duckdb",
        )
        self.assertEqual(
            duck_opt.sql("duckdb", copy=False),
            'SELECT "t"."doc"."a"[0] AS "_col_0", "t"."m"[1] AS "0", "t"."arr"[1] AS "0", "t"."arr"["t"."i"] AS "i" FROM "t" AS "t"',
        )
        self.assertEqual(
            duck_opt.sql("bigquery", copy=False),
            "SELECT `t`.`doc`.`a`[0] AS `_col_0`, `t`.`m`[1] AS `0`, `t`.`arr`[0] AS `0`, `t`.`arr`[`t`.`i` + -1] AS `i` FROM `t` AS `t`",
        )
        self.assertEqual(
            duck_opt.sql("spark", copy=False),
            "SELECT `t`.`doc`.`a`[0] AS `_col_0`, `t`.`m`[1] AS `0`, `t`.`arr`[0] AS `0`, `t`.`arr`[`t`.`i` + -1] AS `i` FROM `t` AS `t`",
        )
        # Re-emitting DuckDB after copy=False cross-dialect calls must remain unchanged
        self.assertEqual(
            duck_opt.sql("duckdb", copy=False),
            'SELECT "t"."doc"."a"[0] AS "_col_0", "t"."m"[1] AS "0", "t"."arr"[1] AS "0", "t"."arr"["t"."i"] AS "i" FROM "t" AS "t"',
        )

        # 0-based BigQuery -> 1-based DuckDB after optimize()
        bq_opt = optimize(
            parse_one("SELECT doc.a[0], arr[0], arr[i] FROM t", read="bigquery"),
            schema=schema,
            dialect="bigquery",
        )
        self.assertEqual(
            bq_opt.sql("bigquery", copy=False),
            "SELECT `t`.`doc`.`a`[0] AS `0`, `t`.`arr`[0] AS `0`, `t`.`arr`[`t`.`i`] AS `i` FROM `t` AS `t`",
        )
        self.assertEqual(
            bq_opt.sql("duckdb", copy=False),
            'SELECT "t"."doc"."a"[0] AS "0", "t"."arr"[1] AS "0", "t"."arr"["t"."i" + 1] AS "i" FROM "t" AS "t"',
        )

        # Postgres 1-based arrays + 0-based JSONB subscripting
        pg_schema = {"t": {"arr": "INT[]", "i": "INT", "doc": "JSONB"}}
        pg_opt = optimize(
            parse_one("SELECT doc[0], doc['a'][0], arr[1], arr[i] FROM t", read="postgres"),
            schema=pg_schema,
            dialect="postgres",
        )
        self.assertEqual(
            pg_opt.sql("postgres"),
            'SELECT "t"."doc"[0] AS "_col_0", "t"."doc"[\'a\'][0] AS "_col_1", "t"."arr"[1] AS "0", "t"."arr"["t"."i"] AS "i" FROM "t" AS "t"',
        )

    def test_annotate_types_idempotency_and_manual_type_fallback(self):
        # Multiple annotate_types calls (untyped -> typed -> typed again) must be idempotent
        tree = parse_one("SELECT doc[0], arr[1], arr[i] FROM t", read="duckdb")
        annotate_types(tree, dialect="duckdb")
        self.assertEqual(tree.sql("duckdb"), "SELECT doc[0], arr[1], arr[i] FROM t")

        schema = {"t": {"doc": "JSON", "arr": "ARRAY<INT>", "i": "INT"}}
        qualified = optimize(tree.copy(), schema=schema, dialect="duckdb")
        annotate_types(qualified, schema=schema, dialect="duckdb")
        annotate_types(qualified, schema=schema, dialect="duckdb")
        self.assertEqual(
            qualified.sql("duckdb"),
            'SELECT "t"."doc"[0] AS "_col_0", "t"."arr"[1] AS "0", "t"."arr"["t"."i"] AS "i" FROM "t" AS "t"',
        )

        # Manual .type assignment without re-running annotate_types must still emit [0]
        manual = parse_one("SELECT doc[0] FROM t", read="duckdb")
        col = manual.find(exp.Column)
        assert col is not None
        col.type = exp.DataType.build("JSON")
        self.assertEqual(manual.sql("duckdb", copy=False), "SELECT doc[0] FROM t")
        self.assertEqual(manual.sql("bigquery", copy=False), "SELECT doc[0] FROM t")

        # DuckDB-parsed JSON brackets optimized with dialect="bigquery" must also reconcile AST & clear meta
        bq_reconciled = optimize(
            parse_one("SELECT doc[0], nested[i][0] FROM t", read="duckdb"),
            schema={"t": {"doc": "JSON", "nested": "JSON", "i": "INT"}},
            dialect="bigquery",
        )
        brackets = list(bq_reconciled.find_all(exp.Bracket))
        self.assertEqual(len(brackets), 3)
        for bracket in brackets:
            self.assertIsNone(bracket.meta_get("speculative_offset"))
            self.assertIsNone(bracket.meta_get("index_offset"))
        self.assertEqual(brackets[0].expressions[0], exp.Literal.number(0))
        self.assertEqual(
            bq_reconciled.sql("bigquery"),
            "SELECT `t`.`doc`[0] AS `_col_0`, `t`.`nested`[`t`.`i`][0] AS `_col_1` FROM `t` AS `t`",
        )

        # Restoring speculative_offset must preserve schema-resolved types on inner columns
        col_schema = {"t": {"doc": "JSON", "i": "BIGINT", "y": "VARCHAR"}}
        for sql, expected_types in (
            ("SELECT doc[CAST(i AS INT)] FROM t", {"i": exp.DType.BIGINT}),
            (
                "SELECT doc[CASE WHEN y = 'a' THEN CAST(i AS INT) ELSE 0 END] FROM t",
                {"i": exp.DType.BIGINT, "y": exp.DType.TEXT},
            ),
        ):
            with self.subTest(sql=sql):
                opt = optimize(parse_one(sql, read="duckdb"), schema=col_schema, dialect="duckdb")
                for col_name, expected_dtype in expected_types.items():
                    matched = [c for c in opt.find_all(exp.Column) if c.name == col_name]
                    self.assertTrue(matched)
                    for c in matched:
                        self.assertTrue(c.is_type(expected_dtype), msg=f"{c.sql()} -> {c.type}")

    def test_bigquery_json_safe_offset_duckdb_live(self):
        con = duckdb.connect()
        try:
            con.execute(
                "CREATE TABLE idx AS SELECT * FROM (VALUES (0), (1), (2), (3), (4)) AS t(id)"
            )
            con.execute("CREATE TABLE jt (id INT, doc JSON, i INT)")
            con.execute("INSERT INTO jt VALUES (1, '[10, 20, 30]'::JSON, 1)")

            cases = [
                ("SELECT JSON '[10, 20, 30]'[SAFE_OFFSET(0)]", [("10",)]),
                ("SELECT JSON '[10, 20, 30]'[SAFE_OFFSET(2)]", [("30",)]),
                ("SELECT JSON '[10, 20, 30]'[SAFE_OFFSET(5)]", [(None,)]),
                ("SELECT JSON '[10, 20, 30]'[SAFE_OFFSET(-1)]", [(None,)]),
                ("SELECT PARSE_JSON('[10, 20, 30]')[SAFE_OFFSET(0)]", [("10",)]),
                ("SELECT PARSE_JSON('[10, 20, 30]')[SAFE_OFFSET(-1)]", [(None,)]),
                ("SELECT JSON '{\"a\": [10, 20, 30]}'.a[SAFE_OFFSET(0)]", [("10",)]),
                ("SELECT JSON '{\"a\": [10, 20, 30]}'.a[SAFE_OFFSET(-1)]", [(None,)]),
                (
                    "SELECT id, JSON '[10, 20, 30]'[SAFE_OFFSET(id - 1)] FROM idx ORDER BY id",
                    [(0, None), (1, "10"), (2, "20"), (3, "30"), (4, None)],
                ),
                (
                    "SELECT id, JSON '[[1, 2], [3, 4]]'[SAFE_OFFSET(id - 1)][SAFE_OFFSET(0)] "
                    "FROM idx WHERE id <= 2 ORDER BY id",
                    [(0, None), (1, "1"), (2, "3")],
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

            # Explicit SQL shape check: non-negative literal JSON SAFE_OFFSET needs no CASE wrapper
            self.assertEqual(
                parse_one("SELECT JSON '[10, 20, 30]'[SAFE_OFFSET(0)]", read="bigquery").sql(
                    "duckdb"
                ),
                "SELECT JSON('[10, 20, 30]')[0]",
            )
            self.assertEqual(
                parse_one("SELECT JSON '[10, 20, 30]'[SAFE_OFFSET(-1)]", read="bigquery").sql(
                    "duckdb"
                ),
                "SELECT CASE WHEN -1 >= 0 THEN JSON('[10, 20, 30]')[-1] END",
            )

            # Schema-typed JSON column with SAFE_OFFSET(0) and negative dynamic SAFE_OFFSET
            jt_schema = {"jt": {"id": "INT", "doc": "JSON", "i": "INT"}}
            opt_sql = optimize(
                parse_one(
                    "SELECT doc[SAFE_OFFSET(0)], doc[SAFE_OFFSET(i - 2)] FROM jt",
                    read="bigquery",
                ),
                schema=jt_schema,
                dialect="bigquery",
            ).sql("duckdb")
            self.assertEqual(
                con.execute(opt_sql).fetchall(),
                [("10", None)],
                msg=f"opt_sql: {opt_sql}",
            )
        finally:
            con.close()


if __name__ == "__main__":
    unittest.main()
