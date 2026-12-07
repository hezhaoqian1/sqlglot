import unittest

import sqlglot
from sqlglot import ErrorLevel, exp


class TestAudit18WeekOfYearCastsAndCopyFalse(unittest.TestCase):
    def test_weekofyear_string_literal_casts_in_postgres_and_oracle(self) -> None:
        # String literal in WEEKOFYEAR('2024-01-01') crashes Postgres (extract(unknown, unknown))
        # and Oracle (ORA-01722 invalid number in TO_CHAR).
        self.assertEqual(
            sqlglot.transpile("SELECT WEEKOFYEAR('2024-01-01')", read="duckdb", write="postgres")[
                0
            ],
            "SELECT EXTRACT(WEEK FROM CAST('2024-01-01' AS DATE))",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT WEEKOFYEAR('2024-01-01 12:30:00')", read="duckdb", write="postgres"
            )[0],
            "SELECT EXTRACT(WEEK FROM CAST('2024-01-01 12:30:00' AS TIMESTAMP))",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT WEEKOFYEAR('2024-01-01')", read="duckdb", write="oracle")[0],
            "SELECT TO_NUMBER(TO_CHAR(TO_DATE('2024-01-01', 'YYYY-MM-DD'), 'IW'))",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT WEEKOFYEAR('2024-01-01 12:30:00')", read="duckdb", write="oracle"
            )[0],
            "SELECT TO_NUMBER(TO_CHAR(TO_TIMESTAMP('2024-01-01 12:30:00', 'YYYY-MM-DD HH24:MI:SS'), 'IW'))",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT WEEKOFYEAR('2024-01-01T12:30:00.123')", read="duckdb", write="oracle"
            )[0],
            """SELECT TO_NUMBER(TO_CHAR(TO_TIMESTAMP('2024-01-01T12:30:00.123', 'YYYY-MM-DD"T"HH24:MI:SS.FF'), 'IW'))""",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT WEEKOFYEAR('2024-01-01t12:30:00')", read="duckdb", write="oracle"
            )[0],
            """SELECT TO_NUMBER(TO_CHAR(TO_TIMESTAMP('2024-01-01t12:30:00', 'YYYY-MM-DD"t"HH24:MI:SS'), 'IW'))""",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT WEEKOFYEAR('2024-01-01T12:30:00Z')", read="duckdb", write="oracle"
            )[0],
            """SELECT TO_NUMBER(TO_CHAR(TO_TIMESTAMP('2024-01-01T12:30:00Z', 'YYYY-MM-DD"T"HH24:MI:SS"Z"'), 'IW'))""",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT WEEKOFYEAR('2024-01-01 12:30:00+02:00')", read="duckdb", write="oracle"
            )[0],
            "SELECT TO_NUMBER(TO_CHAR(TO_TIMESTAMP_TZ('2024-01-01 12:30:00+02:00', 'YYYY-MM-DD HH24:MI:SSTZH:TZM'), 'IW'))",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT WEEKOFYEAR('2024-01-01 12:30:00 UTC')", read="duckdb", write="oracle"
            )[0],
            "SELECT TO_NUMBER(TO_CHAR(TO_TIMESTAMP_TZ('2024-01-01 12:30:00 UTC', 'YYYY-MM-DD HH24:MI:SS TZR'), 'IW'))",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT WEEKOFYEAR('2024-01-01 12:30')", read="duckdb", write="oracle"
            )[0],
            "SELECT TO_NUMBER(TO_CHAR(TO_TIMESTAMP('2024-01-01 12:30', 'YYYY-MM-DD HH24:MI'), 'IW'))",
        )
        # Non-literal column expressions stay unchanged
        self.assertEqual(
            sqlglot.transpile("SELECT WEEKOFYEAR(d) FROM t", read="duckdb", write="postgres")[0],
            "SELECT EXTRACT(WEEK FROM d) FROM t",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT WEEKOFYEAR(d) FROM t", read="duckdb", write="oracle")[0],
            "SELECT TO_NUMBER(TO_CHAR(d, 'IW')) FROM t",
        )

    def test_duckdb_ignorenulls_filter_any_value_and_copy_false(self) -> None:
        # ANY_VALUE(x) FILTER (WHERE y > 0) IGNORE NULLS must not raise UnsupportedError on DuckDB
        out = sqlglot.transpile(
            "SELECT ANY_VALUE(x) FILTER (WHERE y > 0) IGNORE NULLS FROM t",
            read="duckdb",
            write="duckdb",
            unsupported_level=ErrorLevel.RAISE,
        )[0]
        self.assertEqual(out, "SELECT ANY_VALUE(x) FILTER(WHERE y > 0) FROM t")

        # First with IgnoreNulls must not reparent First.this under copy=False
        ign = exp.IgnoreNulls(this=exp.First(this=exp.column("x")))
        orig_first = ign.this
        orig_x = orig_first.this
        self.assertEqual(ign.sql("duckdb", copy=False), "ANY_VALUE(x)")
        self.assertIs(orig_x.parent, orig_first)

        # _arrow_json_extract_sql multi-path must not reparent children under copy=False
        je = sqlglot.parse_one("SELECT JSON_EXTRACT(doc, '$.a', '$.b') FROM t", read="sqlite")
        je_node = je.find(exp.JSONExtract)
        assert je_node is not None
        orig_expr, orig_path = je_node.expression, je_node.expressions[0]
        self.assertEqual(je.sql("duckdb", copy=False), je.sql("duckdb", copy=False))
        self.assertIs(orig_expr.parent, je_node)
        self.assertIs(orig_path.parent, je_node)

    def test_duckdb_unnest_and_timestampfromparts_copy_false_idempotent(self) -> None:
        # BigQuery UNNEST with explode_array must not duplicate max_depth or lose alias
        bq_unnest = sqlglot.parse_one(
            "SELECT x FROM UNNEST([STRUCT(1 AS a)]) AS x", read="bigquery"
        )
        u_node = bq_unnest.find(exp.Unnest)
        assert u_node is not None
        u_node.set("explode_array", True)
        first = bq_unnest.sql("duckdb", copy=False)
        second = bq_unnest.sql("duckdb", copy=False)
        self.assertEqual(first, second)
        self.assertEqual(first.count("max_depth"), 1)

        # TimestampFromParts with milli/nano/zone must not drop AT TIME ZONE or corrupt sec
        ts = sqlglot.parse_one(
            "SELECT TIMESTAMP_FROM_PARTS(2024, 1, 2, 3, 4, 5, 123)", read="snowflake"
        )
        self.assertEqual(ts.sql("duckdb", copy=False), ts.sql("duckdb", copy=False))

        ts_tz = exp.TimestampTzFromParts(
            year=exp.Literal.number(2024),
            month=exp.Literal.number(1),
            day=exp.Literal.number(2),
            hour=exp.Literal.number(3),
            min=exp.Literal.number(4),
            sec=exp.Literal.number(5),
            nano=exp.Literal.number(100),
            zone=exp.Literal.string("UTC"),
        )
        first_tz = ts_tz.sql("duckdb", copy=False)
        second_tz = ts_tz.sql("duckdb", copy=False)
        self.assertEqual(first_tz, second_tz)
        self.assertIn("AT TIME ZONE 'UTC'", second_tz)

        ts_ltz = exp.TimestampLtzFromParts(
            year=exp.Literal.number(2024),
            month=exp.Literal.number(1),
            day=exp.Literal.number(2),
            hour=exp.Literal.number(3),
            min=exp.Literal.number(4),
            sec=exp.Literal.number(5),
            nano=exp.Literal.number(100),
        )
        self.assertEqual(ts_ltz.sql("duckdb", copy=False), ts_ltz.sql("duckdb", copy=False))
        self.assertIsNotNone(ts_ltz.args.get("nano"))

    def test_postgres_snowflake_presto_copy_false_and_hash_preservation(self) -> None:
        # 1. Postgres bracket_sql must not mutate live Array into Paren or wipe _hash under copy=False
        pg_arr = sqlglot.parse_one("SELECT ARRAY[1, 2, 3][1]", read="postgres")
        pg_bracket = pg_arr.find(exp.Bracket)
        assert pg_bracket is not None
        _ = hash(pg_arr)
        first_pg = pg_arr.sql("postgres", copy=False)
        second_pg = pg_arr.sql("postgres", copy=False)
        self.assertEqual(first_pg, second_pg)
        self.assertEqual(second_pg, "SELECT (ARRAY[1, 2, 3])[1]")
        self.assertIsInstance(pg_bracket.this, exp.Array)
        self.assertIsNotNone(pg_arr._hash)
        self.assertEqual(pg_arr.sql("duckdb", copy=False), "SELECT [1, 2, 3][1]")

        # 2. Postgres interval_sql must not wipe live ancestor _hash
        pg_int = sqlglot.parse_one("SELECT INTERVAL '2' QUARTER", read="duckdb")
        _ = hash(pg_int)
        self.assertIsNotNone(pg_int._hash)
        pg_int.sql("postgres", copy=False)
        self.assertIsNotNone(pg_int._hash)

        # 3. Snowflake window_sql must not strip spec in-place under copy=False
        sf_win = sqlglot.parse_one(
            "SELECT FIRST_VALUE(x) OVER (ORDER BY y ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING) FROM t",
            read="postgres",
        )
        win_node = sf_win.find(exp.Window)
        assert win_node is not None
        orig_spec = win_node.args.get("spec")
        assert orig_spec is not None
        sf_win.sql("snowflake", copy=False)
        self.assertIs(win_node.args.get("spec"), orig_spec)
        self.assertIn(
            "ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING",
            sf_win.sql("postgres", copy=False),
        )

        # 4. Snowflake timestampfromparts_sql & withingroup_sql must not mutate under copy=False
        sf_ts = exp.TimestampFromParts(
            year=exp.Literal.number(2024),
            month=exp.Literal.number(1),
            day=exp.Literal.number(2),
            hour=exp.Literal.number(3),
            min=exp.Literal.number(4),
            sec=exp.Literal.number(5),
            milli=exp.Literal.number(500),
        )
        self.assertEqual(sf_ts.sql("snowflake", copy=False), sf_ts.sql("snowflake", copy=False))
        self.assertIsNotNone(sf_ts.args.get("milli"))

        sf_mode = sqlglot.parse_one(
            "SELECT MODE() WITHIN GROUP (ORDER BY x) FROM t", read="postgres"
        )
        ord_node = sf_mode.find(exp.Ordered)
        assert ord_node is not None
        orig_ord_this = ord_node.this
        sf_mode.sql("snowflake", copy=False)
        self.assertIs(orig_ord_this.parent, ord_node)

        # 5. Presto datatype_sql must not strip TIMESTAMP(6) precision in-place under copy=False
        pr_dt = sqlglot.parse_one("SELECT CAST(x AS TIMESTAMP(6)) FROM t", read="postgres")
        dt_node = pr_dt.find(exp.DataType)
        assert dt_node is not None
        self.assertTrue(dt_node.expressions)
        pr_dt.sql("presto", copy=False)
        self.assertTrue(dt_node.expressions)
        self.assertEqual(pr_dt.sql("postgres", copy=False), "SELECT CAST(x AS TIMESTAMP(6)) FROM t")

        # 6. Presto delete_sql & DuckDB arrayagg/ignorenulls must not wipe live ancestor _hash
        pr_del = sqlglot.parse_one("DELETE FROM t AS a WHERE a.x = 1", read="postgres")
        _ = hash(pr_del)
        pr_del.sql("presto", copy=False)
        self.assertIsNotNone(pr_del._hash)

        dk_agg = sqlglot.parse_one("SELECT ARRAY_AGG(x IGNORE NULLS) FROM t", read="bigquery")
        _ = hash(dk_agg)
        dk_agg.sql("duckdb", copy=False)
        self.assertIsNotNone(dk_agg._hash)

        # 7. Snowflake select_sql (OFFSET without LIMIT) & unnest_sql must not mutate live AST under copy=False
        sf_off = sqlglot.parse_one("SELECT x FROM t OFFSET 5", read="postgres")
        self.assertIsNone(sf_off.args.get("limit"))
        self.assertEqual(sf_off.sql("snowflake", copy=False), "SELECT x FROM t LIMIT NULL OFFSET 5")
        self.assertIsNone(sf_off.args.get("limit"))

        sf_un_node = sqlglot.parse_one(
            "SELECT val FROM UNNEST(arr) AS val WITH OFFSET AS pos", read="bigquery"
        ).find(exp.Unnest)
        assert sf_un_node is not None
        self.assertEqual(
            sf_un_node.sql("snowflake", copy=False), sf_un_node.sql("snowflake", copy=False)
        )
        self.assertEqual(
            sf_un_node.sql("bigquery", copy=False),
            "UNNEST(arr) AS val WITH OFFSET AS pos",
        )


if __name__ == "__main__":
    unittest.main()
