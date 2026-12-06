import unittest

import sqlglot


class TestAuditFix12Round6ParserAndImmutability(unittest.TestCase):
    def test_parser_preserves_operator_comments_on_cast_and_json_operators(self) -> None:
        # 1. :: cast operator with newline comment (Postgres / DuckDB / Snowflake)
        for dialect in ("postgres", "duckdb", "snowflake"):
            with self.subTest(cast_dialect=dialect):
                out = sqlglot.transpile(
                    "SELECT a\n/* keep_cast */ ::INT FROM t",
                    read=dialect,
                    write=dialect,
                )[0]
                self.assertIn("keep_cast", out)

        # 2. JSON operators ->, ->>, #>, #>> with newline comments (Postgres JSON_OPERATORS & DuckDB/MySQL COLUMN_OPERATORS)
        for dialect, sql in (
            ("postgres", "SELECT a\n/* keep_arrow */ -> 'b' FROM t"),
            ("postgres", "SELECT a\n/* keep_darrow */ ->> 'b' FROM t"),
            ("postgres", "SELECT a\n/* keep_hash */ #> '{b}' FROM t"),
            ("postgres", "SELECT a\n/* keep_dhash */ #>> '{b}' FROM t"),
            ("duckdb", "SELECT a\n/* keep_duck_arrow */ -> 'b' FROM t"),
            ("mysql", "SELECT a\n/* keep_mysql_arrow */ -> '$.b' FROM t"),
        ):
            with self.subTest(json_dialect=dialect, sql=sql):
                out = sqlglot.transpile(sql, read=dialect, write=dialect)[0]
                self.assertIn("keep_", out)

        # Snowflake variant colon extract preserves operator & bracket comments without leaking
        sf_colon = sqlglot.parse_one("SELECT a\n/* keep_colon */ :b FROM t", read="snowflake")
        self.assertIn("keep_colon", sf_colon.sql("duckdb"))
        sf_colon_cast = sqlglot.parse_one(
            "SELECT a:b\n/* keep_colon_cast */ ::INT FROM t", read="snowflake"
        )
        self.assertIn("keep_colon_cast", sf_colon_cast.sql("snowflake"))
        sf_bracket_no_leak = sqlglot.parse_one(
            "SELECT a\n/* c1 */ :b[0] /* c2 */, d FROM t", read="snowflake"
        )
        self.assertEqual(sf_bracket_no_leak.expressions[0].comments, [" c1 ", " c2 "])
        self.assertFalse(sf_bracket_no_leak.expressions[1].comments)
        sf_bracket_inline = sqlglot.parse_one(
            "SELECT a /* c1 */ :b[0] /* c2 */, d FROM t", read="snowflake"
        )
        self.assertEqual(sf_bracket_inline.expressions[0].this.comments, [" c1 "])
        self.assertEqual(sf_bracket_inline.expressions[0].comments, [" c2 "])
        self.assertFalse(sf_bracket_inline.expressions[1].comments)
        sf_bracket_cast = sqlglot.parse_one("SELECT a:b[0] /* c2 */ ::INT FROM t", read="snowflake")
        self.assertIn("c2", sf_bracket_cast.sql("duckdb"))
        sf_bracket_inner = sqlglot.parse_one("SELECT a:b[/* c_in */ 0] FROM t", read="snowflake")
        self.assertIn("c_in", sf_bracket_inner.sql("duckdb"))
        sf_bracket_dyn = sqlglot.parse_one("SELECT a:b[k] /* c_dyn */ FROM t", read="snowflake")
        self.assertEqual(sf_bracket_dyn.expressions[0].comments, [" c_dyn "])
        self.assertFalse(sf_bracket_dyn.expressions[0].this.comments)

        # 3. Bitshift << / >> and ?? operators in _parse_bitwise preserve operator comments
        for sql, marker in (
            ("SELECT a\n/* keep_lshift */ << 2 FROM t", "keep_lshift"),
            ("SELECT a\n/* keep_rshift */ >> 1 FROM t", "keep_rshift"),
        ):
            out = sqlglot.transpile(sql, read="postgres", write="postgres")[0]
            self.assertIn(marker, out)

    def test_embed_ignore_nulls_copy_false_no_duplicate_ignore_nulls(self) -> None:
        parsed = sqlglot.parse_one(
            "SELECT ARRAY_AGG(x IGNORE NULLS ORDER BY y) FROM t", read="bigquery"
        )
        before = repr(parsed)
        first = parsed.sql("bigquery", copy=False)
        second = parsed.sql("bigquery", copy=False)
        self.assertEqual(first, "SELECT ARRAY_AGG(x IGNORE NULLS ORDER BY y) FROM t")
        self.assertEqual(first, second)
        self.assertEqual(repr(parsed), before)

    def test_pivotalias_and_partitionbyrange_copy_false_immutability(self) -> None:
        # 1. PivotAlias unpivot alias conversion (Snowflake identifiers -> Oracle literals & vice versa)
        unpivot = sqlglot.parse_one(
            "SELECT * FROM t UNPIVOT (v FOR k IN (a AS col_a, b AS col_b))",
            read="snowflake",
        )
        before_u = repr(unpivot)
        first_u = unpivot.sql("oracle", copy=False)
        second_u = unpivot.sql("oracle", copy=False)
        self.assertEqual(first_u, second_u)
        self.assertEqual(repr(unpivot), before_u)

        # 2. PartitionByRangePropertyDynamic interval literal rewrite
        part = sqlglot.parse_one(
            "CREATE TABLE t (a DATE) PARTITION BY RANGE (a) (START ('2019-01-01') END ('2021-01-01') EVERY (INTERVAL '1' DAY))",
            read="starrocks",
        )
        dyn = part.find(sqlglot.exp.PartitionByRangePropertyDynamic)
        assert dyn is not None
        before_p = repr(dyn)
        first_p = dyn.sql(copy=False)
        second_p = dyn.sql(copy=False)
        self.assertEqual(first_p, second_p)
        self.assertEqual(repr(dyn), before_p)

    def test_postgres_interval_quarter_and_presto_jsonformat_copy_false_immutability(self) -> None:
        # 1. Postgres INTERVAL '2' QUARTER -> INTERVAL '6' MONTH must not mutate AST
        pg_interval = sqlglot.parse_one("SELECT INTERVAL '2' QUARTER", read="duckdb")
        before_pg = repr(pg_interval)
        first_pg = pg_interval.sql("postgres", copy=False)
        second_pg = pg_interval.sql("postgres", copy=False)
        self.assertEqual(first_pg, "SELECT INTERVAL '6 MONTH'")
        self.assertEqual(first_pg, second_pg)
        self.assertEqual(repr(pg_interval), before_pg)

        # 2. Presto JSON_FORMAT(CAST(x AS JSON)) (from Spark TO_JSON) must not mutate AST
        presto_jf = sqlglot.parse_one("SELECT TO_JSON(x)", read="spark")
        before_pr = repr(presto_jf)
        first_pr = presto_jf.sql("presto", copy=False)
        second_pr = presto_jf.sql("presto", copy=False)
        self.assertEqual(first_pr, "SELECT JSON_FORMAT(CAST(x AS JSON))")
        self.assertEqual(first_pr, second_pr)
        self.assertEqual(repr(presto_jf), before_pr)


if __name__ == "__main__":
    unittest.main()
