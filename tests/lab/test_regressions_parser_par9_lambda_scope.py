import unittest

import duckdb

from sqlglot import ErrorLevel, exp, parse_one
from sqlglot.optimizer.qualify import qualify


class TestParserPar9LambdaScope(unittest.TestCase):
    def test_root_deep_dot_lambda_body_converts_column_and_qualifies(self) -> None:
        schema = {
            "tbl": {"arr": "ARRAY<STRUCT<a: STRUCT<b: STRUCT<c: STRUCT<d: STRUCT<e: INT>>>>>>"}
        }
        for dialect, sql in (
            ("spark", "SELECT TRANSFORM(arr, x -> x.a.b.c.d) FROM tbl"),
            ("spark", "SELECT TRANSFORM(arr, x -> x.a.b.c.d.e) FROM tbl"),
            ("spark", "SELECT FILTER(arr, x -> x.a.b.c.d.e.f.g) FROM tbl"),
            ("spark", "SELECT TRANSFORM(arr, `x` -> `x`.a.b.c.d) FROM tbl"),
            ("trino", "SELECT TRANSFORM(arr, x -> x.a.b.c.d) FROM tbl"),
            ("duckdb", "SELECT LIST_TRANSFORM(arr, LAMBDA x : x.a.b.c.d) FROM tbl"),
            ("spark", "SELECT TRANSFORM(arr, x -> TRANSFORM(arr, y -> y.a.b.c.d)) FROM tbl"),
        ):
            with self.subTest(dialect=dialect, sql=sql):
                parsed = parse_one(sql, read=dialect, error_level=ErrorLevel.RAISE)
                lam = parsed.find(exp.Lambda)
                self.assertIsNotNone(lam)
                assert lam is not None
                stray_cols = [
                    c for c in lam.find_all(exp.Column) if c.parts and c.parts[0].name in ("x", "y")
                ]
                self.assertEqual(stray_cols, [])

        # Previously crashed with OptimizeError: Column 'c' could not be resolved for table: 'b'
        for sql in (
            "SELECT TRANSFORM(arr, x -> x.a.b.c.d) FROM tbl",
            "SELECT TRANSFORM(arr, x -> x.a.b.c.d.e) FROM tbl",
        ):
            with self.subTest(qualify_sql=sql):
                qualified = qualify(parse_one(sql, read="spark"), schema=schema, dialect="spark")
                self.assertIn("`x`.`a`.`b`.`c`.`d`", qualified.sql("spark"))

        # Live DuckDB execution equivalence on deep nested struct lambda
        con = duckdb.connect()
        try:
            duck_sql = (
                "SELECT LIST_TRANSFORM([{'a': {'b': {'c': {'d': 42}}}}], LAMBDA x : x.a.b.c.d)"
            )
            orig = con.execute(duck_sql).fetchall()
            parsed = parse_one(duck_sql, read="duckdb")
            duck_lam = parsed.find(exp.Lambda)
            assert duck_lam is not None
            self.assertEqual(list(duck_lam.find_all(exp.Column)), [])
            self.assertEqual(con.execute(parsed.sql("duckdb")).fetchall(), orig)
        finally:
            con.close()

    def test_dot_chain_method_args_and_non_matching_base(self) -> None:
        # Lambda parameter inside method call on a deep Dot chain of another lambda parameter
        parsed = parse_one(
            "SELECT TRANSFORM(arr, (x, y) -> x.a.b.c.d.foo(y))",
            read="spark",
        )
        lam = parsed.find(exp.Lambda)
        assert lam is not None
        self.assertEqual(list(lam.find_all(exp.Column)), [])
        self.assertEqual(parsed.sql("spark"), "SELECT TRANSFORM(arr, (x, y) -> x.a.b.c.d.foo(y))")

        # Non-matching Dot base stays exp.Column while lambda param elsewhere is converted
        non_match_add = parse_one(
            "SELECT TRANSFORM(arr, x -> tbl.a.b.c.d + x)",
            read="spark",
        )
        lam2 = non_match_add.find(exp.Lambda)
        assert lam2 is not None
        cols = list(lam2.find_all(exp.Column))
        self.assertEqual(len(cols), 1)
        self.assertEqual(cols[0].parts[0].name, "tbl")

        # Lambda param inside method arg on non-matching Dot chain is converted
        non_match_call = parse_one(
            "SELECT TRANSFORM(arr, x -> tbl.a.b.c.d.foo(x))",
            read="spark",
        )
        lam3 = non_match_call.find(exp.Lambda)
        assert lam3 is not None
        self.assertEqual(list(lam3.find_all(exp.Column)), [])

    def test_subquery_columns_inside_lambda_are_not_corrupted(self) -> None:
        schema = {"tbl": {"arr": "ARRAY<STRUCT<v: INT>>"}, "t": {"x": "INT"}}

        # Qualified column `t.x` inside subquery must remain exp.Column
        q1 = "SELECT TRANSFORM(arr, t -> t.v + (SELECT MAX(t.x) FROM t)) FROM tbl"
        p1 = parse_one(q1, read="spark")
        sub1 = p1.find(exp.Subquery)
        assert sub1 is not None
        sub1_cols = list(sub1.find_all(exp.Column))
        self.assertEqual(len(sub1_cols), 1)
        self.assertEqual(sub1_cols[0].table, "t")
        self.assertEqual(sub1_cols[0].name, "x")

        # Unqualified column `x` inside subquery must remain exp.Column and qualify to `t`.`x`
        q2 = "SELECT TRANSFORM(arr, x -> x + (SELECT MAX(x) FROM t)) FROM tbl"
        p2 = parse_one(q2, read="spark")
        sub2 = p2.find(exp.Subquery)
        assert sub2 is not None
        self.assertEqual(len(list(sub2.find_all(exp.Column))), 1)
        qualified_q2 = qualify(p2.copy(), schema=schema, dialect="spark").sql("spark")
        self.assertIn("MAX(`t`.`x`)", qualified_q2)

        # Subquery outer ORDER BY on exp.Subquery must also remain exp.Column
        q3 = "SELECT TRANSFORM(arr, x -> x + ((SELECT x FROM t) ORDER BY x LIMIT 1)) FROM tbl"
        p3 = parse_one(q3, read="spark")
        sub3 = p3.find(exp.Subquery)
        assert sub3 is not None
        self.assertEqual(len(list(sub3.find_all(exp.Column))), 2)

        # ClickHouse uncorrelated scalar subquery inside arrayMap
        ch = parse_one(
            "SELECT arrayMap(x -> x + (SELECT max(x) FROM t), arr) FROM tbl",
            read="clickhouse",
        )
        ch_sub = ch.find(exp.Subquery)
        assert ch_sub is not None
        self.assertEqual(len(list(ch_sub.find_all(exp.Column))), 1)

        # Snowflake typed lambda must NOT inject CAST(x AS INT) into inner subquery column
        sf = parse_one(
            "SELECT TRANSFORM(arr, x INT -> x + (SELECT MAX(x) FROM t))",
            read="snowflake",
        )
        self.assertEqual(
            sf.sql("snowflake"),
            "SELECT TRANSFORM(arr, x -> CAST(x AS INT) + (SELECT MAX(x) FROM t))",
        )
        sf_sub = sf.find(exp.Subquery)
        assert sf_sub is not None
        self.assertEqual(len(list(sf_sub.find_all(exp.Column))), 1)

    def test_snowflake_typed_lambda_casts_parameter_not_leaf_field_and_shadowing(self) -> None:
        # Parameter `x` is cast to OBJECT, NOT the extracted field `x.a` or `x.a.b.c.d`
        for sql, expected in (
            (
                "SELECT TRANSFORM(arr, x OBJECT -> x.a)",
                "SELECT TRANSFORM(arr, x -> CAST(x AS OBJECT).a)",
            ),
            (
                "SELECT TRANSFORM(arr, x OBJECT -> x.a.b)",
                "SELECT TRANSFORM(arr, x -> CAST(x AS OBJECT).a.b)",
            ),
            (
                "SELECT TRANSFORM(arr, x OBJECT -> x.a.b.c.d)",
                "SELECT TRANSFORM(arr, x -> CAST(x AS OBJECT).a.b.c.d)",
            ),
            (
                "SELECT TRANSFORM(arr, x OBJECT -> x.a.b.c.d + 1)",
                "SELECT TRANSFORM(arr, x -> CAST(x AS OBJECT).a.b.c.d + 1)",
            ),
            # Nested lambda: inner shadows `x` with VARCHAR, outer `y` still captured as INT
            (
                "SELECT TRANSFORM(arr, (x INT, y INT) -> TRANSFORM(other, x VARCHAR -> x + y))",
                "SELECT TRANSFORM(arr, (x, y) -> TRANSFORM(other, x -> CAST(x AS VARCHAR) + CAST(y AS INT)))",
            ),
            # Inner untyped `x` shadows outer typed `x INT`
            (
                "SELECT TRANSFORM(arr, x INT -> TRANSFORM(other, x -> x + 1))",
                "SELECT TRANSFORM(arr, x -> TRANSFORM(other, x -> x + 1))",
            ),
        ):
            with self.subTest(sql=sql):
                parsed = parse_one(sql, read="snowflake", error_level=ErrorLevel.RAISE)
                self.assertEqual(parsed.sql("snowflake"), expected)
                lam = parsed.find(exp.Lambda)
                assert lam is not None
                stray = [
                    c for c in lam.find_all(exp.Column) if c.parts and c.parts[0].name in ("x", "y")
                ]
                self.assertEqual(stray, [])

    def test_comments_malformed_and_deep_expression_safe(self) -> None:
        p_id = parse_one("SELECT TRANSFORM(arr, x -> x /* c1 */ + 1)", read="spark")
        self.assertIn("/* c1 */", p_id.sql("spark"))

        for sql in (
            "SELECT TRANSFORM(arr, x -> x.a /* c1 */ + 1)",
            "SELECT TRANSFORM(arr, x -> x.a.b.c.d /* c1 */)",
        ):
            with self.subTest(sql=sql):
                parsed = parse_one(sql, read="spark", error_level=ErrorLevel.RAISE)
                dot = parsed.find(exp.Dot)
                assert dot is not None
                self.assertEqual(dot.comments, [" c1 "])

        for dialect, sql in (
            ("spark", "SELECT TRANSFORM(arr, x -> .)"),
            ("spark", "SELECT TRANSFORM(arr, x -> x.)"),
            ("spark", "SELECT TRANSFORM(arr, (,) -> *)"),
            ("spark", "SELECT TRANSFORM(arr, () -> 1)"),
            ("snowflake", "SELECT TRANSFORM(arr, (x INT) -> .)"),
        ):
            with self.subTest(dialect=dialect, sql=sql):
                parsed = parse_one(sql, read=dialect, error_level=ErrorLevel.IGNORE)
                self.assertIsNotNone(parsed)

        # Iterative _replace_lambda must not hit RecursionError on deeply nested ASTs
        deep_terms = " + ".join(["1"] * 1200)
        deep_parsed = parse_one(f"SELECT TRANSFORM(arr, x -> {deep_terms} + x)", read="spark")
        lam = deep_parsed.find(exp.Lambda)
        assert lam is not None
        self.assertEqual(list(lam.find_all(exp.Column)), [])


if __name__ == "__main__":
    unittest.main()
