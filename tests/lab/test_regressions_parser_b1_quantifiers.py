import unittest

import duckdb

from sqlglot import ErrorLevel, exp, parse_one, transpile
from sqlglot.errors import ParseError
from sqlglot.optimizer import optimize
from sqlglot.transforms import any_to_exists


class TestParserB1Quantifiers(unittest.TestCase):
    def setUp(self) -> None:
        self.con = duckdb.connect()
        self.con.execute(
            """
            CREATE TABLE t (id INT, val INT, arr INT[]);
            INSERT INTO t VALUES
              (1, 10, [5, 15]),
              (2, 20, [5, 15]),
              (3, 5, [5, 15]),
              (4, NULL, [5, 15]),
              (5, 10, [5, NULL]),
              (6, 3, [5, NULL]),
              (7, NULL, [5, NULL]),
              (8, 10, [NULL]),
              (9, NULL, [NULL]),
              (10, 10, []),
              (11, NULL, []),
              (12, 10, NULL),
              (13, NULL, NULL);
            CREATE TABLE u (id INT, val INT);
            INSERT INTO u VALUES
              (1, 10), (1, 20),
              (2, 10), (2, 20),
              (3, 5),  (3, 10),
              (4, NULL);
            """
        )
        self.schema = {
            "t": {"id": "INT", "val": "INT", "arr": "ARRAY<INT>"},
            "u": {"id": "INT", "val": "INT"},
        }

    def tearDown(self) -> None:
        self.con.close()

    def _assert_duckdb_opt_equiv(self, sql: str, ordered: bool = True) -> str:
        parsed = parse_one(sql, read="duckdb")
        optimized_sql = optimize(parsed, schema=self.schema, dialect="duckdb").sql("duckdb")
        orig_rows = self.con.execute(sql).fetchall()
        opt_rows = self.con.execute(optimized_sql).fetchall()
        if not ordered:
            orig_rows = sorted(orig_rows)
            opt_rows = sorted(opt_rows)
        self.assertEqual(
            opt_rows,
            orig_rows,
            f"DuckDB mismatch!\nORIG: {sql}\nOPT:  {optimized_sql}",
        )
        return optimized_sql

    def test_duckdb_negated_all_no_silent_row_loss(self) -> None:
        sql = "SELECT id FROM t WHERE id <= 4 AND NOT (val > ALL([5, 15])) ORDER BY id"
        opt_sql = self._assert_duckdb_opt_equiv(sql)
        self.assertIn("<= ANY([5, 15])", opt_sql)

    def test_duckdb_negated_some_no_false_positives(self) -> None:
        sql = "SELECT id FROM t WHERE id <= 4 AND NOT (val = SOME([10, 20])) ORDER BY id"
        opt_sql = self._assert_duckdb_opt_equiv(sql)
        self.assertIn("<> ALL ([10, 20])", opt_sql)

    def test_duckdb_constant_lhs_not_swapped_into_syntax_error(self) -> None:
        for sql in (
            "SELECT id FROM t WHERE 5 < ALL([10, 20]) ORDER BY id",
            "SELECT id FROM t WHERE 5 < SOME([10, 20]) ORDER BY id",
            "SELECT id FROM t WHERE 5 < ALL(arr) ORDER BY id",
            "SELECT id FROM t WHERE 5 < SOME(arr) ORDER BY id",
            "SELECT id FROM t WHERE NOT (5 < ALL(arr)) ORDER BY id",
            "SELECT id FROM t WHERE NOT (5 < SOME(arr)) ORDER BY id",
        ):
            with self.subTest(sql=sql):
                self._assert_duckdb_opt_equiv(sql)

    def test_duckdb_full_3vl_demorgan_matrix(self) -> None:
        for op in ("=", "<>", "<", "<=", ">", ">="):
            for quant in ("ALL", "SOME"):
                for rhs in ("arr", "[5, 15]", "[10, 20]"):
                    sql = f"SELECT id FROM t WHERE NOT (val {op} {quant}({rhs})) ORDER BY id"
                    with self.subTest(sql=sql):
                        self._assert_duckdb_opt_equiv(sql)

    def test_duckdb_subquery_and_pattern_quantifier_forms(self) -> None:
        for sql in (
            "SELECT id FROM t WHERE val = ALL((SELECT 10) UNION (SELECT 20)) ORDER BY id",
            "SELECT id FROM t WHERE val = SOME((SELECT 10) UNION (SELECT 20)) ORDER BY id",
            "SELECT id FROM t WHERE val = ALL((SELECT 10)) ORDER BY id",
            "SELECT id FROM t WHERE val = SOME((SELECT 10)) ORDER BY id",
            "SELECT id FROM t WHERE val = ALL(VALUES (10), (20)) ORDER BY id",
            "SELECT id FROM t WHERE val = SOME(VALUES (10), (20)) ORDER BY id",
            "SELECT id FROM t WHERE NOT (val = ALL(VALUES (10), (20))) ORDER BY id",
            "SELECT id FROM t WHERE NOT (val = SOME(VALUES (10), (20))) ORDER BY id",
            "SELECT id FROM t WHERE val = ALL((SELECT 10) LIMIT 1) ORDER BY id",
            "SELECT id FROM t WHERE NOT (val = ALL((SELECT 10) LIMIT 1)) ORDER BY id",
            "SELECT id FROM t WHERE val = SOME((SELECT val FROM t WHERE val IS NOT NULL ORDER BY val) LIMIT 1) ORDER BY id",
            "SELECT id FROM t WHERE val = ALL((SELECT val FROM t WHERE val IS NOT NULL ORDER BY val) LIMIT 1) ORDER BY id",
            "SELECT id FROM t WHERE NOT (val = ALL((SELECT val FROM t WHERE val IS NOT NULL ORDER BY val) LIMIT 1)) ORDER BY id",
            "SELECT id FROM t WHERE NOT (val = ALL((VALUES (10), (20)) LIMIT 1)) ORDER BY id",
            "SELECT id FROM t WHERE val = SOME(((SELECT 10) UNION ALL (SELECT 20)) ORDER BY 1 LIMIT 1) ORDER BY id",
            "SELECT id FROM t WHERE val = SOME(((SELECT 20) UNION ALL (SELECT 10)) ORDER BY 1 LIMIT 1) ORDER BY id",
            "SELECT id FROM t WHERE val = SOME((SELECT 20 UNION ALL SELECT 10) ORDER BY 1 LIMIT 1) ORDER BY id",
            "SELECT id FROM t WHERE val = SOME(((SELECT 10) UNION (SELECT 20)) ORDER BY 1 OFFSET 1) ORDER BY id",
            "SELECT id FROM t WHERE val = SOME(((SELECT 10) UNION (SELECT 10)) OFFSET 1) ORDER BY id",
            "SELECT a.id FROM t a WHERE a.id <= 4 AND a.val = SOME((SELECT b.val FROM u b WHERE b.id = a.id ORDER BY b.val) LIMIT 1) ORDER BY a.id",
            "SELECT a.id FROM t a WHERE a.id <= 4 AND a.val = ALL((SELECT b.val FROM u b WHERE b.id = a.id ORDER BY b.val) LIMIT 1) ORDER BY a.id",
            "SELECT a.id FROM t a WHERE a.id <= 4 AND a.val = SOME((SELECT b.val FROM u b WHERE b.id = a.id ORDER BY b.val) OFFSET 1) ORDER BY a.id",
            "SELECT a.id FROM t a WHERE a.id <= 4 AND a.val = ALL((SELECT b.val FROM u b WHERE b.id = a.id ORDER BY b.val) OFFSET 1) ORDER BY a.id",
            "SELECT a.id FROM t a WHERE a.id <= 4 AND a.val = ALL((SELECT b.val FROM u b WHERE b.id = a.id ORDER BY b.val DESC) LIMIT 1) ORDER BY a.id",
            "SELECT a.id FROM t a WHERE a.id <= 4 AND a.val = SOME((SELECT b.val FROM u b WHERE b.id = a.id ORDER BY b.val DESC) LIMIT 1) ORDER BY a.id",
            "SELECT a.id FROM t a WHERE a.id <= 4 AND NOT (a.val = ALL((SELECT b.val FROM u b WHERE b.id = a.id ORDER BY b.val DESC) LIMIT 1)) ORDER BY a.id",
            "SELECT a.id FROM t a WHERE a.id <= 4 AND NOT (a.val = SOME((SELECT b.val FROM u b WHERE b.id = a.id ORDER BY b.val DESC) LIMIT 1)) ORDER BY a.id",
        ):
            with self.subTest(sql=sql):
                self._assert_duckdb_opt_equiv(sql)

        # Without outer ORDER BY, leaked inner LIMIT 1 would silently truncate outer results to 1 row
        for sql in (
            "SELECT id FROM t WHERE NOT (val = ALL((SELECT val FROM t WHERE val IS NOT NULL ORDER BY val) LIMIT 1))",
            "SELECT id FROM t WHERE NOT (val = ALL((VALUES (10), (20)) LIMIT 1))",
        ):
            with self.subTest(sql=sql):
                self._assert_duckdb_opt_equiv(sql, ordered=False)

        rlike_sql = "SELECT 'a' ~ ALL(['a'])"
        parsed = parse_one(rlike_sql, read="duckdb")
        self.assertIsInstance(parsed.expressions[0].expression, exp.All)
        self.assertEqual(parsed.sql("postgres"), "SELECT 'a' ~ ALL (ARRAY['a'])")
        self.assertEqual(self.con.execute(rlike_sql).fetchall(), [(True,)])

    def test_parameterized_quantifiers_parse_and_optimize(self) -> None:
        pg_sql = "SELECT id FROM t WHERE NOT (val > ALL($1))"
        pg_parsed = parse_one(pg_sql, read="postgres")
        self.assertIsInstance(pg_parsed.find(exp.GT).expression, exp.All)
        pg_opt = optimize(pg_parsed, schema=self.schema, dialect="postgres").sql("postgres")
        self.assertIn("<= ANY($1)", pg_opt)

        q_sql = "SELECT id FROM t WHERE NOT (val = SOME(?))"
        q_parsed = parse_one(q_sql, read="duckdb")
        self.assertIsInstance(q_parsed.find(exp.EQ).expression, exp.Any)
        q_opt = optimize(q_parsed, schema=self.schema, dialect="duckdb").sql("duckdb")
        self.assertIn("<> ALL (?)", q_opt)

    def test_replace_placeholders_all_compatibility(self) -> None:
        expr = parse_one("x >= ALL(:x)")
        self.assertIsInstance(expr, exp.GTE)
        self.assertIsInstance(expr.expression, exp.All)
        replaced = exp.replace_placeholders(expr, x=parse_one("SELECT 1"))
        self.assertEqual(replaced.sql(), "x >= ALL(SELECT 1)")

    def test_ast_and_cross_dialect_quantifiers(self) -> None:
        for dialect in ("", "duckdb", "postgres", "snowflake"):
            for op in ("=", "<>", "!=", "<", "<=", ">", ">="):
                all_expr = parse_one(f"x {op} ALL(arr)", read=dialect)
                self.assertIsInstance(all_expr.expression, exp.All)
                self.assertIsInstance(all_expr.expression.this, exp.Paren)

                some_expr = parse_one(f"x {op} SOME(arr)", read=dialect)
                self.assertIsInstance(some_expr.expression, exp.Any)
                self.assertIsInstance(some_expr.expression.this, exp.Paren)

        # Postgres pattern operators (~, ~*, !~, !~*, SIMILAR TO)
        for sql in (
            "SELECT a ~ ALL(ARRAY['^a', '^b'])",
            "SELECT a ~* ALL(ARRAY['^a', '^b'])",
            "SELECT a !~ ALL(ARRAY['^a', '^b'])",
            "SELECT a !~* SOME(ARRAY['^a', '^b'])",
            "SELECT a SIMILAR TO ALL(ARRAY['a%'])",
            "SELECT a NOT SIMILAR TO SOME(ARRAY['a%'])",
        ):
            with self.subTest(sql=sql):
                parsed = parse_one(sql, read="postgres")
                quant = parsed.find((exp.All, exp.Any))
                self.assertIsNotNone(quant)

        # Postgres -> ClickHouse SOME array transpilation matches ANY
        self.assertEqual(
            transpile("x = SOME(ARRAY[1])", read="postgres", write="clickhouse")[0],
            "has([1], x)",
        )
        self.assertEqual(
            transpile("x <> SOME(ARRAY[1])", read="postgres", write="clickhouse")[0],
            "NOT has([1], x)",
        )

        # Postgres -> Spark any_to_exists transform works for SOME
        spark_tree = any_to_exists(
            parse_one("SELECT * FROM tbl WHERE 5 > SOME(tbl.col)", read="postgres")
        )
        self.assertEqual(
            spark_tree.sql("spark"),
            "SELECT * FROM tbl WHERE EXISTS(tbl.col, x -> 5 > x)",
        )

        # Single-paren preservation on ALL(TABLE t), ALL(VALUES ...), ALL((SELECT 1)), ALL((SELECT 1) UNION (SELECT 2))
        tbl_expr = parse_one("SELECT 1 = ALL(TABLE t)", read="postgres")
        self.assertIsInstance(tbl_expr.find(exp.All).this, exp.Select)
        self.assertEqual(tbl_expr.sql("postgres"), "SELECT 1 = ALL (SELECT * FROM t)")

        tbl_comment_expr = parse_one("SELECT 1 = ALL(/* c */ TABLE t)", read="postgres")
        self.assertEqual(
            tbl_comment_expr.sql("postgres"), "SELECT 1 = ALL (/* c */ SELECT * FROM t)"
        )

        vals_expr = parse_one("SELECT 1 = ALL(VALUES (1), (2))", read="postgres")
        self.assertIsInstance(vals_expr.find(exp.All).this, exp.Values)
        self.assertEqual(vals_expr.sql("postgres"), "SELECT 1 = ALL (VALUES (1), (2))")

        double_subq = parse_one("SELECT 1 = ALL((SELECT 1))", read="postgres")
        self.assertIsInstance(double_subq.find(exp.All).this, exp.Select)
        self.assertEqual(double_subq.sql("postgres"), "SELECT 1 = ALL (SELECT 1)")

        nested_comments = parse_one(
            "SELECT 1 = ALL(/* c1 */ (/* c2 */ (/* c3 */ SELECT 1)))", read="postgres"
        )
        self.assertEqual(
            nested_comments.sql("postgres"),
            "SELECT 1 = ALL (/* c1 */ /* c2 */ /* c3 */ SELECT 1)",
        )

        subq_limit = parse_one("SELECT 1 = ALL((SELECT 1) LIMIT 1)", read="postgres")
        self.assertEqual(subq_limit.sql("postgres"), "SELECT 1 = ALL ((SELECT 1) LIMIT 1)")

        union_subq = parse_one("SELECT 1 = ALL((SELECT 1) UNION (SELECT 2))", read="postgres")
        self.assertEqual(union_subq.sql("postgres"), "SELECT 1 = ALL ((SELECT 1) UNION (SELECT 2))")

        tuple_expr = parse_one("SELECT 1 = ALL (1, 2)", read="snowflake")
        self.assertIsInstance(tuple_expr.find(exp.All).this, exp.Tuple)
        self.assertEqual(tuple_expr.sql("snowflake"), "SELECT 1 = ALL (1, 2)")

    def test_negative_controls_untouched(self) -> None:
        # ClickHouse any(col) after '=' MUST remain aggregate AnyValue, NOT exp.Any quantifier
        ch_agg = parse_one("SELECT x = any(y) FROM t", read="clickhouse")
        self.assertIsInstance(ch_agg.expressions[0].right, exp.AnyValue)
        self.assertEqual(ch_agg.sql("clickhouse"), "SELECT x = any(y) FROM t")

        # ClickHouse subquery ANY(SELECT ...) still works
        ch_subq = parse_one("SELECT 2 = ANY(SELECT 2)", read="clickhouse")
        self.assertIsInstance(ch_subq.expressions[0].right, exp.Any)

        # Spark / DuckDB / Trino EXISTS(arr, lambda) after '=' MUST NOT backtrack into Tuple
        for dialect in ("spark", "duckdb", "trino", ""):
            ex = parse_one("SELECT flag = EXISTS(arr, x -> x > 1) FROM t", read=dialect)
            rhs = ex.expressions[0].right
            self.assertIsInstance(rhs, exp.Exists)
            self.assertIsInstance(rhs.expression, exp.Lambda)

        # Standalone SOME(flag) / ALL(flag) / method-qualified calls MUST NOT become quantifiers
        for sql in (
            "SELECT SOME(flag) FROM t",
            "SELECT a, SOME(flag) FROM t",
            "SELECT (SOME(flag)) FROM t",
        ):
            parsed = parse_one(sql, read="postgres")
            self.assertIsNone(parsed.find(exp.Any))
            self.assertIsInstance(parsed.find(exp.Anonymous), exp.Anonymous)

        qualified = parse_one("SELECT t.ALL(x), t.SOME(x) FROM t", read="postgres")
        self.assertIsNone(qualified.find((exp.All, exp.Any)))

        select_all = parse_one("SELECT ALL(flag) FROM t", read="duckdb")
        self.assertIsNone(select_all.find(exp.All))
        self.assertIsInstance(select_all.expressions[0], exp.Paren)

        grant_all = parse_one("GRANT ALL(c1, c2) ON t TO GROUP sales_admin", read="redshift")
        self.assertIsNone(grant_all.find(exp.All))

    def test_malformed_quantifiers_no_crash(self) -> None:
        malformed = (
            "SELECT 1 = ALL(",
            "SELECT 1 = SOME(",
            "SELECT 1 = ALL()",
            "SELECT 1 = SOME()",
            "SELECT 1 = ALL((",
            "SELECT 1 = ALL(1,)",
        )
        for sql in malformed:
            for level in (ErrorLevel.IGNORE, ErrorLevel.WARN):
                with self.subTest(sql=sql, level=level):
                    expr = parse_one(sql, read="duckdb", error_level=level)
                    self.assertIsNotNone(expr)
                    expr.sql("duckdb")

        for unclosed in ("SELECT 1 = ALL(", "SELECT 1 = SOME(", "SELECT 1 = ALL(("):
            with self.subTest(unclosed=unclosed):
                with self.assertRaises(ParseError):
                    parse_one(unclosed, read="duckdb", error_level=ErrorLevel.RAISE)


if __name__ == "__main__":
    unittest.main()
