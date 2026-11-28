import unittest

import duckdb

from sqlglot import ErrorLevel, exp, parse_one
from sqlglot.errors import ParseError
from sqlglot.optimizer import optimize


class TestParserPar4ExistsModifiers(unittest.TestCase):
    def setUp(self) -> None:
        self.con = duckdb.connect()
        self.con.execute(
            """
            CREATE TABLE t (id INT, val INT);
            INSERT INTO t VALUES (1, 10), (2, 20);
            CREATE TABLE u (id INT, val INT);
            INSERT INTO u VALUES (1, 10), (1, 11), (2, 20);
            """
        )
        self.schema = {
            "t": {"id": "INT", "val": "INT"},
            "u": {"id": "INT", "val": "INT"},
        }

    def tearDown(self) -> None:
        self.con.close()

    def _assert_duckdb_opt_equiv(self, sql: str) -> str:
        parsed = parse_one(sql, read="duckdb")
        opt_sql = optimize(parsed, schema=self.schema, dialect="duckdb").sql("duckdb")
        orig_rows = self.con.execute(sql).fetchall()
        opt_rows = self.con.execute(opt_sql).fetchall()
        self.assertEqual(
            opt_rows,
            orig_rows,
            f"DuckDB mismatch!\nORIG: {sql}\nOPT:  {opt_sql}",
        )
        return opt_sql

    def test_duckdb_correlated_exists_modifiers_no_silent_wrong_results(self) -> None:
        for sql in (
            "SELECT a.id FROM t a WHERE EXISTS ((SELECT 1 FROM u b WHERE b.id = a.id) LIMIT 0) ORDER BY a.id",
            "SELECT a.id FROM t a WHERE NOT EXISTS ((SELECT 1 FROM u b WHERE b.id = a.id) LIMIT 0) ORDER BY a.id",
            "SELECT a.id FROM t a WHERE EXISTS (((SELECT 1 FROM u b WHERE b.id = a.id)) LIMIT 0) ORDER BY a.id",
            "SELECT a.id FROM t a WHERE EXISTS ((((SELECT 1 FROM u b WHERE b.id = a.id))) OFFSET 1) ORDER BY a.id",
            "SELECT a.id FROM t a WHERE EXISTS (((SELECT 1 FROM u b WHERE b.id = a.id)) FETCH FIRST 0 ROWS ONLY) ORDER BY a.id",
            "SELECT a.id FROM t a WHERE EXISTS ((SELECT 1 FROM u b WHERE b.id = a.id) OFFSET 1) ORDER BY a.id",
            "SELECT a.id FROM t a WHERE NOT EXISTS ((SELECT 1 FROM u b WHERE b.id = a.id) OFFSET 1) ORDER BY a.id",
            "SELECT a.id FROM t a WHERE EXISTS ((SELECT 1 FROM u b WHERE b.id = a.id) ORDER BY 1 LIMIT 0) ORDER BY a.id",
            "SELECT a.id FROM t a WHERE EXISTS ((SELECT 1 FROM u b WHERE b.id = a.id) FETCH FIRST 0 ROWS ONLY) ORDER BY a.id",
            "SELECT a.id FROM t a WHERE EXISTS ((SELECT 1 FROM u b WHERE b.id = a.id) OFFSET 1 FETCH FIRST 1 ROWS ONLY) ORDER BY a.id",
            "SELECT a.id FROM t a WHERE EXISTS (((SELECT 1 FROM u b WHERE b.id = a.id) UNION ALL (SELECT 2)) OFFSET 2) ORDER BY a.id",
            "SELECT a.id FROM t a WHERE NOT EXISTS (((SELECT 1 FROM u b WHERE b.id = a.id) UNION ALL (SELECT 2)) OFFSET 2) ORDER BY a.id",
            "SELECT a.id FROM t a WHERE EXISTS ((VALUES (1)) LIMIT 0) ORDER BY a.id",
            "SELECT a.id FROM t a WHERE EXISTS ((VALUES (1)) OFFSET 1) ORDER BY a.id",
            "SELECT a.id FROM t a WHERE EXISTS (VALUES (1) LIMIT 0) ORDER BY a.id",
            "SELECT a.id FROM t a WHERE EXISTS (VALUES (1), (2) OFFSET 2) ORDER BY a.id",
            "SELECT a.id FROM t a WHERE EXISTS (TABLE u LIMIT 0) ORDER BY a.id",
            "SELECT a.id FROM t a WHERE EXISTS ((TABLE u) OFFSET 3) ORDER BY a.id",
        ):
            with self.subTest(sql=sql):
                self._assert_duckdb_opt_equiv(sql)

    def test_exists_fetch_preserves_subquery_and_builds_subquery_modifiers(self) -> None:
        fetch_expr = parse_one(
            "SELECT EXISTS ((SELECT 1) FETCH FIRST 1 ROWS ONLY)", read="postgres"
        )
        exists = fetch_expr.find(exp.Exists)
        self.assertIsNotNone(exists)
        self.assertIsInstance(exists.this, exp.Subquery)
        self.assertIsInstance(exists.this.this, exp.Select)
        self.assertIsInstance(exists.this.args.get("limit"), exp.Fetch)
        self.assertEqual(
            fetch_expr.sql("postgres"),
            "SELECT EXISTS((SELECT 1) FETCH FIRST 1 ROWS ONLY)",
        )

        limit_expr = parse_one("SELECT EXISTS ((SELECT 1) LIMIT 0)", read="postgres")
        exists_limit = limit_expr.find(exp.Exists)
        self.assertIsInstance(exists_limit.this, exp.Subquery)
        self.assertIsInstance(exists_limit.this.args.get("limit"), exp.Limit)

        order_limit_expr = parse_one(
            "SELECT EXISTS ((SELECT 1) ORDER BY 1 LIMIT 0)", read="postgres"
        )
        exists_ol = order_limit_expr.find(exp.Exists)
        self.assertIsInstance(exists_ol.this, exp.Subquery)
        self.assertIsInstance(exists_ol.this.args.get("order"), exp.Order)
        self.assertIsInstance(exists_ol.this.args.get("limit"), exp.Limit)

        offset_expr = parse_one("SELECT EXISTS ((SELECT 1) OFFSET 1)", read="postgres")
        exists_off = offset_expr.find(exp.Exists)
        self.assertIsInstance(exists_off.this, exp.Subquery)
        self.assertIsInstance(exists_off.this.args.get("offset"), exp.Offset)
        self.assertEqual(offset_expr.sql("postgres"), "SELECT EXISTS((SELECT 1) OFFSET 1)")

        values_expr = parse_one("SELECT EXISTS (VALUES (1), (2) LIMIT 1 OFFSET 1)", read="postgres")
        exists_vals = values_expr.find(exp.Exists)
        self.assertIsInstance(exists_vals.this, exp.Values)
        self.assertEqual(
            values_expr.sql("postgres"),
            "SELECT EXISTS(VALUES (1), (2) LIMIT 1 OFFSET 1)",
        )

        table_expr = parse_one("SELECT EXISTS (TABLE u LIMIT 0)", read="postgres")
        self.assertEqual(table_expr.sql("postgres"), "SELECT EXISTS(SELECT * FROM u LIMIT 0)")

        union_offset = parse_one(
            "SELECT EXISTS (((SELECT 1) UNION (SELECT 2)) OFFSET 1)", read="postgres"
        )
        self.assertIsInstance(union_offset.find(exp.Exists).this, exp.Subquery)
        self.assertEqual(
            union_offset.sql("postgres"),
            "SELECT EXISTS(((SELECT 1) UNION (SELECT 2)) OFFSET 1)",
        )

    def test_negative_controls_lambda_placeholder_aggregate_and_qualified(self) -> None:
        # Spark/DuckDB/Trino EXISTS(array, lambda) including keyword lambda params under IMMEDIATE
        for dialect, sql, is_two_arg in (
            ("spark", "SELECT EXISTS(arr, x -> x > 1)", True),
            ("spark", "SELECT EXISTS((arr), x -> x > 1)", True),
            ("spark", "SELECT EXISTS((SELECT ARRAY(1, 2)), x -> x > 1)", True),
            ("spark", "SELECT EXISTS(((a, b)), x -> x.a > 1)", True),
            ("spark", "SELECT EXISTS((case) -> 1)", False),
            ("spark", "SELECT EXISTS((values) -> 1)", False),
            ("spark", "SELECT EXISTS((from) -> 1)", False),
            ("spark", "SELECT EXISTS((x, from) -> x > 1)", False),
            ("spark", "SELECT EXISTS((x, values) -> x > 1)", False),
            ("duckdb", "SELECT EXISTS((with) -> 1)", False),
            ("trino", "SELECT EXISTS((and, or) -> 1)", False),
        ):
            for level in (ErrorLevel.RAISE, ErrorLevel.IMMEDIATE):
                with self.subTest(dialect=dialect, sql=sql, level=level):
                    parsed = parse_one(sql, read=dialect, error_level=level)
                    exists = parsed.find(exp.Exists)
                    self.assertIsNotNone(exists)
                    if is_two_arg:
                        self.assertIsInstance(exists.expression, exp.Lambda)
                    else:
                        self.assertIsInstance(exists.this, exp.Lambda)

        # Position metadata and /* sqlglot.anonymous */ preserved for EXISTS((SELECT ...))
        pos_expr = parse_one("SELECT EXISTS((SELECT 1))", read="postgres").find(exp.Exists)
        self.assertIsNotNone(pos_expr)
        self.assertEqual(pos_expr.meta.get("line"), 1)
        self.assertEqual(pos_expr.meta.get("start"), 7)

        anon_expr = parse_one("SELECT EXISTS((SELECT 1)) /* sqlglot.anonymous */", read="postgres")
        self.assertIsInstance(anon_expr.expressions[0], exp.Anonymous)

        anon_mod = parse_one(
            "SELECT EXISTS((SELECT 1) LIMIT 0) /* sqlglot.anonymous */", read="postgres"
        )
        self.assertIsInstance(anon_mod.expressions[0], exp.Anonymous)

        # Placeholder replacement stays intact
        placeholder = parse_one("SELECT * FROM t WHERE EXISTS(:x)")
        self.assertEqual(
            exp.replace_placeholders(placeholder, x=parse_one("SELECT 1")).sql(),
            "SELECT * FROM t WHERE EXISTS(SELECT 1)",
        )

        # Aggregate ARRAY_AGG((SELECT 1) ORDER BY id) keeps ORDER BY on aggregate, not subquery
        agg = parse_one("SELECT ARRAY_AGG((SELECT 1) ORDER BY id) FROM t", read="duckdb")
        self.assertEqual(agg.sql("duckdb"), "SELECT ARRAY_AGG((SELECT 1) ORDER BY id) FROM t")
        self.assertEqual(self.con.execute(agg.sql("duckdb")).fetchall(), [([1, 1],)])

        # Qualified method call t.EXISTS(...) does not hijack into subquery predicate
        qualified = parse_one("SELECT t.EXISTS((SELECT 1)) FROM t", read="postgres")
        self.assertIsInstance(qualified.expressions[0], exp.Dot)

        # Comments around and inside EXISTS are preserved
        commented = parse_one(
            "SELECT /* c1 */ EXISTS (/* c2 */ (SELECT 1) LIMIT 0 /* c3 */)", read="postgres"
        )
        self.assertIn("/* c1 */", commented.sql("postgres"))
        self.assertIn("/* c2 */", commented.sql("postgres"))
        self.assertIn("/* c3 */", commented.sql("postgres"))

    def test_malformed_exists_no_crash(self) -> None:
        for sql in (
            "SELECT EXISTS(",
            "SELECT EXISTS()",
            "SELECT EXISTS((",
            "SELECT EXISTS((SELECT 1)",
            "SELECT EXISTS((SELECT 1) LIMIT)",
            "SELECT EXISTS((SELECT 1) OFFSET)",
            "SELECT EXISTS(VALUES (1) LIMIT)",
        ):
            for level in (ErrorLevel.IGNORE, ErrorLevel.WARN):
                with self.subTest(sql=sql, level=level):
                    expr = parse_one(sql, read="duckdb", error_level=level)
                    self.assertIsNotNone(expr)
                    expr.sql("duckdb")

        for unclosed in ("SELECT EXISTS(", "SELECT EXISTS((", "SELECT EXISTS((SELECT 1)"):
            with self.subTest(unclosed=unclosed):
                with self.assertRaises(ParseError):
                    parse_one(unclosed, read="duckdb", error_level=ErrorLevel.RAISE)


if __name__ == "__main__":
    unittest.main()
