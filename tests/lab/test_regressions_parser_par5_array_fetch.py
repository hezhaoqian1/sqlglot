import unittest

import duckdb

from sqlglot import ErrorLevel, exp, parse_one
from sqlglot.errors import ParseError, UnsupportedError
from sqlglot.optimizer import optimize


class TestParserPar5ArrayAndFetch(unittest.TestCase):
    def setUp(self) -> None:
        self.con = duckdb.connect()
        self.con.execute(
            """
            CREATE TABLE t (id INT, val INT);
            INSERT INTO t VALUES (1, 10), (2, 20), (3, 30);
            CREATE TABLE u (id INT, val INT);
            INSERT INTO u VALUES (1, 100), (1, 200), (2, 300), (2, 400);
            CREATE TABLE s (v INT);
            INSERT INTO s VALUES (10), (20);
            """
        )
        self.schema = {
            "t": {"id": "INT", "val": "INT"},
            "u": {"id": "INT", "val": "INT"},
            "s": {"v": "INT"},
        }

    def tearDown(self) -> None:
        self.con.close()

    def _assert_duckdb_equiv(self, sql: str, run_optimize: bool = True) -> None:
        parsed = parse_one(sql, read="duckdb")
        roundtripped = parsed.sql("duckdb")
        orig_rows = self.con.execute(sql).fetchall()
        rt_rows = self.con.execute(roundtripped).fetchall()
        self.assertEqual(
            rt_rows, orig_rows, f"Roundtrip mismatch!\nORIG: {sql}\nRT  : {roundtripped}"
        )
        if run_optimize:
            opt_sql = optimize(parsed, schema=self.schema, dialect="duckdb").sql("duckdb")
            opt_rows = self.con.execute(opt_sql).fetchall()
            self.assertEqual(
                opt_rows, orig_rows, f"Optimize mismatch!\nORIG: {sql}\nOPT : {opt_sql}"
            )

    def test_duckdb_array_subquery_modifiers_roundtrip_and_optimize(self) -> None:
        for sql in (
            "SELECT ARRAY((SELECT val FROM t ORDER BY val) LIMIT 2)",
            "SELECT ARRAY((SELECT val FROM t ORDER BY val) OFFSET 1)",
            "SELECT ARRAY((SELECT val FROM t ORDER BY val) FETCH FIRST 2 ROWS ONLY)",
            "SELECT ARRAY((SELECT val FROM t ORDER BY val) OFFSET 1 FETCH FIRST 1 ROWS ONLY)",
            "SELECT ARRAY((SELECT val FROM t) ORDER BY 1 LIMIT 2)",
            "SELECT ARRAY(((SELECT val FROM t ORDER BY val)) LIMIT 2)",
            "SELECT ARRAY((SELECT 1) LIMIT 0) FROM t",
            "SELECT ARRAY(VALUES (1), (2))",
            "SELECT ARRAY(VALUES (1), (2) LIMIT 1)",
            "SELECT ARRAY((VALUES (1), (2)) LIMIT 1)",
            "SELECT ARRAY((VALUES (1), (2)) OFFSET 1)",
            "SELECT ARRAY(((SELECT 1) UNION ALL (SELECT 2)) ORDER BY 1 OFFSET 1)",
            "SELECT ARRAY(((SELECT 1) UNION ALL (SELECT 2)) ORDER BY 1 LIMIT 1)",
            "SELECT ARRAY(TABLE s LIMIT 1)",
            "SELECT ARRAY((TABLE s) OFFSET 1)",
            "SELECT a.id, ARRAY((SELECT b.val FROM u b WHERE b.id = a.id ORDER BY b.val) LIMIT 1) FROM t a ORDER BY a.id",
            "SELECT a.id, ARRAY((SELECT b.val FROM u b WHERE b.id = a.id ORDER BY b.val) OFFSET 1) FROM t a ORDER BY a.id",
            "SELECT a.id, ARRAY((SELECT b.val FROM u b WHERE b.id = a.id ORDER BY b.val) LIMIT 0) FROM t a ORDER BY a.id",
            "SELECT a.id, ARRAY(((SELECT b.val FROM u b WHERE b.id = a.id ORDER BY b.val)) LIMIT 1) FROM t a ORDER BY a.id",
        ):
            with self.subTest(sql=sql):
                self._assert_duckdb_equiv(sql)

    def test_postgres_array_subquery_values_and_bracket_constructors(self) -> None:
        for sql in (
            "SELECT ARRAY((SELECT val FROM t ORDER BY val) LIMIT 2)",
            "SELECT ARRAY((SELECT val FROM t ORDER BY val) OFFSET 1)",
            "SELECT ARRAY((SELECT val FROM t ORDER BY val) FETCH FIRST 2 ROWS ONLY)",
            "SELECT ARRAY(VALUES (1), (2))",
            "SELECT ARRAY(VALUES (1), (2) LIMIT 1)",
            "SELECT ARRAY((VALUES (1), (2)) OFFSET 1)",
            "SELECT ARRAY[(SELECT 1)]",
            "SELECT ARRAY[(SELECT 1), (SELECT 2)]",
        ):
            with self.subTest(sql=sql):
                parsed = parse_one(sql, read="postgres")
                self.assertEqual(parsed.sql("postgres"), sql)

        # DuckDB [(SELECT 1)] <-> Postgres ARRAY[(SELECT 1)] transpilation keeps value_constructor
        self.assertEqual(
            parse_one("SELECT [(SELECT 1)]", read="duckdb").sql("postgres"),
            "SELECT ARRAY[(SELECT 1)]",
        )
        self.assertEqual(
            parse_one("SELECT ARRAY[(SELECT 1)]", read="postgres").sql("duckdb"),
            "SELECT [(SELECT 1)]",
        )

        # Column named VALUES / TABLE inside ARRAY(...) falls back cleanly to identifier
        self.assertEqual(
            parse_one("SELECT ARRAY(values)", read="postgres").sql("postgres"),
            "SELECT ARRAY[values]",
        )
        self.assertEqual(
            parse_one("SELECT ARRAY(values, 1)", read="postgres").sql("postgres"),
            "SELECT ARRAY[values, 1]",
        )
        self.assertEqual(
            parse_one("SELECT ARRAY(values, 1)", read="duckdb").sql("duckdb"),
            "SELECT [values, 1]",
        )
        self.assertEqual(
            parse_one("SELECT ARRAY(TABLE)", read="spark").sql("spark"),
            "SELECT ARRAY(TABLE)",
        )

        # Doris still treats ARRAY(VALUES ...) as unsupported query constructor and keeps
        # Doris-parsed ARRAY((SELECT ...)) as value_constructor=True.
        pg_vals = parse_one("SELECT ARRAY(VALUES (1), (2))", read="postgres")
        with self.assertRaises(UnsupportedError):
            pg_vals.sql("doris", unsupported_level=ErrorLevel.RAISE)

        doris_arr = parse_one("SELECT ARRAY((SELECT 1) LIMIT 1)", read="doris")
        arr_node = doris_arr.expressions[0]
        self.assertIsInstance(arr_node, exp.Array)
        self.assertTrue(arr_node.args.get("value_constructor"))
        self.assertEqual(doris_arr.sql("doris"), "SELECT ARRAY((SELECT 1) LIMIT 1)")

    def test_parse_limit_fetch_does_not_discard_function_arguments(self) -> None:
        for sql in (
            "SELECT ARRAY_AGG(val ORDER BY id FETCH FIRST 1 ROWS ONLY) FROM t",
            "SELECT COALESCE(val FETCH FIRST 1 ROWS ONLY, 0) FROM t",
        ):
            with self.subTest(sql=sql):
                with self.assertRaises(ParseError):
                    parse_one(sql, read="duckdb", error_level=ErrorLevel.RAISE)
                # Under IGNORE, the function argument expression must NOT be replaced by bare Fetch
                ignored = parse_one(sql, read="duckdb", error_level=ErrorLevel.IGNORE)
                fn = ignored.expressions[0]
                self.assertIsNone(fn.find(exp.Fetch))
                self.assertIsNotNone(fn.find(exp.Column))

    def test_negative_controls_comments_positions_and_malformed(self) -> None:
        # Multi-arg / non-query ARRAY(...) and keyword lambda probe under IMMEDIATE
        self.assertEqual(
            parse_one("SELECT ARRAY(1, 2, 3)", read="spark").sql("spark"), "SELECT ARRAY(1, 2, 3)"
        )
        self.assertEqual(
            parse_one("SELECT ARRAY((SELECT 1), (SELECT 2))", read="spark").sql("spark"),
            "SELECT ARRAY((SELECT 1), (SELECT 2))",
        )
        self.assertEqual(
            parse_one("SELECT ARRAY((SELECT 1) + 1)", read="spark").sql("spark"),
            "SELECT ARRAY((SELECT 1) + 1)",
        )
        for level in (ErrorLevel.RAISE, ErrorLevel.IMMEDIATE):
            lam = parse_one("SELECT ARRAY((case) -> 1)", read="spark", error_level=level)
            self.assertIsInstance(lam.expressions[0], exp.Array)
            self.assertIsInstance(lam.expressions[0].expressions[0], exp.Lambda)

        # BigQuery ARRAY((SELECT ...) OFFSET 1) continues working via BigQuery FUNCTION_PARSERS
        bq = parse_one("SELECT ARRAY((SELECT val FROM t ORDER BY val) OFFSET 1)", read="bigquery")
        self.assertEqual(
            bq.sql("bigquery"),
            "SELECT ARRAY((SELECT val FROM t ORDER BY val) OFFSET 1)",
        )

        # Qualified method call t.ARRAY(...) is untouched
        qualified = parse_one("SELECT t.ARRAY((SELECT 1)) FROM t", read="postgres")
        self.assertIsInstance(qualified.expressions[0], exp.Dot)

        # Position metadata, /* sqlglot.anonymous */, and comments preserved
        arr_expr = parse_one("SELECT ARRAY((SELECT 1) LIMIT 1)", read="postgres").expressions[0]
        self.assertIsInstance(arr_expr, exp.Array)
        self.assertEqual(arr_expr.meta.get("line"), 1)
        self.assertEqual(arr_expr.meta.get("start"), 7)

        anon = parse_one(
            "SELECT ARRAY((SELECT 1) LIMIT 1) /* sqlglot.anonymous */", read="postgres"
        )
        self.assertIsInstance(anon.expressions[0], exp.Anonymous)

        commented = parse_one(
            "SELECT /* c1 */ ARRAY (/* c2 */ (SELECT 1) LIMIT 1 /* c3 */)", read="postgres"
        )
        sql_out = commented.sql("postgres")
        self.assertIn("/* c1 */", sql_out)
        self.assertIn("/* c2 */", sql_out)
        self.assertIn("/* c3 */", sql_out)

        # Malformed inputs do not crash under IGNORE / WARN
        for bad in (
            "SELECT ARRAY(",
            "SELECT ARRAY((",
            "SELECT ARRAY((SELECT 1)",
            "SELECT ARRAY((SELECT 1) LIMIT)",
            "SELECT ARRAY((SELECT 1) OFFSET)",
            "SELECT ARRAY(VALUES (1) LIMIT)",
        ):
            for level in (ErrorLevel.IGNORE, ErrorLevel.WARN):
                with self.subTest(bad=bad, level=level):
                    e = parse_one(bad, read="duckdb", error_level=level)
                    self.assertIsNotNone(e)
                    e.sql("duckdb")


if __name__ == "__main__":
    unittest.main()
