import unittest

import duckdb

import sqlglot
from sqlglot import exp


class TestArrDt3aWeekArrayToStringBinop(unittest.TestCase):
    def setUp(self) -> None:
        self.duck = duckdb.connect(":memory:")
        self.duck.execute("CREATE TABLE t (arr VARCHAR[], x VARCHAR, _x VARCHAR)")
        self.duck.execute("INSERT INTO t VALUES (['a', NULL, 'b'], 'FALLBACK', 'ALT')")

    def tearDown(self) -> None:
        self.duck.close()

    def test_mysql_week_default_mode_zero_live_duckdb(self) -> None:
        # MySQL WEEK(d) defaults to mode 0 (Sunday-based, 0..53), NOT DuckDB ISO WEEK (1..53).
        expected = {
            "2022-01-01": 0,  # Sat -> ISO 52, MySQL mode 0 = 0
            "2022-01-02": 1,  # Sun -> ISO 52, MySQL mode 0 = 1
            "2023-01-01": 1,  # Sun -> ISO 52, MySQL mode 0 = 1
            "2024-01-01": 0,  # Mon -> ISO 1,  MySQL mode 0 = 0
            "2024-12-31": 52,  # Tue -> ISO 1,  MySQL mode 0 = 52
            "2020-12-31": 52,  # Thu -> ISO 53, MySQL mode 0 = 52
        }
        for dt, val in expected.items():
            with self.subTest(dt=dt):
                sql = sqlglot.transpile(f"SELECT WEEK('{dt}')", read="mysql", write="duckdb")[0]
                self.assertEqual(self.duck.execute(sql).fetchall(), [(val,)])

        # NULL propagates cleanly
        null_sql = sqlglot.transpile("SELECT WEEK(NULL)", read="mysql", write="duckdb")[0]
        self.assertEqual(self.duck.execute(null_sql).fetchall(), [(None,)])

        # Preserve MySQL round-trip, base sqlglot pin, and Snowflake/DuckDB 1-arg WEEK
        self.assertEqual(sqlglot.transpile("WEEK(x)", read="mysql", write="mysql")[0], "WEEK(x)")
        self.assertEqual(
            sqlglot.transpile("WEEK(x)", read="mysql", write="")[0], "WEEK(CAST(x AS DATE))"
        )
        self.assertEqual(
            sqlglot.transpile("WEEK('2024-04-15')", read="snowflake", write="duckdb")[0],
            "WEEK(CAST('2024-04-15' AS DATE))",
        )
        self.assertEqual(exp.Week().sql("duckdb"), "WEEK()")

    def test_mysql_week_explicit_modes_live_duckdb(self) -> None:
        # Mode 0 (%U), Mode 1 (Monday 0..53 >=4 days), Mode 3 (ISO WEEKOFYEAR), Mode 5 (%W)
        cases = [
            ("2022-01-01", 0, 0),
            ("2022-01-01", 1, 0),
            ("2022-01-01", 3, 52),
            ("2022-01-01", 5, 0),
            ("2023-01-01", 0, 1),
            ("2023-01-01", 1, 0),
            ("2023-01-01", 3, 52),
            ("2023-01-01", 5, 0),
            ("2024-01-01", 0, 0),
            ("2024-01-01", 1, 1),
            ("2024-01-01", 3, 1),
            ("2024-01-01", 5, 1),
            ("2024-12-30", 1, 53),
            ("2024-12-31", 1, 53),
            ("2024-12-31", 3, 1),
            ("2024-12-31", 5, 53),
            ("2020-12-31", 1, 53),
            ("2020-12-31", 3, 53),
        ]
        for dt, mode, val in cases:
            with self.subTest(dt=dt, mode=mode):
                sql = sqlglot.transpile(
                    f"SELECT WEEK('{dt}', {mode})", read="mysql", write="duckdb"
                )[0]
                self.assertEqual(self.duck.execute(sql).fetchall(), [(val,)])

        # NULL with mode 1 propagates cleanly
        null_m1 = sqlglot.transpile("SELECT WEEK(NULL, 1)", read="mysql", write="duckdb")[0]
        self.assertEqual(self.duck.execute(null_m1).fetchall(), [(None,)])

        # Unsupported mode warns instead of silently dropping mode
        gen = sqlglot.Dialect.get_or_raise("duckdb").generator()
        gen.generate(sqlglot.parse_one("SELECT WEEK('2023-01-01', 2)", read="mysql"))
        self.assertTrue(gen.unsupported_messages)

    def test_duckdb_array_to_string_lambda_capture_live(self) -> None:
        # Column named x (or uppercase X, or x + _x) must not be shadowed by lambda parameter x
        for read_dialect, query in (
            ("postgres", "SELECT ARRAY_TO_STRING(arr, ',', x) FROM t"),
            ("bigquery", "SELECT ARRAY_TO_STRING(arr, ',', x) FROM t"),
            ("postgres", "SELECT ARRAY_TO_STRING(arr, ',', X) FROM t"),
            ("postgres", "SELECT ARRAY_TO_STRING(arr, ',', COALESCE(x, _x)) FROM t"),
        ):
            with self.subTest(read=read_dialect, query=query):
                out = sqlglot.transpile(query, read=read_dialect, write="duckdb")[0]
                self.assertEqual(self.duck.execute(out).fetchall(), [("a,FALLBACK,b",)])

        # Non-colliding literal keeps lambda parameter x
        self.assertEqual(
            sqlglot.transpile(
                "SELECT ARRAY_TO_STRING(arr, ',', 'MISSING') FROM t",
                read="postgres",
                write="duckdb",
            )[0],
            "SELECT ARRAY_TO_STRING(LIST_TRANSFORM(arr, LAMBDA x : COALESCE(CAST(x AS TEXT), 'MISSING')), ',') FROM t",
        )

    def test_condition_binop_wraps_between_and_in_not_any_all(self) -> None:
        between_is = exp.column("x").between(1, 10).is_(exp.null())
        self.assertEqual(between_is.sql("duckdb"), "(x BETWEEN 1 AND 10) IS NULL")
        self.assertEqual(
            self.duck.execute("SELECT (5 BETWEEN 1 AND 10) IS NULL").fetchall(), [(False,)]
        )

        in_eq = exp.column("x").isin(1, 2).eq(True)
        self.assertEqual(in_eq.sql("duckdb"), "(x IN (1, 2)) = TRUE")
        self.assertEqual(self.duck.execute("SELECT (1 IN (1, 2)) = TRUE").fetchall(), [(True,)])

        # SubqueryPredicate (ANY / ALL) MUST NOT be wrapped in outer parens
        eq_any = exp.column("x").eq(exp.Any(this=exp.paren(exp.column("arr"))))
        self.assertEqual(eq_any.sql("postgres"), "x = ANY(arr)")
        eq_all = exp.column("x").eq(exp.All(this=exp.paren(exp.column("arr"))))
        self.assertEqual(eq_all.sql("postgres"), "x = ALL (arr)")

    def test_copy_false_immutability(self) -> None:
        for read_dialect, sql in (
            ("mysql", "SELECT WEEK(d) FROM t"),
            ("mysql", "SELECT WEEK(d, 1) FROM t"),
            ("postgres", "SELECT ARRAY_TO_STRING(arr, ',', x) FROM t"),
            ("snowflake", "SELECT ARRAY_TO_STRING(arr, ',') FROM t"),
        ):
            with self.subTest(read=read_dialect, sql=sql):
                tree = sqlglot.parse_one(sql, read=read_dialect)
                first = tree.sql("duckdb", copy=False)
                second = tree.sql("duckdb", copy=False)
                self.assertEqual(first, second)

        a2s = sqlglot.parse_one("SELECT ARRAY_TO_STRING(arr, ',', x) FROM t", read="postgres").find(
            exp.ArrayToString
        )
        assert a2s is not None
        orig_this, orig_sep, orig_null = a2s.this, a2s.expression, a2s.args["null"]
        a2s.sql("duckdb", copy=False)
        self.assertIs(orig_this.parent, a2s)
        self.assertIs(orig_sep.parent, a2s)
        self.assertIs(orig_null.parent, a2s)


if __name__ == "__main__":
    unittest.main()
