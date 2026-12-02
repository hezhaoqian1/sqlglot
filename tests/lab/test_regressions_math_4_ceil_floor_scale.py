import sqlite3
import unittest

import duckdb
import sqlglot
from sqlglot import exp


class TestMath4CeilFloorScale(unittest.TestCase):
    """Cross-dialect TDD regressions for 2-arg FLOOR(x, scale) and CEIL(x, scale) lowering."""

    def test_scaled_floor_ceil_live_sqlite_and_duckdb_parity(self):
        ddb = duckdb.connect()
        sq = sqlite3.connect(":memory:")

        # Exact expected values across positive/negative inputs and positive/zero/negative scales
        cases = [
            ("FLOOR", "1.753", "2", 1.75),
            ("FLOOR", "-1.753", "2", -1.76),
            ("FLOOR", "123.45", "-1", 120.0),
            ("FLOOR", "-123.45", "-1", -130.0),
            ("FLOOR", "3345.1", "-2", 3300.0),
            ("FLOOR", "-3345.1", "-2", -3400.0),
            ("FLOOR", "1.753", "0", 1.0),
            ("FLOOR", "-0.1", "0", -1.0),
            ("FLOOR", "1.753", "(-0)", 1.0),
            ("FLOOR", "NULL", "2", None),
            ("CEIL", "1.753", "2", 1.76),
            ("CEIL", "-1.753", "2", -1.75),
            ("CEIL", "123.45", "-1", 130.0),
            ("CEIL", "-123.45", "-1", -120.0),
            ("CEIL", "3345.1", "-2", 3400.0),
            ("CEIL", "-3345.1", "-2", -3300.0),
            ("CEIL", "1.753", "0", 2.0),
            ("CEIL", "-0.1", "0", 0.0),
            ("CEIL", "NULL", "2", None),
        ]
        for src in ("snowflake", "clickhouse", "spark"):
            for fn, x, scale, expected in cases:
                q = f"SELECT {fn}({x}, {scale})"
                with self.subTest(src=src, q=q):
                    sqlite_sql = sqlglot.transpile(q, read=src, write="sqlite")[0]
                    duck_sql = sqlglot.transpile(q, read=src, write="duckdb")[0]
                    sv = sq.execute(sqlite_sql).fetchone()[0]
                    dv = ddb.execute(duck_sql).fetchone()[0]
                    if expected is None:
                        self.assertIsNone(sv, sqlite_sql)
                        self.assertIsNone(dv, duck_sql)
                    else:
                        self.assertAlmostEqual(float(sv), expected, msg=sqlite_sql)
                        self.assertAlmostEqual(float(dv), expected, msg=duck_sql)

        # Dynamic scale expression (non-literal) executes cleanly in SQLite & matches expected value
        sq.execute("CREATE TABLE t (x REAL, n INTEGER)")
        sq.executemany(
            "INSERT INTO t VALUES (?, ?)",
            [(1.753, 2), (-1.753, 2), (123.45, -1), (-123.45, -1), (1.753, 0)],
        )
        for fn, expected_vals in (
            ("FLOOR", [1.75, -1.76, 120.0, -130.0, 1.0]),
            ("CEIL", [1.76, -1.75, 130.0, -120.0, 2.0]),
        ):
            sql_q = sqlglot.transpile(
                f"SELECT {fn}(x, n) FROM t", read="snowflake", write="sqlite"
            )[0]
            rows = [r[0] for r in sq.execute(sql_q).fetchall()]
            for got, exp_val in zip(rows, expected_vals):
                self.assertAlmostEqual(float(got), exp_val, msg=sql_q)

        # Operator precedence when embedded in arithmetic expressions (live SQLite)
        for q, expected in (
            ("SELECT 1.0 / FLOOR(1.753, 2)", 1.0 / 1.75),
            ("SELECT 2 * FLOOR(1.753, 2)", 3.5),
            ("SELECT -FLOOR(1.753, 2)", -1.75),
            ("SELECT FLOOR(1.753, 2) + 1", 2.75),
            ("SELECT FLOOR(1.0 + 0.753, 2)", 1.75),
            ("SELECT 1.0 / CEIL(123.45, -1)", 1.0 / 130.0),
        ):
            with self.subTest(prec_q=q):
                sqlite_sql = sqlglot.transpile(q, read="snowflake", write="sqlite")[0]
                self.assertAlmostEqual(
                    float(sq.execute(sqlite_sql).fetchone()[0]), expected, msg=sqlite_sql
                )

    def test_cross_dialect_native_and_lowered_sql(self):
        # Native 2-arg dialects preserve native FLOOR(x, scale) / CEIL(x, scale)
        for tgt in ("snowflake", "clickhouse", "spark", "databricks", "druid", ""):
            with self.subTest(native_tgt=tgt):
                self.assertEqual(
                    sqlglot.transpile("SELECT FLOOR(1.753, 2)", read="snowflake", write=tgt)[0],
                    "SELECT FLOOR(1.753, 2)",
                )
                self.assertEqual(
                    sqlglot.transpile("SELECT CEIL(1.753, 2)", read="snowflake", write=tgt)[0],
                    "SELECT CEIL(1.753, 2)",
                )

        # 1-arg-only targets lower positive, negative, zero, and dynamic scales cleanly
        for tgt in (
            "postgres",
            "redshift",
            "sqlite",
            "mysql",
            "bigquery",
            "oracle",
            "presto",
            "trino",
            "hive",
            "spark2",
        ):
            with self.subTest(lower_tgt=tgt):
                self.assertEqual(
                    sqlglot.transpile("SELECT FLOOR(1.753, 2)", read="snowflake", write=tgt)[0],
                    "SELECT FLOOR(1.753 * 100.0) / 100.0",
                )
                self.assertEqual(
                    sqlglot.transpile("SELECT CEIL(1.753, 2)", read="snowflake", write=tgt)[0],
                    "SELECT CEIL(1.753 * 100.0) / 100.0",
                )
                self.assertEqual(
                    sqlglot.transpile("SELECT FLOOR(123.45, -1)", read="snowflake", write=tgt)[0],
                    "SELECT FLOOR(123.45 / 10.0) * 10.0",
                )
                self.assertEqual(
                    sqlglot.transpile("SELECT FLOOR(1.753, 0)", read="snowflake", write=tgt)[0],
                    "SELECT FLOOR(1.753)",
                )
                self.assertEqual(
                    sqlglot.transpile("SELECT FLOOR(a + b, 2)", read="snowflake", write=tgt)[0],
                    "SELECT FLOOR((a + b) * 100.0) / 100.0",
                )
                self.assertEqual(
                    sqlglot.transpile("SELECT FLOOR(x, n)", read="snowflake", write=tgt)[0],
                    "SELECT FLOOR(x * POWER(10.0, n)) / POWER(10.0, n)",
                )
                self.assertTrue(
                    sqlglot.transpile("SELECT 1.0 / FLOOR(x, 2)", read="snowflake", write=tgt)[
                        0
                    ].endswith("/ (FLOOR(x * 100.0) / 100.0)"),
                )
                self.assertEqual(
                    sqlglot.transpile("SELECT 2 * FLOOR(x, 2)", read="snowflake", write=tgt)[0],
                    "SELECT 2 * (FLOOR(x * 100.0) / 100.0)",
                )

        # Teradata wraps binary exponent inside ** operator
        self.assertEqual(
            sqlglot.transpile("SELECT FLOOR(x, n + 1)", read="snowflake", write="teradata")[0],
            "SELECT FLOOR(x * 10.0 ** (n + 1)) / 10.0 ** (n + 1)",
        )
        # Huge integer scale (> 18) falls back to POWER() without computing 10**scale
        self.assertEqual(
            sqlglot.transpile("SELECT FLOOR(x, 1000000000)", read="snowflake", write="postgres")[0],
            "SELECT FLOOR(x * POWER(10.0, 1000000000)) / POWER(10.0, 1000000000)",
        )

    def test_copy_false_non_mutation_and_malformed(self):
        for q in (
            "SELECT FLOOR(a + b, 2)",
            "SELECT CEIL(a + b, -1)",
            "SELECT FLOOR(a, 0)",
            "SELECT FLOOR(a, n + 1)",
            "SELECT 1 / FLOOR(a, 2)",
        ):
            for tgt in (
                "postgres",
                "sqlite",
                "mysql",
                "bigquery",
                "teradata",
                "snowflake",
                "spark",
            ):
                with self.subTest(q=q, tgt=tgt):
                    ast = sqlglot.parse_one(q, read="snowflake")
                    before_repr = repr(ast)
                    before_parents = [(id(n), id(n.parent)) for n in ast.walk()]
                    out1 = ast.sql(tgt, copy=False)
                    out2 = ast.sql(tgt, copy=False)
                    self.assertEqual(out1, out2)
                    self.assertEqual(repr(ast), before_repr)
                    self.assertEqual([(id(n), id(n.parent)) for n in ast.walk()], before_parents)

        # Malformed ASTs must not crash
        for malformed in (
            exp.Floor(),
            exp.Ceil(),
            exp.Floor(decimals=exp.Literal.number(2)),
            exp.Ceil(decimals=exp.Literal.number(2)),
            exp.Floor(
                this=exp.column("x"), decimals=exp.Literal(this="not_a_num", is_string=False)
            ),
            exp.Floor(
                this=exp.column("x"), decimals=exp.Literal(this="1e9999999999", is_string=False)
            ),
        ):
            for tgt in (
                "postgres",
                "sqlite",
                "bigquery",
                "teradata",
                "snowflake",
                "spark",
                "duckdb",
                "tsql",
                "fabric",
                "doris",
                "starrocks",
            ):
                with self.subTest(malformed=repr(malformed), tgt=tgt):
                    self.assertIsInstance(malformed.sql(tgt), str)

    def test_doris_starrocks_tsql_and_duckdb_copy_false(self):
        # Doris & StarRocks natively support 2-arg FLOOR(x, d) and CEIL(x, d)
        for src in ("snowflake", "doris", "starrocks"):
            for tgt in ("doris", "starrocks"):
                with self.subTest(src=src, tgt=tgt):
                    self.assertEqual(
                        sqlglot.transpile("SELECT FLOOR(1.753, 2)", read=src, write=tgt)[0],
                        "SELECT FLOOR(1.753, 2)",
                    )
                    self.assertEqual(
                        sqlglot.transpile("SELECT CEIL(1.753, 2)", read=src, write=tgt)[0],
                        "SELECT CEIL(1.753, 2)",
                    )
                    self.assertEqual(
                        sqlglot.transpile("SELECT FLOOR(123.45, -2)", read=src, write=tgt)[0],
                        "SELECT FLOOR(123.45, -2)",
                    )

        # T-SQL & Fabric lower CEIL to CEILING and use POWER(CAST(10 AS FLOAT), n) for dynamic scale
        for tgt in ("tsql", "fabric"):
            with self.subTest(tsql_tgt=tgt):
                self.assertEqual(
                    sqlglot.transpile("SELECT CEIL(x)", read="snowflake", write=tgt)[0],
                    "SELECT CEILING(x)",
                )
                self.assertEqual(
                    sqlglot.transpile("SELECT CEIL(1.753, 2)", read="snowflake", write=tgt)[0],
                    "SELECT CEILING(1.753 * 100.0) / 100.0",
                )
                self.assertEqual(
                    sqlglot.transpile("SELECT CEIL(123.45, -1)", read="snowflake", write=tgt)[0],
                    "SELECT CEILING(123.45 / 10.0) * 10.0",
                )
                self.assertEqual(
                    sqlglot.transpile("SELECT CEIL(1.753, 0)", read="snowflake", write=tgt)[0],
                    "SELECT CEILING(1.753)",
                )
                self.assertEqual(
                    sqlglot.transpile("SELECT 2 * CEIL(x, 2)", read="snowflake", write=tgt)[0],
                    "SELECT 2 * (CEILING(x * 100.0) / 100.0)",
                )
                self.assertEqual(
                    sqlglot.transpile("SELECT CEIL(x, n)", read="snowflake", write=tgt)[0],
                    "SELECT CEILING(x * POWER(CAST(10 AS FLOAT), n)) / POWER(CAST(10 AS FLOAT), n)",
                )
                self.assertEqual(
                    sqlglot.transpile("SELECT FLOOR(x, n)", read="snowflake", write=tgt)[0],
                    "SELECT FLOOR(x * POWER(CAST(10 AS FLOAT), n)) / POWER(CAST(10 AS FLOAT), n)",
                )
                self.assertEqual(
                    sqlglot.transpile("SELECT FLOOR(123.45, -1)", read="snowflake", write=tgt)[0],
                    "SELECT FLOOR(123.45 / 10.0) * 10.0",
                )

        # DuckDB _scale_rounding_sql must not mutate AST parents under copy=False
        for q in (
            "SELECT FLOOR(a + b, 2)",
            "SELECT CEIL(a + b, 1.5)",
            "SELECT FLOOR(123.45, -1)",
            "SELECT CEIL(x, n)",
        ):
            for tgt in ("duckdb", "tsql", "doris", "starrocks"):
                with self.subTest(copy_false_q=q, tgt=tgt):
                    ast = sqlglot.parse_one(q, read="snowflake")
                    before_repr = repr(ast)
                    before_parents = [(id(n), id(n.parent)) for n in ast.walk()]
                    out1 = ast.sql(tgt, copy=False)
                    out2 = ast.sql(tgt, copy=False)
                    self.assertEqual(out1, out2)
                    self.assertEqual(repr(ast), before_repr)
                    self.assertEqual([(id(n), id(n.parent)) for n in ast.walk()], before_parents)


if __name__ == "__main__":
    unittest.main()
