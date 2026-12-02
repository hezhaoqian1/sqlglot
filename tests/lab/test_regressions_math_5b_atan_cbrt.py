import math
import sqlite3
import unittest

import duckdb
import sqlglot
from sqlglot import exp


class TestMath5bAtanAndCbrt(unittest.TestCase):
    """Cross-dialect TDD regressions for MySQL 2-arg ATAN(y, x) and CBRT(x) lowering."""

    def test_mysql_two_arg_atan_live_parity_and_cross_dialect(self):
        ddb = duckdb.connect()
        sq = sqlite3.connect(":memory:")

        # Live execution parity in DuckDB 2.0.1 and SQLite 3.53.1 across all 4 quadrants + axes + NULL
        coords = [
            (1.0, 1.0),
            (1.0, -1.0),
            (-1.0, 1.0),
            (-1.0, -1.0),
            (0.0, 1.0),
            (0.0, -1.0),
            (1.0, 0.0),
            (-1.0, 0.0),
            (3.5, -2.25),
        ]
        for y, x in coords:
            q = f"SELECT ATAN({y}, {x})"
            with self.subTest(y=y, x=x):
                duck_sql = sqlglot.transpile(q, read="mysql", write="duckdb")[0]
                sqlite_sql = sqlglot.transpile(q, read="mysql", write="sqlite")[0]
                self.assertIn("ATAN2", duck_sql)
                self.assertIn("ATAN2", sqlite_sql)
                dv = ddb.execute(duck_sql).fetchone()[0]
                sv = sq.execute(sqlite_sql).fetchone()[0]
                expected = math.atan2(y, x)
                self.assertAlmostEqual(dv, expected, places=12, msg=duck_sql)
                self.assertAlmostEqual(sv, expected, places=12, msg=sqlite_sql)

        for q in ("SELECT ATAN(NULL, 1.0)", "SELECT ATAN(1.0, NULL)", "SELECT ATAN(NULL, NULL)"):
            with self.subTest(null_q=q):
                duck_sql = sqlglot.transpile(q, read="mysql", write="duckdb")[0]
                sqlite_sql = sqlglot.transpile(q, read="mysql", write="sqlite")[0]
                self.assertIsNone(ddb.execute(duck_sql).fetchone()[0])
                self.assertIsNone(sq.execute(sqlite_sql).fetchone()[0])

        # Cross-dialect SQL generation matrix
        ast = sqlglot.parse_one("SELECT ATAN(y, x)", read="mysql")
        for dialect, expected in (
            ("", "SELECT ATAN(y, x)"),
            ("mysql", "SELECT ATAN(y, x)"),
            ("doris", "SELECT ATAN(y, x)"),
            ("singlestore", "SELECT ATAN(y, x)"),
            ("starrocks", "SELECT ATAN2(y, x)"),
            ("duckdb", "SELECT ATAN2(y, x)"),
            ("sqlite", "SELECT ATAN2(y, x)"),
            ("postgres", "SELECT ATAN2(y, x)"),
            ("bigquery", "SELECT ATAN2(y, x)"),
            ("snowflake", "SELECT ATAN2(y, x)"),
            ("spark", "SELECT ATAN2(y, x)"),
            ("databricks", "SELECT ATAN2(y, x)"),
            ("hive", "SELECT ATAN2(y, x)"),
            ("presto", "SELECT ATAN2(y, x)"),
            ("trino", "SELECT ATAN2(y, x)"),
            ("clickhouse", "SELECT ATAN2(y, x)"),
            ("oracle", "SELECT ATAN2(y, x)"),
            ("redshift", "SELECT ATAN2(y, x)"),
            ("teradata", "SELECT ATAN2(y, x)"),
            ("tsql", "SELECT ATN2(y, x)"),
            ("fabric", "SELECT ATN2(y, x)"),
        ):
            with self.subTest(atan_tgt=dialect):
                self.assertEqual(ast.sql(dialect), expected)

        # 1-arg ATAN(x) stays ATAN(x) everywhere
        ast1 = sqlglot.parse_one("SELECT ATAN(x)", read="mysql")
        for dialect in ("", "mysql", "duckdb", "sqlite", "postgres", "tsql", "bigquery", "oracle"):
            with self.subTest(atan1_tgt=dialect):
                self.assertEqual(ast1.sql(dialect), "SELECT ATAN(x)")

    def test_cbrt_live_sqlite_parity_and_cross_dialect(self):
        ddb = duckdb.connect()
        sq = sqlite3.connect(":memory:")

        # Live execution parity between SQLite 3.53.1 (lowered) and DuckDB 2.0.1 (native CBRT)
        values = [27, -27, 8, -8, 0, 1, -1, 2, -2, 0.008, -0.008, 1000000, -1000000, 125.5, -125.5]
        for src in ("postgres", "duckdb", "bigquery", "snowflake", "spark"):
            for val in values:
                q = f"SELECT CBRT({val})"
                with self.subTest(src=src, val=val):
                    sqlite_sql = sqlglot.transpile(q, read=src, write="sqlite")[0]
                    duck_sql = sqlglot.transpile(q, read=src, write="duckdb")[0]
                    self.assertNotIn("CBRT", sqlite_sql)
                    sv = sq.execute(sqlite_sql).fetchone()[0]
                    dv = ddb.execute(duck_sql).fetchone()[0]
                    self.assertAlmostEqual(sv, dv, places=11, msg=sqlite_sql)

        # Postgres ||/ cube root operator -> SQLite live execution
        for val, expected in ((27, 3.0), (-27, -3.0), (0, 0.0)):
            sqlite_sql = sqlglot.transpile(f"SELECT ||/ ({val})", read="postgres", write="sqlite")[
                0
            ]
            self.assertAlmostEqual(sq.execute(sqlite_sql).fetchone()[0], expected, places=11)

        # NULL propagation
        sqlite_null = sqlglot.transpile("SELECT CBRT(NULL)", read="duckdb", write="sqlite")[0]
        self.assertIsNone(sq.execute(sqlite_null).fetchone()[0])

        # Operator precedence live in SQLite 3.53.1
        for q, expected in (
            ("SELECT 10 / CBRT(27)", 10.0 / 3.0),
            ("SELECT 2 * CBRT(-27)", -6.0),
            ("SELECT -CBRT(-27)", 3.0),
            ("SELECT 1 + CBRT(27)", 4.0),
            ("SELECT CBRT(27) + 1", 4.0),
            ("SELECT POWER(CBRT(27), 2)", 9.0),
            ("SELECT CBRT(8 + 19)", 3.0),
            ("SELECT CBRT(27) || '!'", "3.0!"),
            ("SELECT CBRT(27) = 3", 1),
        ):
            with self.subTest(prec_q=q):
                sqlite_sql = sqlglot.transpile(q, read="duckdb", write="sqlite")[0]
                actual = sq.execute(sqlite_sql).fetchone()[0]
                if isinstance(expected, float):
                    self.assertAlmostEqual(actual, expected, places=11, msg=sqlite_sql)
                else:
                    self.assertEqual(actual, expected, msg=sqlite_sql)

        # Cross-dialect matrix: SQLite & MySQL lower with full-precision float exponent (1E0 / 3),
        # while base dialect, Doris, StarRocks, DuckDB, Postgres, BigQuery, Snowflake, Spark,
        # Presto, Trino, ClickHouse keep native CBRT, and SingleStore preserves its existing transform.
        ast = sqlglot.parse_one("SELECT CBRT(x)", read="duckdb")
        for dialect, expected in (
            ("", "SELECT CBRT(x)"),
            ("sqlite", "SELECT SIGN(x) * POWER(ABS(x), 1E0 / 3)"),
            ("mysql", "SELECT SIGN(x) * POWER(ABS(x), 1E0 / 3)"),
            ("doris", "SELECT CBRT(x)"),
            ("starrocks", "SELECT CBRT(x)"),
            ("singlestore", "SELECT POWER(x, 1 / 3)"),
            ("duckdb", "SELECT CBRT(x)"),
            ("postgres", "SELECT CBRT(x)"),
            ("bigquery", "SELECT CBRT(x)"),
            ("snowflake", "SELECT CBRT(x)"),
            ("spark", "SELECT CBRT(x)"),
            ("hive", "SELECT CBRT(x)"),
            ("presto", "SELECT CBRT(x)"),
            ("trino", "SELECT CBRT(x)"),
            ("clickhouse", "SELECT CBRT(x)"),
        ):
            with self.subTest(cbrt_tgt=dialect):
                self.assertEqual(ast.sql(dialect), expected)

        # Explicit parens must not produce redundant double parens
        self.assertEqual(
            sqlglot.transpile("SELECT (CBRT(x))", read="duckdb", write="sqlite")[0],
            "SELECT (SIGN(x) * POWER(ABS(x), 1E0 / 3))",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT 10 / CBRT(x)", read="duckdb", write="mysql")[0],
            "SELECT 10 / (SIGN(x) * POWER(ABS(x), 1E0 / 3))",
        )

    def test_copy_false_non_mutation_and_malformed(self):
        for src, q in (
            ("mysql", "SELECT ATAN(y, x)"),
            ("mysql", "SELECT ATAN(y + 1, x - 2)"),
            ("duckdb", "SELECT CBRT(x)"),
            ("duckdb", "SELECT 10 / CBRT(x + 1)"),
        ):
            for tgt in ("sqlite", "mysql", "doris", "starrocks", "tsql", "duckdb", "postgres", ""):
                with self.subTest(src=src, q=q, tgt=tgt):
                    ast = sqlglot.parse_one(q, read=src)
                    before_repr = repr(ast)
                    before_parents = [(id(n), id(n.parent)) for n in ast.walk()]
                    out1 = ast.sql(tgt, copy=False)
                    out2 = ast.sql(tgt, copy=False)
                    self.assertEqual(out1, out2)
                    self.assertEqual(repr(ast), before_repr)
                    self.assertEqual([(id(n), id(n.parent)) for n in ast.walk()], before_parents)

        # Malformed ASTs must not crash
        for malformed in (
            exp.Atan(),
            exp.Atan(this=exp.column("y")),
            exp.Atan(expression=exp.column("x")),
            exp.Cbrt(),
        ):
            for tgt in ("sqlite", "mysql", "doris", "tsql", "duckdb", ""):
                with self.subTest(malformed=repr(malformed), tgt=tgt):
                    self.assertIsInstance(malformed.sql(tgt), str)


if __name__ == "__main__":
    unittest.main()
