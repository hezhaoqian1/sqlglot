import math
import sqlite3
import unittest

import duckdb
import sqlglot
from sqlglot import exp


class TestMath7aPiDegreesRadians(unittest.TestCase):
    """Cross-dialect TDD regressions for PI(), DEGREES(x), and RADIANS(x) lowering."""

    def test_pi_degrees_radians_live_formula_parity(self):
        ddb = duckdb.connect()
        sq = sqlite3.connect(":memory:")

        # Generated BigQuery/Oracle/Teradata SQL executes identically in live DuckDB 2.0.1 & SQLite 3.53.1
        for tgt in ("bigquery", "oracle", "teradata"):
            pi_sql = sqlglot.transpile("SELECT PI()", read="duckdb", write=tgt)[0]
            self.assertEqual(pi_sql, "SELECT ACOS(-1)")
            self.assertAlmostEqual(ddb.execute(pi_sql).fetchone()[0], math.pi, places=14)
            self.assertAlmostEqual(sq.execute(pi_sql).fetchone()[0], math.pi, places=14)

        for val in (0.0, 1.0, -1.0, math.pi, -math.pi / 2, math.pi / 3, 2.5):
            bq_deg = sqlglot.transpile(f"SELECT DEGREES({val})", read="duckdb", write="bigquery")[0]
            self.assertNotIn("DEGREES", bq_deg)
            self.assertAlmostEqual(
                ddb.execute(bq_deg).fetchone()[0], math.degrees(val), places=12, msg=bq_deg
            )
            self.assertAlmostEqual(
                sq.execute(bq_deg).fetchone()[0], math.degrees(val), places=12, msg=bq_deg
            )

        for val in (0.0, 90.0, 180.0, -180.0, 45.0, -270.0, 360.0):
            bq_rad = sqlglot.transpile(f"SELECT RADIANS({val})", read="duckdb", write="bigquery")[0]
            self.assertNotIn("RADIANS", bq_rad)
            self.assertAlmostEqual(
                ddb.execute(bq_rad).fetchone()[0], math.radians(val), places=12, msg=bq_rad
            )
            self.assertAlmostEqual(
                sq.execute(bq_rad).fetchone()[0], math.radians(val), places=12, msg=bq_rad
            )

        # NULL propagation & compound expression precedence live
        for q, expected in (
            ("SELECT DEGREES(NULL)", None),
            ("SELECT RADIANS(NULL)", None),
            ("SELECT DEGREES(PI() / 3)", 60.0),
            ("SELECT RADIANS(90 + 90)", math.pi),
            ("SELECT 180.0 / DEGREES(PI() / 2)", 2.0),
            ("SELECT 2.0 * RADIANS(90)", math.pi),
            ("SELECT -DEGREES(PI())", -180.0),
            ("SELECT 1 + DEGREES(PI() / 6)", 31.0),
        ):
            with self.subTest(live_q=q):
                bq_sql = sqlglot.transpile(q, read="duckdb", write="bigquery")[0]
                dv = ddb.execute(bq_sql).fetchone()[0]
                sv = sq.execute(bq_sql).fetchone()[0]
                if expected is None:
                    self.assertIsNone(dv, bq_sql)
                    self.assertIsNone(sv, bq_sql)
                else:
                    self.assertAlmostEqual(dv, expected, places=12, msg=bq_sql)
                    self.assertAlmostEqual(sv, expected, places=12, msg=bq_sql)

    def test_cross_dialect_matrix_and_precedence(self):
        pi_ast = sqlglot.parse_one("SELECT PI()", read="duckdb")
        deg_ast = sqlglot.parse_one("SELECT DEGREES(x)", read="duckdb")
        rad_ast = sqlglot.parse_one("SELECT RADIANS(x)", read="duckdb")

        for tgt in ("bigquery", "oracle"):
            with self.subTest(lower_tgt=tgt):
                self.assertEqual(pi_ast.sql(tgt), "SELECT ACOS(-1)")
                self.assertEqual(deg_ast.sql(tgt), "SELECT x * (180.0 / ACOS(-1))")
                self.assertEqual(rad_ast.sql(tgt), "SELECT x * (ACOS(-1) / 180.0)")

        # Teradata lacks PI() but natively supports DEGREES(x) and RADIANS(x)
        self.assertEqual(pi_ast.sql("teradata"), "SELECT ACOS(-1)")
        self.assertEqual(deg_ast.sql("teradata"), "SELECT DEGREES(x)")
        self.assertEqual(rad_ast.sql("teradata"), "SELECT RADIANS(x)")
        self.assertEqual(
            sqlglot.transpile("SELECT DEGREES(PI())", read="duckdb", write="teradata")[0],
            "SELECT DEGREES(ACOS(-1))",
        )

        # Native dialects & base dialect preserved
        for tgt in (
            "",
            "duckdb",
            "sqlite",
            "postgres",
            "redshift",
            "mysql",
            "doris",
            "starrocks",
            "singlestore",
            "snowflake",
            "tsql",
            "fabric",
            "presto",
            "trino",
            "hive",
            "spark",
            "databricks",
            "clickhouse",
        ):
            with self.subTest(native_tgt=tgt):
                self.assertEqual(pi_ast.sql(tgt), "SELECT PI()")
                self.assertEqual(deg_ast.sql(tgt), "SELECT DEGREES(x)")
                self.assertEqual(rad_ast.sql(tgt), "SELECT RADIANS(x)")

        # Inner operand wrapping & outer precedence (no redundant double parens)
        self.assertEqual(
            sqlglot.transpile("SELECT DEGREES(a + b)", read="duckdb", write="bigquery")[0],
            "SELECT (a + b) * (180.0 / ACOS(-1))",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT RADIANS(a + b)", read="duckdb", write="oracle")[0],
            "SELECT (a + b) * (ACOS(-1) / 180.0)",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT (DEGREES(x))", read="duckdb", write="bigquery")[0],
            "SELECT (x * (180.0 / ACOS(-1)))",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT (RADIANS(x))", read="duckdb", write="oracle")[0],
            "SELECT (x * (ACOS(-1) / 180.0))",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT DEGREES(x) ** 2", read="teradata", write="teradata")[0],
            "SELECT DEGREES(x) ** 2",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT 10 / RADIANS(x)", read="duckdb", write="oracle")[0],
            "SELECT 10 / (x * (ACOS(-1) / 180.0))",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT -DEGREES(x)", read="duckdb", write="bigquery")[0],
            "SELECT -(x * (180.0 / ACOS(-1)))",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT DEGREES(x) || '!'", read="duckdb", write="oracle")[0],
            "SELECT (x * (180.0 / ACOS(-1))) || '!'",
        )

    def test_copy_false_non_mutation_and_malformed(self):
        for src, q in (
            ("duckdb", "SELECT PI()"),
            ("duckdb", "SELECT DEGREES(x + 1)"),
            ("duckdb", "SELECT 10 / RADIANS(x + 1)"),
        ):
            for tgt in ("bigquery", "oracle", "teradata", "duckdb", ""):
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
        for malformed in (exp.Pi(), exp.Degrees(), exp.Radians()):
            for tgt in ("bigquery", "oracle", "teradata", "duckdb", ""):
                with self.subTest(malformed=repr(malformed), tgt=tgt):
                    self.assertIsInstance(malformed.sql(tgt), str)


if __name__ == "__main__":
    unittest.main()
