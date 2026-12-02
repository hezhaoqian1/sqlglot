import sqlite3
import unittest

import duckdb
import sqlglot
from sqlglot import exp
from sqlglot.optimizer.annotate_types import annotate_types


class TestMath3cPmodLowering(unittest.TestCase):
    """Cross-dialect TDD regressions for Spark/Hive/Databricks PMOD lowering."""

    def test_spark_hive_databricks_pmod_live_duckdb_and_sqlite(self):
        ddb = duckdb.connect()
        sq = sqlite3.connect(":memory:")

        # Exhaustive sign, zero, float, division-by-zero, and NULL matrix
        # matching Apache Spark / Hive PMOD(a, b) semantics.
        cases = [
            ("10", "3", 1),
            ("-10", "3", 2),
            ("-7", "3", 2),
            ("7", "3", 1),
            ("-6", "3", 0),
            ("0", "3", 0),
            ("10", "-3", -2),
            ("-10", "-3", -1),
            ("-6", "-3", 0),
            ("-7.5", "3", 1.5),
            ("7.5", "-3", -1.5),
            ("-7.5", "-3", -1.5),
            ("-7.5", "2.5", 0.0),
            ("7", "0", None),
            ("-7", "0", None),
            ("7.5", "0", None),
            ("NULL", "3", None),
            ("7", "NULL", None),
        ]
        for a, b, expected in cases:
            q = f"SELECT PMOD({a}, {b})"
            with self.subTest(q=q):
                duck_sql = sqlglot.transpile(q, read="spark", write="duckdb")[0]
                sqlite_sql = sqlglot.transpile(q, read="spark", write="sqlite")[0]
                self.assertNotIn("PMOD", duck_sql)
                self.assertNotIn("PMOD", sqlite_sql)

                dv = ddb.execute(duck_sql).fetchone()[0]
                sv = sq.execute(sqlite_sql).fetchone()[0]
                if expected is None:
                    self.assertIsNone(dv, duck_sql)
                    self.assertIsNone(sv, sqlite_sql)
                elif isinstance(expected, float):
                    self.assertAlmostEqual(float(dv), expected, msg=duck_sql)
                    self.assertAlmostEqual(float(sv), expected, msg=sqlite_sql)
                else:
                    self.assertEqual(dv, expected, duck_sql)
                    self.assertEqual(sv, expected, sqlite_sql)

        # Operator precedence when embedded inside arithmetic and binary expressions
        for q, expected in (
            ("SELECT 2 * PMOD(-7, 3)", 4),
            ("SELECT -PMOD(-7, 3)", -2),
            ("SELECT PMOD(1 - 8, 1 + 2)", 2),
            ("SELECT PMOD(-7, 3) + PMOD(-10, 3)", 4),
        ):
            with self.subTest(precedence_q=q):
                duck_sql = sqlglot.transpile(q, read="spark", write="duckdb")[0]
                sqlite_sql = sqlglot.transpile(q, read="spark", write="sqlite")[0]
                self.assertEqual(ddb.execute(duck_sql).fetchone()[0], expected, duck_sql)
                self.assertEqual(sq.execute(sqlite_sql).fetchone()[0], expected, sqlite_sql)

    def test_cross_dialect_sql_and_roundtrips(self):
        # Hive / Spark2 / Spark / Databricks preserve native PMOD round-trips
        for src in ("hive", "spark2", "spark", "databricks"):
            for tgt in ("hive", "spark2", "spark", "databricks"):
                with self.subTest(src=src, tgt=tgt):
                    ast = sqlglot.parse_one("SELECT PMOD(a, b)", read=src)
                    self.assertIsInstance(ast.find(exp.Pmod), exp.Pmod)
                    self.assertEqual(ast.sql(tgt), "SELECT PMOD(a, b)")

        # Non-Spark targets lower PMOD using dialect-appropriate MOD/NULLIF semantics
        self.assertEqual(
            sqlglot.transpile("SELECT PMOD(a, b)", read="spark", write="mysql")[0],
            "SELECT (((a % b) + b) % b)",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT PMOD(a, b)", read="spark", write="postgres")[0],
            "SELECT (((a % NULLIF(b, 0)) + b) % NULLIF(b, 0))",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT PMOD(a, b)", read="spark", write="bigquery")[0],
            "SELECT (MOD((MOD(a, NULLIF(b, 0))) + b, NULLIF(b, 0)))",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT PMOD(a, b)", read="spark", write="snowflake")[0],
            "SELECT (((a % NULLIF(b, 0)) + b) % NULLIF(b, 0))",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT PMOD(a, b)", read="spark", write="oracle")[0],
            "SELECT (MOD(((MOD(a, NULLIF(b, 0))) + b), NULLIF(b, 0)))",
        )

        # Annotated DOUBLE columns lower cleanly to Postgres DECIMAL casts & SQLite MOD()
        annotated = annotate_types(
            sqlglot.parse_one("SELECT PMOD(t.f, t.n) FROM t", read="spark"),
            schema={"t": {"f": "DOUBLE", "n": "INT"}},
            dialect="spark",
        )
        pmod_node = annotated.find(exp.Pmod)
        self.assertIsNotNone(pmod_node)
        assert pmod_node is not None
        self.assertTrue(pmod_node.is_type(exp.DType.DOUBLE))
        self.assertIn("CAST(t.f AS DECIMAL)", annotated.sql("postgres"))
        self.assertIn("MOD(", annotated.sql("sqlite"))

    def test_copy_false_non_mutation_and_malformed(self):
        for q in ("SELECT PMOD(a, b)", "SELECT PMOD(a + 1, b - 2)"):
            for tgt in ("duckdb", "postgres", "sqlite", "mysql", "bigquery", "spark"):
                with self.subTest(q=q, tgt=tgt):
                    ast = sqlglot.parse_one(q, read="spark")
                    before_repr = repr(ast)
                    before_parents = [(id(n), id(n.parent)) for n in ast.walk()]
                    out1 = ast.sql(tgt, copy=False)
                    out2 = ast.sql(tgt, copy=False)
                    self.assertEqual(out1, out2)
                    self.assertEqual(repr(ast), before_repr)
                    self.assertEqual([(id(n), id(n.parent)) for n in ast.walk()], before_parents)

        # Extra arguments must not corrupt the boolean `safe` flag
        extra = sqlglot.parse_one("SELECT PMOD(a, b, c)", read="postgres").find(exp.Pmod)
        self.assertIsNotNone(extra)
        assert extra is not None
        self.assertIs(extra.args.get("safe"), False)

        # Malformed ASTs must not crash
        for malformed in (
            exp.Pmod(),
            exp.Pmod(this=exp.column("a")),
            exp.Pmod(expression=exp.column("b")),
            exp.Pmod(this=exp.Paren(), expression=exp.Paren(), safe=True),
        ):
            for tgt in ("duckdb", "postgres", "sqlite", "bigquery", "spark", "doris", "starrocks"):
                with self.subTest(tgt=tgt):
                    self.assertIsInstance(malformed.sql(tgt), str)

    def test_doris_and_starrocks_pmod_roundtrip_and_lowering(self):
        ddb = duckdb.connect()
        sq = sqlite3.connect(":memory:")

        native_dialects = ("hive", "spark2", "spark", "databricks", "doris", "starrocks")
        for src in ("doris", "starrocks"):
            for tgt in native_dialects:
                with self.subTest(src=src, tgt=tgt):
                    ast = sqlglot.parse_one("SELECT PMOD(a, b)", read=src)
                    self.assertIsInstance(ast.find(exp.Pmod), exp.Pmod)
                    self.assertEqual(ast.sql(tgt), "SELECT PMOD(a, b)")

        for src in ("hive", "spark2", "spark", "databricks"):
            for tgt in ("doris", "starrocks"):
                with self.subTest(src=src, tgt=tgt):
                    self.assertEqual(
                        sqlglot.transpile("SELECT PMOD(a, b)", read=src, write=tgt)[0],
                        "SELECT PMOD(a, b)",
                    )

        # Live DuckDB & SQLite parity against official Doris & StarRocks PMOD examples
        live_cases = [
            ("13", "5", 3),
            ("-13", "5", 2),
            ("0", "-12", 0),
            ("11", "5", 1),
            ("-11", "5", 4),
            ("11", "-5", -4),
            ("-11", "-5", -1),
            ("-7.5", "3", 1.5),
            ("7", "0", None),
            ("0", "NULL", None),
        ]
        for src in ("doris", "starrocks"):
            for a, b, expected in live_cases:
                q = f"SELECT PMOD({a}, {b})"
                with self.subTest(src=src, q=q):
                    duck_sql = sqlglot.transpile(q, read=src, write="duckdb")[0]
                    sqlite_sql = sqlglot.transpile(q, read=src, write="sqlite")[0]
                    self.assertNotIn("PMOD", duck_sql)
                    self.assertNotIn("PMOD", sqlite_sql)
                    dv = ddb.execute(duck_sql).fetchone()[0]
                    sv = sq.execute(sqlite_sql).fetchone()[0]
                    if expected is None:
                        self.assertIsNone(dv, duck_sql)
                        self.assertIsNone(sv, sqlite_sql)
                    elif isinstance(expected, float):
                        self.assertAlmostEqual(float(dv), expected, msg=duck_sql)
                        self.assertAlmostEqual(float(sv), expected, msg=sqlite_sql)
                    else:
                        self.assertEqual(dv, expected, duck_sql)
                        self.assertEqual(sv, expected, sqlite_sql)

            with self.subTest(src=src, check="cross_dialect_sql"):
                self.assertEqual(
                    sqlglot.transpile("SELECT PMOD(a, b)", read=src, write="postgres")[0],
                    "SELECT (((a % NULLIF(b, 0)) + b) % NULLIF(b, 0))",
                )
                self.assertEqual(
                    sqlglot.transpile("SELECT PMOD(a, b)", read=src, write="mysql")[0],
                    "SELECT (((a % b) + b) % b)",
                )
                self.assertEqual(
                    sqlglot.transpile("SELECT PMOD(a, b)", read=src, write="bigquery")[0],
                    "SELECT (MOD((MOD(a, NULLIF(b, 0))) + b, NULLIF(b, 0)))",
                )

            with self.subTest(src=src, check="annotate_types"):
                annotated = annotate_types(
                    sqlglot.parse_one("SELECT PMOD(t.f, t.n) FROM t", read=src),
                    schema={"t": {"f": "DOUBLE", "n": "INT"}},
                    dialect=src,
                )
                pmod_node = annotated.find(exp.Pmod)
                self.assertIsNotNone(pmod_node)
                assert pmod_node is not None
                self.assertTrue(pmod_node.is_type(exp.DType.DOUBLE))

            with self.subTest(src=src, check="copy_false"):
                for tgt in ("doris", "starrocks", "spark", "duckdb", "postgres"):
                    ast = sqlglot.parse_one("SELECT PMOD(a + 1, b - 2)", read=src)
                    before_repr = repr(ast)
                    before_parents = [(id(n), id(n.parent)) for n in ast.walk()]
                    out1 = ast.sql(tgt, copy=False)
                    out2 = ast.sql(tgt, copy=False)
                    self.assertEqual(out1, out2)
                    self.assertEqual(repr(ast), before_repr)
                    self.assertEqual([(id(n), id(n.parent)) for n in ast.walk()], before_parents)


if __name__ == "__main__":
    unittest.main()
