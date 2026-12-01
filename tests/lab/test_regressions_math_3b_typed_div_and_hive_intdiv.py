from __future__ import annotations

import sqlite3
import unittest

import duckdb

import sqlglot
from sqlglot import exp
from sqlglot.optimizer.annotate_types import annotate_types


class TestMath3bTypedDivAndHiveIntDiv(unittest.TestCase):
    def setUp(self) -> None:
        self.duck = duckdb.connect()
        self.sqlite = sqlite3.connect(":memory:")

    def tearDown(self) -> None:
        self.duck.close()
        self.sqlite.close()

    def _eval_duck(self, sql: str):
        row = self.duck.execute(sql).fetchone()
        assert row is not None
        return row[0]

    def _eval_sqlite(self, sql: str):
        row = self.sqlite.execute(sql).fetchone()
        assert row is not None
        return row[0]

    def test_unannotated_typed_division_integer_exprs_live_parity(self) -> None:
        # In TYPED_DIVISION=True dialects (Postgres, SQLite, Presto, T-SQL),
        # integer `/` truncates toward zero even without annotate_types().
        cases = [
            ("postgres", "SELECT 7 / 2", 3),
            ("postgres", "SELECT -7 / 2", -3),
            ("postgres", "SELECT 7 / -2", -3),
            ("postgres", "SELECT -7 / -2", 3),
            ("postgres", "SELECT (7) / (2)", 3),
            ("postgres", "SELECT (10 + 5) / (2 + 1)", 5),
            ("postgres", "SELECT (10 + 5) / 2", 7),
            ("postgres", "SELECT 10 / 7 / 2", 0),
            ("postgres", "SELECT 20 / (7 / 2)", 6),
            ("postgres", "SELECT 7 / 2 * 3", 9),
            ("postgres", "SELECT 3 * 5 / 2", 7),
            ("postgres", "SELECT 10 + 5 / 2", 12),
            ("postgres", "SELECT ABS(-7) / 2", 3),
            ("postgres", "SELECT (7 % 3) / 2", 0),
            ("postgres", "SELECT CAST(7 AS INT) / 2", 3),
            ("postgres", "SELECT 7 / CAST(2 AS INT)", 3),
            ("postgres", "SELECT (CAST(7 AS INT)) / 2", 3),
            ("postgres", "SELECT -(7 / 2)", -3),
            ("postgres", "SELECT ~(7 / 2)", -4),
            ("sqlite", "SELECT 7 / 2", 3),
            ("sqlite", "SELECT -7 / 2", -3),
            ("sqlite", "SELECT (10 + 5) / 2", 7),
            ("sqlite", "SELECT 10 / 7 / 2", 0),
            ("sqlite", "SELECT 7 / 2 * 3", 9),
            ("sqlite", "SELECT CAST(7 AS INTEGER) / 2", 3),
            ("presto", "SELECT 7 / 2", 3),
            ("tsql", "SELECT -7 / 2", -3),
        ]

        for src, sql, expected in cases:
            with self.subTest(src=src, sql=sql):
                tree = sqlglot.parse_one(sql, read=src)
                duck_sql = tree.sql("duckdb")
                sqlite_sql = tree.sql("sqlite")
                self.assertEqual(self._eval_duck(duck_sql), expected, f"duckdb={duck_sql}")
                self.assertEqual(self._eval_sqlite(sqlite_sql), expected, f"sqlite={sqlite_sql}")

        # MySQL and BigQuery targets receive integer division too.
        self.assertEqual(
            sqlglot.transpile("SELECT 7 / 2", read="postgres", write="mysql")[0],
            "SELECT 7 DIV 2",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT -7 / 2", read="sqlite", write="mysql")[0],
            "SELECT -7 DIV 2",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT 7 / 2", read="postgres", write="bigquery")[0],
            "SELECT DIV(7, 2)",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT CAST(7 AS INT) / 2", read="postgres", write="mysql")[0],
            "SELECT CAST(7 AS SIGNED) DIV 2",
        )

        # Safe division by zero from SQLite stays NULL in DuckDB.
        for sql in ("SELECT 7 / 0", "SELECT (10 + 5) / 0"):
            with self.subTest(safe_zero=sql):
                tree = sqlglot.parse_one(sql, read="sqlite")
                self.assertIsNone(self._eval_duck(tree.sql("duckdb")))
                self.assertIsNone(self._eval_sqlite(tree.sql("sqlite")))

        # Float literals, mixed float NULLIF, and untyped columns stay floating-point division.
        for src, sql, expected in [
            ("postgres", "SELECT 7 / 2.0", 3.5),
            ("postgres", "SELECT 7.0 / 2", 3.5),
            ("postgres", "SELECT CAST(7 AS DOUBLE PRECISION) / 2", 3.5),
            ("mysql", "SELECT 7 / 2", 3.5),
            ("duckdb", "SELECT 7 / 2", 3.5),
        ]:
            with self.subTest(float_src=src, sql=sql):
                tree = sqlglot.parse_one(sql, read=src)
                self.assertAlmostEqual(
                    float(self._eval_duck(tree.sql("duckdb"))), expected, places=9
                )
                self.assertAlmostEqual(
                    float(self._eval_sqlite(tree.sql("sqlite"))), expected, places=9
                )

        # Postgres NULLIF(7, 0.5) promotes to NUMERIC, so NULLIF(7, 0.5) / 2 must NOT be treated as int div.
        self.assertEqual(
            sqlglot.transpile("SELECT NULLIF(7, 0.5) / 2", read="postgres", write="duckdb")[0],
            "SELECT NULLIF(7, 0.5) / 2",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT NULLIF(7, 0) / 2", read="postgres", write="duckdb")[0],
            "SELECT CAST(TRUNC(NULLIF(7, 0) / 2) AS BIGINT)",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT a / b FROM t", read="postgres", write="duckdb")[0],
            "SELECT a / b FROM t",
        )

    def test_chained_div_mixed_typed_and_float_live_parity(self) -> None:
        # Chained divisions must not flatten through Generator.binary() and drop
        # inner integer-division or float-cast lowering.
        cases = [
            ("postgres", "SELECT 7 / 2 / 2.0", 1.5),
            ("postgres", "SELECT -7 / 2 / 2.0", -1.5),
            ("sqlite", "SELECT 7 / 2 / 2.0", 1.5),
            ("sqlite", "SELECT -7 / 2 / 2.0", -1.5),
            ("presto", "SELECT 7 / 2 / 2.0", 1.5),
            ("tsql", "SELECT 7 / 2 / 2.0", 1.5),
            ("duckdb", "SELECT 7 / 2 / 2.0", 1.75),
            ("mysql", "SELECT 7 / 2 / 2.0", 1.75),
        ]
        for src, sql, expected in cases:
            for use_annotate in (False, True):
                with self.subTest(src=src, sql=sql, annotate=use_annotate):
                    tree = sqlglot.parse_one(sql, read=src)
                    if use_annotate:
                        tree = annotate_types(tree, dialect=src)
                    duck_sql = tree.sql("duckdb")
                    sqlite_sql = tree.sql("sqlite")
                    self.assertAlmostEqual(
                        float(self._eval_duck(duck_sql)),
                        expected,
                        places=9,
                        msg=f"duckdb={duck_sql}",
                    )
                    self.assertAlmostEqual(
                        float(self._eval_sqlite(sqlite_sql)),
                        expected,
                        places=9,
                        msg=f"sqlite={sqlite_sql}",
                    )

        # Inner integer division followed by untyped column divisor still lowers inner `7 / 2`.
        self.assertEqual(
            sqlglot.transpile("SELECT 7 / 2 / x FROM t", read="postgres", write="duckdb")[0],
            "SELECT CAST(TRUNC(7 / 2) AS BIGINT) / x FROM t",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT 7 / 2 / x FROM t", read="postgres", write="mysql")[0],
            "SELECT 7 DIV 2 / x FROM t",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT 7 / 2 / 2.0", read="sqlite", write="mysql")[0],
            "SELECT 7 DIV 2 / 2.0",
        )
        # Programmatic right-child Div(10.0, Div(7, 2, typed=True), typed=True) wraps infix DIV.
        nested_right = exp.Div(
            this=exp.Literal.number("10.0"),
            expression=exp.Div(
                this=exp.Literal.number(7), expression=exp.Literal.number(2), typed=True
            ),
            typed=True,
        )
        self.assertEqual(nested_right.sql("mysql"), "10.0 / (7 DIV 2)")

    def test_large_int64_overflow_literals_not_treated_as_int_div(self) -> None:
        # Literals >= 2**63 are NUMERIC/DECIMAL in Postgres/T-SQL/Presto and REAL in SQLite,
        # so they must NOT be lowered to BIGINT/int64 division (which overflows DuckDB INT64).
        for src in ("postgres", "sqlite", "presto", "tsql"):
            with self.subTest(src=src):
                tree = sqlglot.parse_one("SELECT 100000000000000000000 / 3", read=src)
                duck_sql = tree.sql("duckdb")
                sqlite_sql = tree.sql("sqlite")
                self.assertNotIn("CAST(TRUNC(", duck_sql)
                self.assertNotIn("//", duck_sql)
                self.assertAlmostEqual(
                    float(self._eval_duck(duck_sql)),
                    float(self._eval_sqlite(sqlite_sql)),
                    delta=1e12,
                )
                self.assertNotIn("DIV", tree.sql("mysql"))

        # Signed 64-bit min (-2**63) is also kept out of unsafe INT64 division.
        self.assertEqual(
            sqlglot.transpile("SELECT -9223372036854775808 / -1", read="postgres", write="duckdb")[
                0
            ],
            "SELECT -9223372036854775808 / -1",
        )
        # Signed 64-bit max (2**63 - 1) still lowers to integer division.
        self.assertEqual(
            sqlglot.transpile("SELECT 9223372036854775807 / 2", read="postgres", write="duckdb")[0],
            "SELECT CAST(TRUNC(9223372036854775807 / 2) AS BIGINT)",
        )

    def test_hive_spark_databricks_intdiv_precedence(self) -> None:
        cases = [
            ("bigquery", "SELECT DIV(10 + 5, 2 + 1)", "SELECT (10 + 5) DIV (2 + 1)"),
            ("bigquery", "SELECT DIV(20, 2 * 5)", "SELECT 20 DIV (2 * 5)"),
            ("bigquery", "SELECT DIV(20, DIV(10, 3))", "SELECT 20 DIV (10 DIV 3)"),
            ("bigquery", "SELECT 10 * DIV(20, 3)", "SELECT 10 * (20 DIV 3)"),
            ("bigquery", "SELECT 20 / DIV(20, 3)", "SELECT 20 / (20 DIV 3)"),
            ("bigquery", "SELECT -DIV(7, 2)", "SELECT -(7 DIV 2)"),
            ("bigquery", "SELECT ~DIV(6, 2)", "SELECT ~(6 DIV 2)"),
            (
                "postgres",
                "SELECT DIV(10 + 5, 2 + 1)",
                "SELECT CAST((10 + 5) DIV (2 + 1) AS DECIMAL)",
            ),
            ("postgres", "SELECT DIV(20, 2 * 5)", "SELECT CAST(20 DIV (2 * 5) AS DECIMAL)"),
        ]
        for src, sql, expected in cases:
            for tgt in ("hive", "spark2", "spark", "databricks"):
                with self.subTest(src=src, tgt=tgt, sql=sql):
                    self.assertEqual(sqlglot.transpile(sql, read=src, write=tgt)[0], expected)

    def test_programmatic_parent_precedence_for_div_lowering(self) -> None:
        # Programmatic unparenthesized Mul(10, Div(7, 2, typed=True)) must parenthesize infix IntDiv.
        node = exp.Mul(
            this=exp.Literal.number(10),
            expression=exp.Div(
                this=exp.Literal.number(7),
                expression=exp.Literal.number(2),
                typed=True,
                safe=True,
            ),
        )
        self.assertEqual(node.sql("duckdb"), "10 * (7 // NULLIF(2, 0))")
        self.assertEqual(node.sql("mysql"), "10 * (7 DIV 2)")
        self.assertEqual(node.sql("spark"), "10 * (7 DIV 2)")
        self.assertEqual(self._eval_duck(f"SELECT {node.sql('duckdb')}"), 30)

    def test_div_and_intdiv_copy_false_non_mutation_and_malformed_ast(self) -> None:
        for src, sql in [
            ("mysql", "SELECT 7 / 2"),
            ("duckdb", "SELECT 7 / 2"),
            ("postgres", "SELECT 7 / 2"),
            ("postgres", "SELECT 10 / 7 / 2"),
            ("sqlite", "SELECT 7 / 2"),
            ("bigquery", "SELECT DIV(10 + 5, 2 + 1)"),
        ]:
            tree = sqlglot.parse_one(sql, read=src)
            before = repr(tree)
            for tgt in ("duckdb", "sqlite", "postgres", "mysql", "hive", "spark", "bigquery"):
                with self.subTest(src=src, tgt=tgt, sql=sql):
                    first = tree.sql(dialect=tgt, copy=False)
                    second = tree.sql(dialect=tgt, copy=False)
                    self.assertEqual(first, second)
                    self.assertEqual(repr(tree), before)
                    for child in tree.walk():
                        if child is not tree:
                            self.assertIsNotNone(child.parent)

        for node in (
            exp.Div(this=None, expression=None),
            exp.Div(this=exp.Literal.number(7), expression=None, typed=True),
            exp.Div(this=exp.Paren(this=None), expression=exp.Literal.number(2), typed=True),
            exp.IntDiv(this=None, expression=None),
        ):
            for tgt in ("duckdb", "sqlite", "postgres", "mysql", "hive", "spark"):
                with self.subTest(node=repr(node), tgt=tgt):
                    self.assertIsInstance(node.sql(dialect=tgt), str)


if __name__ == "__main__":
    unittest.main()
