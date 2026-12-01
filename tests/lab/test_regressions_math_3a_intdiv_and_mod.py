from __future__ import annotations

import sqlite3
import unittest

import duckdb

import sqlglot
from sqlglot import exp
from sqlglot.optimizer.annotate_types import annotate_types


class TestMath3aIntDivAndMod(unittest.TestCase):
    def setUp(self) -> None:
        self.duck = duckdb.connect()
        self.sqlite = sqlite3.connect(":memory:")

    def tearDown(self) -> None:
        self.duck.close()
        self.sqlite.close()

    def _eval_duck(self, sql: str):
        val = self.duck.execute(sql).fetchone()
        assert val is not None
        return val[0]

    def _eval_sqlite(self, sql: str):
        val = self.sqlite.execute(sql).fetchone()
        assert val is not None
        return val[0]

    def test_intdiv_non_integer_operands_live_parity(self) -> None:
        # DuckDB's `//` falls back to floating-point division whenever either
        # operand is DOUBLE, FLOAT, or DECIMAL (including decimal literals).
        # Postgres DIV(), MySQL DIV, Spark/Hive DIV, and SQLite CAST(a / b AS INT)
        # all truncate the quotient toward zero.
        cases = [
            ("mysql", "SELECT 7.5 DIV 2", 3),
            ("mysql", "SELECT -7.5 DIV 2", -3),
            ("mysql", "SELECT 7 DIV 2.5", 2),
            ("mysql", "SELECT -7 DIV 2.5", -2),
            ("mysql", "SELECT 7.5 DIV -2.5", -3),
            ("mysql", "SELECT -7.5 DIV -2.5", 3),
            ("mysql", "SELECT 2.0 DIV 3", 0),
            ("mysql", "SELECT 1e2 DIV 3", 33),
            ("mysql", "SELECT (5 + 2.5) DIV 2", 3),
            ("mysql", "SELECT (7 / 2) DIV 2", 1),
            ("mysql", "SELECT CAST(7.5 AS DOUBLE) DIV 2", 3),
            ("mysql", "SELECT CAST(7.5 AS DECIMAL(10, 2)) DIV 2", 3),
            ("mysql", "SELECT CAST(7.0 AS SIGNED) DIV 2", 3),
            ("postgres", "SELECT DIV(7.5, 2)", 3),
            ("postgres", "SELECT DIV(-7.5, 2)", -3),
            ("postgres", "SELECT DIV(7, 2.5)", 2),
            ("postgres", "SELECT DIV(-7, 2.5)", -2),
            ("postgres", "SELECT DIV(20, DIV(10, 3))", 6),
            ("bigquery", "SELECT DIV(7.5, 2)", 3),
            ("bigquery", "SELECT DIV(-7.5, 2)", -3),
            ("bigquery", "SELECT DIV(7, 2.5)", 2),
            ("spark", "SELECT 7.5 DIV 2", 3),
            ("spark", "SELECT -7.5 DIV 2", -3),
            ("spark", "SELECT 7 DIV 2.5", 2),
        ]

        for src, sql, expected in cases:
            with self.subTest(src=src, sql=sql):
                tree = sqlglot.parse_one(sql, read=src)
                duck_sql = tree.sql("duckdb")
                sqlite_sql = tree.sql("sqlite")

                duck_val = self._eval_duck(duck_sql)
                sqlite_val = self._eval_sqlite(sqlite_sql)
                self.assertEqual(float(duck_val), float(expected), f"duckdb={duck_sql}")
                self.assertEqual(float(sqlite_val), float(expected), f"sqlite={sqlite_sql}")

        # Integer literals / integer casts still use native `//` in DuckDB.
        self.assertEqual(
            sqlglot.transpile("SELECT 7 DIV 2", read="mysql", write="duckdb")[0], "SELECT 7 // 2"
        )
        self.assertEqual(
            sqlglot.transpile("SELECT -7 DIV 2", read="mysql", write="duckdb")[0],
            "SELECT -7 // 2",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT CAST(7.5 AS SIGNED) DIV 2", read="mysql", write="duckdb")[0],
            "SELECT CAST(7.5 AS BIGINT) // 2",
        )

        # NULL propagation on non-integer IntDiv.
        for src, sql in [
            ("mysql", "SELECT NULL DIV 2.5"),
            ("mysql", "SELECT 7.5 DIV NULL"),
            ("postgres", "SELECT DIV(NULL, 2.5)"),
            ("postgres", "SELECT DIV(7.5, NULL)"),
        ]:
            with self.subTest(null_src=src, sql=sql):
                tree = sqlglot.parse_one(sql, read=src)
                self.assertIsNone(self._eval_duck(tree.sql("duckdb")))
                self.assertIsNone(self._eval_sqlite(tree.sql("sqlite")))

    def test_intdiv_typed_columns_live_parity(self) -> None:
        self.duck.execute("CREATE TABLE t (i INT, j INT, f DOUBLE, d DECIMAL(10, 2))")
        self.duck.execute(
            "INSERT INTO t VALUES (7, 2, 7.5, 7.50), (-7, 2, -7.5, -7.50), (7, 3, 7.0, 7.00)"
        )
        self.sqlite.execute("CREATE TABLE t (i INT, j INT, f REAL, d REAL)")
        self.sqlite.execute(
            "INSERT INTO t VALUES (7, 2, 7.5, 7.50), (-7, 2, -7.5, -7.50), (7, 3, 7.0, 7.00)"
        )

        schema = {"t": {"i": "INT", "j": "INT", "f": "DOUBLE", "d": "DECIMAL(10, 2)"}}
        queries = [
            ("mysql", "SELECT t.f DIV t.j FROM t ORDER BY t.f"),
            ("mysql", "SELECT t.d DIV t.j FROM t ORDER BY t.d"),
            ("mysql", "SELECT t.i DIV t.j FROM t ORDER BY t.i, t.j"),
            ("postgres", "SELECT DIV(t.d, t.j) FROM t ORDER BY t.d"),
        ]
        for src, sql in queries:
            with self.subTest(src=src, sql=sql):
                tree = annotate_types(sqlglot.parse_one(sql, read=src), schema=schema, dialect=src)
                duck_sql = tree.sql("duckdb")
                sqlite_sql = tree.sql("sqlite")
                duck_rows = [float(r[0]) for r in self.duck.execute(duck_sql).fetchall()]
                sqlite_rows = [float(r[0]) for r in self.sqlite.execute(sqlite_sql).fetchall()]
                self.assertEqual(
                    duck_rows, sqlite_rows, f"duckdb={duck_sql} vs sqlite={sqlite_sql}"
                )

    def test_intdiv_precedence_across_dialects_live_parity(self) -> None:
        cases = [
            ("postgres", "SELECT DIV(10 + 5, 2 + 1)", 5.0),
            ("postgres", "SELECT DIV(20, 2 * 5)", 2.0),
            ("postgres", "SELECT 10 * DIV(20, 3)", 60.0),
            ("postgres", "SELECT 20 / DIV(20, 3)", 20.0 / 6.0),
            ("postgres", "SELECT -DIV(7, 2)", -3.0),
            ("postgres", "SELECT -DIV(-7, 2)", 3.0),
            ("bigquery", "SELECT DIV(10 + 5, 2 + 1)", 5.0),
            ("bigquery", "SELECT DIV(20, 2 * 5)", 2.0),
            ("bigquery", "SELECT DIV(20, DIV(10, 3))", 6.0),
            ("bigquery", "SELECT 10 * DIV(20, 3)", 60.0),
            ("bigquery", "SELECT 20 / DIV(20, 3)", 20.0 / 6.0),
            ("bigquery", "SELECT -DIV(7, 2)", -3.0),
            ("bigquery", "SELECT -DIV(-7, 2)", 3.0),
            ("bigquery", "SELECT ~DIV(6, 2)", -4.0),
            ("bigquery", "SELECT DIV(10 + 5.5, 2 + 1)", 5.0),
            ("bigquery", "SELECT DIV(20.5, 2 * 5)", 2.0),
            ("mysql", "SELECT (10 + 5) DIV (2 + 1)", 5.0),
            ("mysql", "SELECT 20 DIV (2 * 5)", 2.0),
            ("mysql", "SELECT 20 DIV (10 DIV 3)", 6.0),
            ("mysql", "SELECT 10 * (20 DIV 3)", 60.0),
        ]

        for src, sql, expected in cases:
            with self.subTest(src=src, sql=sql):
                tree = sqlglot.parse_one(sql, read=src)
                duck_sql = tree.sql("duckdb")
                sqlite_sql = tree.sql("sqlite")
                duck_val = float(self._eval_duck(duck_sql))
                sqlite_val = float(self._eval_sqlite(sqlite_sql))
                self.assertAlmostEqual(duck_val, expected, places=9, msg=f"duckdb={duck_sql}")
                # Postgres `20 / DIV(20, 3)` is `20 / CAST(6 AS DECIMAL)` -> float in both.
                self.assertAlmostEqual(sqlite_val, expected, places=9, msg=f"sqlite={sqlite_sql}")

        # Verify MySQL and Snowflake preserve operand and parent precedence too.
        for src in ("bigquery", "postgres"):
            with self.subTest(precedence_src=src):
                self.assertIn(
                    "(10 + 5) DIV (2 + 1)",
                    sqlglot.transpile("SELECT DIV(10 + 5, 2 + 1)", read=src, write="mysql")[0],
                )
                self.assertIn(
                    "20 DIV (2 * 5)",
                    sqlglot.transpile("SELECT DIV(20, 2 * 5)", read=src, write="mysql")[0],
                )
                self.assertIn(
                    "(10 + 5) / (2 + 1)",
                    sqlglot.transpile("SELECT DIV(10 + 5, 2 + 1)", read=src, write="snowflake")[0],
                )
                self.assertIn(
                    "20 / (2 * 5)",
                    sqlglot.transpile("SELECT DIV(20, 2 * 5)", read=src, write="snowflake")[0],
                )

    def test_negative_and_float_mod_four_dialects_live_parity(self) -> None:
        # 1. Negative integers: Postgres, MySQL, DuckDB, SQLite all use truncating remainder
        # (sign follows the dividend). SQLite keeps `%` for integers so return type stays integer.
        int_cases = [
            ("postgres", "SELECT 7 % 3", 1),
            ("postgres", "SELECT -7 % 3", -1),
            ("postgres", "SELECT 7 % -3", 1),
            ("postgres", "SELECT -7 % -3", -1),
            ("postgres", "SELECT -6 % 3", 0),
            ("postgres", "SELECT MOD(-7, 3)", -1),
            ("postgres", "SELECT MOD(7, -3)", 1),
            ("postgres", "SELECT MOD(-7, -3)", -1),
            ("mysql", "SELECT -7 MOD 3", -1),
            ("mysql", "SELECT 7 MOD -3", 1),
            ("mysql", "SELECT -7 MOD -3", -1),
            ("duckdb", "SELECT ((-7 % 3) + 3) % 3", 2),
            ("sqlite", "SELECT -7 % 3", -1),
            ("sqlite", "SELECT 7 % -3", 1),
            ("sqlite", "SELECT -7 % -3", -1),
        ]
        for src, sql, expected in int_cases:
            with self.subTest(kind="int", src=src, sql=sql):
                tree = sqlglot.parse_one(sql, read=src)
                duck_sql = tree.sql("duckdb")
                sqlite_sql = tree.sql("sqlite")
                self.assertEqual(self._eval_duck(duck_sql), expected, f"duckdb={duck_sql}")
                self.assertEqual(self._eval_sqlite(sqlite_sql), expected, f"sqlite={sqlite_sql}")
                self.assertIsInstance(self._eval_sqlite(sqlite_sql), int, f"sqlite={sqlite_sql}")

        # 2. Negative and positive float/decimal modulo:
        # SQLite's `%` truncates BOTH operands to int64 before taking the remainder
        # (e.g., -7.5 % 2 -> -1.0 instead of -1.5; 7 % -2.5 -> 1.0 instead of 2.0),
        # whereas SQLite's MOD(a, b) computes the true floating-point remainder matching
        # Postgres, MySQL, and DuckDB.
        float_cases = [
            ("postgres", "SELECT 5.5 % 2", 1.5),
            ("postgres", "SELECT -7.5 % 2", -1.5),
            ("postgres", "SELECT 7.5 % -2", 1.5),
            ("postgres", "SELECT -7.5 % -2", -1.5),
            ("postgres", "SELECT 7 % 2.5", 2.0),
            ("postgres", "SELECT -7 % 2.5", -2.0),
            ("postgres", "SELECT 7 % -2.5", 2.0),
            ("postgres", "SELECT -7 % -2.5", -2.0),
            ("postgres", "SELECT -7.5 % -2.5", 0.0),
            ("postgres", "SELECT MOD(-7.5, 2)", -1.5),
            ("postgres", "SELECT MOD(-7, -2.5)", -2.0),
            ("mysql", "SELECT -7.5 MOD 2", -1.5),
            ("mysql", "SELECT MOD(7, -2.5)", 2.0),
            ("duckdb", "SELECT (5 + 0.5) % 2", 1.5),
            ("duckdb", "SELECT (7 / 2) % 2", 1.5),
            ("duckdb", "SELECT (-7.5 % 2 + 2) % 2", 0.5),
            ("duckdb", "SELECT CAST(-7.5 AS DOUBLE) % 2", -1.5),
            ("duckdb", "SELECT 7 % NULLIF(2.5, 0)", 2.0),
            ("sqlite", "SELECT MOD(5.5, 2)", 1.5),
            ("sqlite", "SELECT MOD(-7.5, 2)", -1.5),
            ("sqlite", "SELECT MOD(7, -2.5)", 2.0),
            ("sqlite", "SELECT MOD(-7.5, -2.5)", 0.0),
            ("bigquery", "SELECT MOD(-7.5, 2)", -1.5),
        ]
        for src, sql, expected in float_cases:
            with self.subTest(kind="float", src=src, sql=sql):
                tree = sqlglot.parse_one(sql, read=src)
                duck_sql = tree.sql("duckdb")
                sqlite_sql = tree.sql("sqlite")
                self.assertAlmostEqual(
                    float(self._eval_duck(duck_sql)), expected, places=9, msg=f"duckdb={duck_sql}"
                )
                self.assertAlmostEqual(
                    float(self._eval_sqlite(sqlite_sql)),
                    expected,
                    places=9,
                    msg=f"sqlite={sqlite_sql}",
                )

        # SQLite self-roundtrip for MOD on float preserves MOD(...) instead of silently degrading to %.
        self.assertEqual(
            sqlglot.transpile("SELECT MOD(-7.5, 2)", read="sqlite", write="sqlite")[0],
            "SELECT MOD(-7.5, 2)",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT (5 + 0.5) % 2", read="duckdb", write="sqlite")[0],
            "SELECT MOD(5 + 0.5, 2)",
        )

        # Safe division by zero & NULL propagation.
        for src, sql in [
            ("mysql", "SELECT -7.5 % 0"),
            ("mysql", "SELECT MOD(-7.5, 0)"),
            ("sqlite", "SELECT MOD(-7.5, 0)"),
            ("postgres", "SELECT NULL % 2.5"),
            ("postgres", "SELECT -7.5 % NULL"),
        ]:
            with self.subTest(zero_or_null=sql, src=src):
                tree = sqlglot.parse_one(sql, read=src)
                self.assertIsNone(self._eval_duck(tree.sql("duckdb")))
                self.assertIsNone(self._eval_sqlite(tree.sql("sqlite")))

    def test_mod_typed_columns_sqlite_live_parity(self) -> None:
        self.duck.execute("CREATE TABLE tm (i INT, j INT, f DOUBLE, d DECIMAL(10, 2))")
        self.duck.execute("INSERT INTO tm VALUES (-7, 3, -7.5, -7.50), (7, -3, 7.5, 7.50)")
        self.sqlite.execute("CREATE TABLE tm (i INT, j INT, f REAL, d REAL)")
        self.sqlite.execute("INSERT INTO tm VALUES (-7, 3, -7.5, -7.50), (7, -3, 7.5, 7.50)")

        schema = {"tm": {"i": "INT", "j": "INT", "f": "DOUBLE", "d": "DECIMAL(10, 2)"}}
        for src, sql in [
            ("duckdb", "SELECT tm.f % tm.j FROM tm ORDER BY tm.f"),
            ("postgres", "SELECT tm.d % tm.j FROM tm ORDER BY tm.d"),
            ("mysql", "SELECT tm.f % tm.j FROM tm ORDER BY tm.f"),
            ("duckdb", "SELECT tm.i % tm.j FROM tm ORDER BY tm.i"),
        ]:
            with self.subTest(src=src, sql=sql):
                tree = annotate_types(sqlglot.parse_one(sql, read=src), schema=schema, dialect=src)
                duck_sql = tree.sql("duckdb")
                sqlite_sql = tree.sql("sqlite")
                duck_rows = [float(r[0]) for r in self.duck.execute(duck_sql).fetchall()]
                sqlite_rows = [float(r[0]) for r in self.sqlite.execute(sqlite_sql).fetchall()]
                self.assertEqual(
                    duck_rows, sqlite_rows, f"duckdb={duck_sql} vs sqlite={sqlite_sql}"
                )

    def test_mod_unary_precedence_bitwise_not_live_parity(self) -> None:
        # In SQLite, `~` binds tighter than `%`, so `~5 % 3` evaluates as `(~5) % 3 = 0`
        # instead of `~(5 % 3) = -3`.
        for src, sql, expected in [
            ("postgres", "SELECT ~MOD(5, 3)", -3),
            ("bigquery", "SELECT ~MOD(5, 3)", -3),
            ("postgres", "SELECT -MOD(-7, 3)", 1),
            ("postgres", "SELECT 10 * MOD(20, 3)", 20),
            ("postgres", "SELECT 10 / MOD(20, 3)", 5),
            ("postgres", "SELECT 10 % MOD(20, 3)", 0),
        ]:
            with self.subTest(src=src, sql=sql):
                tree = sqlglot.parse_one(sql, read=src)
                duck_sql = tree.sql("duckdb")
                sqlite_sql = tree.sql("sqlite")
                self.assertAlmostEqual(
                    float(self._eval_duck(duck_sql)),
                    float(expected),
                    places=9,
                    msg=f"duckdb={duck_sql}",
                )
                self.assertAlmostEqual(
                    float(self._eval_sqlite(sqlite_sql)),
                    float(expected),
                    places=9,
                    msg=f"sqlite={sqlite_sql}",
                )

    def test_postgres_float_div_and_mod_cast_to_numeric(self) -> None:
        # PostgreSQL `div()` and `%` only exist for integer and numeric types —
        # passing DOUBLE PRECISION / REAL raises "does not exist".
        self.assertEqual(
            sqlglot.transpile("SELECT CAST(7.5 AS DOUBLE) DIV 2", read="mysql", write="postgres")[
                0
            ],
            "SELECT DIV(CAST(CAST(7.5 AS DOUBLE PRECISION) AS DECIMAL), 2)",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT CAST(-7.5 AS DOUBLE) % 2", read="duckdb", write="postgres")[
                0
            ],
            "SELECT CAST(CAST(-7.5 AS DOUBLE PRECISION) AS DECIMAL) % 2",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT 10 * MOD(CAST(7.5 AS DOUBLE), 2)", read="bigquery", write="postgres"
            )[0],
            "SELECT 10 * (CAST(CAST(7.5 AS DOUBLE PRECISION) AS DECIMAL) % 2)",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT (7 / 2) % 2", read="duckdb", write="postgres")[0],
            "SELECT CAST(CAST(7 AS DOUBLE PRECISION) / 2 AS DECIMAL) % 2",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT (7 / 2) % 2", read="postgres", write="postgres")[0],
            "SELECT (7 / 2) % 2",
        )

        schema = {"t": {"i": "INT", "j": "INT", "f": "DOUBLE", "d": "DECIMAL(10, 2)"}}
        div_f = annotate_types(
            sqlglot.parse_one("SELECT t.f DIV t.j FROM t", read="mysql"),
            schema=schema,
            dialect="mysql",
        )
        self.assertEqual(div_f.sql("postgres"), "SELECT DIV(CAST(t.f AS DECIMAL), t.j) FROM t")

        mod_f = annotate_types(
            sqlglot.parse_one("SELECT t.f % t.j FROM t", read="duckdb"),
            schema=schema,
            dialect="duckdb",
        )
        self.assertEqual(mod_f.sql("postgres"), "SELECT CAST(t.f AS DECIMAL) % t.j FROM t")

        # Integer and DECIMAL/NUMERIC operands stay untouched in Postgres.
        self.assertEqual(
            sqlglot.transpile("SELECT 7.5 DIV 2", read="mysql", write="postgres")[0],
            "SELECT DIV(7.5, 2)",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT -7.5 % 2", read="duckdb", write="postgres")[0],
            "SELECT -7.5 % 2",
        )
        mod_d = annotate_types(
            sqlglot.parse_one("SELECT t.d % t.j FROM t", read="duckdb"),
            schema=schema,
            dialect="duckdb",
        )
        self.assertEqual(mod_d.sql("postgres"), "SELECT t.d % t.j FROM t")

        # Redshift unparameterized DECIMAL defaults to DECIMAL(18, 0) (scale 0) and
        # natively supports DOUBLE PRECISION %, so Redshift must NOT inherit Postgres's cast.
        self.assertEqual(
            sqlglot.transpile("SELECT CAST(-7.5 AS DOUBLE) % 2", read="duckdb", write="redshift")[
                0
            ],
            "SELECT CAST(-7.5 AS DOUBLE PRECISION) % 2",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT (7.5 / 2) % 2", read="duckdb", write="redshift")[0],
            "SELECT (CAST(7.5 AS DOUBLE PRECISION) / 2) % 2",
        )
        self.assertEqual(
            mod_f.sql("redshift"),
            "SELECT t.f % t.j FROM t",
        )
        # Materialize & RisingWave share Postgres's arbitrary-precision DECIMAL and reject DOUBLE %.
        self.assertEqual(mod_f.sql("materialize"), "SELECT CAST(t.f AS DECIMAL) % t.j FROM t")
        self.assertEqual(mod_f.sql("risingwave"), "SELECT CAST(t.f AS DECIMAL) % t.j FROM t")

    def test_typed_division_annotated_four_dialects_live_parity(self) -> None:
        for src, sql, expected in [
            ("postgres", "SELECT 7 / 2", 3),
            ("postgres", "SELECT -7 / 2", -3),
            ("postgres", "SELECT 7 / -2", -3),
            ("postgres", "SELECT -7 / -2", 3),
            ("sqlite", "SELECT 7 / 2", 3),
            ("sqlite", "SELECT -7 / 2", -3),
            ("sqlite", "SELECT 7 / -2", -3),
            ("sqlite", "SELECT -7 / -2", 3),
            ("mysql", "SELECT 7 / 2", 3.5),
            ("duckdb", "SELECT 7 / 2", 3.5),
        ]:
            with self.subTest(src=src, sql=sql):
                tree = annotate_types(sqlglot.parse_one(sql, read=src), dialect=src)
                duck_sql = tree.sql("duckdb")
                sqlite_sql = tree.sql("sqlite")
                self.assertAlmostEqual(
                    float(self._eval_duck(duck_sql)),
                    float(expected),
                    places=9,
                    msg=f"duckdb={duck_sql}",
                )
                self.assertAlmostEqual(
                    float(self._eval_sqlite(sqlite_sql)),
                    float(expected),
                    places=9,
                    msg=f"sqlite={sqlite_sql}",
                )

    def test_copy_false_non_mutation_and_malformed_ast(self) -> None:
        for src, sql in [
            ("postgres", "SELECT DIV(10 + 5, 2 + 1)"),
            ("mysql", "SELECT 7.5 DIV 2"),
            ("mysql", "SELECT 7 % 2"),
            ("mysql", "SELECT -7.5 % 2"),
            ("duckdb", "SELECT CAST(-7.5 AS DOUBLE) % 2"),
            ("bigquery", "SELECT ~MOD(5, 3)"),
        ]:
            tree = sqlglot.parse_one(sql, read=src)
            before = repr(tree)
            for tgt in ("duckdb", "sqlite", "postgres", "redshift", "mysql", "snowflake"):
                with self.subTest(src=src, tgt=tgt, sql=sql):
                    first = tree.sql(dialect=tgt, copy=False)
                    second = tree.sql(dialect=tgt, copy=False)
                    self.assertEqual(first, second)
                    self.assertEqual(repr(tree), before)
                    for child in tree.walk():
                        if child is not tree:
                            self.assertIsNotNone(child.parent)

        self.assertEqual(
            exp.Mod(this=exp.Paren(this=None), expression=exp.Literal.number(2.5)).sql("sqlite"),
            "MOD((), 2.5)",
        )

        for node in (
            exp.IntDiv(this=None, expression=None),
            exp.IntDiv(this=exp.Literal.number(7.5), expression=None),
            exp.Mod(this=None, expression=None),
            exp.Mod(this=exp.Literal.number(5.5), expression=None),
            exp.Mod(this=exp.Paren(this=None), expression=exp.Literal.number(2.5)),
        ):
            for tgt in ("duckdb", "sqlite", "postgres", "redshift", "mysql"):
                with self.subTest(node=repr(node), tgt=tgt):
                    self.assertIsInstance(node.sql(dialect=tgt), str)


if __name__ == "__main__":
    unittest.main()
