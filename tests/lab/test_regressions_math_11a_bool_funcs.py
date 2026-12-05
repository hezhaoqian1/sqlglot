import sqlite3
import unittest

import sqlglot
from sqlglot import exp


class TestMath11aBoolFuncs(unittest.TestCase):
    def test_snowflake_boolnot_booland_boolor_cross_dialect(self) -> None:
        # Snowflake preserves native functions
        self.assertEqual(
            sqlglot.transpile("SELECT BOOLNOT(0)", read="snowflake", write="snowflake")[0],
            "SELECT BOOLNOT(0)",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT BOOLAND(1, -2)", read="snowflake", write="snowflake")[0],
            "SELECT BOOLAND(1, -2)",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT BOOLOR(1, 0)", read="snowflake", write="snowflake")[0],
            "SELECT BOOLOR(1, 0)",
        )

        # DuckDB keeps its existing specialized lowering
        self.assertEqual(
            sqlglot.transpile("SELECT BOOLNOT(0)", read="snowflake", write="duckdb")[0],
            "SELECT NOT (ROUND(0, 0))",
        )

        # Standard SQL dialects lower Snowflake's numeric-rounding BOOLNOT/BOOLAND/BOOLOR
        for dialect in ("postgres", "bigquery", "spark", "mysql", "sqlite", "presto", "oracle"):
            with self.subTest(dialect=dialect):
                self.assertEqual(
                    sqlglot.transpile("SELECT BOOLNOT(x)", read="snowflake", write=dialect)[0],
                    "SELECT ROUND(x) = 0",
                )
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT * FROM t WHERE NOT BOOLNOT(x) AND y > 0",
                        read="snowflake",
                        write=dialect,
                    )[0],
                    "SELECT * FROM t WHERE NOT (ROUND(x) = 0) AND y > 0",
                )
                self.assertEqual(
                    sqlglot.transpile("SELECT BOOLAND(a, b)", read="snowflake", write=dialect)[0],
                    "SELECT (ROUND(a) <> 0 AND ROUND(b) <> 0)",
                )
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT * FROM t WHERE y > 0 AND BOOLOR(a, b)",
                        read="snowflake",
                        write=dialect,
                    )[0],
                    "SELECT * FROM t WHERE y > 0 AND (ROUND(a) <> 0 OR ROUND(b) <> 0)",
                )
                self.assertEqual(
                    sqlglot.transpile("SELECT (BOOLAND(a, b))", read="snowflake", write=dialect)[0],
                    "SELECT (ROUND(a) <> 0 AND ROUND(b) <> 0)",
                )

    def test_tsql_and_fabric_scalar_vs_predicate_context(self) -> None:
        for dialect in ("tsql", "fabric"):
            with self.subTest(dialect=dialect):
                # Predicate contexts emit search conditions directly (with TSQL 2-arg ROUND)
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT * FROM t WHERE BOOLNOT(x)", read="snowflake", write=dialect
                    )[0],
                    "SELECT * FROM t WHERE ROUND(x, 0) = 0",
                )
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT * FROM t WHERE NOT BOOLNOT(x)", read="snowflake", write=dialect
                    )[0],
                    "SELECT * FROM t WHERE NOT (ROUND(x, 0) = 0)",
                )
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT * FROM t WHERE y > 0 AND BOOLOR(a, b)",
                        read="snowflake",
                        write=dialect,
                    )[0],
                    "SELECT * FROM t WHERE y > 0 AND (ROUND(a, 0) <> 0 OR ROUND(b, 0) <> 0)",
                )
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT CASE WHEN BOOLAND(a, b) THEN 1 ELSE 0 END",
                        read="snowflake",
                        write=dialect,
                    )[0],
                    "SELECT CASE WHEN (ROUND(a, 0) <> 0 AND ROUND(b, 0) <> 0) THEN 1 ELSE 0 END",
                )

                # Scalar contexts emit 3-valued BIT CASE expressions
                self.assertEqual(
                    sqlglot.transpile("SELECT BOOLNOT(x)", read="snowflake", write=dialect)[0],
                    "SELECT CASE WHEN ROUND(x, 0) = 0 THEN CAST(1 AS BIT) WHEN NOT (ROUND(x, 0) = 0) THEN CAST(0 AS BIT) END",
                )
                self.assertEqual(
                    sqlglot.transpile("SELECT BOOLAND(a, b)", read="snowflake", write=dialect)[0],
                    "SELECT CASE WHEN ROUND(a, 0) <> 0 AND ROUND(b, 0) <> 0 THEN CAST(1 AS BIT) WHEN NOT (ROUND(a, 0) <> 0 AND ROUND(b, 0) <> 0) THEN CAST(0 AS BIT) END",
                )
                self.assertEqual(
                    sqlglot.transpile("SELECT BOOLOR(a, b)", read="snowflake", write=dialect)[0],
                    "SELECT CASE WHEN ROUND(a, 0) <> 0 OR ROUND(b, 0) <> 0 THEN CAST(1 AS BIT) WHEN NOT (ROUND(a, 0) <> 0 OR ROUND(b, 0) <> 0) THEN CAST(0 AS BIT) END",
                )

    def test_non_round_input_programmatic_bool_nodes(self) -> None:
        self.assertEqual(
            exp.Boolnot(this=exp.column("x")).sql("postgres"),
            "NOT (x)",
        )
        self.assertEqual(
            exp.Not(this=exp.Boolnot(this=exp.column("x"))).sql("postgres"),
            "NOT (NOT (x))",
        )
        self.assertEqual(
            exp.Booland(this=exp.column("a"), expression=exp.column("b")).sql("postgres"),
            "((a) AND (b))",
        )
        self.assertEqual(
            exp.Boolor(this=exp.column("a"), expression=exp.column("b")).sql("postgres"),
            "((a) OR (b))",
        )

        # Malformed missing-arg nodes fall back safely
        self.assertEqual(exp.Boolnot().sql("postgres"), "BOOLNOT()")
        self.assertEqual(exp.Booland().sql("postgres"), "BOOLAND()")
        self.assertEqual(exp.Boolor().sql("postgres"), "BOOLOR()")
        self.assertEqual(exp.Boolnot().sql("tsql"), "BOOLNOT()")
        self.assertEqual(exp.Booland().sql("tsql"), "BOOLAND()")
        self.assertEqual(exp.Boolor().sql("tsql"), "BOOLOR()")

    def test_live_sqlite_snowflake_truth_table_parity(self) -> None:
        con = sqlite3.connect(":memory:")
        try:
            # Verify Snowflake rounding & 3-valued truth table semantics live in SQLite 3.53.1
            cases = [
                ("SELECT BOOLNOT(0)", 1),
                ("SELECT BOOLNOT(1)", 0),
                ("SELECT BOOLNOT(-2)", 0),
                ("SELECT BOOLNOT(0.3)", 1),
                ("SELECT BOOLNOT(-0.4)", 1),
                ("SELECT BOOLNOT(0.5)", 0),
                ("SELECT BOOLNOT(-0.5)", 0),
                ("SELECT BOOLNOT(NULL)", None),
                ("SELECT BOOLAND(1, -2)", 1),
                ("SELECT BOOLAND(0.3, 1)", 0),
                ("SELECT BOOLAND(0.6, -0.6)", 1),
                ("SELECT BOOLAND(0, NULL)", 0),
                ("SELECT BOOLAND(1, NULL)", None),
                ("SELECT BOOLOR(0, 0)", 0),
                ("SELECT BOOLOR(0.3, -0.4)", 0),
                ("SELECT BOOLOR(0.3, 0.6)", 1),
                ("SELECT BOOLOR(1, NULL)", 1),
                ("SELECT BOOLOR(0, NULL)", None),
            ]
            for sf_sql, expected in cases:
                with self.subTest(sf_sql=sf_sql):
                    sqlite_sql = sqlglot.transpile(sf_sql, read="snowflake", write="sqlite")[0]
                    actual = con.execute(sqlite_sql).fetchone()[0]
                    self.assertEqual(actual, expected)
        finally:
            con.close()

    def test_copy_false_non_mutating(self) -> None:
        tree = sqlglot.parse_one(
            "SELECT BOOLNOT(x), BOOLAND(a, b), BOOLOR(a, b) FROM t WHERE BOOLNOT(x)",
            read="snowflake",
        )
        before = repr(tree)
        for dialect in ("postgres", "sqlite", "tsql", "bigquery", "snowflake"):
            with self.subTest(dialect=dialect):
                _ = tree.sql(dialect, copy=False)
                self.assertEqual(repr(tree), before)


if __name__ == "__main__":
    unittest.main()
