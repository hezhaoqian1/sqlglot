import sqlite3
import unittest

import duckdb
import sqlglot
from sqlglot import exp
from sqlglot.errors import ErrorLevel


class TestMath2dLogAndBankers(unittest.TestCase):
    """Cross-dialect TDD regressions for ClickHouse roundBankers, DAX LOG, and Teradata LOG."""

    def test_clickhouse_round_bankers_lowering(self):
        for src, q in (
            ("bigquery", "SELECT ROUND(2.25, 1, 'ROUND_HALF_EVEN')"),
            ("snowflake", "SELECT ROUND(2.25, 1, 'HALF_TO_EVEN')"),
            ("snowflake", "SELECT ROUND(2.25, 1, ('half_to_even'))"),
        ):
            with self.subTest(src=src, q=q):
                out = sqlglot.transpile(
                    q, read=src, write="clickhouse", unsupported_level=ErrorLevel.RAISE
                )[0]
                self.assertEqual(out, "SELECT roundBankers(2.25, 1)")

        # Default rounding modes still emit plain 2-arg ROUND in ClickHouse without warning
        for src, q in (
            ("bigquery", "SELECT ROUND(2.25, 1, 'ROUND_HALF_AWAY_FROM_ZERO')"),
            ("snowflake", "SELECT ROUND(2.25, 1, 'HALF_AWAY_FROM_ZERO')"),
            ("tsql", "SELECT ROUND(2.25, 1, 0)"),
        ):
            with self.subTest(default_src=src, q=q):
                out = sqlglot.transpile(
                    q, read=src, write="clickhouse", unsupported_level=ErrorLevel.RAISE
                )[0]
                self.assertEqual(out, "SELECT ROUND(2.25, 1)")

    def test_dax_log_argument_order(self):
        ddb = duckdb.connect()
        sq = sqlite3.connect(":memory:")

        # DAX LOG(number, base) has value first, base second (LOG_BASE_FIRST = False)
        dax_sql = "EVALUATE FILTER(Sales, LOG(Sales[Amount], 10) > 2)"
        self.assertEqual(
            sqlglot.transpile(dax_sql, read="dax", write="duckdb")[0],
            'SELECT * FROM Sales WHERE LOG(10, Sales."Amount") > 2',
        )
        self.assertEqual(
            sqlglot.transpile(dax_sql, read="dax", write="postgres")[0],
            'SELECT * FROM Sales WHERE LOG(10, Sales."Amount") > 2',
        )
        self.assertEqual(
            sqlglot.transpile(dax_sql, read="dax", write="bigquery")[0],
            "SELECT * FROM Sales WHERE LOG(Sales.`Amount`, 10) > 2",
        )
        self.assertEqual(
            sqlglot.transpile(dax_sql, read="dax", write="tsql")[0],
            "SELECT * FROM Sales WHERE LOG(Sales.[Amount], 10) > 2",
        )

        # 1-arg DAX LOG(number) defaults to base 10
        dax_one_arg = "EVALUATE FILTER(Sales, LOG(Sales[Amount]) > 2)"
        self.assertEqual(
            sqlglot.transpile(dax_one_arg, read="dax", write="duckdb")[0],
            'SELECT * FROM Sales WHERE LOG(Sales."Amount") > 2',
        )
        self.assertEqual(
            sqlglot.transpile(dax_one_arg, read="dax", write="mysql")[0],
            "SELECT * FROM Sales WHERE LOG(10, Sales.`Amount`) > 2",
        )
        self.assertEqual(
            sqlglot.transpile(dax_one_arg, read="dax", write="bigquery")[0],
            "SELECT * FROM Sales WHERE LOG(Sales.`Amount`, 10) > 2",
        )

        # Reverse direction: base-first dialects -> DAX emit LOG(number, base)
        self.assertEqual(
            sqlglot.transpile(
                "SELECT * FROM Sales WHERE LOG(10, Sales.Amount) > 2", read="spark", write="dax"
            )[0],
            "SELECT * FROM Sales WHERE LOG(Sales.Amount, 10) > 2",
        )

        # Live DuckDB & SQLite check on DAX LOG(100, 10) = 2.0, LOG(25, 5) = 2.0, LOG(8, 2) = 3.0
        for expr_sql, expected in (
            ("LOG(100, 10)", 2.0),
            ("LOG(25, 5)", 2.0),
            ("LOG(8, 2)", 3.0),
            ("LOG(100)", 2.0),
        ):
            q = f"EVALUATE FILTER(t, {expr_sql} = 2)"
            node = sqlglot.parse_one(q, read="dax").find(exp.Log)
            self.assertIsNotNone(node)
            assert node is not None
            sel = exp.select(node.copy())
            with self.subTest(expr_sql=expr_sql):
                self.assertAlmostEqual(ddb.execute(sel.sql("duckdb")).fetchone()[0], expected)
                self.assertAlmostEqual(sq.execute(sel.sql("sqlite")).fetchone()[0], expected)

    def test_teradata_log_lowering_and_precedence(self):
        ddb = duckdb.connect()
        sq = sqlite3.connect(":memory:")

        # 1-arg base-10 LOG and explicit base 10 use Teradata native LOG(x);
        # arbitrary base (incl. base 2 / LOG2) uses LN(x) / LN(b) with precedence parens
        for src, q, expected in (
            ("postgres", "SELECT LOG(x)", "SELECT LOG(x)"),
            ("teradata", "SELECT LOG(x)", "SELECT LOG(x)"),
            ("postgres", "SELECT LOG(10, x)", "SELECT LOG(x)"),
            ("postgres", "SELECT LOG((10), x)", "SELECT LOG(x)"),
            ("postgres", "SELECT LOG(10.0, x)", "SELECT LOG(x)"),
            ("bigquery", "SELECT LOG(x, 10)", "SELECT LOG(x)"),
            ("duckdb", "SELECT LOG10(x)", "SELECT LOG(x)"),
            ("mysql", "SELECT LOG(100)", "SELECT LN(100)"),
            ("postgres", "SELECT LOG(2, 8)", "SELECT LN(8) / LN(2)"),
            ("duckdb", "SELECT LOG2(8)", "SELECT LN(8) / LN(2)"),
            ("bigquery", "SELECT LOG(125, 5)", "SELECT LN(125) / LN(5)"),
            ("spark", "SELECT LOG(b, x)", "SELECT LN(x) / LN(b)"),
            # Negative / non-10 bases must NOT match base 10
            ("postgres", "SELECT LOG(-10, x)", "SELECT LN(x) / LN(-10)"),
            ("postgres", "SELECT LOG(1e9999999999, x)", "SELECT LN(x) / LN(1e9999999999)"),
            # Precedence safety around multiplicative/unary/power/mod parents
            ("postgres", "SELECT 1 / LOG(2, 8)", "SELECT 1 / (LN(8) / LN(2))"),
            ("postgres", "SELECT 2 * LOG(2, 8)", "SELECT 2 * (LN(8) / LN(2))"),
            ("postgres", "SELECT -LOG(2, 8)", "SELECT -(LN(8) / LN(2))"),
            ("postgres", "SELECT POWER(LOG(2, 8), 2)", "SELECT (LN(8) / LN(2)) ** 2"),
            ("postgres", "SELECT LOG(2, 8) % 2", "SELECT (LN(8) / LN(2)) MOD 2"),
            ("postgres", "SELECT LOG(2, 8) + 1", "SELECT LN(8) / LN(2) + 1"),
        ):
            with self.subTest(src=src, q=q):
                self.assertEqual(
                    sqlglot.transpile(q, read=src, write="teradata")[0],
                    expected,
                )

        # Live DuckDB & SQLite numeric parity for LN(x) / LN(b) and precedence forms
        for q, expected in (
            ("SELECT LOG(2, 8)", 3.0),
            ("SELECT LOG(5, 125)", 3.0),
            ("SELECT 1.0 / LOG(2, 8)", 1.0 / 3.0),
            ("SELECT 2 * LOG(2, 8)", 6.0),
            ("SELECT -LOG(2, 8)", -3.0),
            ("SELECT LOG(2, 8) + 1", 4.0),
        ):
            td_sql = sqlglot.transpile(q, read="postgres", write="teradata")[0]
            with self.subTest(td_sql=td_sql):
                self.assertAlmostEqual(ddb.execute(td_sql).fetchone()[0], expected)
                self.assertAlmostEqual(sq.execute(td_sql).fetchone()[0], expected)

    def test_copy_false_non_mutation_and_malformed(self):
        cases = [
            ("bigquery", "SELECT ROUND(x, 2, 'ROUND_HALF_EVEN')", "clickhouse"),
            ("dax", "EVALUATE FILTER(Sales, LOG(Sales[Amount], 10) > 2)", "duckdb"),
            ("postgres", "SELECT 1 / LOG(2, x)", "teradata"),
            ("postgres", "SELECT LOG(10, x)", "teradata"),
        ]
        for src, q, tgt in cases:
            with self.subTest(src=src, q=q, tgt=tgt):
                ast = sqlglot.parse_one(q, read=src)
                before_repr = repr(ast)
                before_parents = [(id(n), id(n.parent)) for n in ast.walk()]
                out1 = ast.sql(tgt, copy=False, unsupported_level=ErrorLevel.IGNORE)
                out2 = ast.sql(tgt, copy=False, unsupported_level=ErrorLevel.IGNORE)
                self.assertEqual(out1, out2)
                self.assertEqual(repr(ast), before_repr)
                self.assertEqual([(id(n), id(n.parent)) for n in ast.walk()], before_parents)

        # Malformed ASTs must not crash
        for malformed in (
            exp.Log(),
            exp.Log(
                this=exp.Literal(this="not_a_num", is_string=False),
                expression=exp.column("x"),
            ),
            exp.Log(
                this=exp.Literal(this="1e9999999999", is_string=False),
                expression=exp.column("x"),
            ),
            exp.Round(
                this=exp.column("x"),
                truncate=exp.Literal.string("HALF_TO_EVEN"),
            ),
        ):
            for tgt in ("clickhouse", "teradata", "dax"):
                with self.subTest(malformed=repr(malformed), tgt=tgt):
                    self.assertIsInstance(
                        malformed.sql(tgt, unsupported_level=ErrorLevel.IGNORE), str
                    )


if __name__ == "__main__":
    unittest.main()
