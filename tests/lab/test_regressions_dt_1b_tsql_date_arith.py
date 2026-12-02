import unittest

from sqlglot import exp, parse_one, transpile
from sqlglot.optimizer.annotate_types import annotate_types


class TestTSQLDateArithDT1b(unittest.TestCase):
    """Cross-dialect tests for T-SQL & Fabric DATE +/- integer days and DATE - DATE."""

    def test_tsql_and_fabric_date_plus_minus_int_and_date_sub(self):
        cases = [
            (
                "postgres",
                "SELECT DATE '2024-01-30' + 5",
                "tsql",
                "SELECT DATEADD(DAY, 5, CAST('2024-01-30' AS DATE))",
            ),
            (
                "postgres",
                "SELECT 5 + DATE '2024-01-30'",
                "tsql",
                "SELECT DATEADD(DAY, 5, CAST('2024-01-30' AS DATE))",
            ),
            (
                "postgres",
                "SELECT DATE '2024-02-01' - 5",
                "tsql",
                "SELECT DATEADD(DAY, -5, CAST('2024-02-01' AS DATE))",
            ),
            (
                "postgres",
                "SELECT DATE '2024-01-15' + (-5)",
                "tsql",
                "SELECT DATEADD(DAY, (-5), CAST('2024-01-15' AS DATE))",
            ),
            (
                "postgres",
                "SELECT DATE '2024-01-15' - (-5)",
                "tsql",
                "SELECT DATEADD(DAY, 5, CAST('2024-01-15' AS DATE))",
            ),
            (
                "postgres",
                "SELECT DATE '2024-01-15' + (1 + 2)",
                "tsql",
                "SELECT DATEADD(DAY, (1 + 2), CAST('2024-01-15' AS DATE))",
            ),
            (
                "postgres",
                "SELECT DATE '2024-01-15' - (1 + 2)",
                "tsql",
                "SELECT DATEADD(DAY, -(1 + 2), CAST('2024-01-15' AS DATE))",
            ),
            (
                "postgres",
                "SELECT DATE '2024-01-15' + 5 + 3",
                "tsql",
                "SELECT DATEADD(DAY, 3, DATEADD(DAY, 5, CAST('2024-01-15' AS DATE)))",
            ),
            (
                "postgres",
                "SELECT DATE '2024-02-01' - DATE '2024-01-31'",
                "tsql",
                "SELECT DATEDIFF(DAY, CAST('2024-01-31' AS DATE), CAST('2024-02-01' AS DATE))",
            ),
            (
                "postgres",
                "SELECT DATE '2024-02-01' - DATE '2024-01-31' - 5",
                "tsql",
                "SELECT DATEDIFF(DAY, CAST('2024-01-31' AS DATE), CAST('2024-02-01' AS DATE)) - 5",
            ),
            (
                "postgres",
                "SELECT DATE '2024-01-15' + 1 - DATE '2024-01-10' - 2",
                "tsql",
                "SELECT DATEDIFF(DAY, CAST('2024-01-10' AS DATE), DATEADD(DAY, 1, CAST('2024-01-15' AS DATE))) - 2",
            ),
            (
                "postgres",
                "SELECT DATE '2024-01-15' + 5 + x",
                "tsql",
                "SELECT DATEADD(DAY, 5, CAST('2024-01-15' AS DATE)) + x",
            ),
            (
                "postgres",
                "SELECT CURRENT_DATE + 5",
                "tsql",
                "SELECT DATEADD(DAY, 5, GETDATE())",
            ),
            (
                "postgres",
                "SELECT CURRENT_DATE - DATE '2024-01-01'",
                "tsql",
                "SELECT DATEDIFF(DAY, CAST('2024-01-01' AS DATE), GETDATE())",
            ),
            (
                "oracle",
                "SELECT DATE '2024-01-15' + 5",
                "tsql",
                "SELECT DATEADD(DAY, 5, CAST('2024-01-15' AS DATE))",
            ),
            (
                "oracle",
                "SELECT DATE '2024-02-01' - DATE '2024-01-31'",
                "tsql",
                "SELECT DATEDIFF(DAY, CAST('2024-01-31' AS DATE), CAST('2024-02-01' AS DATE))",
            ),
            # Fabric inherits TSQLGenerator
            (
                "postgres",
                "SELECT DATE '2024-01-30' + 5",
                "fabric",
                "SELECT DATEADD(DAY, 5, CAST('2024-01-30' AS DATE))",
            ),
            (
                "postgres",
                "SELECT DATE '2024-02-01' - DATE '2024-01-31'",
                "fabric",
                "SELECT DATEDIFF(DAY, CAST('2024-01-31' AS DATE), CAST('2024-02-01' AS DATE))",
            ),
        ]
        for src, sql, tgt, expected in cases:
            with self.subTest(src=src, sql=sql, tgt=tgt):
                self.assertEqual(transpile(sql, read=src, write=tgt)[0], expected)

    def test_annotated_columns_and_negative_guards(self):
        schema = {"t": {"d": "DATE", "d2": "DATE", "n": "INT", "dt": "DATETIME"}}
        for sql, expected in (
            ("SELECT t.d + t.n FROM t", "SELECT DATEADD(DAY, t.n, t.d) FROM t"),
            ("SELECT t.n + t.d FROM t", "SELECT DATEADD(DAY, t.n, t.d) FROM t"),
            ("SELECT t.d - t.n FROM t", "SELECT DATEADD(DAY, -t.n, t.d) FROM t"),
            ("SELECT t.d - t.d2 FROM t", "SELECT DATEDIFF(DAY, t.d2, t.d) FROM t"),
            ("SELECT t.dt + t.n FROM t", "SELECT t.dt + t.n FROM t"),
        ):
            with self.subTest(sql=sql):
                annotated = annotate_types(
                    parse_one(sql, read="postgres"), schema=schema, dialect="postgres"
                )
                self.assertEqual(annotated.sql("tsql"), expected)

        # Native T-SQL GETDATE() + 5, DATETIME + 5, DATE + untyped, DATE + float remain untouched
        for src, sql in (
            ("tsql", "SELECT GETDATE() + 5"),
            ("tsql", "SELECT CAST('2024-01-15' AS DATETIME) + 5"),
            ("postgres", "SELECT DATE '2024-01-15' + n"),
            ("postgres", "SELECT DATE '2024-01-15' + 0.5"),
        ):
            with self.subTest(src=src, sql=sql):
                out = transpile(sql, read=src, write="tsql")[0]
                self.assertNotIn("DATEADD", out)
                self.assertNotIn("DATEDIFF", out)

    def test_copy_false_non_mutation_malformed_and_wide_chains(self):
        for sql in (
            "SELECT DATE '2024-01-15' + 5",
            "SELECT DATE '2024-01-15' - 5",
            "SELECT DATE '2024-02-01' - DATE '2024-01-31'",
            "SELECT DATE '2024-02-01' - DATE '2024-01-31' - 5",
        ):
            expr = parse_one(sql, read="postgres")
            before_repr = repr(expr)
            before_parents = [(id(n), id(n.parent)) for n in expr.walk()]
            out1 = expr.sql(dialect="tsql", copy=False)
            out2 = expr.sql(dialect="tsql", copy=False)
            self.assertEqual(out1, out2)
            self.assertEqual(repr(expr), before_repr)
            self.assertEqual([(id(n), id(n.parent)) for n in expr.walk()], before_parents)

        self.assertEqual(exp.Add().sql("tsql"), "+")
        self.assertEqual(exp.Sub().sql("tsql"), "-")
        for chain_sql in (
            "SELECT " + " + ".join(["1"] * 1200),
            "SELECT " + " - ".join(["1"] * 1200),
        ):
            self.assertEqual(parse_one(chain_sql, read="postgres").sql("tsql"), chain_sql)


if __name__ == "__main__":
    unittest.main()
