import math
import unittest

import duckdb
import sqlglot
from sqlglot import exp


class TestMath6aIsInfAndNanvl(unittest.TestCase):
    """Cross-dialect TDD regressions for Presto/Trino IS_INFINITE and NANVL lowering."""

    def test_presto_trino_is_infinite_parse_and_transpile(self):
        # IS_INFINITE must parse as exp.IsInf (not Anonymous) across Presto family
        for src in ("presto", "trino", "athena", "dune"):
            with self.subTest(parse_src=src):
                ast = sqlglot.parse_one("SELECT IS_INFINITE(x)", read=src)
                self.assertIsInstance(ast.find(exp.IsInf), exp.IsInf)
                self.assertIsNone(ast.find(exp.Anonymous))
                self.assertEqual(ast.sql(src), "SELECT IS_INFINITE(x)")
                self.assertEqual(ast.sql("duckdb"), "SELECT ISINF(x)")
                self.assertEqual(ast.sql("bigquery"), "SELECT IS_INF(x)")
                self.assertEqual(ast.sql("clickhouse"), "SELECT isInfinite(x)")

        # Transpiling IS_INF / ISINF / isInfinite -> Presto/Trino/Athena/Dune emits IS_INFINITE
        for src, q in (
            ("bigquery", "SELECT IS_INF(x)"),
            ("duckdb", "SELECT ISINF(x)"),
            ("clickhouse", "SELECT isInfinite(x)"),
        ):
            for tgt in ("presto", "trino", "athena", "dune"):
                with self.subTest(src=src, tgt=tgt):
                    self.assertEqual(
                        sqlglot.transpile(q, read=src, write=tgt)[0],
                        "SELECT IS_INFINITE(x)",
                    )

        # Live DuckDB 2.0.1 execution of Presto IS_INFINITE
        ddb = duckdb.connect()
        for val_sql, expected in (
            ("CAST('Infinity' AS DOUBLE)", True),
            ("CAST('-Infinity' AS DOUBLE)", True),
            ("CAST('NaN' AS DOUBLE)", False),
            ("42.5", False),
            ("NULL", None),
        ):
            duck_sql = sqlglot.transpile(
                f"SELECT IS_INFINITE({val_sql})", read="presto", write="duckdb"
            )[0]
            self.assertEqual(ddb.execute(duck_sql).fetchone()[0], expected, duck_sql)

    def test_nanvl_live_duckdb_and_cross_dialect(self):
        ddb = duckdb.connect()

        # Live DuckDB 2.0.1 execution from Oracle & Spark NANVL
        for src in ("oracle", "spark", "databricks"):
            for x_sql, y_sql, check in (
                ("CAST('NaN' AS DOUBLE)", "0.0", lambda v: v == 0.0),
                ("CAST('NaN' AS FLOAT)", "-1.5", lambda v: v == -1.5),
                ("3.5", "0.0", lambda v: v == 3.5),
                ("0.0", "9.0", lambda v: v == 0.0),
                ("1", "0", lambda v: v == 1),
                ("NULL", "0.0", lambda v: v is None),
                ("CAST('Infinity' AS DOUBLE)", "0.0", lambda v: math.isinf(v) and v > 0),
                ("CAST('-Infinity' AS DOUBLE)", "0.0", lambda v: math.isinf(v) and v < 0),
            ):
                q = f"SELECT NANVL({x_sql}, {y_sql})"
                with self.subTest(src=src, x_sql=x_sql, y_sql=y_sql):
                    duck_sql = sqlglot.transpile(q, read=src, write="duckdb")[0]
                    self.assertNotIn("NANVL", duck_sql)
                    val = ddb.execute(duck_sql).fetchone()[0]
                    self.assertTrue(check(val), f"{duck_sql} -> {val!r}")

            # Arithmetic / operator context around lowered CASE ... END
            q_expr = "SELECT 2 * NANVL(CAST('NaN' AS DOUBLE), 5.0) + 1"
            duck_sql = sqlglot.transpile(q_expr, read=src, write="duckdb")[0]
            self.assertEqual(ddb.execute(duck_sql).fetchone()[0], 11.0, duck_sql)

        # Cross-dialect SQL generation matrix
        ast = sqlglot.parse_one("SELECT NANVL(x, 0)", read="oracle")
        for dialect, expected in (
            ("", "SELECT NANVL(x, 0)"),
            ("oracle", "SELECT NANVL(x, 0)"),
            ("spark2", "SELECT NANVL(x, 0)"),
            ("spark", "SELECT NANVL(x, 0)"),
            ("databricks", "SELECT NANVL(x, 0)"),
            ("duckdb", "SELECT CASE WHEN ISNAN(x) THEN 0 ELSE x END"),
            ("bigquery", "SELECT CASE WHEN IS_NAN(x) THEN 0 ELSE x END"),
            ("presto", "SELECT CASE WHEN IS_NAN(x) THEN 0 ELSE x END"),
            ("trino", "SELECT CASE WHEN IS_NAN(x) THEN 0 ELSE x END"),
            ("athena", "SELECT CASE WHEN IS_NAN(x) THEN 0 ELSE x END"),
            ("dune", "SELECT CASE WHEN IS_NAN(x) THEN 0 ELSE x END"),
        ):
            with self.subTest(nanvl_tgt=dialect):
                self.assertEqual(ast.sql(dialect), expected)

    def test_copy_false_non_mutation_and_malformed(self):
        for src, q in (
            ("presto", "SELECT IS_INFINITE(x)"),
            ("oracle", "SELECT NANVL(x, 0)"),
            ("spark", "SELECT NANVL(a + b, c * 2)"),
        ):
            for tgt in ("duckdb", "bigquery", "presto", "trino", "oracle", "spark", ""):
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
            exp.IsInf(),
            exp.Nanvl(),
            exp.Nanvl(this=exp.column("x")),
            exp.Nanvl(expression=exp.Literal.number(0)),
        ):
            for tgt in ("duckdb", "bigquery", "presto", "trino", "oracle", "spark", ""):
                with self.subTest(malformed=repr(malformed), tgt=tgt):
                    self.assertIsInstance(malformed.sql(tgt), str)


if __name__ == "__main__":
    unittest.main()
