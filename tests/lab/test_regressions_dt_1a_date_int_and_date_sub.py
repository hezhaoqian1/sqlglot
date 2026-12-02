import datetime
import sqlite3
import unittest

import duckdb

from sqlglot import ErrorLevel, exp, parse_one, transpile
from sqlglot.optimizer.annotate_types import annotate_types


class TestDateIntAndDateSubDT1a(unittest.TestCase):
    """Cross-dialect regression tests for DATE +/- integer days and DATE - DATE."""

    def test_duckdb_vs_sqlite_live_date_plus_minus_int_and_date_sub(self):
        con_d = duckdb.connect(":memory:")
        con_s = sqlite3.connect(":memory:")
        try:
            cases = [
                ("postgres", "SELECT DATE '2024-01-15' + 5"),
                ("postgres", "SELECT 5 + DATE '2024-01-15'"),
                ("postgres", "SELECT DATE '2024-01-30' + 5"),
                ("postgres", "SELECT DATE '2024-01-15' - 5"),
                ("postgres", "SELECT DATE '2024-02-01' - 5"),
                ("postgres", "SELECT DATE '2024-01-15' + 0"),
                ("postgres", "SELECT DATE '2024-01-15' - 0"),
                ("postgres", "SELECT DATE '2024-01-15' + (-5)"),
                ("postgres", "SELECT DATE '2024-01-15' - (-5)"),
                ("postgres", "SELECT DATE '2024-01-15' + (1 + 2)"),
                ("postgres", "SELECT DATE '2024-01-15' - (1 + 2)"),
                ("postgres", "SELECT DATE '2024-01-15' + (2 * 7)"),
                ("postgres", "SELECT DATE '2024-01-15' + 5 + 3"),
                ("postgres", "SELECT DATE '2024-01-15' - 5 + 3"),
                ("postgres", "SELECT 5 + DATE '2024-01-15' + 3"),
                ("postgres", "SELECT DATE '2024-01-15' + CAST(5 AS INT)"),
                ("postgres", "SELECT DATE '2024-01-15' - CAST(5 AS INT)"),
                ("postgres", "SELECT DATE '2024-01-15' + CAST(-5 AS INT)"),
                ("postgres", "SELECT DATE '2024-01-15' - CAST(-5 AS INT)"),
                ("postgres", "SELECT DATE '2024-01-15' + CAST(NULL AS INT)"),
                ("postgres", "SELECT DATE '2024-01-15' - CAST(NULL AS INT)"),
                ("postgres", "SELECT DATE '2024-01-20' - DATE '2024-01-15'"),
                ("postgres", "SELECT DATE '2024-02-01' - DATE '2024-01-31'"),
                ("postgres", "SELECT DATE '2024-01-15' - DATE '2024-01-20'"),
                ("postgres", "SELECT DATE '2025-01-01' - DATE '2024-01-01'"),
                ("postgres", "SELECT DATE '2024-01-01' - DATE '2025-01-01'"),
                ("postgres", "SELECT DATE '2024-02-01' - CAST(NULL AS DATE)"),
                ("postgres", "SELECT (DATE '2024-01-15' + 5) - DATE '2024-01-10'"),
                ("postgres", "SELECT DATE '2024-02-01' - DATE '2024-01-31' - 5"),
                ("postgres", "SELECT DATE '2024-01-15' + 1 - DATE '2024-01-10' - 2"),
                ("postgres", "SELECT (DATE '2024-02-01' - DATE '2024-01-31') + 5"),
                ("postgres", "SELECT (DATE '2024-02-01' - DATE '2024-01-31') * 2"),
                ("oracle", "SELECT DATE '2024-01-15' + 5"),
                ("oracle", "SELECT DATE '2024-02-01' - DATE '2024-01-31'"),
                ("duckdb", "SELECT LAST_DAY(DATE '2024-01-15') + 1"),
                ("duckdb", "SELECT LAST_DAY(DATE '2024-02-15') - DATE '2024-02-01'"),
                ("snowflake", "SELECT TO_DATE('2024-01-15') + 5"),
                ("snowflake", "SELECT TO_DATE('2024-02-01') - TO_DATE('2024-01-31')"),
            ]
            for src, sql in cases:
                with self.subTest(src=src, sql=sql):
                    ast = parse_one(sql, read=src)
                    duck_sql = ast.sql("duckdb")
                    sqlite_sql = ast.sql("sqlite", unsupported_level=ErrorLevel.RAISE)
                    d_val = con_d.execute(duck_sql).fetchone()[0]
                    s_val = con_s.execute(sqlite_sql).fetchone()[0]
                    expected = d_val.isoformat() if isinstance(d_val, datetime.date) else d_val
                    self.assertEqual(s_val, expected, f"duck={duck_sql!r} sqlite={sqlite_sql!r}")

            # Postgres DATE +/- (DATE - DATE) returns DATE (DuckDB DATE - DATE returns BIGINT)
            for sql, expected in (
                (
                    "SELECT DATE '2024-01-15' + (DATE '2024-01-20' - DATE '2024-01-15')",
                    "2024-01-20",
                ),
                (
                    "SELECT DATE '2024-01-15' - (DATE '2024-01-20' - DATE '2024-01-15')",
                    "2024-01-10",
                ),
                (
                    "SELECT DATE '2024-01-15' + 5 + INTERVAL '1' DAY",
                    "2024-01-21",
                ),
                (
                    "SELECT DATE '2024-01-15' - 5 - INTERVAL '1' DAY",
                    "2024-01-09",
                ),
                (
                    "SELECT DATE '2024-01-15' + 5 + INTERVAL '2' HOUR",
                    "2024-01-20 02:00:00",
                ),
            ):
                with self.subTest(sql=sql):
                    sqlite_sql = parse_one(sql, read="postgres").sql(
                        "sqlite", unsupported_level=ErrorLevel.RAISE
                    )
                    self.assertEqual(con_s.execute(sqlite_sql).fetchone()[0], expected)

            # CURRENT_DATE arithmetic without spurious SQLite warnings
            cur_add = parse_one("SELECT CURRENT_DATE + 5", read="postgres").sql(
                "sqlite", unsupported_level=ErrorLevel.RAISE
            )
            self.assertEqual(cur_add, "SELECT DATE(CURRENT_DATE, '5 DAY')")
            self.assertEqual(
                con_s.execute(f"SELECT ({cur_add}) = DATE('now', '5 DAY')").fetchone()[0], 1
            )

            cur_sub = parse_one("SELECT CURRENT_DATE - DATE '2024-01-01'", read="postgres").sql(
                "sqlite", unsupported_level=ErrorLevel.RAISE
            )
            self.assertEqual(
                cur_sub,
                "SELECT CAST((JULIANDAY(CURRENT_DATE) - JULIANDAY(DATE('2024-01-01'))) AS INTEGER)",
            )
            self.assertGreater(con_s.execute(cur_sub).fetchone()[0], 0)
        finally:
            con_d.close()
            con_s.close()

    def test_annotated_columns_live_duckdb_vs_sqlite(self):
        con_d = duckdb.connect(":memory:")
        con_s = sqlite3.connect(":memory:")
        try:
            con_d.execute("CREATE TABLE t (d DATE, d2 DATE, n INT)")
            con_d.execute(
                "INSERT INTO t VALUES "
                "(DATE '2024-01-30', DATE '2024-01-15', 5), "
                "(DATE '2024-02-01', DATE '2024-02-10', -3), "
                "(NULL, DATE '2024-01-01', 2), "
                "(DATE '2024-01-15', DATE '2024-01-10', NULL)"
            )
            con_s.execute("CREATE TABLE t (d TEXT, d2 TEXT, n INTEGER)")
            con_s.execute(
                "INSERT INTO t VALUES "
                "('2024-01-30', '2024-01-15', 5), "
                "('2024-02-01', '2024-02-10', -3), "
                "(NULL, '2024-01-01', 2), "
                "('2024-01-15', '2024-01-10', NULL)"
            )
            schema = {"t": {"d": "DATE", "d2": "DATE", "n": "INT"}}
            queries = [
                "SELECT t.d + t.n FROM t",
                "SELECT t.n + t.d FROM t",
                "SELECT t.d - t.n FROM t",
                "SELECT t.d - t.d2 FROM t",
                "SELECT t.n + t.d + 3 FROM t",
                "SELECT (t.d - t.d2) + 5 FROM t",
                "SELECT (t.d + t.n) - t.d2 FROM t",
            ]
            for sql in queries:
                with self.subTest(sql=sql):
                    annotated = annotate_types(
                        parse_one(sql, read="postgres"), schema=schema, dialect="postgres"
                    )
                    duck_sql = annotated.sql("duckdb")
                    sqlite_sql = annotated.sql("sqlite", unsupported_level=ErrorLevel.RAISE)
                    d_rows = [
                        row[0].isoformat() if isinstance(row[0], datetime.date) else row[0]
                        for row in con_d.execute(duck_sql).fetchall()
                    ]
                    s_rows = [row[0] for row in con_s.execute(sqlite_sql).fetchall()]
                    self.assertEqual(s_rows, d_rows, f"sqlite={sqlite_sql!r}")
        finally:
            con_d.close()
            con_s.close()

    def test_mysql_family_transpilation(self):
        cases = [
            (
                "SELECT DATE '2024-01-30' + 5",
                "mysql",
                "SELECT DATE_ADD(CAST('2024-01-30' AS DATE), INTERVAL 5 DAY)",
            ),
            (
                "SELECT 5 + DATE '2024-01-30'",
                "mysql",
                "SELECT DATE_ADD(CAST('2024-01-30' AS DATE), INTERVAL 5 DAY)",
            ),
            (
                "SELECT DATE '2024-02-01' - 5",
                "mysql",
                "SELECT DATE_SUB(CAST('2024-02-01' AS DATE), INTERVAL 5 DAY)",
            ),
            (
                "SELECT DATE '2024-01-15' + (-5)",
                "mysql",
                "SELECT DATE_ADD(CAST('2024-01-15' AS DATE), INTERVAL (-5) DAY)",
            ),
            (
                "SELECT DATE '2024-01-15' - (-5)",
                "mysql",
                "SELECT DATE_SUB(CAST('2024-01-15' AS DATE), INTERVAL (-5) DAY)",
            ),
            (
                "SELECT DATE '2024-01-15' + (1 + 2)",
                "mysql",
                "SELECT DATE_ADD(CAST('2024-01-15' AS DATE), INTERVAL (1 + 2) DAY)",
            ),
            (
                "SELECT DATE '2024-01-15' + 5 + 3",
                "mysql",
                "SELECT DATE_ADD(DATE_ADD(CAST('2024-01-15' AS DATE), INTERVAL 5 DAY), INTERVAL 3 DAY)",
            ),
            (
                "SELECT DATE '2024-02-01' - DATE '2024-01-31'",
                "mysql",
                "SELECT DATEDIFF(CAST('2024-02-01' AS DATE), CAST('2024-01-31' AS DATE))",
            ),
            (
                "SELECT CURRENT_DATE + 5",
                "mysql",
                "SELECT DATE_ADD(CURRENT_DATE, INTERVAL 5 DAY)",
            ),
            (
                "SELECT CURRENT_DATE - DATE '2024-01-01'",
                "mysql",
                "SELECT DATEDIFF(CURRENT_DATE, CAST('2024-01-01' AS DATE))",
            ),
            (
                "SELECT DATE '2024-01-30' + 5",
                "singlestore",
                "SELECT DATE_ADD('2024-01-30' :> DATE, INTERVAL 5 DAY)",
            ),
            (
                "SELECT DATE '2024-02-01' - DATE '2024-01-31'",
                "singlestore",
                "SELECT DATEDIFF('2024-02-01' :> DATE, '2024-01-31' :> DATE)",
            ),
            (
                "SELECT DATE '2024-01-30' + 5",
                "doris",
                "SELECT DATE_ADD(CAST('2024-01-30' AS DATE), INTERVAL 5 DAY)",
            ),
            (
                "SELECT DATE '2024-02-01' - DATE '2024-01-31'",
                "doris",
                "SELECT DATEDIFF(CAST('2024-02-01' AS DATE), CAST('2024-01-31' AS DATE))",
            ),
            (
                "SELECT DATE '2024-01-30' + 5",
                "starrocks",
                "SELECT DATE_ADD(CAST('2024-01-30' AS DATE), INTERVAL 5 DAY)",
            ),
            (
                "SELECT DATE '2024-02-01' - DATE '2024-01-31'",
                "starrocks",
                "SELECT DATE_DIFF('DAY', CAST('2024-02-01' AS DATE), CAST('2024-01-31' AS DATE))",
            ),
        ]
        for sql, target, expected in cases:
            with self.subTest(sql=sql, target=target):
                self.assertEqual(transpile(sql, read="postgres", write=target)[0], expected)

    def test_presto_trino_athena_and_hive_spark_databricks(self):
        cases = [
            (
                "SELECT DATE '2024-01-30' + 5",
                "presto",
                "SELECT DATE_ADD('DAY', 5, CAST('2024-01-30' AS DATE))",
            ),
            (
                "SELECT 5 + DATE '2024-01-30'",
                "presto",
                "SELECT DATE_ADD('DAY', 5, CAST('2024-01-30' AS DATE))",
            ),
            (
                "SELECT DATE '2024-02-01' - 5",
                "presto",
                "SELECT DATE_ADD('DAY', 5 * -1, CAST('2024-02-01' AS DATE))",
            ),
            (
                "SELECT DATE '2024-02-01' - (1 + 2)",
                "trino",
                "SELECT DATE_ADD('DAY', (1 + 2) * -1, CAST('2024-02-01' AS DATE))",
            ),
            (
                "SELECT DATE '2024-02-01' - DATE '2024-01-31'",
                "presto",
                "SELECT DATE_DIFF('DAY', CAST('2024-01-31' AS DATE), CAST('2024-02-01' AS DATE))",
            ),
            (
                "SELECT DATE '2024-02-01' - DATE '2024-01-31'",
                "trino",
                "SELECT DATE_DIFF('DAY', CAST('2024-01-31' AS DATE), CAST('2024-02-01' AS DATE))",
            ),
            (
                "SELECT CURRENT_DATE + 5",
                "athena",
                "SELECT DATE_ADD('DAY', 5, CURRENT_DATE)",
            ),
            (
                "SELECT DATE '2024-01-30' + 5",
                "hive",
                "SELECT DATE_ADD(CAST('2024-01-30' AS DATE), 5)",
            ),
            (
                "SELECT 5 + DATE '2024-01-30'",
                "spark",
                "SELECT DATE_ADD(CAST('2024-01-30' AS DATE), 5)",
            ),
            (
                "SELECT DATE '2024-02-01' - 5",
                "spark",
                "SELECT DATE_ADD(CAST('2024-02-01' AS DATE), -5)",
            ),
            (
                "SELECT DATE '2024-02-01' - (1 + 2)",
                "spark2",
                "SELECT DATE_ADD(CAST('2024-02-01' AS DATE), (1 + 2) * -1)",
            ),
            (
                "SELECT DATE '2024-01-30' + 5",
                "databricks",
                "SELECT DATEADD(DAY, 5, CAST('2024-01-30' AS DATE))",
            ),
            # Hive / Spark / Databricks natively treat DATE - DATE as INTERVAL DAY; do not break it.
            (
                "SELECT DATE '2024-02-01' - DATE '2024-01-31'",
                "spark",
                "SELECT CAST('2024-02-01' AS DATE) - CAST('2024-01-31' AS DATE)",
            ),
            (
                "SELECT DATE '2024-01-15' + (DATE '2024-02-01' - DATE '2024-01-31')",
                "spark",
                "SELECT CAST('2024-01-15' AS DATE) + (CAST('2024-02-01' AS DATE) - CAST('2024-01-31' AS DATE))",
            ),
        ]
        for sql, target, expected in cases:
            with self.subTest(sql=sql, target=target):
                self.assertEqual(transpile(sql, read="postgres", write=target)[0], expected)

    def test_negative_guards_and_non_mutation(self):
        # DATE + TIME, TIMESTAMP + int, DATE + untyped col, DATE + float must remain untouched
        untouched = [
            ("SELECT CAST('2020-01-01' AS DATE) + CAST('23:59:59' AS TIME)", "mysql"),
            ("SELECT CAST('2020-01-01' AS DATE) + CAST('23:59:59' AS TIME)", "presto"),
            ("SELECT CAST('2024-01-15 12:00:00' AS TIMESTAMP) + 5", "mysql"),
            ("SELECT CAST('2024-01-15 12:00:00' AS TIMESTAMP) + 5", "sqlite"),
            ("SELECT CAST('2024-01-15' AS DATE) + n", "mysql"),
            ("SELECT CAST('2024-01-15' AS DATE) + n", "presto"),
            ("SELECT CAST('2024-01-15' AS DATE) + n", "spark"),
            ("SELECT CAST('2024-01-15' AS DATE) + 0.5", "mysql"),
            ("SELECT CAST('2024-01-15' AS DATE) + 0.5", "sqlite"),
        ]
        for sql, target in untouched:
            with self.subTest(sql=sql, target=target):
                out = transpile(sql, read="postgres", write=target)[0]
                self.assertNotIn("DATE_ADD", out)
                self.assertNotIn("DATE_SUB", out)
                self.assertNotIn("DATEDIFF", out)
                self.assertNotIn("JULIANDAY", out)

        # copy=False non-mutation & idempotency across all four generator families
        for sql in (
            "SELECT DATE '2024-01-15' + 5",
            "SELECT 5 + DATE '2024-01-15'",
            "SELECT DATE '2024-01-15' - 5",
            "SELECT DATE '2024-02-01' - DATE '2024-01-31'",
            "SELECT DATE '2024-01-15' + 5 + 3",
        ):
            for target in ("sqlite", "mysql", "presto", "spark"):
                with self.subTest(sql=sql, target=target):
                    expr = parse_one(sql, read="postgres")
                    before_repr = repr(expr)
                    before_parents = [(id(n), id(n.parent)) for n in expr.walk()]
                    out1 = expr.sql(dialect=target, copy=False)
                    out2 = expr.sql(dialect=target, copy=False)
                    self.assertEqual(out1, out2)
                    self.assertEqual(repr(expr), before_repr)
                    self.assertEqual([(id(n), id(n.parent)) for n in expr.walk()], before_parents)

        # Malformed ASTs and wide 1,200-term +/- chains (no RecursionError, linear time)
        for target in ("sqlite", "mysql", "presto", "spark"):
            self.assertEqual(exp.Add().sql(target), "+")
            self.assertEqual(exp.Sub().sql(target), "-")
            self.assertEqual(
                exp.Add(this=exp.Paren(), expression=exp.Literal.number(1)).sql(target), "() + 1"
            )
            for chain_sql in (
                "SELECT " + " + ".join(["1"] * 1200),
                "SELECT " + " - ".join(["1"] * 1200),
                "SELECT " + " + ".join(["a"] * 1200),
            ):
                chain_ast = parse_one(chain_sql, read="postgres")
                self.assertEqual(chain_ast.sql(target), chain_sql)

    def test_chained_same_class_binary_does_not_drop_inner_rewrites(self):
        cases = [
            (
                "SELECT DATE '2024-02-01' - DATE '2024-01-31' - 5",
                "mysql",
                "SELECT DATEDIFF(CAST('2024-02-01' AS DATE), CAST('2024-01-31' AS DATE)) - 5",
            ),
            (
                "SELECT DATE '2024-02-01' - DATE '2024-01-31' - 5",
                "presto",
                "SELECT DATE_DIFF('DAY', CAST('2024-01-31' AS DATE), CAST('2024-02-01' AS DATE)) - 5",
            ),
            (
                "SELECT DATE '2024-01-15' + 1 - DATE '2024-01-10' - 2",
                "mysql",
                "SELECT DATEDIFF(DATE_ADD(CAST('2024-01-15' AS DATE), INTERVAL 1 DAY), CAST('2024-01-10' AS DATE)) - 2",
            ),
            (
                "SELECT DATE '2024-01-15' + 5 + INTERVAL '1' DAY",
                "mysql",
                "SELECT DATE_ADD(CAST('2024-01-15' AS DATE), INTERVAL 5 DAY) + INTERVAL '1' DAY",
            ),
            (
                "SELECT DATE '2024-01-15' - 5 - INTERVAL '1' DAY",
                "mysql",
                "SELECT DATE_SUB(CAST('2024-01-15' AS DATE), INTERVAL 5 DAY) - INTERVAL '1' DAY",
            ),
            (
                "SELECT DATE '2024-01-15' + 5 + INTERVAL '1' DAY",
                "presto",
                "SELECT DATE_ADD('DAY', 5, CAST('2024-01-15' AS DATE)) + INTERVAL '1' DAY",
            ),
            (
                "SELECT DATE '2024-01-15' + 5 + INTERVAL '1' DAY",
                "spark",
                "SELECT DATE_ADD(CAST('2024-01-15' AS DATE), 5) + INTERVAL '1' DAY",
            ),
            (
                "SELECT DATE '2024-01-15' + 5 + x",
                "sqlite",
                "SELECT DATE(DATE('2024-01-15'), '5 DAY') + x",
            ),
            (
                "SELECT DATE '2024-01-15' + 5 + x",
                "mysql",
                "SELECT DATE_ADD(CAST('2024-01-15' AS DATE), INTERVAL 5 DAY) + x",
            ),
            (
                "SELECT DATE '2024-01-15' + 5 + x",
                "presto",
                "SELECT DATE_ADD('DAY', 5, CAST('2024-01-15' AS DATE)) + x",
            ),
            (
                "SELECT DATE '2024-01-15' + 5 + x",
                "spark",
                "SELECT DATE_ADD(CAST('2024-01-15' AS DATE), 5) + x",
            ),
            (
                "SELECT DATE '2024-02-01' - DATE '2024-01-31' - x",
                "sqlite",
                "SELECT CAST((JULIANDAY(DATE('2024-02-01')) - JULIANDAY(DATE('2024-01-31'))) AS INTEGER) - x",
            ),
            (
                "SELECT DATE '2024-02-01' - DATE '2024-01-31' - x",
                "mysql",
                "SELECT DATEDIFF(CAST('2024-02-01' AS DATE), CAST('2024-01-31' AS DATE)) - x",
            ),
            (
                "SELECT DATE '2024-01-15' + INTERVAL '1' DAY + x",
                "sqlite",
                "SELECT DATE(DATE('2024-01-15'), '1 DAY') + x",
            ),
        ]
        for sql, target, expected in cases:
            with self.subTest(sql=sql, target=target):
                self.assertEqual(transpile(sql, read="postgres", write=target)[0], expected)


if __name__ == "__main__":
    unittest.main()
