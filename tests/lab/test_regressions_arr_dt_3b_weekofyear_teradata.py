import sqlite3
import unittest

import sqlglot
from sqlglot import exp


class TestArrDt3bWeekOfYearTeradata(unittest.TestCase):
    def setUp(self) -> None:
        self.sqlite = sqlite3.connect(":memory:")

    def tearDown(self) -> None:
        self.sqlite.close()

    def test_weekofyear_postgres_family(self) -> None:
        for target in ("postgres", "redshift", "materialize", "risingwave"):
            with self.subTest(target=target):
                self.assertEqual(
                    sqlglot.transpile("SELECT WEEKOFYEAR(d) FROM t", read="duckdb", write=target)[
                        0
                    ],
                    "SELECT EXTRACT(WEEK FROM d) FROM t",
                )
                self.assertEqual(
                    sqlglot.transpile("SELECT WEEKISO(d) FROM t", read="snowflake", write=target)[
                        0
                    ],
                    "SELECT EXTRACT(WEEK FROM d) FROM t",
                )
                self.assertEqual(exp.WeekOfYear().sql(target), "WEEK_OF_YEAR()")

    def test_weekofyear_tsql_family(self) -> None:
        for target in ("tsql", "fabric"):
            with self.subTest(target=target):
                self.assertEqual(
                    sqlglot.transpile("SELECT WEEKOFYEAR(d) FROM t", read="duckdb", write=target)[
                        0
                    ],
                    "SELECT DATEPART(ISO_WEEK, d) FROM t",
                )
                self.assertEqual(
                    sqlglot.transpile("SELECT WEEK(d) FROM t", read="presto", write=target)[0],
                    "SELECT DATEPART(ISO_WEEK, d) FROM t",
                )
                self.assertEqual(exp.WeekOfYear().sql(target), "WEEK_OF_YEAR()")

    def test_weekofyear_sqlite_live_modern_and_legacy(self) -> None:
        expected = {
            "2020-12-31": 53,
            "2021-01-01": 53,
            "2022-01-01": 52,
            "2023-01-01": 52,
            "2023-01-02": 1,
            "2024-01-01": 1,
            "2024-12-30": 1,
            "2024-12-31": 1,
        }
        for target in ("sqlite", "sqlite, version=3.45"):
            for dt, iso_week in expected.items():
                with self.subTest(target=target, dt=dt):
                    out = sqlglot.transpile(
                        f"SELECT WEEKOFYEAR(DATE '{dt}')", read="duckdb", write=target
                    )[0]
                    self.assertEqual(self.sqlite.execute(out).fetchall(), [(iso_week,)])

            # Precedence under arithmetic (* 2) and NULL propagation
            with self.subTest(target=target, case="precedence_and_null"):
                mul_sql = sqlglot.transpile(
                    "SELECT WEEKOFYEAR(DATE '2023-01-01') * 2", read="duckdb", write=target
                )[0]
                self.assertEqual(self.sqlite.execute(mul_sql).fetchall(), [(104,)])

                null_sql = sqlglot.transpile(
                    "SELECT WEEKOFYEAR(NULL)", read="duckdb", write=target
                )[0]
                self.assertEqual(self.sqlite.execute(null_sql).fetchall(), [(None,)])

                self.assertEqual(exp.WeekOfYear().sql(target), "WEEK_OF_YEAR()")

    def test_weekofyear_oracle(self) -> None:
        self.assertEqual(
            sqlglot.transpile("SELECT WEEKOFYEAR(d) FROM t", read="duckdb", write="oracle")[0],
            "SELECT TO_NUMBER(TO_CHAR(d, 'IW')) FROM t",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT WEEK(d) FROM t", read="presto", write="oracle")[0],
            "SELECT TO_NUMBER(TO_CHAR(d, 'IW')) FROM t",
        )
        self.assertEqual(exp.WeekOfYear().sql("oracle"), "WEEK_OF_YEAR()")

    def test_teradata_window_and_weekofyear_copy_false_immutability(self) -> None:
        # Teradata strips default ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING
        # without mutating the AST under copy=False.
        sql = (
            "SELECT SUM(x) OVER (ORDER BY y ROWS BETWEEN UNBOUNDED PRECEDING AND "
            "UNBOUNDED FOLLOWING) FROM t"
        )
        tree = sqlglot.parse_one(sql, read="teradata")
        win = tree.find(exp.Window)
        assert win is not None
        orig_spec = win.args.get("spec")
        assert orig_spec is not None

        self.assertEqual(tree.sql("teradata", copy=False), "SELECT SUM(x) OVER (ORDER BY y) FROM t")
        self.assertIs(win.args.get("spec"), orig_spec)
        self.assertIs(orig_spec.parent, win)
        # Subsequent generation to Postgres must still include the original window frame!
        self.assertEqual(
            tree.sql("postgres", copy=False),
            "SELECT SUM(x) OVER (ORDER BY y NULLS FIRST ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING) FROM t",
        )

        # WeekOfYear copy=False immutability across all updated generators
        woy_tree = sqlglot.parse_one("SELECT WEEKOFYEAR(d) FROM t", read="duckdb")
        woy = woy_tree.find(exp.WeekOfYear)
        assert woy is not None
        orig_this = woy.this
        for target in ("postgres", "tsql", "sqlite", "sqlite, version=3.45", "oracle"):
            with self.subTest(target=target):
                first = woy_tree.sql(target, copy=False)
                second = woy_tree.sql(target, copy=False)
                self.assertEqual(first, second)
                self.assertIs(orig_this.parent, woy)


if __name__ == "__main__":
    unittest.main()
