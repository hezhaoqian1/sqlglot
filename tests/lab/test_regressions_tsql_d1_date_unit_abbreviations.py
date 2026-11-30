import datetime
import sqlite3
import unittest

import duckdb

import sqlglot
from sqlglot import exp


class TestRegressionsTSQLD1DateUnitAbbreviations(unittest.TestCase):
    def test_duckdb_live_tsql_dateadd_datediff_datepart_abbreviations(self):
        con = duckdb.connect()
        try:
            # y / dy / dayofyear / w / dw / weekday all mean DAY in T-SQL DATEADD
            for unit in ("y", "Y", "dy", "dayofyear", "w", "W", "dw", "weekday"):
                with self.subTest(dateadd_day_unit=unit):
                    duck_sql = sqlglot.transpile(
                        f"SELECT DATEADD({unit}, 1, CAST('2024-01-15' AS DATE))",
                        read="tsql",
                        write="duckdb",
                    )[0]
                    res = con.execute(duck_sql).fetchall()[0][0]
                    self.assertEqual(
                        res.date() if isinstance(res, datetime.datetime) else res,
                        datetime.date(2024, 1, 16),
                        f"sql: {duck_sql}",
                    )

            # Time unit abbreviations in DATEADD
            time_add_cases = [
                ("hh", 2, datetime.datetime(2024, 1, 15, 12, 20, 30)),
                ("HH", 2, datetime.datetime(2024, 1, 15, 12, 20, 30)),
                ("mi", 5, datetime.datetime(2024, 1, 15, 10, 25, 30)),
                ("n", 5, datetime.datetime(2024, 1, 15, 10, 25, 30)),
                ("ss", 15, datetime.datetime(2024, 1, 15, 10, 20, 45)),
                ("s", 15, datetime.datetime(2024, 1, 15, 10, 20, 45)),
                ("ms", 500, datetime.datetime(2024, 1, 15, 10, 20, 30, 500000)),
                ("mcs", 250, datetime.datetime(2024, 1, 15, 10, 20, 30, 250)),
                ("ns", 5000, datetime.datetime(2024, 1, 15, 10, 20, 30, 5)),
            ]
            for unit, amount, expected in time_add_cases:
                with self.subTest(dateadd_time_unit=unit):
                    duck_sql = sqlglot.transpile(
                        f"SELECT DATEADD({unit}, {amount}, CAST('2024-01-15 10:20:30' AS DATETIME2))",
                        read="tsql",
                        write="duckdb",
                    )[0]
                    self.assertEqual(con.execute(duck_sql).fetchall(), [(expected,)], duck_sql)

            # y / dy / dayofyear / w / dw / weekday all count DAY boundaries in T-SQL DATEDIFF
            for func in ("DATEDIFF", "DATEDIFF_BIG"):
                for unit in ("y", "Y", "dy", "dayofyear", "w", "W", "dw", "weekday"):
                    with self.subTest(func=func, datediff_day_unit=unit):
                        duck_sql = sqlglot.transpile(
                            f"SELECT {func}({unit}, '2024-01-01', '2024-01-10')",
                            read="tsql",
                            write="duckdb",
                        )[0]
                        self.assertEqual(con.execute(duck_sql).fetchall(), [(9,)], duck_sql)

            # Time unit abbreviations in DATEDIFF / DATEDIFF_BIG
            time_diff_cases = [
                ("hh", 2),
                ("HH", 2),
                ("mi", 150),
                ("n", 150),
                ("ss", 9045),
                ("s", 9045),
                ("ms", 9045000),
                ("mcs", 9045000000),
                ("ns", 9045000000000),
            ]
            for func in ("DATEDIFF", "DATEDIFF_BIG"):
                for unit, expected in time_diff_cases:
                    with self.subTest(func=func, datediff_time_unit=unit):
                        duck_sql = sqlglot.transpile(
                            f"SELECT {func}({unit}, '2024-01-15 10:00:00', '2024-01-15 12:30:45')",
                            read="tsql",
                            write="duckdb",
                        )[0]
                        self.assertEqual(con.execute(duck_sql).fetchall(), [(expected,)], duck_sql)

            # DATEPART(w, ...) is 1-based weekday (2024-01-17 is Wednesday -> 4), NOT week-of-year (3)
            for unit in ("w", "W"):
                with self.subTest(datepart_w=unit):
                    duck_sql = sqlglot.transpile(
                        f"SELECT DATEPART({unit}, CAST('2024-01-17' AS DATE))",
                        read="tsql",
                        write="duckdb",
                    )[0]
                    self.assertEqual(con.execute(duck_sql).fetchall(), [(4,)], duck_sql)
        finally:
            con.close()

    def test_sqlite_live_tsql_dateadd_and_datediff_abbreviations(self):
        con = sqlite3.connect(":memory:")
        try:
            for unit in ("y", "dy", "dayofyear", "w", "dw", "weekday"):
                with self.subTest(dateadd_day=unit):
                    sql = sqlglot.transpile(
                        f"SELECT DATEADD({unit}, 1, '2024-01-15')",
                        read="tsql",
                        write="sqlite",
                    )[0]
                    self.assertEqual(con.execute(sql).fetchall(), [("2024-01-16",)], sql)

            for unit, expected in (
                ("hh", "2024-01-15 12:20:30"),
                ("mi", "2024-01-15 10:22:30"),
                ("n", "2024-01-15 10:22:30"),
                ("ss", "2024-01-15 10:20:32"),
                ("s", "2024-01-15 10:20:32"),
            ):
                with self.subTest(dateadd_time=unit):
                    sql = sqlglot.transpile(
                        f"SELECT DATEADD({unit}, 2, CAST('2024-01-15 10:20:30' AS DATETIME))",
                        read="tsql",
                        write="sqlite",
                    )[0]
                    self.assertEqual(con.execute(sql).fetchall(), [(expected,)], sql)

            for unit in ("y", "dy", "dayofyear", "w", "dw", "weekday"):
                with self.subTest(datediff_day=unit):
                    sql = sqlglot.transpile(
                        f"SELECT DATEDIFF({unit}, '2024-01-01', '2024-01-10')",
                        read="tsql",
                        write="sqlite",
                    )[0]
                    self.assertEqual(con.execute(sql).fetchall(), [(9,)], sql)

            for unit, expected in (("hh", 2), ("mi", 150), ("n", 150), ("ss", 9045), ("s", 9045)):
                with self.subTest(datediff_time=unit):
                    sql = sqlglot.transpile(
                        f"SELECT DATEDIFF({unit}, '2024-01-15 10:00:00', '2024-01-15 12:30:45')",
                        read="tsql",
                        write="sqlite",
                    )[0]
                    self.assertEqual(con.execute(sql).fetchall(), [(expected,)], sql)
        finally:
            con.close()

    def test_tsql_and_fabric_cross_dialect_units_and_positive_controls(self):
        for dialect in ("tsql", "fabric"):
            with self.subTest(dialect=dialect):
                tree = sqlglot.parse_one("SELECT DATEPART(w, d)", read=dialect)
                self.assertIsInstance(tree.expressions[0], exp.DayOfWeek)
                self.assertEqual(tree.sql(dialect), "SELECT DATEPART(WEEKDAY, d)")
                self.assertEqual(tree.sql("duckdb"), "SELECT (DAYOFWEEK(d) + 1)")
                self.assertEqual(tree.sql("postgres"), "SELECT (EXTRACT(DOW FROM d) + 1)")
                self.assertEqual(tree.sql("bigquery"), "SELECT EXTRACT(DAYOFWEEK FROM d)")
                self.assertEqual(tree.sql("spark"), "SELECT DAYOFWEEK(d)")

        self.assertEqual(
            sqlglot.transpile("SELECT DATEADD(hh, 2, d)", read="tsql", write="postgres")[0],
            "SELECT d + INTERVAL '2 HOUR'",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT DATEADD(n, 5, d)", read="tsql", write="bigquery")[0],
            "SELECT DATE_ADD(d, INTERVAL 5 MINUTE)",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT DATEADD(mcs, 5, d)", read="tsql", write="snowflake")[0],
            "SELECT DATEADD(MICROSECOND, 5, d)",
        )

        # Positive controls: wk / ww / WEEK remain WEEK and yy / yyyy remain YEAR
        for unit in ("WEEK", "wk", "ww"):
            self.assertEqual(
                sqlglot.transpile(f"SELECT DATEPART({unit}, d)", read="tsql", write="tsql")[0],
                "SELECT DATEPART(WEEK, d)",
            )
            self.assertEqual(
                sqlglot.transpile(f"SELECT DATEADD({unit}, 1, d)", read="tsql", write="duckdb")[0],
                "SELECT d + INTERVAL 1 WEEK",
            )
        for unit in ("year", "yy", "yyyy"):
            self.assertEqual(
                sqlglot.transpile(f"SELECT DATEADD({unit}, 1, d)", read="tsql", write="duckdb")[0],
                "SELECT d + INTERVAL 1 YEAR",
            )


if __name__ == "__main__":
    unittest.main()
