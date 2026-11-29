import datetime
import unittest

import duckdb

import sqlglot
from sqlglot.errors import ErrorLevel, ParseError


class TestRegressionsParserAud412bTsqlDateAnchors(unittest.TestCase):
    def test_dateadd_integer_anchor_transpilation_and_duckdb(self):
        con = duckdb.connect()
        try:
            cases = [
                (
                    "SELECT DATEADD(DAY, 5, 0)",
                    "SELECT DATEADD(DAY, 5, CAST('1900-01-01' AS DATETIME2))",
                    "SELECT CAST('1900-01-01' AS TIMESTAMP) + INTERVAL 5 DAY",
                    "SELECT CAST('1900-01-01' AS TIMESTAMP) + INTERVAL '5 DAY'",
                    datetime.datetime(1900, 1, 6, 0, 0),
                ),
                (
                    "SELECT DATEADD(DAY, 5, -1)",
                    "SELECT DATEADD(DAY, 5, CAST('1899-12-31' AS DATETIME2))",
                    "SELECT CAST('1899-12-31' AS TIMESTAMP) + INTERVAL 5 DAY",
                    "SELECT CAST('1899-12-31' AS TIMESTAMP) + INTERVAL '5 DAY'",
                    datetime.datetime(1900, 1, 5, 0, 0),
                ),
                (
                    "SELECT DATEADD(DAY, 5, (0))",
                    "SELECT DATEADD(DAY, 5, CAST('1900-01-01' AS DATETIME2))",
                    "SELECT CAST('1900-01-01' AS TIMESTAMP) + INTERVAL 5 DAY",
                    "SELECT CAST('1900-01-01' AS TIMESTAMP) + INTERVAL '5 DAY'",
                    datetime.datetime(1900, 1, 6, 0, 0),
                ),
                (
                    "SELECT DATEADD(DAY, 5, -(1))",
                    "SELECT DATEADD(DAY, 5, CAST('1899-12-31' AS DATETIME2))",
                    "SELECT CAST('1899-12-31' AS TIMESTAMP) + INTERVAL 5 DAY",
                    "SELECT CAST('1899-12-31' AS TIMESTAMP) + INTERVAL '5 DAY'",
                    datetime.datetime(1900, 1, 5, 0, 0),
                ),
                (
                    "SELECT DATEADD(HOUR, 5, 0)",
                    "SELECT DATEADD(HOUR, 5, CAST('1900-01-01' AS DATETIME2))",
                    "SELECT CAST('1900-01-01' AS TIMESTAMP) + INTERVAL 5 HOUR",
                    "SELECT CAST('1900-01-01' AS TIMESTAMP) + INTERVAL '5 HOUR'",
                    datetime.datetime(1900, 1, 1, 5, 0),
                ),
            ]
            for sql, exp_tsql, exp_duck, exp_pg, expected_val in cases:
                with self.subTest(sql=sql):
                    self.assertEqual(sqlglot.transpile(sql, read="tsql", write="tsql")[0], exp_tsql)
                    duck_sql = sqlglot.transpile(sql, read="tsql", write="duckdb")[0]
                    self.assertEqual(duck_sql, exp_duck)
                    self.assertEqual(
                        sqlglot.transpile(sql, read="tsql", write="postgres")[0], exp_pg
                    )
                    self.assertEqual(con.execute(duck_sql).fetchall(), [(expected_val,)])
        finally:
            con.close()

    def test_dateadd_datediff_truncation_idioms_in_duckdb(self):
        con = duckdb.connect()
        try:
            cases = [
                (
                    "SELECT DATEADD(MONTH, DATEDIFF(MONTH, 0, CAST('2024-03-15' AS DATE)), 0)",
                    datetime.datetime(2024, 3, 1, 0, 0),
                ),
                (
                    "SELECT DATEADD(YEAR, DATEDIFF(YEAR, 0, CAST('2024-03-15' AS DATE)), 0)",
                    datetime.datetime(2024, 1, 1, 0, 0),
                ),
                (
                    "SELECT DATEADD(DAY, DATEDIFF(DAY, 0, CAST('2024-03-15 14:30:00' AS DATETIME2)), 0)",
                    datetime.datetime(2024, 3, 15, 0, 0),
                ),
            ]
            for sql, expected_val in cases:
                with self.subTest(sql=sql):
                    duck_sql = sqlglot.transpile(sql, read="tsql", write="duckdb")[0]
                    self.assertEqual(con.execute(duck_sql).fetchall(), [(expected_val,)])
        finally:
            con.close()

    def test_datediff_integer_end_date_and_both_integer_anchors(self):
        con = duckdb.connect()
        try:
            for fnc in ("DATEDIFF", "DATEDIFF_BIG"):
                cases = [
                    (f"SELECT {fnc}(DAY, CAST('2024-03-15' AS DATE), 0)", -45364),
                    (f"SELECT {fnc}(DAY, 0, 5)", 5),
                    (f"SELECT {fnc}(DAY, -1, 1)", 2),
                    (f"SELECT {fnc}(DAY, (0), (5))", 5),
                    (f"SELECT {fnc}(DAY, -(1), -(-1))", 2),
                ]
                for sql, expected_val in cases:
                    with self.subTest(sql=sql):
                        duck_sql = sqlglot.transpile(sql, read="tsql", write="duckdb")[0]
                        self.assertEqual(con.execute(duck_sql).fetchall(), [(expected_val,)])
                        tsql_out = sqlglot.transpile(sql, read="tsql", write="tsql")[0]
                        self.assertNotIn("CAST(0 AS", tsql_out)
                        self.assertNotIn("CAST(5 AS", tsql_out)
        finally:
            con.close()

    def test_fabric_inherits_integer_date_anchors(self):
        self.assertEqual(
            sqlglot.transpile("SELECT DATEADD(DAY, 5, 0)", read="fabric", write="duckdb")[0],
            "SELECT CAST('1900-01-01' AS TIMESTAMP) + INTERVAL 5 DAY",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT DATEDIFF(DAY, '2021-01-01', 0)", read="fabric", write="duckdb"
            )[0],
            "SELECT DATE_DIFF('DAY', CAST('2021-01-01' AS TIMESTAMP), CAST('1900-01-01' AS TIMESTAMP))",
        )

    def test_non_anchor_float_overflow_and_short_args_preserved(self):
        # Number offset (arg 1) in DATEADD must remain numeric; string date must not gain casts
        self.assertEqual(
            sqlglot.transpile("SELECT DATEADD(DAY, 0, '2024-03-15')", read="tsql", write="tsql")[0],
            "SELECT DATEADD(DAY, 0, '2024-03-15')",
        )
        # Float and out-of-range integer anchors must not crash or wrap in invalid CAST(... AS DATETIME2)
        for sql in (
            "SELECT DATEADD(DAY, 5, 1.5)",
            "SELECT DATEADD(DAY, 5, -1.5)",
            "SELECT DATEADD(DAY, 5, 999999999999)",
            "SELECT DATEDIFF(HOUR, '2021-01-01', 1.5)",
            "SELECT DATEDIFF_BIG(HOUR, '2021-01-01', -1.5)",
            "SELECT DATEDIFF(DAY, '2021-01-01', 999999999999)",
            "SELECT DATEDIFF(DAY, 999999999999, 0)",
        ):
            with self.subTest(sql=sql):
                out = sqlglot.transpile(sql, read="tsql", write="tsql")[0]
                self.assertNotIn("CAST(1.5 AS", out)
                self.assertNotIn("CAST(-1.5 AS", out)
                self.assertNotIn("CAST(999999999999 AS", out)

        # Short/malformed calls do not raise unexpected errors
        sqlglot.parse_one("SELECT DATEADD(x, 1)", read="tsql")
        with self.assertRaises(ParseError):
            sqlglot.parse_one("SELECT DATEDIFF(DAY, 0)", read="tsql")
        sqlglot.parse_one("SELECT DATEDIFF(DAY, 0)", read="tsql", error_level=ErrorLevel.IGNORE)


if __name__ == "__main__":
    unittest.main()
