import unittest

import duckdb

import sqlglot
from sqlglot import ErrorLevel, exp
from sqlglot.optimizer.annotate_types import annotate_types


class TestRegressionsParserW43TSQLDatepartWeekday(unittest.TestCase):
    def test_tsql_datepart_weekday_and_dw_parse_as_dayofweek(self):
        for dialect in ("tsql", "fabric"):
            for sql in (
                "SELECT DATEPART(WEEKDAY, d)",
                "SELECT DATEPART(dw, d)",
                "SELECT DATEPART(DW, d)",
                'SELECT DATEPART("dw", d)',
                "SELECT DATEPART([weekday], d)",
            ):
                with self.subTest(dialect=dialect, sql=sql):
                    tree = sqlglot.parse_one(sql, read=dialect)
                    dow = tree.expressions[0]
                    self.assertIsInstance(dow, exp.DayOfWeek)
                    self.assertFalse(dow.args.get("zero_based"))
                    self.assertEqual(tree.sql(dialect), "SELECT DATEPART(WEEKDAY, d)")
                    annotated = annotate_types(tree, dialect=dialect)
                    self.assertTrue(annotated.expressions[0].is_type(exp.DType.INT))

    def test_tsql_datepart_weekday_transpiles_with_one_based_sunday_semantics(self):
        for src in (
            "SELECT DATEPART(WEEKDAY, d)",
            "SELECT DATEPART(dw, d)",
        ):
            with self.subTest(src=src):
                tree = sqlglot.parse_one(src, read="tsql")
                self.assertEqual(tree.sql("tsql"), "SELECT DATEPART(WEEKDAY, d)")
                self.assertEqual(tree.sql("fabric"), "SELECT DATEPART(WEEKDAY, d)")
                self.assertEqual(tree.sql("duckdb"), "SELECT (DAYOFWEEK(d) + 1)")
                self.assertEqual(tree.sql("postgres"), "SELECT (EXTRACT(DOW FROM d) + 1)")
                self.assertEqual(tree.sql("redshift"), "SELECT (EXTRACT(DOW FROM d) + 1)")
                self.assertEqual(tree.sql("bigquery"), "SELECT EXTRACT(DAYOFWEEK FROM d)")
                self.assertEqual(tree.sql("snowflake"), "SELECT (DAYOFWEEK(d) + 1)")
                self.assertEqual(tree.sql("spark"), "SELECT DAYOFWEEK(d)")
                self.assertEqual(tree.sql("databricks"), "SELECT DAYOFWEEK(d)")
                self.assertEqual(tree.sql("mysql"), "SELECT DAYOFWEEK(d)")
                self.assertEqual(tree.sql("presto"), "SELECT ((DAY_OF_WEEK(d) % 7) + 1)")
                self.assertEqual(tree.sql("trino"), "SELECT ((DAY_OF_WEEK(d) % 7) + 1)")
                self.assertEqual(tree.sql("clickhouse"), "SELECT toDayOfWeek(d, 3)")

        # Precedence and comments are preserved when adjusted in target dialects
        mul_sql = sqlglot.transpile(
            "SELECT 2 * DATEPART(WEEKDAY /* part */, d) /* outer */",
            read="tsql",
            write="duckdb",
        )[0]
        self.assertEqual(mul_sql, "SELECT 2 * (DAYOFWEEK(d) + 1) /* part */ /* outer */")

        # Malformed DATEPART(WEEKDAY) with missing second arg does not crash under IGNORE
        malformed = sqlglot.parse_one(
            "SELECT DATEPART(WEEKDAY)", read="tsql", error_level=ErrorLevel.IGNORE
        )
        self.assertIsInstance(malformed.expressions[0], exp.Extract)

    def test_duckdb_live_tsql_datepart_weekday_matches_sunday_1_to_saturday_7(self):
        con = duckdb.connect()
        try:
            # 2024-01-07 is Sunday (T-SQL default DATEFIRST 7 -> 1) through 2024-01-13 Saturday (-> 7)
            expected_days = [
                ("2024-01-07", 1),
                ("2024-01-08", 2),
                ("2024-01-09", 3),
                ("2024-01-10", 4),
                ("2024-01-11", 5),
                ("2024-01-12", 6),
                ("2024-01-13", 7),
            ]
            for date_str, expected in expected_days:
                for part in ("WEEKDAY", "dw"):
                    tsql = f"SELECT DATEPART({part}, CAST('{date_str}' AS DATE))"
                    duck_sql = sqlglot.transpile(tsql, read="tsql", write="duckdb")[0]
                    with self.subTest(date=date_str, part=part):
                        self.assertEqual(
                            con.execute(duck_sql).fetchall(),
                            [(expected,)],
                            f"sql: {duck_sql}",
                        )

            # DuckDB -> T-SQL -> DuckDB round-trip preserves DuckDB's 0-based Sunday=0..Saturday=6
            for date_str, one_based in expected_days:
                duck_orig = f"SELECT DAYOFWEEK(CAST('{date_str}' AS DATE))"
                tsql_mid = sqlglot.transpile(duck_orig, read="duckdb", write="tsql")[0]
                duck_rt = sqlglot.transpile(tsql_mid, read="tsql", write="duckdb")[0]
                with self.subTest(roundtrip=date_str):
                    self.assertEqual(
                        con.execute(duck_rt).fetchall(),
                        [(one_based - 1,)],
                        f"tsql={tsql_mid} -> duck={duck_rt}",
                    )
        finally:
            con.close()


if __name__ == "__main__":
    unittest.main()
