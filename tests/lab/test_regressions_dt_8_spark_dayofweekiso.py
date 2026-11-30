import datetime
import sqlite3
import unittest

import duckdb

from sqlglot import ErrorLevel, exp, parse_one


class TestDT8SparkDayOfWeekIso(unittest.TestCase):
    def test_spark_dayofweekiso_all_weekdays_live_and_roundtrip(self):
        dates = [
            "2012-08-08",  # Wednesday (exact date in tests/dialects/test_presto.py:456)
            "2024-01-01",  # Monday
            "2024-01-02",  # Tuesday
            "2024-01-03",  # Wednesday
            "2024-01-04",  # Thursday
            "2024-01-05",  # Friday
            "2024-01-06",  # Saturday
            "2024-01-07",  # Sunday
        ]
        dcon = duckdb.connect()
        scon = sqlite3.connect(":memory:")
        try:
            for ds in dates:
                expected_iso = datetime.date.fromisoformat(ds).isoweekday()
                src = parse_one(f"SELECT DAY_OF_WEEK(CAST('{ds}' AS DATE))", read="presto")
                for target in ("spark2", "spark", "databricks"):
                    with self.subTest(ds=ds, target=target):
                        spark_sql = src.copy().sql(target, unsupported_level=ErrorLevel.RAISE)
                        self.assertEqual(
                            spark_sql,
                            f"SELECT (((DAYOFWEEK(CAST('{ds}' AS DATE)) + 5) % 7) + 1)",
                        )
                        # Round-trip Spark -> DuckDB live execution (Spark DAYOFWEEK is Sun=1..Sat=7)
                        rt_duck = parse_one(spark_sql, read=target).sql(
                            "duckdb", unsupported_level=ErrorLevel.RAISE
                        )
                        self.assertEqual(
                            dcon.execute(rt_duck).fetchone(),
                            (expected_iso,),
                            msg=f"spark={spark_sql} rt_duck={rt_duck}",
                        )
                        # Cross-verify the Spark arithmetic directly in live SQLite 3.53.1
                        sqlite_dow = scon.execute(
                            f"SELECT CAST(STRFTIME('%w', '{ds}') AS INTEGER) + 1"
                        ).fetchone()[0]
                        self.assertEqual(
                            scon.execute(f"SELECT ((({sqlite_dow} + 5) % 7) + 1)").fetchone(),
                            (expected_iso,),
                        )

            # Precedence preservation: DAY_OF_WEEK(d) * 2
            mul_src = parse_one("SELECT DAY_OF_WEEK(DATE '2012-08-08') * 2", read="presto")
            mul_spark = mul_src.copy().sql("spark", unsupported_level=ErrorLevel.RAISE)
            self.assertEqual(
                mul_spark,
                "SELECT (((DAYOFWEEK(CAST('2012-08-08' AS DATE)) + 5) % 7) + 1) * 2",
            )
            rt_mul = parse_one(mul_spark, read="spark").sql(
                "duckdb", unsupported_level=ErrorLevel.RAISE
            )
            self.assertEqual(dcon.execute(rt_mul).fetchone(), (6,), msg=rt_mul)

            # NULL input returns NULL
            null_spark = parse_one("SELECT DAY_OF_WEEK(CAST(NULL AS DATE))", read="presto").sql(
                "spark", unsupported_level=ErrorLevel.RAISE
            )
            rt_null = parse_one(null_spark, read="spark").sql(
                "duckdb", unsupported_level=ErrorLevel.RAISE
            )
            self.assertEqual(dcon.execute(rt_null).fetchone(), (None,))
        finally:
            dcon.close()
            scon.close()

        # Malformed 0-arg and copy=False AST immutability
        for target in ("spark2", "spark", "databricks"):
            self.assertIsInstance(exp.select(exp.DayOfWeekIso()).sql(target), str)
            t = parse_one("SELECT DAY_OF_WEEK(d)", read="presto")
            before = repr(t)
            first = t.sql(target, copy=False)
            second = t.sql(target, copy=False)
            self.assertEqual(first, second)
            self.assertEqual(repr(t), before)


if __name__ == "__main__":
    unittest.main()
