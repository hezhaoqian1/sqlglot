import datetime
import sqlite3
import unittest

import duckdb

from sqlglot import ErrorLevel, exp, parse_one


class TestDT9SingleStoreDayOfWeekIso(unittest.TestCase):
    def test_singlestore_dayofweekiso_all_weekdays_live_and_roundtrip(self):
        dates = [
            "2014-04-18",  # Friday (exact date in tests/dialects/test_singlestore.py:323)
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
                src = parse_one(f"SELECT DAYOFWEEK_ISO('{ds}')")
                with self.subTest(ds=ds):
                    ss_sql = src.copy().sql("singlestore", unsupported_level=ErrorLevel.RAISE)
                    self.assertEqual(ss_sql, f"SELECT (((DAYOFWEEK('{ds}') + 5) % 7) + 1)")

                    # Round-trip SingleStore -> DuckDB live execution
                    rt_duck = parse_one(ss_sql, read="singlestore").sql(
                        "duckdb", unsupported_level=ErrorLevel.RAISE
                    )
                    self.assertEqual(
                        dcon.execute(rt_duck).fetchone(),
                        (expected_iso,),
                        msg=f"ss={ss_sql} rt_duck={rt_duck}",
                    )

                    # Cross-verify in live SQLite 3.53.1 (Sun=1..Sat=7)
                    sqlite_dow = scon.execute(
                        f"SELECT CAST(STRFTIME('%w', '{ds}') AS INTEGER) + 1"
                    ).fetchone()[0]
                    self.assertEqual(
                        scon.execute(f"SELECT ((({sqlite_dow} + 5) % 7) + 1)").fetchone(),
                        (expected_iso,),
                    )

            # Precedence preservation: DAYOFWEEK_ISO(d) * 2
            mul_ss = parse_one("SELECT DAYOFWEEK_ISO('2014-04-18') * 2").sql(
                "singlestore", unsupported_level=ErrorLevel.RAISE
            )
            self.assertEqual(mul_ss, "SELECT (((DAYOFWEEK('2014-04-18') + 5) % 7) + 1) * 2")
            rt_mul = parse_one(mul_ss, read="singlestore").sql(
                "duckdb", unsupported_level=ErrorLevel.RAISE
            )
            self.assertEqual(dcon.execute(rt_mul).fetchone(), (10,), msg=rt_mul)

            # NULL input returns NULL
            null_ss = parse_one("SELECT DAYOFWEEK_ISO(CAST(NULL AS DATE))").sql(
                "singlestore", unsupported_level=ErrorLevel.RAISE
            )
            rt_null = parse_one(null_ss, read="singlestore").sql(
                "duckdb", unsupported_level=ErrorLevel.RAISE
            )
            self.assertEqual(dcon.execute(rt_null).fetchone(), (None,))
        finally:
            dcon.close()
            scon.close()

        # Malformed 0-arg and copy=False AST immutability
        self.assertIsInstance(exp.select(exp.DayOfWeekIso()).sql("singlestore"), str)
        t = parse_one("SELECT DAYOFWEEK_ISO(d)")
        before = repr(t)
        first = t.sql("singlestore", copy=False)
        second = t.sql("singlestore", copy=False)
        self.assertEqual(first, second)
        self.assertEqual(repr(t), before)


if __name__ == "__main__":
    unittest.main()
