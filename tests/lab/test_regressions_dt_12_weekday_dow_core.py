from __future__ import annotations

import unittest

import sqlglot
from sqlglot import exp
from sqlglot.dialects.dialect import build_dayofweek_iso_zero_based


class TestRegressionsDT12WeekdayDowBatches(unittest.TestCase):
    def test_b1_core_dayofweekiso_zero_based_and_extract_hooks(self) -> None:
        iso1 = exp.DayOfWeekIso(this=exp.column("d"))
        iso0 = build_dayofweek_iso_zero_based([exp.column("d")])
        self.assertIsInstance(iso0, exp.DayOfWeekIso)
        self.assertTrue(iso0.args.get("zero_based"))
        self.assertEqual(iso1.sql(), "DAYOFWEEK_ISO(d)")
        self.assertEqual(iso0.sql(), "(DAYOFWEEK_ISO(d) - 1)")

        # copy=False AST immutability
        before = repr(iso0)
        iso0.sql(copy=False)
        self.assertEqual(repr(iso0), before)

        # Malformed ASTs do not crash base Generator
        for node in (
            exp.DayOfWeekIso(),
            exp.DayOfWeekIso(zero_based=True),
            exp.Extract(this=exp.var("DOW"), zero_based_dow=True),
        ):
            self.assertIsInstance(node.sql(), str)

        # Base dialect preserves EXTRACT(DOW / ISODOW FROM d)
        self.assertEqual(
            sqlglot.transpile("SELECT EXTRACT(DOW FROM d)", read="postgres", write="")[0],
            "SELECT EXTRACT(DOW FROM d)",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT EXTRACT(ISODOW FROM d)", read="postgres", write="")[0],
            "SELECT EXTRACT(ISODOW FROM d)",
        )

    def test_b2_mysql_doris_starrocks_singlestore_weekday_and_iso(self) -> None:
        for src in ("mysql", "doris", "starrocks"):
            for target in ("mysql", "doris", "starrocks"):
                with self.subTest(src=src, target=target):
                    self.assertEqual(
                        sqlglot.transpile("SELECT WEEKDAY(d)", read=src, write=target)[0],
                        "SELECT WEEKDAY(d)",
                    )
            self.assertEqual(
                sqlglot.transpile("SELECT WEEKDAY(d)", read=src, write="singlestore")[0],
                "SELECT ((DAYOFWEEK(d) + 5) % 7)",
            )

        self.assertEqual(
            sqlglot.transpile("SELECT DAY_OF_WEEK_ISO(d)", read="starrocks", write="starrocks")[0],
            "SELECT DAY_OF_WEEK_ISO(d)",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT DAY_OF_WEEK_ISO(d)", read="starrocks", write="mysql")[0],
            "SELECT (WEEKDAY(d) + 1)",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT DAY_OF_WEEK_ISO(d)", read="starrocks", write="singlestore")[
                0
            ],
            "SELECT (((DAYOFWEEK(d) + 5) % 7) + 1)",
        )
        # Postgres EXTRACT(DOW/ISODOW) -> MySQL family
        self.assertEqual(
            sqlglot.transpile("SELECT EXTRACT(DOW FROM d)", read="postgres", write="mysql")[0],
            "SELECT (DAYOFWEEK(d) - 1)",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT EXTRACT(ISODOW FROM d)", read="postgres", write="mysql")[0],
            "SELECT (WEEKDAY(d) + 1)",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT EXTRACT(ISODOW FROM d)", read="postgres", write="starrocks")[
                0
            ],
            "SELECT DAY_OF_WEEK_ISO(d)",
        )

    def test_b3_hive_spark2_spark_databricks_weekday_and_iso(self) -> None:
        for src in ("spark2", "spark", "databricks"):
            for target in ("spark2", "spark", "databricks", "mysql"):
                with self.subTest(src=src, target=target):
                    self.assertEqual(
                        sqlglot.transpile("SELECT WEEKDAY(d)", read=src, write=target)[0],
                        "SELECT WEEKDAY(d)",
                    )
            self.assertEqual(
                sqlglot.transpile("SELECT WEEKDAY(d)", read=src, write="hive")[0],
                "SELECT ((DAYOFWEEK(TO_DATE(d)) + 5) % 7)",
            )

        self.assertEqual(
            sqlglot.transpile("SELECT EXTRACT(DOW FROM d)", read="postgres", write="spark")[0],
            "SELECT (DAYOFWEEK(d) - 1)",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT EXTRACT(DOW FROM d)", read="postgres", write="hive")[0],
            "SELECT (DAYOFWEEK(d) - 1)",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT EXTRACT(ISODOW FROM d)", read="postgres", write="spark")[0],
            "SELECT EXTRACT(DOW_ISO FROM d)",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT EXTRACT(ISODOW FROM d)", read="postgres", write="spark2")[0],
            "SELECT (((DAYOFWEEK(d) + 5) % 7) + 1)",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT EXTRACT(ISODOW FROM d)", read="postgres", write="hive")[0],
            "SELECT (((DAYOFWEEK(d) + 5) % 7) + 1)",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT EXTRACT(DAYOFWEEKISO FROM d)", read="snowflake", write="spark"
            )[0],
            "SELECT EXTRACT(DOW_ISO FROM d)",
        )


if __name__ == "__main__":
    unittest.main()
