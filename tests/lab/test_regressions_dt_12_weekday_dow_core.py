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

    def test_b4_duckdb_date_part_and_isodow_live(self) -> None:
        import duckdb

        # DATE_PART('dow'/'weekday'/'isodow') & zero_based DayOfWeekIso in DuckDB
        self.assertEqual(
            sqlglot.transpile("SELECT DATE_PART('dow', d)", read="duckdb", write="mysql")[0],
            "SELECT (DAYOFWEEK(d) - 1)",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT DATE_PART('isodow', d)", read="duckdb", write="mysql")[0],
            "SELECT (WEEKDAY(d) + 1)",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT WEEKDAY(d)", read="mysql", write="duckdb")[0],
            "SELECT (ISODOW(CAST(d AS DATE)) - 1)",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT EXTRACT(DOW_ISO FROM d)", read="spark", write="duckdb")[0],
            "SELECT EXTRACT(ISODOW FROM d)",
        )
        # Array DATE_PART remains untouched
        self.assertEqual(
            sqlglot.transpile(
                "SELECT MAKE_DATE(DATE_PART(['year', 'month', 'day'], CURRENT_DATE))",
                read="duckdb",
                write="duckdb",
            )[0],
            "SELECT MAKE_DATE(DATE_PART(['year', 'month', 'day'], CURRENT_DATE))",
        )
        # Live 7-day DuckDB verification for MySQL/Spark WEEKDAY -> DuckDB (Mon=0..Sun=6)
        con = duckdb.connect()
        try:
            for idx, day in enumerate(
                (
                    "2024-01-01",
                    "2024-01-02",
                    "2024-01-03",
                    "2024-01-04",
                    "2024-01-05",
                    "2024-01-06",
                    "2024-01-07",
                )
            ):
                for src in ("mysql", "spark"):
                    q = sqlglot.transpile(f"SELECT WEEKDAY('{day}')", read=src, write="duckdb")[0]
                    self.assertEqual(con.execute(q).fetchone()[0], idx, q)
        finally:
            con.close()

    def test_b5_snowflake_extract_dow_and_dayofweekiso(self) -> None:
        self.assertEqual(
            sqlglot.transpile("SELECT EXTRACT(DOW FROM d)", read="snowflake", write="spark")[0],
            "SELECT (DAYOFWEEK(d) - 1)",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT DATE_PART(DAYOFWEEK, d)", read="snowflake", write="mysql")[0],
            "SELECT (DAYOFWEEK(d) - 1)",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT WEEKDAY(d)", read="spark", write="snowflake")[0],
            "SELECT (DAYOFWEEKISO(TO_DATE(d)) - 1)",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT EXTRACT(ISODOW FROM d)", read="postgres", write="snowflake")[
                0
            ],
            "SELECT DATE_PART(DAYOFWEEKISO, d)",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT EXTRACT(DOW_ISO FROM d)", read="spark", write="snowflake")[0],
            "SELECT DATE_PART(DAYOFWEEKISO, d)",
        )

    def test_b6_postgres_and_redshift_dow_and_isodow(self) -> None:
        # Postgres native EXTRACT(ISODOW) & DOW normalization for Snowflake/Redshift synonyms
        self.assertEqual(
            sqlglot.transpile("SELECT ISODOW(d)", read="duckdb", write="postgres")[0],
            "SELECT EXTRACT(ISODOW FROM d)",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT WEEKDAY(d)", read="mysql", write="postgres")[0],
            "SELECT (EXTRACT(ISODOW FROM CAST(d AS DATE)) - 1)",
        )
        for src, sql, expected in (
            ("snowflake", "SELECT EXTRACT(DAYOFWEEK FROM d)", "SELECT EXTRACT(DOW FROM d)"),
            ("snowflake", "SELECT DATE_PART(DOW, d)", "SELECT EXTRACT(DOW FROM d)"),
            ("redshift", "SELECT EXTRACT(DW FROM d)", "SELECT EXTRACT(DOW FROM d)"),
            ("redshift", "SELECT EXTRACT(WEEKDAY FROM d)", "SELECT EXTRACT(DOW FROM d)"),
            ("redshift", "SELECT DATE_PART('weekday', d)", "SELECT DATE_PART('dow', d)"),
            ("redshift", "SELECT DATE_PART(dw, d)", "SELECT DATE_PART('dow', d)"),
        ):
            with self.subTest(pg_src=src, sql=sql):
                self.assertEqual(sqlglot.transpile(sql, read=src, write="postgres")[0], expected)

        # Redshift lacks ISODOW -> emulates ISO day-of-week via 0-based DOW
        rs_iso1 = "SELECT (((CAST(EXTRACT(DOW FROM d) AS INTEGER) + 6) % 7) + 1)"
        for src, sql in (
            ("duckdb", "SELECT ISODOW(d)"),
            ("postgres", "SELECT EXTRACT(ISODOW FROM d)"),
            ("postgres", "SELECT DATE_PART('isodow', d)"),
            ("snowflake", "SELECT EXTRACT(DAYOFWEEKISO FROM d)"),
            ("spark", "SELECT EXTRACT(DOW_ISO FROM d)"),
        ):
            with self.subTest(rs_src=src, sql=sql):
                self.assertEqual(sqlglot.transpile(sql, read=src, write="redshift")[0], rs_iso1)
        self.assertEqual(
            sqlglot.transpile("SELECT DATE_PART(weekday, d)", read="redshift", write="spark")[0],
            "SELECT (DAYOFWEEK(d) - 1)",
        )

    def test_b7_presto_trino_and_clickhouse_dow_modes(self) -> None:
        # Presto/Trino EXTRACT(DOW|DAY_OF_WEEK) is ISO 1..7, not 0-based Sun=0..Sat=6
        for src in ("presto", "trino"):
            for part in ("DOW", "DAY_OF_WEEK"):
                self.assertEqual(
                    sqlglot.transpile(f"SELECT EXTRACT({part} FROM d)", read=src, write="duckdb")[
                        0
                    ],
                    "SELECT ISODOW(d)",
                )
        self.assertEqual(
            sqlglot.transpile("SELECT EXTRACT(DOW FROM d)", read="postgres", write="presto")[0],
            "SELECT (DAY_OF_WEEK(d) % 7)",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT EXTRACT(ISODOW FROM d)", read="postgres", write="presto")[0],
            "SELECT DAY_OF_WEEK(d)",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT toDayOfWeek(d, 1)", read="clickhouse", write="presto")[0],
            "SELECT (DAY_OF_WEEK(d) - 1)",
        )

        # ClickHouse modes 1/2/3 + preserving mode 0 and 3-arg tz as Anonymous
        self.assertEqual(
            sqlglot.transpile("SELECT toDayOfWeek(d, 1)", read="clickhouse", write="clickhouse")[0],
            "SELECT toDayOfWeek(d, 1)",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT toDayOfWeek(d, 1)", read="clickhouse", write="mysql")[0],
            "SELECT WEEKDAY(d)",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT toDayOfWeek(d, 2)", read="clickhouse", write="duckdb")[0],
            "SELECT DAYOFWEEK(d)",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT toDayOfWeek(d, 3)", read="clickhouse", write="mysql")[0],
            "SELECT DAYOFWEEK(d)",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT toDayOfWeek(d, 0)", read="clickhouse", write="clickhouse")[0],
            "SELECT toDayOfWeek(d, 0)",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT toDayOfWeek(d, 1, 'UTC')", read="clickhouse", write="clickhouse"
            )[0],
            "SELECT toDayOfWeek(d, 1, 'UTC')",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT EXTRACT(DOW FROM d)", read="postgres", write="clickhouse")[0],
            "SELECT toDayOfWeek(d, 2)",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT EXTRACT(ISODOW FROM d)", read="postgres", write="clickhouse")[
                0
            ],
            "SELECT toDayOfWeek(d)",
        )


if __name__ == "__main__":
    unittest.main()
