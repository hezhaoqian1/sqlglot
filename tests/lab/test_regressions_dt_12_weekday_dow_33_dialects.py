from __future__ import annotations

import sqlite3
import unittest

import duckdb

import sqlglot
from sqlglot import exp

# Full 7-day week: Monday 2024-01-01 through Sunday 2024-01-07
WEEK_DATES: list[tuple[str, int, int, int, int]] = [
    # (iso_date, iso_1_based, iso_0_based, sun_0_based, sun_1_based)
    ("2024-01-01", 1, 0, 1, 2),  # Mon
    ("2024-01-02", 2, 1, 2, 3),  # Tue
    ("2024-01-03", 3, 2, 3, 4),  # Wed
    ("2024-01-04", 4, 3, 4, 5),  # Thu
    ("2024-01-05", 5, 4, 5, 6),  # Fri
    ("2024-01-06", 6, 5, 6, 7),  # Sat
    ("2024-01-07", 7, 6, 0, 1),  # Sun
]


class TestRegressionsDT12WeekdayDow33Dialects(unittest.TestCase):
    def setUp(self) -> None:
        self.duck = duckdb.connect()
        self.sqlite = sqlite3.connect(":memory:")

    def tearDown(self) -> None:
        self.duck.close()
        self.sqlite.close()

    def _eval_duck(self, sql: str) -> object:
        return self.duck.execute(sql).fetchone()[0]

    def _eval_sqlite(self, sql: str) -> object:
        return self.sqlite.execute(sql).fetchone()[0]

    def test_weekday_iso_zero_based_all_7_days_live_duckdb_and_sqlite(self) -> None:
        # MySQL / Doris / StarRocks / Spark2 / Spark / Databricks WEEKDAY(d) is Mon=0..Sun=6.
        # Previously transpiled verbatim to DuckDB WEEKDAY(d) (Sun=0..Sat=6 -> 7/7 days WRONG!)
        # and crashed SQLite with `no such function: WEEKDAY`.
        for src in ("mysql", "doris", "starrocks", "spark2", "spark", "databricks"):
            for d, _iso1, iso0, _sun0, _sun1 in WEEK_DATES:
                sql = f"SELECT WEEKDAY('{d}')"
                with self.subTest(src=src, date=d):
                    duck_sql = sqlglot.transpile(sql, read=src, write="duckdb")[0]
                    sqlite_sql = sqlglot.transpile(sql, read=src, write="sqlite")[0]
                    self.assertEqual(self._eval_duck(duck_sql), iso0, duck_sql)
                    self.assertEqual(self._eval_sqlite(sqlite_sql), iso0, sqlite_sql)

        # ClickHouse toDayOfWeek(d, 1) is also Mon=0..Sun=6
        for d, _iso1, iso0, _sun0, _sun1 in WEEK_DATES:
            sql = f"SELECT toDayOfWeek(CAST('{d}' AS DATE), 1)"
            with self.subTest(src="clickhouse", date=d):
                duck_sql = sqlglot.transpile(sql, read="clickhouse", write="duckdb")[0]
                sqlite_sql = sqlglot.transpile(sql, read="clickhouse", write="sqlite")[0]
                self.assertEqual(self._eval_duck(duck_sql), iso0, duck_sql)
                self.assertEqual(self._eval_sqlite(sqlite_sql), iso0, sqlite_sql)

    def test_extract_dow_zero_based_and_presto_iso_all_7_days_live(self) -> None:
        # 1. Presto/Trino EXTRACT(DOW FROM d) & EXTRACT(DAY_OF_WEEK FROM d) are ISO Mon=1..Sun=7.
        # Previously transpiled to DuckDB EXTRACT(DOW FROM d) (Sun=0..Sat=6 -> 7/7 days WRONG!).
        for src in ("presto", "trino"):
            for part in ("DOW", "DAY_OF_WEEK"):
                for d, iso1, _iso0, _sun0, _sun1 in WEEK_DATES:
                    sql = f"SELECT EXTRACT({part} FROM DATE '{d}')"
                    with self.subTest(src=src, part=part, date=d):
                        duck_sql = sqlglot.transpile(sql, read=src, write="duckdb")[0]
                        sqlite_sql = sqlglot.transpile(sql, read=src, write="sqlite")[0]
                        self.assertEqual(self._eval_duck(duck_sql), iso1, duck_sql)
                        self.assertEqual(self._eval_sqlite(sqlite_sql), iso1, sqlite_sql)

        # 2. Postgres/Snowflake/Redshift/DuckDB EXTRACT(DOW)/DATE_PART('dow') are Sun=0..Sat=6.
        for src, tmpl in (
            ("postgres", "SELECT EXTRACT(DOW FROM DATE '{d}')"),
            ("postgres", "SELECT DATE_PART('dow', DATE '{d}')"),
            ("snowflake", "SELECT EXTRACT(DOW FROM DATE '{d}')"),
            ("snowflake", "SELECT DATE_PART(DAYOFWEEK, DATE '{d}')"),
            ("redshift", "SELECT DATE_PART(weekday, DATE '{d}')"),
            ("duckdb", "SELECT DATE_PART('dow', DATE '{d}')"),
            ("duckdb", "SELECT DATE_PART('weekday', DATE '{d}')"),
        ):
            for d, _iso1, _iso0, sun0, _sun1 in WEEK_DATES:
                sql = tmpl.format(d=d)
                with self.subTest(src=src, sql=sql):
                    duck_sql = sqlglot.transpile(sql, read=src, write="duckdb")[0]
                    sqlite_sql = sqlglot.transpile(sql, read=src, write="sqlite")[0]
                    self.assertEqual(self._eval_duck(duck_sql), sun0, duck_sql)
                    self.assertEqual(self._eval_sqlite(sqlite_sql), sun0, sqlite_sql)

        # 3. DuckDB DATE_PART('isodow', d) & StarRocks DAY_OF_WEEK_ISO(d) are ISO Mon=1..Sun=7.
        for src, tmpl in (
            ("duckdb", "SELECT DATE_PART('isodow', DATE '{d}')"),
            ("starrocks", "SELECT DAY_OF_WEEK_ISO('{d}')"),
            ("postgres", "SELECT EXTRACT(ISODOW FROM DATE '{d}')"),
        ):
            for d, iso1, _iso0, _sun0, _sun1 in WEEK_DATES:
                sql = tmpl.format(d=d)
                with self.subTest(src=src, sql=sql):
                    duck_sql = sqlglot.transpile(sql, read=src, write="duckdb")[0]
                    sqlite_sql = sqlglot.transpile(sql, read=src, write="sqlite")[0]
                    self.assertEqual(self._eval_duck(duck_sql), iso1, duck_sql)
                    self.assertEqual(self._eval_sqlite(sqlite_sql), iso1, sqlite_sql)

    def test_cross_dialect_transpilation_matrix_and_roundtrips(self) -> None:
        # WEEKDAY (Mon=0..Sun=6) across all major target dialects
        expected_weekday_targets = {
            "mysql": "SELECT WEEKDAY(d)",
            "doris": "SELECT WEEKDAY(d)",
            "starrocks": "SELECT WEEKDAY(d)",
            "spark2": "SELECT WEEKDAY(d)",
            "spark": "SELECT WEEKDAY(d)",
            "databricks": "SELECT WEEKDAY(d)",
            "duckdb": "SELECT (ISODOW(d) - 1)",
            "snowflake": "SELECT (DAYOFWEEKISO(d) - 1)",
            "presto": "SELECT (DAY_OF_WEEK(d) - 1)",
            "trino": "SELECT (DAY_OF_WEEK(d) - 1)",
            "postgres": "SELECT (EXTRACT(ISODOW FROM d) - 1)",
            "redshift": "SELECT ((CAST(EXTRACT(DOW FROM d) AS INTEGER) + 6) % 7)",
            "clickhouse": "SELECT toDayOfWeek(d, 1)",
            "bigquery": "SELECT MOD(EXTRACT(DAYOFWEEK FROM d) + 5, 7)",
            "sqlite": "SELECT ((CAST(STRFTIME('%w', d) AS INTEGER) + 6) % 7)",
            "tsql": "SELECT ((DATEPART(WEEKDAY, d) + 5) % 7)",
            "hive": "SELECT ((DAYOFWEEK(d) + 5) % 7)",
            "singlestore": "SELECT ((DAYOFWEEK(d) + 5) % 7)",
            "exasol": "SELECT (MOD((CAST(TO_CHAR(d, 'D') AS INTEGER) + 5), 7))",
            "teradata": "SELECT ((DAYOFWEEK(d) + 5) MOD 7)",
        }
        for target, expected in expected_weekday_targets.items():
            with self.subTest(src="clickhouse", target=target):
                self.assertEqual(
                    sqlglot.transpile("SELECT toDayOfWeek(d, 1)", read="clickhouse", write=target)[
                        0
                    ],
                    expected,
                )

        # Spark/MySQL WEEKDAY(d) preserves native WEEKDAY(d) across MySQL/Doris/StarRocks/Spark/Databricks
        # and casts to DATE when transpiling to typed dialects (matching DAYOFWEEK(d))
        for src in ("mysql", "spark"):
            for target in ("mysql", "doris", "starrocks", "spark2", "spark", "databricks"):
                with self.subTest(weekday_roundtrip_src=src, target=target):
                    self.assertEqual(
                        sqlglot.transpile("SELECT WEEKDAY(d)", read=src, write=target)[0],
                        "SELECT WEEKDAY(d)",
                    )
            self.assertEqual(
                sqlglot.transpile("SELECT WEEKDAY(d)", read=src, write="duckdb")[0],
                "SELECT (ISODOW(CAST(d AS DATE)) - 1)",
            )
            self.assertEqual(
                sqlglot.transpile("SELECT WEEKDAY(d)", read=src, write="postgres")[0],
                "SELECT (EXTRACT(ISODOW FROM CAST(d AS DATE)) - 1)",
            )

        # DayOfWeekIso (Mon=1..Sun=7) across dialects that previously emitted invalid DAYOFWEEK_ISO
        expected_iso1_targets = {
            "duckdb": "SELECT ISODOW(d)",
            "snowflake": "SELECT DAYOFWEEKISO(d)",
            "presto": "SELECT DAY_OF_WEEK(d)",
            "clickhouse": "SELECT toDayOfWeek(d)",
            "starrocks": "SELECT DAY_OF_WEEK_ISO(d)",
            "mysql": "SELECT (WEEKDAY(d) + 1)",
            "doris": "SELECT (WEEKDAY(d) + 1)",
            "postgres": "SELECT EXTRACT(ISODOW FROM d)",
            "redshift": "SELECT (((CAST(EXTRACT(DOW FROM d) AS INTEGER) + 6) % 7) + 1)",
            "bigquery": "SELECT (MOD(EXTRACT(DAYOFWEEK FROM d) + 5, 7) + 1)",
            "spark": "SELECT (((DAYOFWEEK(d) + 5) % 7) + 1)",
            "singlestore": "SELECT (((DAYOFWEEK(d) + 5) % 7) + 1)",
            "hive": "SELECT (((DAYOFWEEK(d) + 5) % 7) + 1)",
            "sqlite": "SELECT (((CAST(STRFTIME('%w', d) AS INTEGER) + 6) % 7) + 1)",
            "tsql": "SELECT (((DATEPART(WEEKDAY, d) + 5) % 7) + 1)",
            "exasol": "SELECT ((MOD((CAST(TO_CHAR(d, 'D') AS INTEGER) + 5), 7)) + 1)",
            "teradata": "SELECT (((DAYOFWEEK(d) + 5) MOD 7) + 1)",
        }
        for target, expected in expected_iso1_targets.items():
            with self.subTest(iso1_target=target):
                self.assertEqual(
                    sqlglot.transpile("SELECT ISODOW(d)", read="duckdb", write=target)[0],
                    expected,
                )

        # 0-based EXTRACT(DOW FROM d) from Postgres/Snowflake/Redshift to 1-based / ISO dialects
        for src, sql in (
            ("postgres", "SELECT EXTRACT(DOW FROM d)"),
            ("snowflake", "SELECT EXTRACT(DOW FROM d)"),
            ("snowflake", "SELECT DATE_PART(DAYOFWEEK, d)"),
            ("redshift", "SELECT EXTRACT(DOW FROM d)"),
            ("redshift", "SELECT DATE_PART(weekday, d)"),
        ):
            for target, expected in (
                ("bigquery", "SELECT (EXTRACT(DAYOFWEEK FROM d) - 1)"),
                ("spark", "SELECT (DAYOFWEEK(d) - 1)"),
                ("databricks", "SELECT (DAYOFWEEK(d) - 1)"),
                ("hive", "SELECT (DAYOFWEEK(d) - 1)"),
                ("mysql", "SELECT (DAYOFWEEK(d) - 1)"),
                ("presto", "SELECT (DAY_OF_WEEK(d) % 7)"),
                ("trino", "SELECT (DAY_OF_WEEK(d) % 7)"),
                ("clickhouse", "SELECT toDayOfWeek(d, 2)"),
                ("sqlite", "SELECT CAST(STRFTIME('%w', d) AS INTEGER)"),
                ("exasol", "SELECT (CAST(TO_CHAR(d, 'D') AS INTEGER) - 1)"),
            ):
                with self.subTest(src=src, sql=sql, target=target):
                    self.assertEqual(sqlglot.transpile(sql, read=src, write=target)[0], expected)

        # ISO EXTRACT_DATE_PART_MAPPING parity
        self.assertEqual(
            sqlglot.transpile("SELECT EXTRACT(ISODOW FROM d)", read="postgres", write="snowflake")[
                0
            ],
            "SELECT DATE_PART(DAYOFWEEKISO, d)",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT EXTRACT(DOW_ISO FROM d)", read="spark", write="duckdb")[0],
            "SELECT EXTRACT(ISODOW FROM d)",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT EXTRACT(DOW_ISO FROM d)", read="spark", write="postgres")[0],
            "SELECT EXTRACT(ISODOW FROM d)",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT EXTRACT(DOW_ISO FROM d)", read="spark", write="snowflake")[0],
            "SELECT DATE_PART(DAYOFWEEKISO, d)",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT EXTRACT(DAYOFWEEKISO FROM d)", read="snowflake", write="spark"
            )[0],
            "SELECT EXTRACT(DOW_ISO FROM d)",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT EXTRACT(DAYOFWEEKISO FROM d)", read="snowflake", write="postgres"
            )[0],
            "SELECT EXTRACT(ISODOW FROM d)",
        )

        # Redshift lacks EXTRACT(ISODOW) / DATE_PART('isodow'): must emulate via DOW
        redshift_iso1 = "SELECT (((CAST(EXTRACT(DOW FROM d) AS INTEGER) + 6) % 7) + 1)"
        for src, sql in (
            ("postgres", "SELECT EXTRACT(ISODOW FROM d)"),
            ("postgres", "SELECT DATE_PART('isodow', d)"),
            ("snowflake", "SELECT EXTRACT(DAYOFWEEKISO FROM d)"),
            ("spark", "SELECT EXTRACT(DOW_ISO FROM d)"),
            ("duckdb", "SELECT DATE_PART('isodow', d)"),
        ):
            with self.subTest(redshift_isodow_src=src, sql=sql):
                self.assertEqual(
                    sqlglot.transpile(sql, read=src, write="redshift")[0], redshift_iso1
                )

        # DuckDB DATE_PART('isodow', d) & Postgres/Snowflake EXTRACT(ISODOW|DAYOFWEEKISO)
        # transpile cleanly to all non-ISODOW dialects
        for src, sql in (
            ("duckdb", "SELECT DATE_PART('isodow', d)"),
            ("postgres", "SELECT EXTRACT(ISODOW FROM d)"),
            ("snowflake", "SELECT EXTRACT(DAYOFWEEKISO FROM d)"),
        ):
            for target, expected in (
                ("bigquery", "SELECT (MOD(EXTRACT(DAYOFWEEK FROM d) + 5, 7) + 1)"),
                ("mysql", "SELECT (WEEKDAY(d) + 1)"),
                ("presto", "SELECT DAY_OF_WEEK(d)"),
                ("clickhouse", "SELECT toDayOfWeek(d)"),
                ("tsql", "SELECT (((DATEPART(WEEKDAY, d) + 5) % 7) + 1)"),
                ("hive", "SELECT (((DAYOFWEEK(d) + 5) % 7) + 1)"),
                ("spark2", "SELECT (((DAYOFWEEK(d) + 5) % 7) + 1)"),
                ("exasol", "SELECT ((MOD((CAST(TO_CHAR(d, 'D') AS INTEGER) + 5), 7)) + 1)"),
                ("teradata", "SELECT (((DAYOFWEEK(d) + 5) MOD 7) + 1)"),
            ):
                with self.subTest(isodow_src=src, target=target):
                    self.assertEqual(sqlglot.transpile(sql, read=src, write=target)[0], expected)

        # Postgres only recognizes DOW (not DAYOFWEEK / WEEKDAY / DW) in EXTRACT & DATE_PART
        for src, sql, expected in (
            ("snowflake", "SELECT EXTRACT(DAYOFWEEK FROM d)", "SELECT EXTRACT(DOW FROM d)"),
            ("snowflake", "SELECT DATE_PART(DOW, d)", "SELECT EXTRACT(DOW FROM d)"),
            ("redshift", "SELECT EXTRACT(DW FROM d)", "SELECT EXTRACT(DOW FROM d)"),
            ("redshift", "SELECT EXTRACT(WEEKDAY FROM d)", "SELECT EXTRACT(DOW FROM d)"),
            ("redshift", "SELECT DATE_PART('weekday', d)", "SELECT DATE_PART('dow', d)"),
            ("redshift", "SELECT DATE_PART(dw, d)", "SELECT DATE_PART('dow', d)"),
        ):
            with self.subTest(pg_dow_src=src, sql=sql):
                self.assertEqual(sqlglot.transpile(sql, read=src, write="postgres")[0], expected)

        # ClickHouse 2-arg mode 1/2/3 round-trips & cross-dialect conversions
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
        # Preserve explicit mode 0 & 3-arg tz form as Anonymous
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

        # A -> B -> A semantic round-trip for WEEKDAY
        for a, b in (
            ("mysql", "spark"),
            ("mysql", "starrocks"),
            ("spark", "databricks"),
            ("doris", "starrocks"),
        ):
            with self.subTest(a=a, b=b):
                q = "SELECT WEEKDAY(d)"
                mid = sqlglot.transpile(q, read=a, write=b)[0]
                back = sqlglot.transpile(mid, read=b, write=a)[0]
                self.assertEqual(back, q)
        # ClickHouse <-> Spark / MySQL round-trips preserve DayOfWeekIso(zero_based=True)
        ch_to_spark = sqlglot.transpile(
            "SELECT toDayOfWeek(d, 1)", read="clickhouse", write="spark"
        )[0]
        self.assertEqual(ch_to_spark, "SELECT WEEKDAY(d)")
        self.assertEqual(
            sqlglot.transpile(ch_to_spark, read="spark", write="clickhouse")[0],
            "SELECT toDayOfWeek(CAST(d AS Nullable(DATE)), 1)",
        )

    def test_null_propagation_malformed_and_copy_false_immutability(self) -> None:
        # NULL propagation live in DuckDB and SQLite
        for src, sql in (
            ("mysql", "SELECT WEEKDAY(d) FROM (SELECT CAST(NULL AS DATE) AS d) AS t"),
            ("spark", "SELECT WEEKDAY(d) FROM (SELECT CAST(NULL AS DATE) AS d) AS t"),
            ("presto", "SELECT EXTRACT(DOW FROM d) FROM (SELECT CAST(NULL AS DATE) AS d) AS t"),
            ("postgres", "SELECT EXTRACT(DOW FROM d) FROM (SELECT CAST(NULL AS DATE) AS d) AS t"),
            ("duckdb", "SELECT ISODOW(d) FROM (SELECT CAST(NULL AS DATE) AS d) AS t"),
        ):
            with self.subTest(null_src=src, sql=sql):
                self.assertIsNone(
                    self._eval_duck(sqlglot.transpile(sql, read=src, write="duckdb")[0])
                )
                self.assertIsNone(
                    self._eval_sqlite(sqlglot.transpile(sql, read=src, write="sqlite")[0])
                )

        # Malformed ASTs do not crash any generator
        for dialect in (
            "duckdb",
            "mysql",
            "starrocks",
            "singlestore",
            "spark",
            "hive",
            "postgres",
            "snowflake",
            "presto",
            "clickhouse",
            "bigquery",
            "sqlite",
            "tsql",
            "exasol",
        ):
            for node in (
                exp.DayOfWeekIso(),
                exp.DayOfWeekIso(zero_based=True),
                exp.DayOfWeek(),
                exp.DayOfWeek(zero_based=True),
                exp.Extract(this=exp.var("DOW"), zero_based_dow=True),
            ):
                with self.subTest(malformed_dialect=dialect, node=repr(node)):
                    self.assertIsInstance(node.sql(dialect), str)

        # copy=False AST immutability across target dialects
        for src, sql in (
            ("spark", "SELECT WEEKDAY(d)"),
            ("mysql", "SELECT WEEKDAY(d)"),
            ("duckdb", "SELECT ISODOW(d)"),
            ("postgres", "SELECT EXTRACT(DOW FROM d)"),
            ("snowflake", "SELECT DATE_PART(DAYOFWEEK, d)"),
        ):
            for target in (
                "duckdb",
                "mysql",
                "starrocks",
                "singlestore",
                "spark",
                "postgres",
                "snowflake",
                "presto",
                "clickhouse",
                "bigquery",
                "sqlite",
                "tsql",
                "exasol",
            ):
                with self.subTest(immut_src=src, target=target):
                    tree = sqlglot.parse_one(sql, read=src)
                    before = repr(tree)
                    tree.sql(target, copy=False)
                    self.assertEqual(repr(tree), before)


if __name__ == "__main__":
    unittest.main()
