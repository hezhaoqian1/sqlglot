from __future__ import annotations

import datetime
import sqlite3
import unittest

import duckdb

import sqlglot
from sqlglot import exp


class TestRegressionsDT73DateDeltaTargets(unittest.TestCase):
    def setUp(self) -> None:
        self.duck = duckdb.connect()
        self.sqlite = sqlite3.connect(":memory:")

    def tearDown(self) -> None:
        self.duck.close()
        self.sqlite.close()

    def _run_duck(self, sql: str):
        return self.duck.execute(sql).fetchone()[0]

    def _run_sqlite(self, sql: str):
        return self.sqlite.execute(sql).fetchone()[0]

    def test_duckdb_date_add_interval_unwrapped_across_targets(self) -> None:
        # Trigger SQL 1 & 2: DuckDB DATE_ADD(d, INTERVAL n unit) previously emitted
        # invalid nested INTERVAL / wrong DAY unit across T-SQL, Presto, Snowflake,
        # Redshift, BigQuery, and MySQL.
        day_tree = sqlglot.parse_one(
            "SELECT DATE_ADD(DATE '2024-01-01', INTERVAL 5 DAY)", read="duckdb"
        )
        self.assertEqual(
            day_tree.sql("tsql"), "SELECT DATEADD(DAY, '5', CAST('2024-01-01' AS DATE))"
        )
        self.assertEqual(
            day_tree.sql("presto"),
            "SELECT DATE_ADD('DAY', CAST('5' AS BIGINT), CAST('2024-01-01' AS DATE))",
        )
        self.assertEqual(
            day_tree.sql("snowflake"), "SELECT DATEADD(DAY, '5', CAST('2024-01-01' AS DATE))"
        )
        self.assertEqual(
            day_tree.sql("redshift"), "SELECT DATEADD(DAY, '5', CAST('2024-01-01' AS DATE))"
        )
        self.assertEqual(
            day_tree.sql("bigquery"),
            "SELECT DATE_ADD(CAST('2024-01-01' AS DATE), INTERVAL '5' DAY)",
        )
        self.assertEqual(
            day_tree.sql("mysql"),
            "SELECT DATE_ADD(CAST('2024-01-01' AS DATE), INTERVAL '5' DAY)",
        )

        # Sub-day unit (HOUR) must NOT silently degrade to DAY!
        hr_tree = sqlglot.parse_one(
            "SELECT DATE_ADD(TIMESTAMP '2024-01-01 10:00:00', INTERVAL 3 HOUR)", read="duckdb"
        )
        self.assertEqual(
            hr_tree.sql("tsql"),
            "SELECT DATEADD(HOUR, '3', CAST('2024-01-01 10:00:00' AS DATETIME2))",
        )
        self.assertEqual(
            hr_tree.sql("presto"),
            "SELECT DATE_ADD('HOUR', CAST('3' AS BIGINT), CAST('2024-01-01 10:00:00' AS TIMESTAMP))",
        )
        self.assertEqual(
            hr_tree.sql("snowflake"),
            "SELECT DATEADD(HOUR, '3', CAST('2024-01-01 10:00:00' AS TIMESTAMPNTZ))",
        )
        self.assertEqual(
            hr_tree.sql("redshift"),
            "SELECT DATEADD(HOUR, '3', CAST('2024-01-01 10:00:00' AS TIMESTAMP))",
        )
        self.assertEqual(
            hr_tree.sql("bigquery"),
            "SELECT DATE_ADD(CAST('2024-01-01 10:00:00' AS DATETIME), INTERVAL '3' HOUR)",
        )
        self.assertEqual(
            hr_tree.sql("mysql"),
            "SELECT DATE_ADD(CAST('2024-01-01 10:00:00' AS DATETIME), INTERVAL '3' HOUR)",
        )

        # Live DuckDB & SQLite check + round-trip via T-SQL -> DuckDB & Presto -> DuckDB
        self.assertEqual(
            self._run_duck(hr_tree.sql("duckdb")), datetime.datetime(2024, 1, 1, 13, 0, 0)
        )
        self.assertEqual(self._run_sqlite(hr_tree.sql("sqlite")), "2024-01-01 13:00:00")
        for mid in ("tsql", "presto", "snowflake", "mysql"):
            mid_sql = hr_tree.sql(mid)
            back_duck = sqlglot.transpile(mid_sql, read=mid, write="duckdb")[0]
            self.assertEqual(
                self._run_duck(back_duck),
                datetime.datetime(2024, 1, 1, 13, 0, 0),
                f"Round-trip failed via {mid}: {mid_sql} -> {back_duck}",
            )

    def test_bigquery_sub_and_datetime_deltas_to_tsql_presto_mysql_snowflake(self) -> None:
        # Trigger SQL 3: BigQuery DATE_SUB / DATETIME_ADD / DATETIME_SUB / TIMESTAMP_SUB
        # previously emitted nonexistent functions in T-SQL, Presto, MySQL, and Snowflake.
        dsub = sqlglot.parse_one(
            "SELECT DATE_SUB(DATE '2024-01-10', INTERVAL 5 DAY)", read="bigquery"
        )
        self.assertEqual(dsub.sql("tsql"), "SELECT DATEADD(DAY, -5, CAST('2024-01-10' AS DATE))")
        self.assertEqual(
            dsub.sql("presto"),
            "SELECT DATE_ADD('DAY', CAST('5' AS BIGINT) * -1, CAST('2024-01-10' AS DATE))",
        )

        dt_add = sqlglot.parse_one(
            "SELECT DATETIME_ADD(DATETIME '2024-01-01 10:00:00', INTERVAL 3 HOUR)",
            read="bigquery",
        )
        self.assertEqual(
            dt_add.sql("tsql"),
            "SELECT DATEADD(HOUR, '3', CAST('2024-01-01 10:00:00' AS DATETIME2))",
        )
        self.assertEqual(
            dt_add.sql("presto"),
            "SELECT DATE_ADD('HOUR', CAST('3' AS BIGINT), CAST('2024-01-01 10:00:00' AS TIMESTAMP))",
        )
        self.assertEqual(
            dt_add.sql("mysql"),
            "SELECT DATE_ADD(CAST('2024-01-01 10:00:00' AS DATETIME), INTERVAL '3' HOUR)",
        )

        dt_sub = sqlglot.parse_one(
            "SELECT DATETIME_SUB(DATETIME '2024-01-01 10:00:00', INTERVAL 3 HOUR)",
            read="bigquery",
        )
        self.assertEqual(
            dt_sub.sql("tsql"),
            "SELECT DATEADD(HOUR, -3, CAST('2024-01-01 10:00:00' AS DATETIME2))",
        )
        self.assertEqual(
            dt_sub.sql("presto"),
            "SELECT DATE_ADD('HOUR', CAST('3' AS BIGINT) * -1, CAST('2024-01-01 10:00:00' AS TIMESTAMP))",
        )
        self.assertEqual(
            dt_sub.sql("mysql"),
            "SELECT DATE_SUB(CAST('2024-01-01 10:00:00' AS DATETIME), INTERVAL '3' HOUR)",
        )
        self.assertEqual(
            dt_sub.sql("snowflake"),
            "SELECT TIMESTAMPADD(HOUR, '3' * -1, CAST('2024-01-01 10:00:00' AS TIMESTAMP))",
        )

        ts_sub = sqlglot.parse_one(
            "SELECT TIMESTAMP_SUB(TIMESTAMP '2024-01-01 10:00:00', INTERVAL 3 HOUR)",
            read="bigquery",
        )
        self.assertEqual(
            ts_sub.sql("tsql"),
            "SELECT DATEADD(HOUR, -3, CAST('2024-01-01 10:00:00' AS DATETIMEOFFSET))",
        )
        self.assertEqual(
            ts_sub.sql("presto"),
            "SELECT DATE_ADD('HOUR', CAST('3' AS BIGINT) * -1, CAST('2024-01-01 10:00:00' AS TIMESTAMP WITH TIME ZONE))",
        )

        # Dynamic column, binary, and negative expressions in T-SQL negation
        self.assertEqual(
            sqlglot.transpile("SELECT DATE_SUB(d, INTERVAL n DAY)", read="mysql", write="tsql")[0],
            "SELECT DATEADD(DAY, -n, d)",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT DATE_SUB(d, INTERVAL (a + b) DAY)", read="mysql", write="tsql"
            )[0],
            "SELECT DATEADD(DAY, -(a + b), d)",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT DATE_SUB(d, INTERVAL -5 DAY)", read="mysql", write="tsql")[0],
            "SELECT DATEADD(DAY, 5, d)",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT DATE_SUB(d, INTERVAL -n DAY)", read="mysql", write="tsql")[0],
            "SELECT DATEADD(DAY, n, d)",
        )

        # Round-trip BigQuery DATETIME_SUB -> T-SQL/Presto/MySQL/Snowflake -> DuckDB
        for mid in ("tsql", "presto", "mysql", "snowflake"):
            mid_sql = dt_sub.sql(mid)
            back_duck = sqlglot.transpile(mid_sql, read=mid, write="duckdb")[0]
            self.assertEqual(
                self._run_duck(back_duck),
                datetime.datetime(2024, 1, 1, 7, 0, 0),
                f"DATETIME_SUB round-trip failed via {mid}: {mid_sql} -> {back_duck}",
            )

    def test_mysql_adddate_and_subdate_parse_and_transpile(self) -> None:
        # Trigger SQL 4: MySQL ADDDATE / SUBDATE (both integer days & INTERVAL forms)
        # previously parsed as Anonymous and crashed all non-MySQL dialects.
        for sql, expected_date in (
            ("SELECT ADDDATE(DATE '2024-01-01', 5)", datetime.date(2024, 1, 6)),
            ("SELECT ADDDATE(DATE '2024-01-01', INTERVAL 5 DAY)", datetime.date(2024, 1, 6)),
            ("SELECT SUBDATE(DATE '2024-01-10', 5)", datetime.date(2024, 1, 5)),
            ("SELECT SUBDATE(DATE '2024-01-10', INTERVAL 5 DAY)", datetime.date(2024, 1, 5)),
        ):
            tree = sqlglot.parse_one(sql, read="mysql")
            self.assertIsInstance(tree.expressions[0], (exp.DateAdd, exp.DateSub))
            duck_sql = tree.sql("duckdb")
            sqlite_sql = tree.sql("sqlite")
            self.assertNotIn("ADDDATE", duck_sql)
            self.assertNotIn("SUBDATE", duck_sql)
            self.assertEqual(self._run_duck(duck_sql).date(), expected_date)
            self.assertEqual(self._run_sqlite(sqlite_sql), expected_date.isoformat())

            # Round-trip via T-SQL, Presto, Postgres, Snowflake, BigQuery
            for mid in ("tsql", "presto", "postgres", "snowflake", "bigquery"):
                mid_sql = tree.sql(mid)
                self.assertNotIn("ADDDATE", mid_sql)
                self.assertNotIn("SUBDATE", mid_sql)
                back_duck = sqlglot.transpile(mid_sql, read=mid, write="duckdb")[0]
                self.assertEqual(
                    self._run_duck(back_duck).date(),
                    expected_date,
                    f"MySQL {sql} round-trip failed via {mid}: {mid_sql} -> {back_duck}",
                )

        # Sub-day INTERVAL unit in MySQL ADDDATE/SUBDATE
        sub_hr = sqlglot.parse_one(
            "SELECT SUBDATE(CAST('2024-01-01 10:00:00' AS DATETIME), INTERVAL 3 HOUR)", read="mysql"
        )
        self.assertEqual(
            self._run_duck(sub_hr.sql("duckdb")), datetime.datetime(2024, 1, 1, 7, 0, 0)
        )
        self.assertEqual(self._run_sqlite(sub_hr.sql("sqlite")), "2024-01-01 07:00:00")

    def test_null_malformed_and_immutability(self) -> None:
        # NULL propagation (nullable typed DATE column works in both DuckDB & SQLite)
        null_sub = sqlglot.parse_one(
            "SELECT SUBDATE(d, 5) FROM (SELECT CAST(NULL AS DATE) AS d) AS t", read="mysql"
        )
        self.assertIsNone(self._run_duck(null_sub.sql("duckdb")))
        self.assertIsNone(self._run_sqlite(null_sub.sql("sqlite")))
        self.assertIsNone(
            self._run_sqlite(
                sqlglot.transpile("SELECT SUBDATE(NULL, 5)", read="mysql", write="sqlite")[0]
            )
        )

        # Malformed 0/1-arg nodes do not crash generators
        for cls in (exp.DateAdd, exp.DateSub, exp.DatetimeAdd, exp.DatetimeSub, exp.TimestampSub):
            for node in (cls(), cls(this=exp.column("d"))):
                for dialect in ("tsql", "presto", "snowflake", "redshift", "bigquery", "mysql"):
                    self.assertIsInstance(node.sql(dialect=dialect), str)

        # Unit-less Interval inside DateAdd does not double-wrap in BigQuery/MySQL
        unitless = exp.DateAdd(
            this=exp.column("d"),
            expression=exp.Interval(this=exp.Literal.number(5)),
            unit=exp.var("DAY"),
        )
        self.assertEqual(unitless.sql("bigquery"), "DATE_ADD(d, INTERVAL 5 DAY)")
        self.assertEqual(unitless.sql("mysql"), "DATE_ADD(d, INTERVAL 5 DAY)")

        # copy=False AST immutability (including child .parent pointers)
        for src, sql in (
            ("duckdb", "SELECT DATE_ADD(DATE '2024-01-01', INTERVAL 5 DAY)"),
            ("bigquery", "SELECT DATE_ADD(DATE '2024-01-01', INTERVAL 5 DAY)"),
            ("bigquery", "SELECT DATE_SUB(DATE '2024-01-10', INTERVAL 5 DAY)"),
            ("bigquery", "SELECT DATETIME_SUB(DATETIME '2024-01-01 10:00:00', INTERVAL 3 HOUR)"),
            ("bigquery", "SELECT TIMESTAMP_SUB(TIMESTAMP '2024-01-01 10:00:00', INTERVAL 3 HOUR)"),
            ("mysql", "SELECT ADDDATE(DATE '2024-01-01', 5)"),
            ("mysql", "SELECT SUBDATE(DATE '2024-01-10', INTERVAL 5 DAY)"),
        ):
            tree = sqlglot.parse_one(sql, read=src)
            node = tree.expressions[0]
            before = repr(tree)
            for tgt in (
                "tsql",
                "presto",
                "snowflake",
                "redshift",
                "postgres",
                "bigquery",
                "mysql",
                "sqlite",
            ):
                tree.sql(dialect=tgt, copy=False)
                self.assertEqual(repr(tree), before, f"AST mutated generating {src}->{tgt}")
                for key in ("this", "expression", "unit"):
                    child = node.args.get(key)
                    if isinstance(child, exp.Expr):
                        self.assertIs(
                            child.parent,
                            node,
                            f"Parent pointer corrupted for {key} generating {src}->{tgt}",
                        )


if __name__ == "__main__":
    unittest.main()
