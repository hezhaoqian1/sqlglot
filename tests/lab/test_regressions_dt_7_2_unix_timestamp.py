from __future__ import annotations

import sqlite3
import unittest

import duckdb

import sqlglot
from sqlglot import exp


class TestRegressionsDT72UnixTimestamp(unittest.TestCase):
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

    def test_mysql_unix_timestamp_zero_and_one_arg_parse_and_transpile(self) -> None:
        # Trigger SQL 1: MySQL 0-arg UNIX_TIMESTAMP() previously parsed as Anonymous
        # and crashed DuckDB / SQLite / Postgres / Snowflake with unknown function.
        zero_tree = sqlglot.parse_one("SELECT UNIX_TIMESTAMP()", read="mysql")
        self.assertIsInstance(zero_tree.expressions[0], exp.TimeToUnix)
        self.assertEqual(zero_tree.sql("mysql"), "SELECT UNIX_TIMESTAMP()")
        self.assertEqual(zero_tree.sql("doris"), "SELECT UNIX_TIMESTAMP()")
        self.assertEqual(zero_tree.sql("starrocks"), "SELECT UNIX_TIMESTAMP()")
        self.assertEqual(zero_tree.sql("duckdb"), "SELECT EPOCH(CURRENT_TIMESTAMP)")
        self.assertEqual(zero_tree.sql("sqlite"), "SELECT UNIXEPOCH()")
        self.assertEqual(zero_tree.sql("postgres"), "SELECT DATE_PART('epoch', CURRENT_TIMESTAMP)")
        self.assertEqual(
            zero_tree.sql("snowflake"), "SELECT EXTRACT(epoch_second FROM CURRENT_TIMESTAMP())"
        )

        # Live execution in DuckDB & SQLite
        self.assertGreater(self._run_duck(zero_tree.sql("duckdb")), 1_700_000_000)
        self.assertGreater(self._run_sqlite(zero_tree.sql("sqlite")), 1_700_000_000)

        # Trigger SQL 2: MySQL 1-arg UNIX_TIMESTAMP('2024-01-01 00:00:00') previously
        # parsed as Anonymous and crashed all non-MySQL dialects.
        one_tree = sqlglot.parse_one("SELECT UNIX_TIMESTAMP('2024-01-01 00:00:00')", read="mysql")
        self.assertIsInstance(one_tree.expressions[0], exp.TimeStrToUnix)
        self.assertEqual(one_tree.sql("mysql"), "SELECT UNIX_TIMESTAMP('2024-01-01 00:00:00')")
        self.assertEqual(
            one_tree.sql("duckdb"), "SELECT EPOCH(CAST('2024-01-01 00:00:00' AS TIMESTAMP))"
        )
        self.assertEqual(one_tree.sql("sqlite"), "SELECT UNIXEPOCH('2024-01-01 00:00:00')")
        self.assertEqual(
            one_tree.sql("postgres"),
            "SELECT DATE_PART('epoch', CAST('2024-01-01 00:00:00' AS TIMESTAMP))",
        )
        self.assertEqual(
            one_tree.sql("bigquery"),
            "SELECT UNIX_SECONDS(CAST('2024-01-01 00:00:00' AS TIMESTAMP))",
        )
        self.assertEqual(
            one_tree.sql("snowflake"),
            "SELECT DATE_PART(epoch_second, CAST('2024-01-01 00:00:00' AS TIMESTAMP))",
        )

        # Live DB equivalence: 2024-01-01 00:00:00 UTC == 1704067200
        self.assertEqual(int(self._run_duck(one_tree.sql("duckdb"))), 1704067200)
        self.assertEqual(self._run_sqlite(one_tree.sql("sqlite")), 1704067200)

        # Typed DATETIME arg does not double-cast in DuckDB/Postgres/Snowflake
        dt_tree = sqlglot.parse_one(
            "SELECT UNIX_TIMESTAMP(CAST('2024-04-29 12:00:00' AS DATETIME))", read="mysql"
        )
        self.assertEqual(
            dt_tree.sql("duckdb"), "SELECT EPOCH(CAST('2024-04-29 12:00:00' AS TIMESTAMP))"
        )
        self.assertEqual(
            dt_tree.sql("postgres"),
            "SELECT DATE_PART('epoch', CAST('2024-04-29 12:00:00' AS TIMESTAMP))",
        )
        self.assertEqual(
            dt_tree.sql("bigquery"),
            "SELECT UNIX_SECONDS(CAST(CAST('2024-04-29 12:00:00' AS DATETIME) AS TIMESTAMP))",
        )
        self.assertEqual(dt_tree.sql("sqlite"), "SELECT UNIXEPOCH(DATETIME('2024-04-29 12:00:00'))")
        self.assertEqual(int(self._run_duck(dt_tree.sql("duckdb"))), 1714392000)
        self.assertEqual(self._run_sqlite(dt_tree.sql("sqlite")), 1714392000)

        # 2-arg call (invalid in MySQL, valid in Doris/StarRocks) stays Anonymous
        two_arg = sqlglot.parse_one("SELECT UNIX_TIMESTAMP('2024-01-01', '%Y-%m-%d')", read="mysql")
        self.assertIsInstance(two_arg.expressions[0], exp.Anonymous)
        self.assertEqual(two_arg.sql("mysql"), "SELECT UNIX_TIMESTAMP('2024-01-01', '%Y-%m-%d')")

        # Precision CURRENT_TIMESTAMP(6) is preserved in MySQL
        prec_ts = exp.select(exp.TimeToUnix(this=exp.CurrentTimestamp(this=exp.Literal.number(6))))
        self.assertEqual(prec_ts.sql("mysql"), "SELECT UNIX_TIMESTAMP(CURRENT_TIMESTAMP(6))")

    def test_spark_unix_timestamp_zero_arg_and_formatted_transpile(self) -> None:
        # Trigger SQL 3: Spark 0-arg UNIX_TIMESTAMP() previously emitted
        # EPOCH(STRPTIME(CURRENT_TIMESTAMP, '%Y-%m-%d %H:%M:%S')) in DuckDB -> Binder Error,
        # and raw STR_TO_UNIX(...) in SQLite / Postgres / BigQuery / Snowflake / MySQL.
        zero_spark = sqlglot.parse_one("SELECT UNIX_TIMESTAMP()", read="spark")
        self.assertEqual(zero_spark.sql("duckdb"), "SELECT EPOCH(CURRENT_TIMESTAMP)")
        self.assertEqual(zero_spark.sql("sqlite"), "SELECT UNIXEPOCH()")
        self.assertEqual(zero_spark.sql("postgres"), "SELECT DATE_PART('epoch', CURRENT_TIMESTAMP)")
        self.assertEqual(zero_spark.sql("bigquery"), "SELECT UNIX_SECONDS(CURRENT_TIMESTAMP())")
        self.assertEqual(
            zero_spark.sql("snowflake"), "SELECT DATE_PART(epoch_second, CURRENT_TIMESTAMP())"
        )
        self.assertEqual(zero_spark.sql("mysql"), "SELECT UNIX_TIMESTAMP()")

        self.assertGreater(self._run_duck(zero_spark.sql("duckdb")), 1_700_000_000)
        self.assertGreater(self._run_sqlite(zero_spark.sql("sqlite")), 1_700_000_000)

        # Trigger SQL 4: Spark UNIX_TIMESTAMP(TIMESTAMP '2024-01-01 00:00:00') previously
        # crashed DuckDB with Binder Error on STRPTIME(TIMESTAMP, STRING_LITERAL).
        ts_spark = sqlglot.parse_one(
            "SELECT UNIX_TIMESTAMP(TIMESTAMP '2024-01-01 00:00:00')", read="spark"
        )
        self.assertEqual(
            ts_spark.sql("duckdb"), "SELECT EPOCH(CAST('2024-01-01 00:00:00' AS TIMESTAMPTZ))"
        )
        self.assertEqual(
            ts_spark.sql("sqlite"), "SELECT UNIXEPOCH(DATETIME('2024-01-01 00:00:00'))"
        )
        self.duck.execute("SET TimeZone = 'UTC'")
        self.assertEqual(int(self._run_duck(ts_spark.sql("duckdb"))), 1704067200)
        self.assertEqual(self._run_sqlite(ts_spark.sql("sqlite")), 1704067200)

        ntz_spark = sqlglot.parse_one(
            "SELECT UNIX_TIMESTAMP(TIMESTAMP_NTZ '2024-01-01 00:00:00')", read="spark"
        )
        self.assertEqual(
            ntz_spark.sql("duckdb"), "SELECT EPOCH(CAST('2024-01-01 00:00:00' AS TIMESTAMP))"
        )
        self.assertEqual(int(self._run_duck(ntz_spark.sql("duckdb"))), 1704067200)

        # Parenthesized & computed temporal arguments must not wrap in STRPTIME/TO_TIMESTAMP/PARSE_TIMESTAMP/STR_TO_DATE
        for spark_sql, expected_epoch in (
            ("SELECT UNIX_TIMESTAMP((TIMESTAMP '2024-01-01 00:00:00'))", 1704067200),
            ("SELECT UNIX_TIMESTAMP((DATE '2024-01-01'))", 1704067200),
            (
                "SELECT UNIX_TIMESTAMP(TIMESTAMP '2024-01-01 00:00:00' + INTERVAL 1 HOUR)",
                1704070800,
            ),
            ("SELECT UNIX_TIMESTAMP(DATE_ADD(DATE '2024-01-01', 1))", 1704153600),
            (
                "SELECT UNIX_TIMESTAMP(COALESCE(NULL, TIMESTAMP '2024-01-01 00:00:00'))",
                1704067200,
            ),
        ):
            tree = sqlglot.parse_one(spark_sql, read="spark")
            before = repr(tree)
            duck_sql = tree.sql("duckdb", copy=False)
            self.assertNotIn("STRPTIME", duck_sql)
            self.assertEqual(int(self._run_duck(duck_sql)), expected_epoch)
            self.assertEqual(self._run_sqlite(tree.sql("sqlite", copy=False)), expected_epoch)
            self.assertEqual(repr(tree), before)
            for tgt, forbidden in (
                ("postgres", "TO_TIMESTAMP"),
                ("bigquery", "PARSE_TIMESTAMP"),
                ("snowflake", "TO_TIMESTAMP"),
                ("mysql", "STR_TO_DATE"),
            ):
                target_tree = tree.copy()
                out = target_tree.sql(tgt, copy=False)
                self.assertNotIn(forbidden, out)
                if "DATE_ADD" not in spark_sql or tgt not in ("postgres", "snowflake"):
                    self.assertEqual(repr(target_tree), before)

        # Snowflake TIMESTAMP_LTZ inside TimeStrToUnix should not double-cast in BigQuery
        ltz = exp.select(
            exp.TimeStrToUnix(
                this=exp.cast(exp.Literal.string("2024-01-01 00:00:00"), exp.DType.TIMESTAMPLTZ)
            )
        )
        self.assertEqual(
            ltz.sql("bigquery"),
            "SELECT UNIX_SECONDS(CAST('2024-01-01 00:00:00' AS TIMESTAMP))",
        )

        # Formatted Spark UNIX_TIMESTAMP -> DuckDB, SQLite, Postgres, BigQuery, Snowflake, MySQL
        fmt_iso = sqlglot.parse_one(
            "SELECT UNIX_TIMESTAMP('2024-01-01', 'yyyy-MM-dd')", read="spark"
        )
        self.assertEqual(fmt_iso.sql("duckdb"), "SELECT EPOCH(STRPTIME('2024-01-01', '%Y-%m-%d'))")
        self.assertEqual(fmt_iso.sql("sqlite"), "SELECT UNIXEPOCH('2024-01-01')")
        self.assertEqual(
            fmt_iso.sql("postgres"),
            "SELECT DATE_PART('epoch', TO_TIMESTAMP('2024-01-01', 'YYYY-MM-DD'))",
        )
        self.assertEqual(
            fmt_iso.sql("bigquery"),
            "SELECT UNIX_SECONDS(PARSE_TIMESTAMP('%Y-%m-%d', '2024-01-01'))",
        )
        self.assertEqual(
            fmt_iso.sql("snowflake"),
            "SELECT DATE_PART(epoch_second, TO_TIMESTAMP('2024-01-01', 'yyyy-mm-DD'))",
        )
        self.assertEqual(
            fmt_iso.sql("mysql"),
            "SELECT UNIX_TIMESTAMP(STR_TO_DATE('2024-01-01', '%Y-%m-%d'))",
        )
        self.assertEqual(int(self._run_duck(fmt_iso.sql("duckdb"))), 1704067200)
        self.assertEqual(self._run_sqlite(fmt_iso.sql("sqlite")), 1704067200)

        # Custom non-ISO format in SQLite emits unsupported warning instead of silently returning NULL
        custom = sqlglot.parse_one(
            "SELECT UNIX_TIMESTAMP('15/01/2024', 'dd/MM/yyyy')", read="spark"
        )
        with self.assertLogs("sqlglot", level="WARNING") as cm:
            sqlite_custom = custom.sql("sqlite")
        self.assertEqual(sqlite_custom, "SELECT STR_TO_UNIX('15/01/2024', '%d/%m/%Y')")
        self.assertTrue(any("custom timestamp formats" in m for m in cm.output))
        self.assertEqual(int(self._run_duck(custom.sql("duckdb"))), 1705276800)

        # SingleStore 0-arg and 1-arg UNIX_TIMESTAMP (format=None) -> DuckDB & SQLite
        ss_zero = sqlglot.parse_one("SELECT UNIX_TIMESTAMP()", read="singlestore")
        self.assertEqual(ss_zero.sql("duckdb"), "SELECT EPOCH(CURRENT_TIMESTAMP)")
        self.assertEqual(ss_zero.sql("sqlite"), "SELECT UNIXEPOCH()")
        self.assertGreater(self._run_duck(ss_zero.sql("duckdb")), 1_700_000_000)

        ss_one = sqlglot.parse_one(
            "SELECT UNIX_TIMESTAMP('2009-02-13 23:31:30')", read="singlestore"
        )
        self.assertEqual(
            ss_one.sql("duckdb"), "SELECT EPOCH(CAST('2009-02-13 23:31:30' AS TIMESTAMP))"
        )
        self.assertEqual(ss_one.sql("sqlite"), "SELECT UNIXEPOCH('2009-02-13 23:31:30')")
        self.assertEqual(int(self._run_duck(ss_one.sql("duckdb"))), 1234567890)
        self.assertEqual(self._run_sqlite(ss_one.sql("sqlite")), 1234567890)

    def test_duckdb_and_presto_time_to_unix_cross_dialect(self) -> None:
        # Trigger SQL 5: DuckDB EPOCH(...) -> SQLite & MySQL previously emitted invalid TIME_TO_UNIX(...)
        duck_now = sqlglot.parse_one("SELECT EPOCH(CURRENT_TIMESTAMP)", read="duckdb")
        self.assertEqual(duck_now.sql("sqlite"), "SELECT UNIXEPOCH()")
        self.assertEqual(duck_now.sql("mysql"), "SELECT UNIX_TIMESTAMP()")
        # BigQuery TimeToUnix conservative pin must remain untouched
        self.assertEqual(
            sqlglot.parse_one("SELECT EPOCH(x)", read="duckdb").sql("bigquery"),
            "SELECT TIME_TO_UNIX(x)",
        )

        duck_ts = sqlglot.parse_one("SELECT EPOCH(TIMESTAMP '2024-01-01 00:00:00')", read="duckdb")
        self.assertEqual(duck_ts.sql("sqlite"), "SELECT UNIXEPOCH(DATETIME('2024-01-01 00:00:00'))")
        self.assertEqual(
            duck_ts.sql("mysql"), "SELECT UNIX_TIMESTAMP(CAST('2024-01-01 00:00:00' AS DATETIME))"
        )
        self.assertEqual(self._run_sqlite(duck_ts.sql("sqlite")), 1704067200)

    def test_round_trip_semantics_and_null_and_malformed_and_immutability(self) -> None:
        # A -> B -> A round-trips preserve semantics
        # 1. MySQL -> DuckDB -> MySQL
        s1 = sqlglot.transpile("SELECT UNIX_TIMESTAMP()", read="mysql", write="duckdb")[0]
        self.assertEqual(
            sqlglot.transpile(s1, read="duckdb", write="mysql")[0], "SELECT UNIX_TIMESTAMP()"
        )

        # 2. MySQL -> SQLite -> DuckDB -> MySQL (live DB verified!)
        m_sql = "SELECT UNIX_TIMESTAMP('2024-01-01 00:00:00')"
        sq_sql = sqlglot.transpile(m_sql, read="mysql", write="sqlite")[0]
        dk_sql = sqlglot.transpile(sq_sql, read="sqlite", write="duckdb")[0]
        back_m = sqlglot.transpile(dk_sql, read="duckdb", write="mysql")[0]
        self.assertEqual(self._run_sqlite(sq_sql), 1704067200)
        self.assertEqual(int(self._run_duck(dk_sql)), 1704067200)
        self.assertEqual(back_m, "SELECT UNIX_TIMESTAMP(CAST('2024-01-01 00:00:00' AS DATETIME))")

        # 3. SQLite UNIXEPOCH() - UNIXEPOCH('2004-01-01 02:34:56') -> DuckDB -> SQLite
        sq_diff = "SELECT UNIXEPOCH() - UNIXEPOCH('2004-01-01 02:34:56')"
        dk_diff = sqlglot.transpile(sq_diff, read="sqlite", write="duckdb")[0]
        self.assertEqual(
            dk_diff,
            "SELECT EPOCH(CURRENT_TIMESTAMP) - EPOCH(CAST('2004-01-01 02:34:56' AS TIMESTAMP))",
        )
        self.assertGreater(self._run_duck(dk_diff), 600_000_000)

        # NULL propagation in live DuckDB & SQLite
        null_mysql = sqlglot.parse_one("SELECT UNIX_TIMESTAMP(NULL)", read="mysql")
        self.assertIsNone(self._run_duck(null_mysql.sql("duckdb")))
        self.assertIsNone(self._run_sqlite(null_mysql.sql("sqlite")))

        # Malformed 0-arg AST nodes do not crash any generator
        for node in (exp.TimeStrToUnix(), exp.TimeToUnix(), exp.StrToUnix()):
            for dialect in ("duckdb", "sqlite", "postgres", "bigquery", "snowflake", "mysql"):
                sql = node.sql(dialect=dialect)
                self.assertIsInstance(sql, str)

        # copy=False AST immutability
        for src_dialect, sql in (
            ("mysql", "SELECT UNIX_TIMESTAMP('2024-01-01 00:00:00')"),
            ("mysql", "SELECT UNIX_TIMESTAMP()"),
            ("spark", "SELECT UNIX_TIMESTAMP()"),
            ("spark", "SELECT UNIX_TIMESTAMP('2024-01-01', 'yyyy-MM-dd')"),
            ("singlestore", "SELECT UNIX_TIMESTAMP('2009-02-13 23:31:30')"),
        ):
            tree = sqlglot.parse_one(sql, read=src_dialect)
            before = repr(tree)
            for tgt in ("duckdb", "sqlite", "postgres", "bigquery", "snowflake", "mysql"):
                tree.sql(dialect=tgt, copy=False)
                self.assertEqual(repr(tree), before, f"AST mutated generating {src_dialect}->{tgt}")


if __name__ == "__main__":
    unittest.main()
