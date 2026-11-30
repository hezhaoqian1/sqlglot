import sqlite3
import unittest

import duckdb

from sqlglot import ErrorLevel, exp, parse_one


class TestDT3MySQLFromUnixtime(unittest.TestCase):
    def test_mysql_and_singlestore_two_arg_from_unixtime_live_and_roundtrip(self):
        dcon = duckdb.connect()
        dcon.execute("SET TimeZone = 'UTC'")
        scon = sqlite3.connect(":memory:")
        try:
            for read_dialect in ("mysql", "singlestore"):
                for sql, expected in (
                    ("SELECT FROM_UNIXTIME(1704067200, '%Y-%m-%d')", "2024-01-01"),
                    (
                        "SELECT FROM_UNIXTIME(1704067200, '%Y-%m-%d %H:%i:%s')",
                        "2024-01-01 00:00:00",
                    ),
                ):
                    with self.subTest(read=read_dialect, sql=sql):
                        tree = parse_one(sql, read=read_dialect)
                        self.assertIsInstance(tree.expressions[0], exp.UnixToStr)

                        duck_sql = tree.copy().sql("duckdb", unsupported_level=ErrorLevel.RAISE)
                        sqlite_sql = tree.copy().sql("sqlite", unsupported_level=ErrorLevel.RAISE)
                        self.assertEqual(
                            dcon.execute(duck_sql).fetchone(), (expected,), msg=duck_sql
                        )
                        self.assertEqual(
                            scon.execute(sqlite_sql).fetchone(), (expected,), msg=sqlite_sql
                        )

            # A -> B -> A round-trip semantic checks across major targets
            src_sql = "SELECT FROM_UNIXTIME(1704067200, '%Y-%m-%d')"
            src_tree = parse_one(src_sql, read="mysql")

            # Exact identity round-trip through Spark / Databricks / Hive / SingleStore
            for mid in ("spark", "databricks", "hive", "singlestore", "mysql"):
                with self.subTest(roundtrip=mid):
                    s1 = src_tree.copy().sql(mid, unsupported_level=ErrorLevel.RAISE)
                    s2 = parse_one(s1, read=mid).sql("mysql", unsupported_level=ErrorLevel.RAISE)
                    self.assertEqual(s2, src_sql, msg=f"mid={mid} s1={s1}")

            # Semantic round-trip through DuckDB, Postgres, BigQuery, Presto, Snowflake
            for mid in ("duckdb", "postgres", "bigquery", "presto", "snowflake"):
                with self.subTest(semantic_roundtrip=mid):
                    s1 = src_tree.copy().sql(mid, unsupported_level=ErrorLevel.RAISE)
                    s2 = parse_one(s1, read=mid).sql("mysql", unsupported_level=ErrorLevel.RAISE)
                    s3_duck = parse_one(s2, read="mysql").sql(
                        "duckdb", unsupported_level=ErrorLevel.RAISE
                    )
                    self.assertEqual(
                        dcon.execute(s3_duck).fetchone(),
                        ("2024-01-01",),
                        msg=f"mid={mid} s1={s1} s2={s2} s3={s3_duck}",
                    )
        finally:
            dcon.close()
            scon.close()

    def test_cross_dialect_unixtostr_sql_and_one_arg_preserved(self):
        tree = parse_one("SELECT FROM_UNIXTIME(1704067200, '%Y-%m-%d')", read="mysql")
        self.assertEqual(tree.copy().sql("mysql"), "SELECT FROM_UNIXTIME(1704067200, '%Y-%m-%d')")
        self.assertEqual(
            tree.copy().sql("duckdb"),
            "SELECT STRFTIME(TO_TIMESTAMP(1704067200), '%Y-%m-%d')",
        )
        self.assertEqual(
            tree.copy().sql("sqlite"),
            "SELECT STRFTIME('%Y-%m-%d', 1704067200, 'unixepoch')",
        )
        self.assertEqual(
            tree.copy().sql("postgres"),
            "SELECT TO_CHAR(TO_TIMESTAMP(1704067200), 'YYYY-MM-DD')",
        )
        self.assertEqual(
            tree.copy().sql("redshift"),
            "SELECT TO_CHAR((TIMESTAMP 'epoch' + 1704067200 * INTERVAL '1 SECOND'), 'YYYY-MM-DD')",
        )
        self.assertEqual(
            tree.copy().sql("snowflake"),
            "SELECT TO_CHAR(TO_TIMESTAMP(1704067200), 'yyyy-mm-DD')",
        )
        self.assertEqual(
            tree.copy().sql("bigquery"),
            "SELECT FORMAT_TIMESTAMP('%F', TIMESTAMP_SECONDS(1704067200))",
        )
        self.assertEqual(
            tree.copy().sql("clickhouse"),
            "SELECT formatDateTime(fromUnixTimestamp(CAST(1704067200 AS Nullable(Int64))), '%Y-%m-%d')",
        )
        self.assertEqual(
            tree.copy().sql("spark"),
            "SELECT FROM_UNIXTIME(1704067200, 'yyyy-MM-dd')",
        )
        self.assertEqual(
            tree.copy().sql("presto"),
            "SELECT DATE_FORMAT(FROM_UNIXTIME(1704067200), '%Y-%m-%d')",
        )

        # 1-arg FROM_UNIXTIME stays exp.UnixToTime
        one_arg = parse_one("SELECT FROM_UNIXTIME(1704067200)", read="mysql")
        self.assertIsInstance(one_arg.expressions[0], exp.UnixToTime)
        self.assertEqual(one_arg.copy().sql("duckdb"), "SELECT TO_TIMESTAMP(1704067200)")
        self.assertEqual(one_arg.copy().sql("postgres"), "SELECT TO_TIMESTAMP(1704067200)")

        # 1-arg UNIX_TO_STR (no explicit format) still emits valid default format in DuckDB/SQLite/Presto/BigQuery
        dcon = duckdb.connect()
        dcon.execute("SET TimeZone = 'UTC'")
        scon = sqlite3.connect(":memory:")
        try:
            u1 = exp.select(exp.UnixToStr(this=exp.Literal.number(1704067200)))
            d_sql = u1.copy().sql("duckdb")
            self.assertEqual(dcon.execute(d_sql).fetchone(), ("2024-01-01 00:00:00",), msg=d_sql)
            s_sql = u1.copy().sql("sqlite")
            self.assertEqual(scon.execute(s_sql).fetchone(), ("2024-01-01 00:00:00",), msg=s_sql)
            self.assertEqual(
                u1.copy().sql("presto"),
                "SELECT DATE_FORMAT(FROM_UNIXTIME(1704067200), '%Y-%m-%d %T')",
            )
            self.assertEqual(
                u1.copy().sql("bigquery"),
                "SELECT FORMAT_TIMESTAMP('%Y-%m-%d %H:%M:%S', TIMESTAMP_SECONDS(1704067200))",
            )
            # Doris & StarRocks inherit MySQLParser 2-arg FROM_UNIXTIME -> UnixToStr
            for read_d in ("doris", "starrocks"):
                t_d = parse_one("SELECT FROM_UNIXTIME(1704067200, '%Y-%m-%d')", read=read_d)
                self.assertIsInstance(t_d.expressions[0], exp.UnixToStr)
                self.assertEqual(
                    dcon.execute(t_d.copy().sql("duckdb")).fetchone(),
                    ("2024-01-01",),
                )
        finally:
            dcon.close()
            scon.close()

        # Malformed 0-arg and empty UnixToStr AST safety + copy=False idempotency
        for bad in (
            parse_one("SELECT FROM_UNIXTIME()", read="mysql", error_level=ErrorLevel.IGNORE),
            exp.select(exp.UnixToStr()),
        ):
            for target in (
                "mysql",
                "duckdb",
                "sqlite",
                "postgres",
                "redshift",
                "snowflake",
                "bigquery",
                "clickhouse",
                "presto",
            ):
                with self.subTest(bad=repr(bad), target=target):
                    self.assertIsInstance(bad.copy().sql(target), str)

        for target in (
            "mysql",
            "duckdb",
            "sqlite",
            "postgres",
            "redshift",
            "snowflake",
            "bigquery",
            "clickhouse",
        ):
            with self.subTest(copy_false=target):
                t = parse_one("SELECT FROM_UNIXTIME(1704067200, '%Y-%m-%d')", read="mysql")
                before = repr(t)
                first = t.sql(target, copy=False)
                second = t.sql(target, copy=False)
                self.assertEqual(first, second)
                self.assertEqual(repr(t), before)


if __name__ == "__main__":
    unittest.main()
