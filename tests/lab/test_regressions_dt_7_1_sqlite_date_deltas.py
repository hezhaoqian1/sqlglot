import sqlite3
import unittest

import duckdb

from sqlglot import ErrorLevel, UnsupportedError, exp, parse_one


class TestDT71SQLiteDateDeltas(unittest.TestCase):
    def test_spark_bigquery_snowflake_date_deltas_live_sqlite_and_duckdb(self):
        cases = [
            # Spark / Hive 2-arg DATE_ADD / DATE_SUB (exp.TsOrDsAdd)
            ("spark", "SELECT DATE_ADD('2024-01-15', 5)", "2024-01-20"),
            ("spark", "SELECT DATE_SUB('2024-01-15', 5)", "2024-01-10"),
            ("spark", "SELECT DATE_ADD('2024-01-15', -3)", "2024-01-12"),
            ("spark", "SELECT DATE_ADD('2024-01-15 10:20:30', 5)", "2024-01-20"),
            ("hive", "SELECT DATE_ADD('2024-02-28', 1)", "2024-02-29"),
            ("spark", "SELECT DATE_ADD(NULL, 5)", None),
            # Spark 3-arg DATE_ADD (exp.TimestampAdd)
            ("spark", "SELECT DATE_ADD(DAY, 5, '2024-01-15')", "2024-01-20 00:00:00"),
            ("spark", "SELECT DATE_ADD(WEEK, 2, '2024-01-15')", "2024-01-29 00:00:00"),
            ("spark", "SELECT DATE_ADD(MONTH, 1, '2024-01-31')", "2024-02-29 00:00:00"),
            ("spark", "SELECT DATE_ADD(QUARTER, 1, '2024-01-15')", "2024-04-15 00:00:00"),
            ("spark", "SELECT DATE_ADD(YEAR, 1, '2024-02-29')", "2025-02-28 00:00:00"),
            ("spark", "SELECT DATE_ADD(HOUR, 3, '2024-01-15 10:00:00')", "2024-01-15 13:00:00"),
            ("spark", "SELECT DATE_ADD(MINUTE, 45, '2024-01-15 10:30:00')", "2024-01-15 11:15:00"),
            ("spark", "SELECT DATE_ADD(SECOND, 90, '2024-01-15 10:00:00')", "2024-01-15 10:01:30"),
            # BigQuery TIMESTAMP_ADD / TIMESTAMP_SUB / DATETIME_ADD / DATETIME_SUB
            (
                "bigquery",
                "SELECT TIMESTAMP_ADD(TIMESTAMP '2024-01-15 10:00:00', INTERVAL 3 HOUR)",
                "2024-01-15 13:00:00",
            ),
            (
                "bigquery",
                "SELECT TIMESTAMP_SUB(TIMESTAMP '2024-01-15 10:00:00', INTERVAL 3 HOUR)",
                "2024-01-15 07:00:00",
            ),
            (
                "bigquery",
                "SELECT DATETIME_ADD(DATETIME '2024-01-31 10:30:00', INTERVAL 1 MONTH)",
                "2024-02-29 10:30:00",
            ),
            (
                "bigquery",
                "SELECT DATETIME_SUB(DATETIME '2024-01-15 10:30:00', INTERVAL 2 WEEK)",
                "2024-01-01 10:30:00",
            ),
            (
                "bigquery",
                "SELECT DATETIME_SUB(DATETIME '2024-04-15 10:30:00', INTERVAL 1 QUARTER)",
                "2024-01-15 10:30:00",
            ),
            (
                "bigquery",
                "SELECT DATETIME_ADD(CAST(NULL AS DATETIME), INTERVAL 2 DAY)",
                None,
            ),
            # Spark ADD_MONTHS (clamps month-end without preserving EOM)
            ("spark", "SELECT ADD_MONTHS(DATE '2024-01-31', 1)", "2024-02-29"),
            ("spark", "SELECT ADD_MONTHS(DATE '2024-02-29', 1)", "2024-03-29"),
            ("spark", "SELECT ADD_MONTHS(DATE '2024-03-31', -1)", "2024-02-29"),
            # Snowflake / Oracle ADD_MONTHS (preserve_end_of_month=True)
            ("snowflake", "SELECT ADD_MONTHS(DATE '2024-01-31', 1)", "2024-02-29"),
            ("snowflake", "SELECT ADD_MONTHS(DATE '2024-02-29', 1)", "2024-03-31"),
            ("snowflake", "SELECT ADD_MONTHS(DATE '2024-02-15', 1)", "2024-03-15"),
            ("snowflake", "SELECT ADD_MONTHS(DATE '2024-03-31', -1)", "2024-02-29"),
            (
                "snowflake",
                "SELECT ADD_MONTHS(TIMESTAMP '2024-02-29 10:30:45', 1)",
                "2024-03-31 10:30:45",
            ),
            ("snowflake", "SELECT ADD_MONTHS(CAST(NULL AS DATE), 1)", None),
            ("oracle", "SELECT ADD_MONTHS(DATE '2024-02-29', 1)", "2024-03-31"),
            # Redshift DATEADD / ADD_MONTHS (TsOrDsAdd with return_type=TIMESTAMP) must preserve time
            (
                "redshift",
                "SELECT DATEADD(HOUR, 3, TIMESTAMP '2024-01-15 10:00:00')",
                "2024-01-15 13:00:00",
            ),
            (
                "redshift",
                "SELECT DATEADD(DAY, 1, TIMESTAMP '2024-01-15 10:00:00')",
                "2024-01-16 10:00:00",
            ),
            (
                "redshift",
                "SELECT ADD_MONTHS(TIMESTAMP '2024-01-15 10:00:00', 1)",
                "2024-02-15 10:00:00",
            ),
        ]

        scon = sqlite3.connect(":memory:")
        dcon = duckdb.connect()
        dcon.execute("SET TimeZone = 'UTC'")
        try:
            for read_dialect, sql, expected in cases:
                with self.subTest(read=read_dialect, sql=sql):
                    tree = parse_one(sql, read=read_dialect)
                    sqlite_sql = tree.copy().sql("sqlite", unsupported_level=ErrorLevel.RAISE)
                    self.assertEqual(
                        scon.execute(sqlite_sql).fetchone(), (expected,), msg=sqlite_sql
                    )

            # Live DuckDB vs SQLite parity on dynamic column offsets
            scon.execute("CREATE TABLE t (d TEXT, ts TEXT, n INTEGER)")
            scon.execute("INSERT INTO t VALUES ('2024-01-15', '2024-01-15 10:00:00', 5)")
            dcon.execute("CREATE TABLE t (d DATE, ts TIMESTAMP, n INTEGER)")
            dcon.execute(
                "INSERT INTO t VALUES (DATE '2024-01-15', TIMESTAMP '2024-01-15 10:00:00', 5)"
            )

            for read_dialect, sql in (
                ("spark", "SELECT DATE_ADD(d, n) FROM t"),
                ("spark", "SELECT DATE_SUB(d, n) FROM t"),
                ("bigquery", "SELECT DATETIME_ADD(ts, INTERVAL n HOUR) FROM t"),
                ("bigquery", "SELECT DATETIME_SUB(ts, INTERVAL n HOUR) FROM t"),
            ):
                with self.subTest(col_parity=sql):
                    tree = parse_one(sql, read=read_dialect)
                    s_sql = tree.copy().sql("sqlite", unsupported_level=ErrorLevel.RAISE)
                    d_sql = tree.copy().sql("duckdb", unsupported_level=ErrorLevel.RAISE)
                    s_val = scon.execute(s_sql).fetchone()[0]
                    d_raw = dcon.execute(d_sql).fetchone()[0]
                    d_val = (
                        d_raw.date().isoformat()
                        if len(s_val) == 10 and hasattr(d_raw, "date")
                        else str(d_raw)
                    )
                    self.assertEqual(s_val, d_val, msg=f"sqlite={s_sql} duckdb={d_sql}")
        finally:
            scon.close()
            dcon.close()

    def test_version_gate_malformed_and_copy_false_immutability(self):
        # Pre-3.46 SQLite warns when month clamping is needed
        with self.assertRaises(UnsupportedError):
            parse_one("SELECT ADD_MONTHS(DATE '2024-01-31', 1)", read="spark").sql(
                "sqlite, version=3.45", unsupported_level=ErrorLevel.RAISE
            )

        # Sub-second / unsupported SQLite date arithmetic units warn instead of silently returning NULL
        for unit in ("MILLISECOND", "MICROSECOND"):
            with self.subTest(unsupported_unit=unit):
                with self.assertRaises(UnsupportedError):
                    parse_one(
                        f"SELECT TIMESTAMP_ADD(TIMESTAMP '2024-01-15 10:00:00', INTERVAL 500 {unit})",
                        read="bigquery",
                    ).sql("sqlite", unsupported_level=ErrorLevel.RAISE)

        # Malformed Interval(this=None) does not crash or emit '(INTERVAL DAY) || ...'
        bad_interval = exp.select(
            exp.DateAdd(this=exp.column("d"), expression=exp.Interval(unit=exp.var("DAY")))
        )
        self.assertIsInstance(bad_interval.sql("sqlite"), str)

        # Malformed 0/1-arg ASTs do not crash SQLite generator
        for empty in (
            exp.select(exp.TsOrDsAdd()),
            exp.select(exp.TimestampAdd()),
            exp.select(exp.TimestampSub()),
            exp.select(exp.DatetimeAdd()),
            exp.select(exp.DatetimeSub()),
            exp.select(exp.AddMonths()),
            exp.select(exp.DateAdd()),
            exp.select(exp.DateSub()),
        ):
            with self.subTest(empty=repr(empty)):
                self.assertIsInstance(empty.copy().sql("sqlite"), str)

        # copy=False AST immutability and parent pointer preservation
        for read_dialect, sql in (
            ("spark", "SELECT DATE_ADD('2024-01-15', 5)"),
            ("spark", "SELECT DATE_SUB('2024-01-15', 5)"),
            ("bigquery", "SELECT DATETIME_SUB(DATETIME '2024-01-15 10:00:00', INTERVAL 2 WEEK)"),
            ("snowflake", "SELECT ADD_MONTHS(DATE '2024-02-29', 1)"),
        ):
            with self.subTest(copy_false=sql):
                t = parse_one(sql, read=read_dialect)
                node = t.expressions[0]
                orig_this_parent = node.this.parent
                orig_expr_parent = node.expression.parent
                before = repr(t)
                first = t.sql("sqlite", copy=False)
                second = t.sql("sqlite", copy=False)
                self.assertEqual(first, second)
                self.assertEqual(repr(t), before)
                self.assertIs(node.this.parent, orig_this_parent)
                self.assertIs(node.expression.parent, orig_expr_parent)


if __name__ == "__main__":
    unittest.main()
