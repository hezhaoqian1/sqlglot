import datetime
import unittest

import duckdb

from sqlglot import Dialects, ErrorLevel, UnsupportedError, exp, parse_one


class TestDT4PostgresTimeMappingAndStrictFormatLeak(unittest.TestCase):
    def test_postgres_time_mapping_live_duckdb_and_roundtrips(self):
        dcon = duckdb.connect()
        try:
            # Previously: Dy -> '%uy' ('7y'), Day -> '%uay' ('7ay'), FMDay -> 'FM%uay' ('FM7ay'),
            # ID -> 'I%u' ('I7'), Mon/Month/FMMonth/HH/AM unmapped!
            cases = [
                ("2024-01-07 15:04:05", "Dy", "Sun"),
                ("2024-01-07 15:04:05", "DY", "Sun"),
                ("2024-01-07 15:04:05", "FMDy", "Sun"),
                ("2024-01-07 15:04:05", "Day", "Sunday"),
                ("2024-01-07 15:04:05", "DAY", "Sunday"),
                ("2024-01-07 15:04:05", "FMDay", "Sunday"),
                ("2024-01-07 15:04:05", "Mon", "Jan"),
                ("2024-01-07 15:04:05", "MON", "Jan"),
                ("2024-01-07 15:04:05", "FMMon", "Jan"),
                ("2024-01-07 15:04:05", "Month", "January"),
                ("2024-01-07 15:04:05", "MONTH", "January"),
                ("2024-01-07 15:04:05", "FMMonth", "January"),
                ("2024-01-07 15:04:05", "ID", "7"),
                ("2024-01-01 15:04:05", "ID", "1"),
                ("2024-01-07 15:04:05", "id", "7"),
                ("2024-01-07 15:04:05", "DD Mon YYYY HH:MI AM", "07 Jan 2024 03:04 PM"),
                ("2024-01-07 15:04:05", "hh24:mi:ss", "15:04:05"),
                ("2024-01-07 03:04:05", "hh12:mi AM", "03:04 AM"),
                ("2024-01-07 03:04:05", "hh:mi AM", "03:04 AM"),
            ]
            for ts, fmt, expected in cases:
                pg_sql = f"SELECT TO_CHAR(TIMESTAMP '{ts}', '{fmt}')"
                duck_sql = parse_one(pg_sql, read="postgres").sql(
                    "duckdb", unsupported_level=ErrorLevel.RAISE
                )
                with self.subTest(fmt=fmt, ts=ts):
                    self.assertEqual(
                        dcon.execute(duck_sql).fetchone(),
                        (expected,),
                        msg=f"pg={pg_sql} duck={duck_sql}",
                    )

            # TO_TIMESTAMP with Mon, HH, AM parses cleanly in DuckDB
            pg_ts = "SELECT TO_TIMESTAMP('05 Dec 2000 10:00 AM', 'DD Mon YYYY HH:MI AM')"
            duck_ts = parse_one(pg_ts, read="postgres").sql(
                "duckdb", unsupported_level=ErrorLevel.RAISE
            )
            self.assertEqual(
                dcon.execute(duck_ts).fetchone(),
                (datetime.datetime(2000, 12, 5, 10, 0, 0),),
                msg=duck_ts,
            )

            # A -> B -> A semantic round-trips: Postgres -> mid -> Postgres -> DuckDB
            for fmt, expected, mids in (
                ("DD Mon YYYY", "07 Jan 2024", ("duckdb", "bigquery", "snowflake")),
                ("FMDay, FMMonth DD, YYYY", "Sunday, January 07, 2024", ("duckdb", "bigquery")),
                ("ID", "7", ("duckdb", "bigquery")),
                ("DD Mon YYYY HH:MI AM", "07 Jan 2024 03:04 PM", ("duckdb", "snowflake", "presto")),
            ):
                pg_src = f"SELECT TO_CHAR(TIMESTAMP '2024-01-07 15:04:05', '{fmt}')"
                for mid in mids:
                    with self.subTest(roundtrip_mid=mid, fmt=fmt):
                        s1 = parse_one(pg_src, read="postgres").sql(
                            mid, unsupported_level=ErrorLevel.RAISE
                        )
                        s2 = parse_one(s1, read=mid).sql(
                            "postgres", unsupported_level=ErrorLevel.RAISE
                        )
                        s3_duck = parse_one(s2, read="postgres").sql(
                            "duckdb", unsupported_level=ErrorLevel.RAISE
                        )
                        self.assertEqual(
                            dcon.execute(s3_duck).fetchone(),
                            (expected,),
                            msg=f"mid={mid} s1={s1} s2={s2} s3={s3_duck}",
                        )
        finally:
            dcon.close()

    def test_no_mstrict_leak_in_any_named_dialect_while_base_ir_preserved(self):
        spark_queries = [
            "SELECT TO_TIMESTAMP('2024-01-15 03:04:05', 'yyyy-MM-dd HH:mm:ss')",
            "SELECT TO_DATE('2024-01-15', 'yyyy-MM-dd')",
            "SELECT UNIX_TIMESTAMP('2024-01-15 03:04:05', 'yyyy-MM-dd HH:mm:ss')",
            "SELECT FROM_UNIXTIME(1704067200, 'yyyy-MM-dd HH:mm:ss')",
        ]
        named_dialects = [d.value for d in Dialects if d.value]
        for sql in spark_queries:
            tree = parse_one(sql, read="spark")
            for target in named_dialects:
                with self.subTest(sql=sql, target=target):
                    out = tree.copy().sql(target, unsupported_level=ErrorLevel.IGNORE)
                    self.assertNotIn("strict", out, msg=f"target={target} sql={sql} out={out}")

        # Base dialect ("") still preserves internal %mstrict IR
        self.assertIn(
            "%mstrict",
            parse_one("SELECT TO_TIMESTAMP('2024-01-15', 'yyyy-MM-dd')", read="spark").sql(""),
        )

        # SingleStore UNIX_TIMESTAMP warns on format and does not emit a bogus 2nd arg
        ss_src = parse_one(
            "SELECT UNIX_TIMESTAMP('2024-01-15 03:04:05', 'yyyy-MM-dd HH:mm:ss')", read="spark"
        )
        with self.assertRaises(UnsupportedError):
            ss_src.copy().sql("singlestore", unsupported_level=ErrorLevel.RAISE)
        self.assertEqual(
            ss_src.copy().sql("singlestore", unsupported_level=ErrorLevel.IGNORE),
            "SELECT UNIX_TIMESTAMP('2024-01-15 03:04:05')",
        )

        # Dynamic column format must not be corrupted by INVERSE_TIME_TRIE (e.g. Drill 'T' -> "''T''")
        self.assertEqual(
            exp.select(exp.UnixToStr(this=exp.column("x"), format=exp.column("FMT"))).sql("drill"),
            "SELECT UNIX_TO_STR(x, FMT)",
        )
        self.assertEqual(
            exp.select(exp.StrToUnix(this=exp.column("x"), format=exp.column("FMT"))).sql("drill"),
            "SELECT STR_TO_UNIX(x, FMT)",
        )

        # Dynamic column format & copy=False AST immutability
        for target in ("sqlite", "tsql", "postgres", "duckdb", "singlestore", "drill"):
            with self.subTest(copy_false=target):
                t = exp.select(exp.StrToTime(this=exp.column("x"), format=exp.column("fmt")))
                before = repr(t)
                first = t.sql(target, copy=False)
                second = t.sql(target, copy=False)
                self.assertEqual(first, second)
                self.assertEqual(repr(t), before)


if __name__ == "__main__":
    unittest.main()
