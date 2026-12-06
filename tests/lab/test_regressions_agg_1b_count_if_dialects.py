import sqlite3
import unittest

import duckdb

import sqlglot
from sqlglot import exp


class TestAgg1bCountIfDialects(unittest.TestCase):
    def setUp(self) -> None:
        self.duck = duckdb.connect(":memory:")
        self.sqlite = sqlite3.connect(":memory:")
        for conn in (self.duck, self.sqlite):
            conn.execute("CREATE TABLE empty_t (id INT, grp INT, x INT, y INT)")
            conn.execute("CREATE TABLE null_t (id INT, grp INT, x INT, y INT)")
            conn.execute("INSERT INTO null_t VALUES (1, 1, NULL, 1), (2, 1, NULL, 2)")
            conn.execute("CREATE TABLE false_t (id INT, grp INT, x INT, y INT)")
            conn.execute("INSERT INTO false_t VALUES (1, 1, -2, 1), (2, 1, 0, 2)")
            conn.execute("CREATE TABLE mix_t (id INT, grp INT, x INT, y INT)")
            conn.execute(
                "INSERT INTO mix_t VALUES "
                "(1, 1, -2, 1), (2, 1, 0, 2), (3, 2, 3, 3), (4, 2, 5, 4), (5, 3, NULL, 5)"
            )

    def tearDown(self) -> None:
        self.duck.close()
        self.sqlite.close()

    def test_count_if_crashing_dialects_live_db_parity(self) -> None:
        # Dialects that previously emitted invalid COUNT_IF(...) now emit valid
        # COUNT(IF/CASE(..., 1, NULL)). Every dialect's generated SQL is executed
        # live against DuckDB 2.0.1 (and SQLite 3.53.1 for ANSI CASE dialects)
        # and compared row-for-row against the ANSI COUNT(*) FILTER oracle.
        dialect_specs = [
            ("mysql", "COUNT(IF(x > 0, 1, NULL))", False),
            ("doris", "COUNT(IF(x > 0, 1, NULL))", False),
            ("starrocks", "COUNT(IF(x > 0, 1, NULL))", False),
            ("oracle", "COUNT(CASE WHEN x > 0 THEN 1 ELSE NULL END)", True),
            ("teradata", "COUNT(CASE WHEN x > 0 THEN 1 ELSE NULL END)", True),
            ("hive", "COUNT(IF(x > 0, 1, NULL))", False),
            ("spark2", "COUNT(IF(x > 0, 1, NULL))", False),
        ]

        for target, expected_agg, check_sqlite in dialect_specs:
            # 1. COUNT_IF(x > 0) on empty, all-NULL, all-FALSE, and mixed tables
            for tbl in ("empty_t", "null_t", "false_t", "mix_t"):
                with self.subTest(target=target, table=tbl):
                    sql_out = sqlglot.transpile(
                        f"SELECT COUNT_IF(x > 0) FROM {tbl}",
                        read="snowflake",
                        write=target,
                    )[0]
                    self.assertEqual(sql_out, f"SELECT {expected_agg} FROM {tbl}")
                    oracle = f"SELECT COUNT(*) FILTER (WHERE x > 0) FROM {tbl}"
                    expected_rows = self.duck.execute(oracle).fetchall()
                    self.assertEqual(self.duck.execute(sql_out).fetchall(), expected_rows)
                    if check_sqlite:
                        self.assertEqual(self.sqlite.execute(sql_out).fetchall(), expected_rows)

            # 2. GROUP BY with empty-match groups (grp=1 all <=0, grp=2 positive, grp=3 NULL)
            with self.subTest(target=target, mode="group_by"):
                sql_grp = sqlglot.transpile(
                    "SELECT grp, COUNT_IF(x > 0) FROM mix_t GROUP BY grp ORDER BY grp",
                    read="snowflake",
                    write=target,
                )[0]
                oracle_grp = (
                    "SELECT grp, COUNT(*) FILTER (WHERE x > 0) FROM mix_t GROUP BY grp ORDER BY grp"
                )
                expected_grp = self.duck.execute(oracle_grp).fetchall()
                self.assertEqual(expected_grp, [(1, 0), (2, 2), (3, 0)])
                self.assertEqual(self.duck.execute(sql_grp).fetchall(), expected_grp)
                if check_sqlite:
                    self.assertEqual(self.sqlite.execute(sql_grp).fetchall(), expected_grp)

            # 3. Cross-dialect source parity: BigQuery COUNTIF and ClickHouse countIf
            for read_dialect, src_sql in (
                ("bigquery", "SELECT COUNTIF(x > 0) FROM empty_t"),
                ("clickhouse", "SELECT countIf(x > 0) FROM mix_t"),
            ):
                with self.subTest(target=target, read_dialect=read_dialect):
                    tbl_name = "empty_t" if read_dialect == "bigquery" else "mix_t"
                    sql_src = sqlglot.transpile(src_sql, read=read_dialect, write=target)[0]
                    self.assertEqual(sql_src, f"SELECT {expected_agg} FROM {tbl_name}")
                    oracle = f"SELECT COUNT(*) FILTER (WHERE x > 0) FROM {tbl_name}"
                    expected_rows = self.duck.execute(oracle).fetchall()
                    self.assertEqual(self.duck.execute(sql_src).fetchall(), expected_rows)
                    if check_sqlite:
                        self.assertEqual(self.sqlite.execute(sql_src).fetchall(), expected_rows)

            # 4. COUNT_IF(DISTINCT x > 0) live execution across all 4 tables
            for tbl, expected_val in (("empty_t", 0), ("null_t", 0), ("false_t", 0), ("mix_t", 1)):
                with self.subTest(target=target, distinct_table=tbl):
                    sql_d = sqlglot.transpile(
                        f"SELECT COUNT_IF(DISTINCT x > 0) FROM {tbl}",
                        read="snowflake",
                        write=target,
                    )[0]
                    self.assertIn("COUNT(DISTINCT ", sql_d)
                    self.assertEqual(self.duck.execute(sql_d).fetchall(), [(expected_val,)])
                    if check_sqlite:
                        self.assertEqual(self.sqlite.execute(sql_d).fetchall(), [(expected_val,)])

            # 5. Empty Distinct does not crash, and copy=False preserves AST
            with self.subTest(target=target, mode="copy_false"):
                empty_d = exp.CountIf(this=exp.Distinct(expressions=[]))
                self.assertEqual(empty_d.sql(target), "COUNT()")
                parsed = sqlglot.parse_one("SELECT COUNT_IF(x > 0) FROM mix_t", read="snowflake")
                before = repr(parsed)
                self.assertEqual(
                    parsed.sql(target, copy=False), f"SELECT {expected_agg} FROM mix_t"
                )
                self.assertEqual(repr(parsed), before)

    def test_spark3_and_databricks_keep_native_count_if(self) -> None:
        for target in ("spark", "databricks"):
            with self.subTest(target=target):
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT COUNT_IF(x > 0) FROM mix_t", read="snowflake", write=target
                    )[0],
                    "SELECT COUNT_IF(x > 0) FROM mix_t",
                )
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT COUNT_IF(DISTINCT x > 0) FROM mix_t",
                        read="snowflake",
                        write=target,
                    )[0],
                    "SELECT COUNT_IF(DISTINCT x > 0) FROM mix_t",
                )


if __name__ == "__main__":
    unittest.main()
