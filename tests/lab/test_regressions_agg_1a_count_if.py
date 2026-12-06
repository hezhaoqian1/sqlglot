import sqlite3
import unittest

import duckdb

import sqlglot
from sqlglot import exp


class TestAgg1aCountIf(unittest.TestCase):
    def setUp(self) -> None:
        self.duck = duckdb.connect(":memory:")
        self.sqlite = sqlite3.connect(":memory:")
        for conn in (self.duck, self.sqlite):
            conn.execute("CREATE TABLE empty_t (id INT, x INT, y INT)")
            conn.execute("CREATE TABLE null_t (id INT, x INT, y INT)")
            conn.execute("INSERT INTO null_t VALUES (1, NULL, 1), (2, NULL, 2)")
            conn.execute("CREATE TABLE false_t (id INT, x INT, y INT)")
            conn.execute("INSERT INTO false_t VALUES (1, -2, 1), (2, 0, 2)")
            conn.execute("CREATE TABLE mix_t (id INT, x INT, y INT)")
            conn.execute(
                "INSERT INTO mix_t VALUES (1, -2, 1), (2, 0, 2), (3, 3, 3), (4, 5, 4), (5, NULL, 5)"
            )

    def tearDown(self) -> None:
        self.duck.close()
        self.sqlite.close()

    def _assert_sqlite_matches_duck_oracle(
        self, query: str, duck_oracle: str, read: str = "snowflake"
    ) -> str:
        sqlite_sql = sqlglot.transpile(query, read=read, write="sqlite")[0]
        duck_rows = self.duck.execute(duck_oracle).fetchall()
        sqlite_rows = self.sqlite.execute(sqlite_sql).fetchall()
        self.assertEqual(sqlite_rows, duck_rows, f"Mismatch for {query} -> {sqlite_sql}")
        return sqlite_sql

    def test_count_if_empty_table_filter_window_and_distinct_live_parity(self) -> None:
        # 1. Empty table MUST return 0, not NULL (matches Snowflake/BigQuery/Presto/Spark & COUNT(*) FILTER)
        sql_empty = self._assert_sqlite_matches_duck_oracle(
            "SELECT COUNT_IF(x > 0) FROM empty_t",
            "SELECT COUNT(*) FILTER (WHERE x > 0) FROM empty_t",
        )
        self.assertEqual(sql_empty, "SELECT COUNT(IIF(x > 0, 1, NULL)) FROM empty_t")
        self.assertEqual(self.sqlite.execute(sql_empty).fetchall(), [(0,)])

        # 2. All-NULL, all-FALSE, and mixed rows
        self._assert_sqlite_matches_duck_oracle(
            "SELECT COUNT_IF(x > 0) FROM null_t",
            "SELECT COUNT(*) FILTER (WHERE x > 0) FROM null_t",
        )
        self._assert_sqlite_matches_duck_oracle(
            "SELECT COUNT_IF(x > 0) FROM false_t",
            "SELECT COUNT(*) FILTER (WHERE x > 0) FROM false_t",
        )
        self._assert_sqlite_matches_duck_oracle(
            "SELECT COUNT_IF(x > 0) FROM mix_t",
            "SELECT COUNT(*) FILTER (WHERE x > 0) FROM mix_t",
        )

        # 3. 0-matching FILTER MUST return 0, not NULL
        sql_filter0 = self._assert_sqlite_matches_duck_oracle(
            "SELECT COUNT_IF(x > 0) FILTER (WHERE y < -99) FROM mix_t",
            "SELECT COUNT(*) FILTER (WHERE x > 0 AND y < -99) FROM mix_t",
            read="duckdb",
        )
        self.assertEqual(
            sql_filter0,
            "SELECT COUNT(IIF(x > 0, 1, NULL)) FILTER(WHERE y < -99) FROM mix_t",
        )
        self.assertEqual(self.sqlite.execute(sql_filter0).fetchall(), [(0,)])

        # 4. Empty window frame on first row MUST return 0, not NULL
        self._assert_sqlite_matches_duck_oracle(
            "SELECT id, COUNT_IF(x > 0) OVER ("
            "ORDER BY id ROWS BETWEEN 2 PRECEDING AND 1 PRECEDING) "
            "FROM mix_t ORDER BY id",
            "SELECT id, COUNT(*) FILTER (WHERE x > 0) OVER ("
            "ORDER BY id ROWS BETWEEN 2 PRECEDING AND 1 PRECEDING) "
            "FROM mix_t ORDER BY id",
        )

        # 5. COUNT_IF(DISTINCT ...) across empty, all-NULL, all-FALSE, and mixed tables
        for tbl, expected in (("empty_t", 0), ("null_t", 0), ("false_t", 0), ("mix_t", 1)):
            with self.subTest(table=tbl):
                sql_d = self._assert_sqlite_matches_duck_oracle(
                    f"SELECT COUNT_IF(DISTINCT x > 0) FROM {tbl}",
                    f"SELECT COUNT(DISTINCT CASE WHEN x > 0 THEN 1 ELSE NULL END) FROM {tbl}",
                )
                self.assertEqual(sql_d, f"SELECT COUNT(DISTINCT IIF(x > 0, 1, NULL)) FROM {tbl}")
                self.assertEqual(self.sqlite.execute(sql_d).fetchall(), [(expected,)])

        # 6. COUNT_IF(DISTINCT ...) with FILTER
        self._assert_sqlite_matches_duck_oracle(
            "SELECT COUNT_IF(DISTINCT x > 0) FILTER (WHERE y >= 3) FROM mix_t",
            "SELECT COUNT(DISTINCT CASE WHEN x > 0 AND y >= 3 THEN 1 ELSE NULL END) FROM mix_t",
            read="duckdb",
        )
        self._assert_sqlite_matches_duck_oracle(
            "SELECT COUNT_IF(DISTINCT x > 0) FILTER (WHERE y < -99) FROM mix_t",
            "SELECT COUNT(DISTINCT CASE WHEN x > 0 AND y < -99 THEN 1 ELSE NULL END) FROM mix_t",
            read="duckdb",
        )

    def test_postgres_family_count_if_uses_count_case(self) -> None:
        query = "SELECT COUNT_IF(x > 0) FROM empty_t"
        for dialect in ("postgres", "redshift", "materialize", "risingwave"):
            with self.subTest(dialect=dialect):
                pg_sql = sqlglot.transpile(query, read="snowflake", write=dialect)[0]
                self.assertEqual(pg_sql, "SELECT COUNT(CASE WHEN x > 0 THEN 1 ELSE NULL END) FROM empty_t")
                # Standard SQL COUNT(CASE ...) executes identically in DuckDB and returns 0
                self.assertEqual(self.duck.execute(pg_sql).fetchall(), [(0,)])

        # Empty DISTINCT CountIf does not raise IndexError
        empty_distinct = exp.CountIf(this=exp.Distinct(expressions=[]))
        self.assertEqual(empty_distinct.sql("postgres"), "COUNT()")
        self.assertEqual(empty_distinct.sql("sqlite"), "COUNT()")

        # DISTINCT preserved in Postgres/Redshift
        self.assertEqual(
            sqlglot.transpile("SELECT COUNT_IF(DISTINCT x > 0) FROM mix_t", write="postgres")[0],
            "SELECT COUNT(DISTINCT CASE WHEN x > 0 THEN 1 ELSE NULL END) FROM mix_t",
        )

    def test_tsql_fabric_count_if_distinct_ensure_bools_and_immutability(self) -> None:
        # 1. Bare column / numeric predicate gets <> 0 in T-SQL & Fabric
        for dialect in ("tsql", "fabric"):
            with self.subTest(dialect=dialect):
                self.assertEqual(
                    sqlglot.transpile("SELECT COUNT_IF(flag) FROM t", read="snowflake", write=dialect)[0],
                    "SELECT COUNT(IIF(flag <> 0, 1, NULL)) FROM t",
                )
                self.assertEqual(
                    sqlglot.transpile("SELECT COUNT_IF(x > 0) FROM t", read="snowflake", write=dialect)[0],
                    "SELECT COUNT(IIF(x > 0, 1, NULL)) FROM t",
                )
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT COUNT_IF(DISTINCT x > 0) FROM t", read="snowflake", write=dialect
                    )[0],
                    "SELECT COUNT(DISTINCT IIF(x > 0, 1, NULL)) FROM t",
                )
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT COUNT_IF(DISTINCT flag) FROM t", read="snowflake", write=dialect
                    )[0],
                    "SELECT COUNT(DISTINCT IIF(flag <> 0, 1, NULL)) FROM t",
                )
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT COUNT_IF(DISTINCT x > 0) FILTER (WHERE y = 1) FROM t",
                        read="duckdb",
                        write=dialect,
                    )[0],
                    "SELECT COUNT(DISTINCT IIF(y = 1 AND x > 0, 1, NULL)) FROM t",
                )

        # 2. copy=False AST immutability on TSQLGenerator.countif_sql and dialect.no_filter_sql
        cases = [
            ("SELECT COUNT_IF(x > 0) FROM t", "tsql"),
            ("SELECT COUNT_IF(x > 0) FROM t", "sqlite"),
            ("SELECT COUNT_IF(x > 0) FROM t", "postgres"),
            ("SELECT COUNT(*) FILTER (WHERE y = 1) FROM t", "tsql"),
            ("SELECT SUM(x) FILTER (WHERE y = 1) FROM t", "tsql"),
            ("SELECT COUNT_IF(x > 0) FILTER (WHERE y = 1) FROM t", "tsql"),
            ("SELECT COUNT_IF(DISTINCT x > 0) FILTER (WHERE y = 1) FROM t", "tsql"),
            ("SELECT PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY x) FILTER (WHERE y = 1) FROM t", "snowflake"),
            ("SELECT ARRAY_AGG(x) FILTER (WHERE y = 1) FROM t", "bigquery"),
        ]
        for sql, target in cases:
            with self.subTest(sql=sql, target=target):
                parsed = sqlglot.parse_one(sql, read="duckdb")
                before = repr(parsed)
                first = parsed.sql(target, copy=False)
                second = parsed.sql(target, copy=False)
                self.assertEqual(first, second)
                self.assertEqual(repr(parsed), before)


        # 3. no_filter_sql preserves parent/arg_key so BigQuery window detection still works
        win_q = sqlglot.parse_one(
            "SELECT APPROX_PERCENTILE(x, 0.5) FILTER (WHERE x > 0) OVER () FROM t",
            read="trino",
        )
        before_win = repr(win_q)
        for copy_flag in (True, False):
            with (
                self.subTest(copy=copy_flag),
                self.assertRaisesRegex(
                    sqlglot.UnsupportedError, "APPROX_QUANTILES does not support window functions"
                ),
            ):
                win_q.sql(
                    "bigquery",
                    copy=copy_flag,
                    unsupported_level=sqlglot.ErrorLevel.RAISE,
                )
        self.assertEqual(repr(win_q), before_win)

        # Positive control: FILTER inside Window ORDER BY (arg_key != "this") is allowed
        ord_q = sqlglot.parse_one(
            "SELECT ROW_NUMBER() OVER (ORDER BY APPROX_PERCENTILE(x, 0.5) FILTER (WHERE x > 0)) FROM t GROUP BY y",
            read="trino",
        )
        before_ord = repr(ord_q)
        expected_ord = (
            "SELECT ROW_NUMBER() OVER (ORDER BY APPROX_QUANTILES(IF(x > 0, x, NULL), 2)[1] NULLS LAST) "
            "FROM t GROUP BY y"
        )
        self.assertEqual(
            ord_q.sql("bigquery", copy=False, unsupported_level=sqlglot.ErrorLevel.RAISE),
            expected_ord,
        )
        self.assertEqual(
            ord_q.sql("bigquery", copy=False, unsupported_level=sqlglot.ErrorLevel.RAISE),
            expected_ord,
        )
        self.assertEqual(repr(ord_q), before_ord)

    def test_duckdb_legacy_and_singlestore_count_if_live_execution(self) -> None:
        # Both DuckDB < 1.2 (COUNT(CASE WHEN ... THEN 1 ELSE NULL END)) and SingleStore
        # (COUNT(IF(..., 1, NULL))) execute directly in live DuckDB 2.0.1 and must match
        # the ANSI COUNT(*) FILTER oracle (returning 0 on empty tables, all-NULL, and DISTINCT).
        targets = [
            ("duckdb, version=1.0", "COUNT(CASE WHEN x > 0 THEN 1 ELSE NULL END)"),
            ("duckdb, version=1.1", "COUNT(CASE WHEN x > 0 THEN 1 ELSE NULL END)"),
            ("singlestore", "COUNT(IF(x > 0, 1, NULL))"),
        ]
        for target, expected_agg in targets:
            for tbl, oracle in (
                ("empty_t", "SELECT COUNT(*) FILTER (WHERE x > 0) FROM empty_t"),
                ("null_t", "SELECT COUNT(*) FILTER (WHERE x > 0) FROM null_t"),
                ("false_t", "SELECT COUNT(*) FILTER (WHERE x > 0) FROM false_t"),
                ("mix_t", "SELECT COUNT(*) FILTER (WHERE x > 0) FROM mix_t"),
            ):
                with self.subTest(target=target, table=tbl):
                    sql_out = sqlglot.transpile(
                        f"SELECT COUNT_IF(x > 0) FROM {tbl}",
                        read="snowflake",
                        write=target,
                    )[0]
                    self.assertEqual(sql_out, f"SELECT {expected_agg} FROM {tbl}")
                    self.assertEqual(
                        self.duck.execute(sql_out).fetchall(),
                        self.duck.execute(oracle).fetchall(),
                    )

            # COUNT_IF(DISTINCT ...) live execution on empty_t and mix_t
            for tbl, expected_val in (("empty_t", 0), ("null_t", 0), ("false_t", 0), ("mix_t", 1)):
                with self.subTest(target=target, distinct_table=tbl):
                    sql_d = sqlglot.transpile(
                        f"SELECT COUNT_IF(DISTINCT x > 0) FROM {tbl}",
                        read="snowflake",
                        write=target,
                    )[0]
                    self.assertIn("COUNT(DISTINCT ", sql_d)
                    self.assertEqual(self.duck.execute(sql_d).fetchall(), [(expected_val,)])

            # Empty Distinct must not raise IndexError, and copy=False must not mutate AST
            empty_d = exp.CountIf(this=exp.Distinct(expressions=[]))
            self.assertEqual(empty_d.sql(target), "COUNT()")
            parsed = sqlglot.parse_one("SELECT COUNT_IF(x > 0) FROM mix_t", read="snowflake")
            before = repr(parsed)
            self.assertEqual(parsed.sql(target, copy=False), f"SELECT {expected_agg} FROM mix_t")
            self.assertEqual(repr(parsed), before)


if __name__ == "__main__":
    unittest.main()
