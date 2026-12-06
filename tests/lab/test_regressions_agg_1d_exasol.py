import sqlite3
import unittest

import duckdb

import sqlglot
from sqlglot import exp


class TestAgg1dExasolCountIf(unittest.TestCase):
    def setUp(self) -> None:
        self.duck = duckdb.connect(":memory:")
        self.sqlite = sqlite3.connect(":memory:")
        for conn in (self.duck, self.sqlite):
            conn.execute("CREATE TABLE empty_t (grp INT, x INT)")
            conn.execute("CREATE TABLE null_t (grp INT, x INT)")
            conn.execute("INSERT INTO null_t VALUES (1, NULL), (1, NULL)")
            conn.execute("CREATE TABLE mix_t (grp INT, x INT)")
            conn.execute("INSERT INTO mix_t VALUES (1, 10), (1, -5), (2, 0), (2, NULL), (3, NULL)")

    def tearDown(self) -> None:
        self.duck.close()
        self.sqlite.close()

    def test_exasol_count_if_to_count_and_live_parity(self) -> None:
        self.assertEqual(
            sqlglot.transpile(
                "SELECT COUNT_IF(x > 0) FROM mix_t", read="snowflake", write="exasol"
            )[0],
            "SELECT COUNT(IF x > 0 THEN 1 ELSE NULL ENDIF) FROM mix_t",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT COUNT_IF(DISTINCT x > 0) FROM mix_t", read="snowflake", write="exasol"
            )[0],
            "SELECT COUNT(DISTINCT IF x > 0 THEN 1 ELSE NULL ENDIF) FROM mix_t",
        )
        self.assertEqual(exp.CountIf(this=exp.Distinct(expressions=[])).sql("exasol"), "COUNT()")

        # Live DuckDB 2.0.1 & SQLite 3.53.1 parity vs ANSI COUNT(*) FILTER (returns 0 on empty/all-NULL)
        for tbl in ("empty_t", "null_t"):
            ex_sql = sqlglot.transpile(
                f"SELECT COUNT_IF(x > 0) FROM {tbl}", read="snowflake", write="exasol"
            )[0]
            duck_exec = sqlglot.transpile(ex_sql, read="exasol", write="duckdb")[0]
            sqlite_exec = sqlglot.transpile(ex_sql, read="exasol", write="sqlite")[0]
            expected = self.duck.execute(
                f"SELECT COUNT(*) FILTER (WHERE x > 0) FROM {tbl}"
            ).fetchall()
            self.assertEqual(expected, [(0,)])
            self.assertEqual(self.duck.execute(duck_exec).fetchall(), expected)
            self.assertEqual(self.sqlite.execute(sqlite_exec).fetchall(), expected)

        grp_sql = sqlglot.transpile(
            "SELECT grp, COUNT_IF(x > 0) FROM mix_t GROUP BY grp ORDER BY grp",
            read="snowflake",
            write="exasol",
        )[0]
        duck_grp = sqlglot.transpile(grp_sql, read="exasol", write="duckdb")[0]
        sqlite_grp = sqlglot.transpile(grp_sql, read="exasol", write="sqlite")[0]
        expected_grp = [(1, 1), (2, 0), (3, 0)]
        self.assertEqual(self.duck.execute(duck_grp).fetchall(), expected_grp)
        self.assertEqual(self.sqlite.execute(sqlite_grp).fetchall(), expected_grp)

        # copy=False AST immutability
        parsed = sqlglot.parse_one("SELECT COUNT_IF(x > 0) FROM mix_t", read="snowflake")
        before = repr(parsed)
        self.assertEqual(parsed.sql("exasol", copy=False), parsed.sql("exasol", copy=False))
        self.assertEqual(repr(parsed), before)


if __name__ == "__main__":
    unittest.main()
