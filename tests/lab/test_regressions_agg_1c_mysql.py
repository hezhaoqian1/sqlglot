import sqlite3
import unittest

import duckdb

import sqlglot
from sqlglot import exp


class TestAgg1cMysqlLogicalAgg(unittest.TestCase):
    def setUp(self) -> None:
        self.duck = duckdb.connect(":memory:")
        self.sqlite = sqlite3.connect(":memory:")
        datasets = {
            "empty_t": [],
            "null_t": [(1, None, 1), (1, None, 2)],
            "neg_zero_t": [(1, -1, 1), (1, 0, 2)],
            "pos2_t": [(1, 2, 1), (1, 3, 2)],
            "neg_only_t": [(1, -2, 1), (1, -1, 2)],
            "zero_null_t": [(1, 0, 1), (1, None, 2)],
            "neg_null_t": [(1, -5, 1), (1, None, 2)],
            "mix_t": [
                (1, -1, 1),
                (1, 0, 0),
                (2, 2, 1),
                (2, 3, 1),
                (3, 0, 1),
                (3, None, 1),
                (4, None, 0),
                (4, None, 1),
            ],
        }
        for conn in (self.duck, self.sqlite):
            for name, rows in datasets.items():
                conn.execute(f"CREATE TABLE {name} (grp INT, c1 INT, y INT)")
                for row in rows:
                    conn.execute(f"INSERT INTO {name} VALUES (?, ?, ?)", row)

    def tearDown(self) -> None:
        self.duck.close()
        self.sqlite.close()

    @staticmethod
    def _norm_bool(val: object) -> bool | None:
        return None if val is None else bool(val)

    def _assert_bool_rows(self, actual: list[tuple], expected: list[tuple], msg: str) -> None:
        norm_actual = [
            tuple(self._norm_bool(v) if i == len(r) - 1 else v for i, v in enumerate(r))
            for r in actual
        ]
        norm_expected = [
            tuple(self._norm_bool(v) if i == len(r) - 1 else v for i, v in enumerate(r))
            for r in expected
        ]
        self.assertEqual(norm_actual, norm_expected, msg)

    def test_mysql_doris_starrocks_logical_or_and_truthiness_and_live_parity(self) -> None:
        for dialect in ("mysql", "doris", "starrocks"):
            with self.subTest(dialect=dialect):
                # 1. Numeric columns normalize with <> 0 (fixes (-1, 0) -> 0 and (2, 3) = TRUE -> 0)
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT BOOLOR_AGG(c1) FROM neg_zero_t", read="snowflake", write=dialect
                    )[0],
                    "SELECT MAX(c1 <> 0) FROM neg_zero_t",
                )
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT BOOLAND_AGG(c1) FROM neg_zero_t", read="snowflake", write=dialect
                    )[0],
                    "SELECT MIN(c1 <> 0) FROM neg_zero_t",
                )
                # 2. Predicates & boolean literals stay clean (preserves doris SELECT MIN(TRUE))
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT BOOL_OR(c1 > 0), BOOL_AND(TRUE) FROM mix_t",
                        read="postgres",
                        write=dialect,
                    )[0],
                    "SELECT MAX(c1 > 0), MIN(TRUE) FROM mix_t",
                )
                # 3. DISTINCT and inner IGNORE NULLS handled cleanly
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT BOOLOR_AGG(DISTINCT c1) FROM mix_t",
                        read="snowflake",
                        write=dialect,
                    )[0],
                    "SELECT MAX(DISTINCT c1 <> 0) FROM mix_t",
                )
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT BOOL_OR(c1 > 0 IGNORE NULLS) FROM mix_t",
                        read="duckdb",
                        write=dialect,
                    )[0],
                    "SELECT MAX(c1 > 0) FROM mix_t",
                )
                # 4. Empty Distinct guard and copy=False immutability
                self.assertEqual(
                    exp.LogicalOr(this=exp.Distinct(expressions=[])).sql(dialect), "MAX()"
                )
                parsed = sqlglot.parse_one("SELECT BOOLOR_AGG(c1) FROM mix_t", read="snowflake")
                before = repr(parsed)
                self.assertEqual(parsed.sql(dialect, copy=False), parsed.sql(dialect, copy=False))
                self.assertEqual(repr(parsed), before)

        # 5. Live execution in BOTH DuckDB 2.0.1 and SQLite 3.53.1 (incl. empty_t & all-NULL null_t)
        for tbl in (
            "empty_t",
            "null_t",
            "neg_zero_t",
            "pos2_t",
            "neg_only_t",
            "zero_null_t",
            "neg_null_t",
        ):
            for fn, duck_fn in (("BOOLOR_AGG", "BOOL_OR"), ("BOOLAND_AGG", "BOOL_AND")):
                with self.subTest(live_fn=fn, table=tbl):
                    mysql_sql = sqlglot.transpile(
                        f"SELECT {fn}(c1) FROM {tbl}", read="snowflake", write="mysql"
                    )[0]
                    expected = self.duck.execute(
                        f"SELECT {duck_fn}(CAST(c1 AS BOOLEAN)) FROM {tbl}"
                    ).fetchall()
                    self._assert_bool_rows(
                        self.duck.execute(mysql_sql).fetchall(), expected, mysql_sql
                    )
                    sqlite_actual = self.sqlite.execute(mysql_sql).fetchall()
                    self._assert_bool_rows(sqlite_actual, expected, mysql_sql)
                    for (val,) in sqlite_actual:
                        self.assertIn(val, (None, 0, 1))

        # 6. GROUP BY parity (group 4 is all-NULL -> must return NULL, not 0)
        mysql_grp = sqlglot.transpile(
            "SELECT grp, BOOLOR_AGG(c1) FROM mix_t GROUP BY grp ORDER BY grp",
            read="snowflake",
            write="mysql",
        )[0]
        expected_grp = self.duck.execute(
            "SELECT grp, BOOL_OR(CAST(c1 AS BOOLEAN)) FROM mix_t GROUP BY grp ORDER BY grp"
        ).fetchall()
        self.assertEqual(expected_grp[-1], (4, None))
        self._assert_bool_rows(self.duck.execute(mysql_grp).fetchall(), expected_grp, mysql_grp)
        self._assert_bool_rows(self.sqlite.execute(mysql_grp).fetchall(), expected_grp, mysql_grp)


if __name__ == "__main__":
    unittest.main()
