import sqlite3
import unittest

import duckdb

import sqlglot
from sqlglot import exp


class TestAgg1cSqliteLogicalAgg(unittest.TestCase):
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
        if val is None:
            return None
        return bool(val)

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

    def test_sqlite_logical_or_and_numeric_truthiness_live_parity(self) -> None:
        # 1. Numeric columns use c1 <> 0 so (-1, 0) -> 1 (TRUE), (2, 3) -> 1 (not 3/2!), NULL -> NULL
        self.assertEqual(
            sqlglot.transpile(
                "SELECT BOOLOR_AGG(c1) FROM neg_zero_t", read="snowflake", write="sqlite"
            )[0],
            "SELECT MAX(c1 <> 0) FROM neg_zero_t",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT BOOLAND_AGG(c1) FROM neg_zero_t", read="snowflake", write="sqlite"
            )[0],
            "SELECT MIN(c1 <> 0) FROM neg_zero_t",
        )
        # Predicates and boolean literals stay clean (no redundant <> 0)
        self.assertEqual(
            sqlglot.transpile(
                "SELECT BOOL_OR(c1 > 0), BOOL_AND(TRUE) FROM mix_t", read="postgres", write="sqlite"
            )[0],
            "SELECT MAX(c1 > 0), MIN(TRUE) FROM mix_t",
        )

        # 2. Live SQLite 3.53.1 vs DuckDB 2.0.1 across ALL edge tables (incl. empty_t & all-NULL null_t)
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
                with self.subTest(dialect="sqlite", fn=fn, table=tbl):
                    sqlite_sql = sqlglot.transpile(
                        f"SELECT {fn}(c1) FROM {tbl}", read="snowflake", write="sqlite"
                    )[0]
                    expected = self.duck.execute(
                        f"SELECT {duck_fn}(CAST(c1 AS BOOLEAN)) FROM {tbl}"
                    ).fetchall()
                    actual = self.sqlite.execute(sqlite_sql).fetchall()
                    self._assert_bool_rows(actual, expected, sqlite_sql)
                    # Exact 0/1/NULL check so `= TRUE` works identically (fixes pos2_t returning 2/3!)
                    for (val,) in actual:
                        self.assertIn(val, (None, 0, 1))

                with self.subTest(dialect="sqlite", pred_fn=duck_fn, table=tbl):
                    sqlite_pred = sqlglot.transpile(
                        f"SELECT {duck_fn}(c1 > 0) FROM {tbl}", read="postgres", write="sqlite"
                    )[0]
                    expected_p = self.duck.execute(
                        f"SELECT {duck_fn}(c1 > 0) FROM {tbl}"
                    ).fetchall()
                    self._assert_bool_rows(
                        self.sqlite.execute(sqlite_pred).fetchall(), expected_p, sqlite_pred
                    )

        # 3. Specifically prove BOOLAND_AGG(2, 3) = TRUE returns TRUE (1), NOT FALSE (0)
        eq_true_sql = sqlglot.transpile(
            "SELECT BOOLAND_AGG(c1) = TRUE FROM pos2_t", read="snowflake", write="sqlite"
        )[0]
        self.assertEqual(self.sqlite.execute(eq_true_sql).fetchall(), [(1,)])

        # 4. GROUP BY (group 4 is all-NULL -> NULL, not 0) and FILTER (WHERE ...) live parity
        sqlite_grp = sqlglot.transpile(
            "SELECT grp, BOOL_OR(c1) FROM mix_t GROUP BY grp ORDER BY grp",
            read="duckdb",
            write="sqlite",
        )[0]
        expected_grp = self.duck.execute(
            "SELECT grp, BOOL_OR(CAST(c1 AS BOOLEAN)) FROM mix_t GROUP BY grp ORDER BY grp"
        ).fetchall()
        self.assertEqual(expected_grp[-1], (4, None))
        self._assert_bool_rows(self.sqlite.execute(sqlite_grp).fetchall(), expected_grp, sqlite_grp)

        sqlite_filter = sqlglot.transpile(
            "SELECT grp, BOOL_OR(c1) FILTER (WHERE y = 1) FROM mix_t GROUP BY grp ORDER BY grp",
            read="duckdb",
            write="sqlite",
        )[0]
        expected_filter = self.duck.execute(
            "SELECT grp, BOOL_OR(CAST(c1 AS BOOLEAN)) FILTER (WHERE y = 1) FROM mix_t GROUP BY grp ORDER BY grp"
        ).fetchall()
        self._assert_bool_rows(
            self.sqlite.execute(sqlite_filter).fetchall(), expected_filter, sqlite_filter
        )

        # 5. Empty Distinct guard and copy=False AST immutability
        self.assertEqual(exp.LogicalOr(this=exp.Distinct(expressions=[])).sql("sqlite"), "MAX()")
        for src in (
            "SELECT BOOL_OR(c1 > 0) FROM mix_t",
            "SELECT BOOLAND_AGG(c1) FROM mix_t",
            "SELECT BOOL_OR(c1 > 0) FILTER (WHERE y = 1) FROM mix_t",
        ):
            parsed = sqlglot.parse_one(src, read="duckdb")
            before = repr(parsed)
            first = parsed.sql("sqlite", copy=False)
            second = parsed.sql("sqlite", copy=False)
            self.assertEqual(first, second)
            self.assertEqual(repr(parsed), before)


if __name__ == "__main__":
    unittest.main()
