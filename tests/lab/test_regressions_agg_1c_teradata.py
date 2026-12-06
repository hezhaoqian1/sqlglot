import sqlite3
import unittest

import duckdb

import sqlglot
from sqlglot import exp


class TestAgg1cTeradataLogicalAgg(unittest.TestCase):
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

    def test_teradata_logical_or_and_case_when_and_live_parity(self) -> None:
        # 1. Predicates wrap in CASE WHEN ... THEN 1 WHEN NOT (...) THEN 0 END (no LOGICAL_OR, 3VL preserved)
        self.assertEqual(
            sqlglot.transpile(
                "SELECT BOOL_OR(c1 > 0) FROM mix_t", read="postgres", write="teradata"
            )[0],
            "SELECT MAX(CASE WHEN c1 > 0 THEN 1 WHEN NOT (c1 > 0) THEN 0 END) FROM mix_t",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT BOOL_AND(c1 > 0) FROM mix_t", read="postgres", write="teradata"
            )[0],
            "SELECT MIN(CASE WHEN c1 > 0 THEN 1 WHEN NOT (c1 > 0) THEN 0 END) FROM mix_t",
        )
        # 2. Numeric columns normalize without ELSE 0 so NULL remains NULL
        self.assertEqual(
            sqlglot.transpile(
                "SELECT BOOLOR_AGG(c1) FROM neg_zero_t", read="snowflake", write="teradata"
            )[0],
            "SELECT MAX(CASE WHEN c1 <> 0 THEN 1 WHEN c1 = 0 THEN 0 END) FROM neg_zero_t",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT BOOLAND_AGG(c1) FROM neg_zero_t", read="snowflake", write="teradata"
            )[0],
            "SELECT MIN(CASE WHEN c1 <> 0 THEN 1 WHEN c1 = 0 THEN 0 END) FROM neg_zero_t",
        )
        # 3. Boolean literals emit 1/0, DISTINCT & IF(..., pred, NULL) preserved
        self.assertEqual(
            sqlglot.transpile(
                "SELECT BOOL_OR(TRUE), BOOL_AND(FALSE) FROM mix_t",
                read="postgres",
                write="teradata",
            )[0],
            "SELECT MAX(1), MIN(0) FROM mix_t",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT BOOL_OR(DISTINCT c1 > 0) FROM mix_t", read="postgres", write="teradata"
            )[0],
            "SELECT MAX(DISTINCT CASE WHEN c1 > 0 THEN 1 WHEN NOT (c1 > 0) THEN 0 END) FROM mix_t",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT BOOL_OR(IF(y = 1, c1 > 0, NULL)) FROM mix_t",
                read="duckdb",
                write="teradata",
            )[0],
            "SELECT MAX(CASE WHEN y = 1 AND c1 > 0 THEN 1 WHEN y = 1 AND NOT (c1 > 0) THEN 0 END) FROM mix_t",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT BOOL_OR(c1 > 0 IGNORE NULLS) FROM mix_t",
                read="duckdb",
                write="teradata",
            )[0],
            "SELECT MAX(CASE WHEN c1 > 0 THEN 1 WHEN NOT (c1 > 0) THEN 0 END) FROM mix_t",
        )

        # 4. Live execution in BOTH DuckDB 2.0.1 and SQLite 3.53.1 (incl. empty_t & all-NULL null_t)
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
                    td_sql = sqlglot.transpile(
                        f"SELECT {fn}(c1) FROM {tbl}", read="snowflake", write="teradata"
                    )[0]
                    expected = self.duck.execute(
                        f"SELECT {duck_fn}(CAST(c1 AS BOOLEAN)) FROM {tbl}"
                    ).fetchall()
                    self._assert_bool_rows(self.duck.execute(td_sql).fetchall(), expected, td_sql)
                    self._assert_bool_rows(self.sqlite.execute(td_sql).fetchall(), expected, td_sql)

                with self.subTest(live_pred=duck_fn, table=tbl):
                    td_pred = sqlglot.transpile(
                        f"SELECT {duck_fn}(c1 > 0) FROM {tbl}", read="postgres", write="teradata"
                    )[0]
                    expected_p = self.duck.execute(
                        f"SELECT {duck_fn}(c1 > 0) FROM {tbl}"
                    ).fetchall()
                    self._assert_bool_rows(
                        self.duck.execute(td_pred).fetchall(), expected_p, td_pred
                    )
                    self._assert_bool_rows(
                        self.sqlite.execute(td_pred).fetchall(), expected_p, td_pred
                    )

        # 5. GROUP BY parity (group 4 is all-NULL -> NULL, not 0)
        for fn, duck_fn in (("BOOLOR_AGG", "BOOL_OR"), ("BOOLAND_AGG", "BOOL_AND")):
            td_grp = sqlglot.transpile(
                f"SELECT grp, {fn}(c1) FROM mix_t GROUP BY grp ORDER BY grp",
                read="snowflake",
                write="teradata",
            )[0]
            expected_grp = self.duck.execute(
                f"SELECT grp, {duck_fn}(CAST(c1 AS BOOLEAN)) FROM mix_t GROUP BY grp ORDER BY grp"
            ).fetchall()
            self.assertEqual(expected_grp[-1], (4, None))
            self._assert_bool_rows(self.duck.execute(td_grp).fetchall(), expected_grp, td_grp)
            self._assert_bool_rows(self.sqlite.execute(td_grp).fetchall(), expected_grp, td_grp)

        # 6. Empty Distinct guard & copy=False AST immutability
        self.assertEqual(exp.LogicalOr(this=exp.Distinct(expressions=[])).sql("teradata"), "MAX()")
        parsed = sqlglot.parse_one("SELECT BOOL_OR(c1 > 0) FROM mix_t", read="postgres")
        before = repr(parsed)
        self.assertEqual(parsed.sql("teradata", copy=False), parsed.sql("teradata", copy=False))
        self.assertEqual(repr(parsed), before)


if __name__ == "__main__":
    unittest.main()
