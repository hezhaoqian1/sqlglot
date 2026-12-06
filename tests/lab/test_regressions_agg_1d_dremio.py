import sqlite3
import unittest

import duckdb

import sqlglot
from sqlglot import exp


class TestAgg1dDremioLogicalAgg(unittest.TestCase):
    def setUp(self) -> None:
        self.duck = duckdb.connect(":memory:")
        self.sqlite = sqlite3.connect(":memory:")
        datasets = {
            "empty_t": [],
            "null_t": [(1, None)],
            "neg_zero_t": [(1, -1), (1, 0)],
            "pos2_t": [(1, 2), (1, 3)],
            "mix_t": [
                (1, -1),
                (1, 0),
                (2, 2),
                (2, 3),
                (3, 0),
                (3, None),
                (4, None),
                (4, None),
            ],
        }
        for conn in (self.duck, self.sqlite):
            for name, rows in datasets.items():
                conn.execute(f"CREATE TABLE {name} (grp INT, c1 INT)")
                for row in rows:
                    conn.execute(f"INSERT INTO {name} VALUES (?, ?)", row)

    def tearDown(self) -> None:
        self.duck.close()
        self.sqlite.close()

    def test_dremio_logical_or_and_case_when_and_live_parity(self) -> None:
        # In Dremio, BOOL_OR/BOOL_AND are 2-arg scalar functions, not 1-arg aggregates.
        # Emulate via 3VL-safe MAX/MIN(CASE WHEN ...) returning NULL on empty / all-NULL groups.
        self.assertEqual(
            sqlglot.transpile("SELECT BOOL_OR(c1 > 0) FROM mix_t", read="postgres", write="dremio")[
                0
            ],
            "SELECT MAX(CASE WHEN c1 > 0 THEN 1 WHEN NOT (c1 > 0) THEN 0 END) FROM mix_t",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT BOOL_AND(c1 > 0) FROM mix_t", read="postgres", write="dremio"
            )[0],
            "SELECT MIN(CASE WHEN c1 > 0 THEN 1 WHEN NOT (c1 > 0) THEN 0 END) FROM mix_t",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT BOOLOR_AGG(c1), BOOLAND_AGG(c1) FROM neg_zero_t",
                read="snowflake",
                write="dremio",
            )[0],
            "SELECT MAX(CASE WHEN c1 <> 0 THEN 1 WHEN c1 = 0 THEN 0 END), MIN(CASE WHEN c1 <> 0 THEN 1 WHEN c1 = 0 THEN 0 END) FROM neg_zero_t",
        )
        self.assertEqual(exp.LogicalOr(this=exp.Distinct(expressions=[])).sql("dremio"), "MAX()")

        for tbl in ("empty_t", "null_t", "neg_zero_t", "pos2_t"):
            for fn, duck_fn in (("BOOLOR_AGG", "BOOL_OR"), ("BOOLAND_AGG", "BOOL_AND")):
                dremio_sql = sqlglot.transpile(
                    f"SELECT {fn}(c1) FROM {tbl}", read="snowflake", write="dremio"
                )[0]
                expected = self.duck.execute(
                    f"SELECT {duck_fn}(CAST(c1 AS BOOLEAN)) FROM {tbl}"
                ).fetchall()
                for conn in (self.duck, self.sqlite):
                    actual = [
                        (None if v is None else bool(v),)
                        for (v,) in conn.execute(dremio_sql).fetchall()
                    ]
                    self.assertEqual(actual, expected, dremio_sql)

        grp_sql = sqlglot.transpile(
            "SELECT grp, BOOLOR_AGG(c1) FROM mix_t GROUP BY grp ORDER BY grp",
            read="snowflake",
            write="dremio",
        )[0]
        self.assertEqual(self.duck.execute(grp_sql).fetchall(), [(1, 1), (2, 1), (3, 0), (4, None)])
        self.assertEqual(
            self.sqlite.execute(grp_sql).fetchall(), [(1, 1), (2, 1), (3, 0), (4, None)]
        )


if __name__ == "__main__":
    unittest.main()
