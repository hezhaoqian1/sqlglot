import sqlite3
import unittest

import duckdb

import sqlglot
from sqlglot import exp


class TestAgg1dSinglestoreLogicalAgg(unittest.TestCase):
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

    def test_singlestore_logical_or_and_no_abs_and_distinct_safe(self) -> None:
        # 1. Numeric columns use c1 <> 0 (fixes MAX(ABS(2, 3)) = 3 != TRUE and DISTINCT crash)
        self.assertEqual(
            sqlglot.transpile(
                "SELECT BOOLOR_AGG(c1), BOOLAND_AGG(c1) FROM pos2_t",
                read="snowflake",
                write="singlestore",
            )[0],
            "SELECT MAX(c1 <> 0), MIN(c1 <> 0) FROM pos2_t",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT BOOL_OR(DISTINCT c1), BOOL_AND(c1 > 0) FROM mix_t",
                read="postgres",
                write="singlestore",
            )[0],
            "SELECT MAX(DISTINCT c1 <> 0), MIN(c1 > 0) FROM mix_t",
        )
        # 2. Empty Distinct guard & copy=False immutability
        self.assertEqual(
            exp.LogicalOr(this=exp.Distinct(expressions=[])).sql("singlestore"), "MAX()"
        )
        parsed = sqlglot.parse_one("SELECT BOOLOR_AGG(DISTINCT c1) FROM mix_t", read="snowflake")
        before = repr(parsed)
        self.assertEqual(
            parsed.sql("singlestore", copy=False), parsed.sql("singlestore", copy=False)
        )
        self.assertEqual(repr(parsed), before)

        # 3. Live execution in SQLite 3.53.1 & DuckDB 2.0.1 (incl. empty_t, all-NULL null_t, grp=4)
        for tbl in ("empty_t", "null_t", "neg_zero_t", "pos2_t"):
            for fn, duck_fn in (("BOOLOR_AGG", "BOOL_OR"), ("BOOLAND_AGG", "BOOL_AND")):
                with self.subTest(fn=fn, table=tbl):
                    ss_sql = sqlglot.transpile(
                        f"SELECT {fn}(c1) FROM {tbl}", read="snowflake", write="singlestore"
                    )[0]
                    expected = self.duck.execute(
                        f"SELECT {duck_fn}(CAST(c1 AS BOOLEAN)) FROM {tbl}"
                    ).fetchall()
                    sqlite_rows = self.sqlite.execute(ss_sql).fetchall()
                    self.assertEqual(
                        [(None if v is None else bool(v),) for (v,) in sqlite_rows],
                        expected,
                        ss_sql,
                    )
                    for (v,) in sqlite_rows:
                        self.assertIn(v, (None, 0, 1))

        # Specifically prove BOOLAND_AGG(2, 3) = TRUE returns 1 (not 0 from MIN(ABS(2, 3)) = 2!)
        eq_sql = sqlglot.transpile(
            "SELECT BOOLAND_AGG(c1) = TRUE FROM pos2_t", read="snowflake", write="singlestore"
        )[0]
        self.assertEqual(self.sqlite.execute(eq_sql).fetchall(), [(1,)])

        grp_sql = sqlglot.transpile(
            "SELECT grp, BOOLOR_AGG(c1) FROM mix_t GROUP BY grp ORDER BY grp",
            read="snowflake",
            write="singlestore",
        )[0]
        self.assertEqual(
            self.duck.execute(grp_sql).fetchall(),
            [(1, True), (2, True), (3, False), (4, None)],
        )


if __name__ == "__main__":
    unittest.main()
