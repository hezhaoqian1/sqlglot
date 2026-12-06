import unittest

import duckdb

import sqlglot
from sqlglot import exp


class TestAgg1cDuckdbLogicalAgg(unittest.TestCase):
    def setUp(self) -> None:
        self.duck = duckdb.connect(":memory:")
        datasets = {
            "empty_t": [],
            "null_t": [(1, None, 1), (1, None, 2)],
            "neg_zero_t": [(1, -1, 1), (1, 0, 2)],
            "pos2_t": [(1, 2, 1), (1, 3, 2)],
            "zero_only_t": [(1, 0, 1), (1, 0, 2)],
            "one_true_t": [(1, 5, 1), (1, 0, 2), (1, None, 3)],
            "mix_t": [
                (1, -1, 1),
                (1, 0, 2),
                (2, 2, 1),
                (2, 3, 2),
                (3, 0, 1),
                (3, None, 2),
                (4, None, 1),
                (4, None, 2),
            ],
        }
        for name, rows in datasets.items():
            self.duck.execute(f"CREATE TABLE {name} (grp INT, c1 INT, y INT)")
            for row in rows:
                self.duck.execute(f"INSERT INTO {name} VALUES (?, ?, ?)", row)

    def tearDown(self) -> None:
        self.duck.close()

    def test_duckdb_logical_or_and_xor_distinct_order_ignore_nulls_and_live_parity(self) -> None:
        # 1. DISTINCT must stay outside CAST(... AS BOOLEAN) (fixes DuckDB syntax crash!)
        self.assertEqual(
            sqlglot.transpile(
                "SELECT BOOL_OR(DISTINCT c1), BOOL_AND(DISTINCT c1) FROM mix_t",
                read="postgres",
                write="duckdb",
            )[0],
            "SELECT BOOL_OR(DISTINCT CAST(c1 AS BOOLEAN)), BOOL_AND(DISTINCT CAST(c1 AS BOOLEAN)) FROM mix_t",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT BOOLXOR_AGG(DISTINCT c1) FROM mix_t",
                read="snowflake",
                write="duckdb",
            )[0],
            "SELECT COUNT_IF(DISTINCT CAST(c1 AS BOOLEAN)) = 1 FROM mix_t",
        )
        # 2. ORDER BY inside BOOL_OR/BOOL_AND must stay outside CAST(... AS BOOLEAN)
        self.assertEqual(
            sqlglot.transpile(
                "SELECT BOOL_OR(c1 ORDER BY y), BOOL_AND(DISTINCT c1 ORDER BY y) FROM mix_t",
                read="postgres",
                write="duckdb",
            )[0],
            "SELECT BOOL_OR(CAST(c1 AS BOOLEAN) ORDER BY y), BOOL_AND(DISTINCT CAST(c1 AS BOOLEAN) ORDER BY y) FROM mix_t",
        )
        # 3. Inner IGNORE NULLS stripped (both outer DuckDB syntax and FILTER-nested inner IgnoreNulls)
        self.assertEqual(
            sqlglot.transpile(
                "SELECT BOOL_OR(c1 IGNORE NULLS) FROM mix_t",
                read="duckdb",
                write="duckdb",
            )[0],
            "SELECT BOOL_OR(CAST(c1 AS BOOLEAN)) FROM mix_t",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT BOOL_OR(c1 IGNORE NULLS) FILTER (WHERE y = 1) FROM mix_t",
                read="duckdb",
                write="duckdb",
            )[0],
            "SELECT BOOL_OR(CAST(c1 AS BOOLEAN)) FILTER(WHERE y = 1) FROM mix_t",
        )

        # 4. Live DuckDB 2.0.1 execution across empty_t, all-NULL null_t, and value tables
        for tbl in ("empty_t", "null_t", "neg_zero_t", "pos2_t", "zero_only_t", "one_true_t"):
            for sql in (
                f"SELECT BOOL_OR(DISTINCT c1) FROM {tbl}",
                f"SELECT BOOL_AND(DISTINCT c1) FROM {tbl}",
                f"SELECT BOOL_OR(c1 ORDER BY y) FROM {tbl}",
            ):
                with self.subTest(live_sql=sql):
                    out = sqlglot.transpile(sql, read="postgres", write="duckdb")[0]
                    actual = self.duck.execute(out).fetchall()
                    if tbl in ("empty_t", "null_t"):
                        self.assertEqual(actual, [(None,)], out)
                    else:
                        self.assertIn(actual, ([(True,)], [(False,)]), out)

            with self.subTest(live_xor=tbl):
                xor_sql = sqlglot.transpile(
                    f"SELECT BOOLXOR_AGG(DISTINCT c1) FROM {tbl}",
                    read="snowflake",
                    write="duckdb",
                )[0]
                actual_xor = self.duck.execute(xor_sql).fetchall()
                expected_xor = (
                    [(None,)]
                    if tbl in ("empty_t", "null_t")
                    else ([(False,)] if tbl == "zero_only_t" else [(True,)])
                )
                self.assertEqual(actual_xor, expected_xor, xor_sql)

        # 5. GROUP BY parity (group 4 is all-NULL -> NULL, not FALSE)
        grp_sql = sqlglot.transpile(
            "SELECT grp, BOOL_OR(DISTINCT c1), BOOL_AND(DISTINCT c1), BOOLXOR_AGG(c1) FROM mix_t GROUP BY grp ORDER BY grp",
            read="snowflake",
            write="duckdb",
        )[0]
        self.assertEqual(
            self.duck.execute(grp_sql).fetchall(),
            [
                (1, True, False, True),
                (2, True, True, False),
                (3, False, False, False),
                (4, None, None, None),
            ],
        )

        # 6. Empty Distinct guard and copy=False AST immutability
        self.assertEqual(
            exp.LogicalOr(this=exp.Distinct(expressions=[])).sql("duckdb"), "BOOL_OR()"
        )
        for src in (
            "SELECT BOOL_OR(DISTINCT c1) FROM mix_t",
            "SELECT BOOL_AND(DISTINCT c1 ORDER BY y) FROM mix_t",
            "SELECT BOOLXOR_AGG(DISTINCT c1) FROM mix_t",
        ):
            parsed = sqlglot.parse_one(src, read="snowflake")
            before = repr(parsed)
            self.assertEqual(parsed.sql("duckdb", copy=False), parsed.sql("duckdb", copy=False))
            self.assertEqual(repr(parsed), before)


if __name__ == "__main__":
    unittest.main()
