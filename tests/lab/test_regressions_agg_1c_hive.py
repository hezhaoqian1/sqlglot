import unittest

import duckdb

import sqlglot
from sqlglot import exp


class TestAgg1cHiveLogicalAgg(unittest.TestCase):
    def setUp(self) -> None:
        self.duck = duckdb.connect(":memory:")
        datasets = {
            "empty_t": [],
            "null_t": [(1, None, None), (1, None, None)],
            "neg_zero_t": [(1, -1, True), (1, 0, False)],
            "pos2_t": [(1, 2, True), (1, 3, True)],
            "neg_only_t": [(1, -2, True), (1, -1, True)],
            "zero_null_t": [(1, 0, False), (1, None, None)],
            "neg_null_t": [(1, -5, True), (1, None, None)],
            "mix_t": [
                (1, -1, True),
                (1, 0, False),
                (2, 2, True),
                (2, 3, True),
                (3, 0, False),
                (3, None, None),
                (4, None, None),
                (4, None, None),
            ],
        }
        for name, rows in datasets.items():
            self.duck.execute(f"CREATE TABLE {name} (grp INT, c1 INT, flag BOOLEAN)")
            for row in rows:
                self.duck.execute(f"INSERT INTO {name} VALUES (?, ?, ?)", row)

    def tearDown(self) -> None:
        self.duck.close()

    def test_hive_logical_or_and_and_spark_native_preserved(self) -> None:
        # 1. Hive predicates & boolean literals stay clean (no redundant CAST)
        self.assertEqual(
            sqlglot.transpile("SELECT BOOL_OR(c1 > 0) FROM mix_t", read="postgres", write="hive")[
                0
            ],
            "SELECT MAX(c1 > 0) FROM mix_t",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT BOOL_AND(TRUE) FROM mix_t", read="postgres", write="hive")[0],
            "SELECT MIN(TRUE) FROM mix_t",
        )
        # 2. Hive column args use CAST(col AS BOOLEAN) so BOTH INT and BOOLEAN columns work in Hive
        self.assertEqual(
            sqlglot.transpile(
                "SELECT BOOLOR_AGG(c1), BOOLAND_AGG(flag) FROM mix_t",
                read="snowflake",
                write="hive",
            )[0],
            "SELECT MAX(CAST(c1 AS BOOLEAN)), MIN(CAST(flag AS BOOLEAN)) FROM mix_t",
        )
        # 3. DISTINCT and inner IGNORE NULLS handled cleanly
        self.assertEqual(
            sqlglot.transpile(
                "SELECT BOOLOR_AGG(DISTINCT c1), BOOL_OR(c1 > 0 IGNORE NULLS) FROM mix_t",
                read="duckdb",
                write="hive",
            )[0],
            "SELECT MAX(DISTINCT CAST(c1 AS BOOLEAN)), MAX(c1 > 0) FROM mix_t",
        )
        # 4. Spark 2, Spark 3, and Databricks MUST keep native BOOL_OR / BOOL_AND
        for spark_dialect in ("spark2", "spark", "databricks"):
            with self.subTest(spark_dialect=spark_dialect):
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT BOOL_OR(c1 > 0), BOOL_AND(flag) FROM mix_t",
                        read="postgres",
                        write=spark_dialect,
                    )[0],
                    "SELECT BOOL_OR(c1 > 0), BOOL_AND(flag) FROM mix_t",
                )

        # 5. Live DuckDB 2.0.1 parity across ALL edge tables (incl. empty_t, all-NULL null_t, INT & BOOLEAN cols)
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
                with self.subTest(live_int=fn, table=tbl):
                    hive_sql = sqlglot.transpile(
                        f"SELECT {fn}(c1) FROM {tbl}", read="snowflake", write="hive"
                    )[0]
                    expected = self.duck.execute(
                        f"SELECT {duck_fn}(CAST(c1 AS BOOLEAN)) FROM {tbl}"
                    ).fetchall()
                    self.assertEqual(self.duck.execute(hive_sql).fetchall(), expected)

                with self.subTest(live_bool=duck_fn, table=tbl):
                    hive_bool = sqlglot.transpile(
                        f"SELECT {duck_fn}(flag) FROM {tbl}", read="postgres", write="hive"
                    )[0]
                    expected_b = self.duck.execute(f"SELECT {duck_fn}(flag) FROM {tbl}").fetchall()
                    self.assertEqual(self.duck.execute(hive_bool).fetchall(), expected_b)

        # 6. GROUP BY parity (group 4 is all-NULL -> NULL, not FALSE)
        hive_grp = sqlglot.transpile(
            "SELECT grp, BOOLOR_AGG(c1), BOOLAND_AGG(flag) FROM mix_t GROUP BY grp ORDER BY grp",
            read="snowflake",
            write="hive",
        )[0]
        expected_grp = self.duck.execute(
            "SELECT grp, BOOL_OR(CAST(c1 AS BOOLEAN)), BOOL_AND(flag) FROM mix_t GROUP BY grp ORDER BY grp"
        ).fetchall()
        self.assertEqual(expected_grp[-1], (4, None, None))
        self.assertEqual(self.duck.execute(hive_grp).fetchall(), expected_grp)

        # 7. Empty Distinct guard & copy=False AST immutability
        self.assertEqual(exp.LogicalOr(this=exp.Distinct(expressions=[])).sql("hive"), "MAX()")
        parsed = sqlglot.parse_one("SELECT BOOLOR_AGG(c1) FROM mix_t", read="snowflake")
        before = repr(parsed)
        self.assertEqual(parsed.sql("hive", copy=False), parsed.sql("hive", copy=False))
        self.assertEqual(repr(parsed), before)


if __name__ == "__main__":
    unittest.main()
