import unittest

import duckdb

import sqlglot


class TestAgg1dDrillLogicalAgg(unittest.TestCase):
    def setUp(self) -> None:
        self.duck = duckdb.connect(":memory:")
        self.duck.execute("CREATE TABLE empty_t (c1 INT)")
        self.duck.execute("CREATE TABLE null_t (c1 INT); INSERT INTO null_t VALUES (NULL), (NULL)")
        self.duck.execute(
            "CREATE TABLE mix_t (grp INT, c1 INT); "
            "INSERT INTO mix_t VALUES (1, -1), (1, 2), (2, -3), (2, 0), (3, NULL)"
        )

    def tearDown(self) -> None:
        self.duck.close()

    def test_drill_native_bool_or_bool_and(self) -> None:
        self.assertEqual(
            sqlglot.transpile(
                "SELECT BOOL_OR(c1 > 0), BOOL_AND(c1 > 0) FROM mix_t",
                read="postgres",
                write="drill",
            )[0],
            "SELECT BOOL_OR(c1 > 0), BOOL_AND(c1 > 0) FROM mix_t",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT BOOLOR_AGG(flag), BOOLAND_AGG(flag) FROM t",
                read="snowflake",
                write="drill",
            )[0],
            "SELECT BOOL_OR(flag), BOOL_AND(flag) FROM t",
        )
        # Live DuckDB 2.0.1 execution confirms identical syntax & NULL semantics on empty/all-NULL
        for tbl, expected in (
            ("empty_t", [(None, None)]),
            ("null_t", [(None, None)]),
        ):
            drill_sql = sqlglot.transpile(
                f"SELECT BOOL_OR(c1 > 0), BOOL_AND(c1 > 0) FROM {tbl}",
                read="postgres",
                write="drill",
            )[0]
            self.assertEqual(self.duck.execute(drill_sql).fetchall(), expected)

        grp_sql = sqlglot.transpile(
            "SELECT grp, BOOL_OR(c1 > 0), BOOL_AND(c1 > 0) FROM mix_t GROUP BY grp ORDER BY grp",
            read="postgres",
            write="drill",
        )[0]
        self.assertEqual(
            self.duck.execute(grp_sql).fetchall(),
            [(1, True, False), (2, False, False), (3, None, None)],
        )


if __name__ == "__main__":
    unittest.main()
