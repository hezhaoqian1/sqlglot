import unittest

import duckdb

import sqlglot
from sqlglot.optimizer import optimize
from sqlglot.optimizer.simplify import simplify


class TestF5SimplifyComparisonQuantifiersLiveDuckDB(unittest.TestCase):
    con: duckdb.DuckDBPyConnection

    SCHEMA = {
        "t": {"x": "INT"},
        "vals": {"v": "INT"},
    }

    @classmethod
    def setUpClass(cls) -> None:
        cls.con = duckdb.connect()
        cls.con.execute(
            "CREATE TABLE t (x INT); INSERT INTO t VALUES (1), (2), (3), (4), (5), (6);"
        )
        cls.con.execute("CREATE TABLE vals (v INT); INSERT INTO vals VALUES (1), (10);")

    @classmethod
    def tearDownClass(cls) -> None:
        cls.con.close()

    def _assert_duckdb_equiv(
        self, sql: str, expected_rows: list[tuple[object, ...]] | None = None
    ) -> None:
        orig_rows = sorted(self.con.execute(sql).fetchall(), key=str)
        if expected_rows is not None:
            self.assertEqual(orig_rows, sorted(expected_rows, key=str))

        simp_sql = simplify(sqlglot.parse_one(sql, read="duckdb"), dialect="duckdb").sql("duckdb")
        self.assertEqual(
            sorted(self.con.execute(simp_sql).fetchall(), key=str),
            orig_rows,
            f"simplify() mismatch!\nORIG: {sql}\nSIMP: {simp_sql}",
        )

        opt_sql = optimize(
            sqlglot.parse_one(sql, read="duckdb"), schema=self.SCHEMA, dialect="duckdb"
        ).sql("duckdb")
        self.assertEqual(
            sorted(self.con.execute(opt_sql).fetchall(), key=str),
            orig_rows,
            f"optimize() mismatch!\nORIG: {sql}\nOPT : {opt_sql}",
        )

    def test_quantified_any_all_range_merges_live_duckdb(self) -> None:
        # Before F5, `_simplify_comparison` assumed the shared variable was on LHS, inverting
        # `1 < ANY(...) AND 5 < ANY(...)` into `1 < ANY(...)` (TRUE instead of FALSE)!
        for sql, expected in [
            ("SELECT 1 < ANY (SELECT 3) AND 5 < ANY (SELECT 3)", [(False,)]),
            ("SELECT 1 < ANY (SELECT 3) OR 5 < ANY (SELECT 3)", [(True,)]),
            ("SELECT 1 < ALL (SELECT 3) AND 5 < ALL (SELECT 3)", [(False,)]),
            ("SELECT 1 < ALL (SELECT 3) OR 5 < ALL (SELECT 3)", [(True,)]),
            ("SELECT 1 > ANY (SELECT 3) AND 5 > ANY (SELECT 3)", [(False,)]),
            ("SELECT 1 > ALL (SELECT 3) OR 5 > ALL (SELECT 3)", [(True,)]),
            ("SELECT 1 = ANY (SELECT 1) AND 5 < ANY (SELECT 1)", [(False,)]),
            ("SELECT 1 = ALL (SELECT 1) AND 2 < ALL (SELECT 1)", [(False,)]),
            ("SELECT 1 = ANY (SELECT v FROM vals) AND 1 <> ANY (SELECT v FROM vals)", [(True,)]),
            ("SELECT 1 < ANY ([3]) AND 5 < ANY ([3])", [(False,)]),
            ("SELECT 1 < ALL ([3]) OR 5 < ALL ([3])", [(True,)]),
            ("SELECT 1 = ALL (SELECT 1 WHERE FALSE) AND 2 < ALL (SELECT 1 WHERE FALSE)", [(True,)]),
        ]:
            with self.subTest(sql=sql):
                self._assert_duckdb_equiv(sql, expected)

    def test_where_clause_quantified_predicates_live_duckdb(self) -> None:
        self._assert_duckdb_equiv(
            "SELECT x FROM t WHERE 1 < ANY (SELECT 3) AND 5 < ANY (SELECT 3)",
            [],
        )
        self._assert_duckdb_equiv(
            "SELECT x FROM t WHERE 1 < ALL (SELECT 3) OR 5 < ALL (SELECT 3)",
            [(1,), (2,), (3,), (4,), (5,), (6,)],
        )

    def test_scalar_range_merges_still_simplify(self) -> None:
        self.assertEqual(
            simplify(sqlglot.parse_one("SELECT x FROM t WHERE x < 5 AND x < 1")).sql(),
            "SELECT x FROM t WHERE x < 1",
        )
        self.assertEqual(
            simplify(sqlglot.parse_one("SELECT x FROM t WHERE 5 > x AND 1 > x")).sql(),
            "SELECT x FROM t WHERE x < 1",
        )
        self.assertEqual(
            simplify(sqlglot.parse_one("SELECT x FROM t WHERE x = 1 AND x < 5")).sql(),
            "SELECT x FROM t WHERE x = 1",
        )


if __name__ == "__main__":
    unittest.main()
