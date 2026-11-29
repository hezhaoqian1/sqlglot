import unittest

import duckdb

import sqlglot
from sqlglot.optimizer import optimize
from sqlglot.optimizer.simplify import simplify


class TestF4SimplifyBinaryNullLiveDuckDB(unittest.TestCase):
    con: duckdb.DuckDBPyConnection

    @classmethod
    def setUpClass(cls) -> None:
        cls.con = duckdb.connect()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.con.close()

    def _assert_duckdb_equiv(self, sql: str, expected_rows: list[tuple[object, ...]]) -> None:
        orig_rows = self.con.execute(sql).fetchall()
        self.assertEqual(orig_rows, expected_rows)

        simp_sql = simplify(sqlglot.parse_one(sql, read="duckdb"), dialect="duckdb").sql("duckdb")
        self.assertEqual(
            self.con.execute(simp_sql).fetchall(),
            orig_rows,
            f"simplify() mismatch!\nORIG: {sql}\nSIMP: {simp_sql}",
        )

        opt_sql = optimize(sqlglot.parse_one(sql, read="duckdb"), dialect="duckdb").sql("duckdb")
        self.assertEqual(
            self.con.execute(opt_sql).fetchall(),
            orig_rows,
            f"optimize() mismatch!\nORIG: {sql}\nOPT : {opt_sql}",
        )

    def test_quantified_all_and_any_with_null_and_empty_set_live_duckdb(self) -> None:
        # In SQL 3VL, `NULL <op> ALL (empty)` is TRUE (not NULL) and
        # `NULL <op> ANY (empty)` is FALSE (not NULL).
        for op in ("=", "<>", "<", "<=", ">", ">="):
            with self.subTest(op=op):
                self._assert_duckdb_equiv(
                    f"SELECT CASE WHEN NULL {op} ALL (SELECT 1 WHERE FALSE) THEN 1 ELSE 0 END",
                    [(1,)],
                )
                self._assert_duckdb_equiv(
                    f"SELECT CASE WHEN NULL {op} ALL ([]) THEN 1 ELSE 0 END",
                    [(1,)],
                )
                self._assert_duckdb_equiv(
                    f"SELECT CASE WHEN NOT (NULL {op} ANY (SELECT 1 WHERE FALSE)) THEN 1 ELSE 0 END",
                    [(1,)],
                )

        self._assert_duckdb_equiv(
            "SELECT IF(NULL = ALL (SELECT 1 WHERE FALSE), 1, 0)",
            [(1,)],
        )
        self._assert_duckdb_equiv(
            "SELECT CASE WHEN x = 1 THEN NULL = ANY (SELECT 1 WHERE FALSE) ELSE TRUE END "
            "FROM (SELECT 1 AS x)",
            [(False,)],
        )
        self._assert_duckdb_equiv(
            "SELECT CASE WHEN x = 1 THEN NULL = ALL ([]) ELSE FALSE END FROM (SELECT 1 AS x)",
            [(True,)],
        )

    def test_non_null_propagating_binary_functions_and_oracle_concat(self) -> None:
        # ARRAY_POSITION is an exp.Binary subclass that returns 2 (not NULL) for NULL element.
        self._assert_duckdb_equiv(
            "SELECT CASE WHEN x = 1 THEN ARRAY_POSITION([1, NULL], NULL) ELSE 0 END "
            "FROM (SELECT 1 AS x)",
            [(2,)],
        )

        # In Oracle, `'a' || NULL` evaluates to `'a'`, NOT `NULL`.
        for sql in (
            "SELECT CASE WHEN x = 1 THEN 'a' || NULL ELSE 'b' END FROM DUAL",
            "SELECT CASE WHEN 'a' || NULL THEN 1 ELSE 0 END FROM DUAL",
        ):
            with self.subTest(sql=sql):
                simp_sql = simplify(sqlglot.parse_one(sql, read="oracle"), dialect="oracle").sql(
                    "oracle"
                )
                self.assertIn("'a' || NULL", simp_sql)

    def test_scalar_null_comparison_in_if_condition_still_folds(self) -> None:
        self.assertEqual(
            simplify(sqlglot.parse_one("SELECT IF(NULL = NULL, 1, 100)")).sql(),
            "SELECT CASE WHEN NULL THEN 1 ELSE 100 END",
        )
        self.assertEqual(
            simplify(sqlglot.parse_one("SELECT CASE WHEN x = NULL THEN 1 ELSE 0 END")).sql(),
            "SELECT CASE WHEN NULL THEN 1 ELSE 0 END",
        )


if __name__ == "__main__":
    unittest.main()
