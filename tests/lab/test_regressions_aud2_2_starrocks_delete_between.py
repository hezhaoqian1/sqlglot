import unittest

import duckdb

import sqlglot
from sqlglot import exp


class TestAud22StarRocksDeleteBetween(unittest.TestCase):
    con: duckdb.DuckDBPyConnection

    @classmethod
    def setUpClass(cls) -> None:
        cls.con = duckdb.connect()
        cls.con.execute(
            "CREATE TABLE t (id INT, x INT, a INT);"
            "INSERT INTO t VALUES (1, 0, 1), (2, 5, 1), (3, 15, 1), (4, 5, 0), (5, 15, 0), (6, NULL, 1);"
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls.con.close()

    def _assert_delete_predicate_equiv_live_duckdb(
        self,
        where_clause: str,
        expected_starrocks_sql: str,
        *,
        read: str = "starrocks",
        expected_ids: list[tuple[int]] | None = None,
    ) -> None:
        orig_delete = f"DELETE FROM t WHERE {where_clause}"
        emitted = sqlglot.parse_one(orig_delete, read=read).sql("starrocks")
        self.assertEqual(emitted, expected_starrocks_sql)

        emitted_where = sqlglot.parse_one(emitted, read="starrocks").find(exp.Where)
        assert emitted_where is not None
        orig_ids = (
            expected_ids
            if expected_ids is not None
            else self.con.execute(f"SELECT id FROM t WHERE {where_clause} ORDER BY id").fetchall()
        )
        emitted_ids = self.con.execute(
            f"SELECT id FROM t WHERE {emitted_where.this.sql('duckdb')} ORDER BY id"
        ).fetchall()
        self.assertEqual(
            emitted_ids,
            orig_ids,
            f"Predicate mismatch!\nORIG: {where_clause}\nEMITTED: {emitted}",
        )

    def test_not_between_and_negated_between_parenthesized_live_duckdb(self) -> None:
        # Before AUD2-2, `NOT x >= 1 AND x <= 10` parsed as `(NOT x >= 1) AND x <= 10`,
        # silently missing rows with x > 10 (e.g. id=3, id=5).
        self._assert_delete_predicate_equiv_live_duckdb(
            "x NOT BETWEEN 1 AND 10",
            "DELETE FROM t WHERE NOT (x >= 1 AND x <= 10)",
        )
        self._assert_delete_predicate_equiv_live_duckdb(
            "NOT x BETWEEN 1 AND 10",
            "DELETE FROM t WHERE NOT (x >= 1 AND x <= 10)",
        )
        self._assert_delete_predicate_equiv_live_duckdb(
            "NOT (x BETWEEN 1 AND 10)",
            "DELETE FROM t WHERE NOT (x >= 1 AND x <= 10)",
        )
        self._assert_delete_predicate_equiv_live_duckdb(
            "a = 1 AND x NOT BETWEEN 1 AND 10",
            "DELETE FROM t WHERE a = 1 AND NOT (x >= 1 AND x <= 10)",
        )
        self._assert_delete_predicate_equiv_live_duckdb(
            "a = 1 OR x NOT BETWEEN 1 AND 10",
            "DELETE FROM t WHERE a = 1 OR NOT (x >= 1 AND x <= 10)",
        )

    def test_tighter_parents_and_symmetric_between_live_duckdb(self) -> None:
        self._assert_delete_predicate_equiv_live_duckdb(
            "x BETWEEN 1 AND 10 IS NULL",
            "DELETE FROM t WHERE (x >= 1 AND x <= 10) IS NULL",
        )
        self._assert_delete_predicate_equiv_live_duckdb(
            "x BETWEEN SYMMETRIC 10 AND 1",
            "DELETE FROM t WHERE (x >= 10 AND x <= 1) OR (x >= 1 AND x <= 10)",
            read="postgres",
            expected_ids=[(2,), (4,)],
        )
        self._assert_delete_predicate_equiv_live_duckdb(
            "a = 1 AND x BETWEEN SYMMETRIC 10 AND 1",
            "DELETE FROM t WHERE a = 1 AND ((x >= 10 AND x <= 1) OR (x >= 1 AND x <= 10))",
            read="postgres",
            expected_ids=[(2,)],
        )
        self._assert_delete_predicate_equiv_live_duckdb(
            "x NOT BETWEEN SYMMETRIC 10 AND 1",
            "DELETE FROM t WHERE NOT ((x >= 10 AND x <= 1) OR (x >= 1 AND x <= 10))",
            read="postgres",
            expected_ids=[(1,), (3,), (5,)],
        )

    def test_existing_plain_between_and_malformed_between(self) -> None:
        self.assertEqual(
            sqlglot.parse_one(
                "DELETE FROM t WHERE a = 1 OR x BETWEEN 1 AND 10", read="starrocks"
            ).sql("starrocks"),
            "DELETE FROM t WHERE a = 1 OR x >= 1 AND x <= 10",
        )
        malformed = exp.Delete(
            this=exp.table_("t"),
            where=exp.Where(
                this=exp.Between(low=exp.Literal.number(1), high=exp.Literal.number(10))
            ),
        )
        self.assertTrue(malformed.sql("starrocks"))


if __name__ == "__main__":
    unittest.main()
