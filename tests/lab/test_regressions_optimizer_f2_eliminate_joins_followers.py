import unittest

import duckdb

import sqlglot
from sqlglot import exp
from sqlglot.optimizer import optimize
from sqlglot.optimizer.eliminate_joins import eliminate_joins


class TestF2EliminateJoinsFollowersLiveDuckDB(unittest.TestCase):
    con: duckdb.DuckDBPyConnection

    SCHEMA = {
        "t0": {"id": "INT"},
        "t1": {"id": "INT", "x": "INT"},
        "t2": {"id": "INT", "y": "INT"},
        "t3": {"id": "INT", "z": "INT"},
    }

    @classmethod
    def setUpClass(cls) -> None:
        cls.con = duckdb.connect()
        cls.con.execute("CREATE TABLE t0 (id INT);")
        cls.con.execute("CREATE TABLE t1 (id INT, x INT); INSERT INTO t1 VALUES (1, 10), (2, 20);")
        cls.con.execute("CREATE TABLE t2 (id INT, y INT); INSERT INTO t2 VALUES (1, 100);")
        cls.con.execute(
            "CREATE TABLE t3 (id INT, z INT);INSERT INTO t3 VALUES (1, 1000), (2, 2000), (3, 3000);"
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls.con.close()

    def _assert_duckdb_equiv(
        self,
        sql: str,
        *,
        expected_rows: list[tuple[object, ...]] | None = None,
        check_full_optimize: bool = True,
    ) -> None:
        orig_rows = sorted(self.con.execute(sql).fetchall(), key=str)
        if expected_rows is not None:
            self.assertEqual(orig_rows, sorted(expected_rows, key=str))

        elim_sql = eliminate_joins(sqlglot.parse_one(sql, read="duckdb")).sql("duckdb")
        elim_rows = sorted(self.con.execute(elim_sql).fetchall(), key=str)
        self.assertEqual(
            elim_rows,
            orig_rows,
            f"eliminate_joins() mismatch!\nORIG: {sql}\nELIM: {elim_sql}",
        )

        if check_full_optimize:
            opt_sql = optimize(
                sqlglot.parse_one(sql, read="duckdb"), schema=self.SCHEMA, dialect="duckdb"
            ).sql("duckdb")
            opt_rows = sorted(self.con.execute(opt_sql).fetchall(), key=str)
            self.assertEqual(
                opt_rows,
                orig_rows,
                f"optimize() mismatch!\nORIG: {sql}\nOPT : {opt_sql}",
            )

    def test_comma_join_anchor_preserved_before_right_full_positional_live_duckdb(self) -> None:
        # Before F2, deleting `, s` attached RIGHT/FULL/POSITIONAL JOIN directly onto `t0`/`t1`,
        # producing phantom rows on empty `t0` and corrupted/NULLed rows on `t1`.
        self._assert_duckdb_equiv(
            "WITH s AS (SELECT COUNT(*) AS c FROM t2) "
            "SELECT t3.id FROM t0, s RIGHT JOIN t3 ON t3.id = 999",
            expected_rows=[],
        )
        self._assert_duckdb_equiv(
            "SELECT t3.id FROM t0, (SELECT 1 AS k) AS s "
            "INNER JOIN t2 ON t2.id = 1 RIGHT JOIN t3 ON t2.id = t3.id",
            expected_rows=[],
        )
        self._assert_duckdb_equiv(
            "SELECT t1.id, t3.id FROM t1, (SELECT 1 AS k) AS s RIGHT JOIN t3 ON FALSE",
            expected_rows=[(1, 1), (1, 2), (1, 3), (2, 1), (2, 2), (2, 3)],
        )
        self._assert_duckdb_equiv(
            "SELECT t1.id, t3.z FROM t1, (SELECT 1 AS k) AS s "
            "INNER JOIN t2 ON t2.id = 1 FULL JOIN t3 ON t2.id = t3.id",
            expected_rows=[
                (1, 1000),
                (1, 2000),
                (1, 3000),
                (2, 1000),
                (2, 2000),
                (2, 3000),
            ],
        )
        self._assert_duckdb_equiv(
            "SELECT t1.id, t3.id FROM t1, (SELECT 1 AS k) AS s POSITIONAL JOIN t3",
            expected_rows=[(1, 1), (1, 2), (1, 3), (2, 1), (2, 2), (2, 3)],
        )

    def test_chained_elimination_preserves_comma_anchor_live_duckdb(self) -> None:
        # Eliminating `LEFT JOIN c` exposes `RIGHT JOIN t3` directly after `, b`;
        # `, b` must remain preserved!
        sql = (
            "SELECT t1.id, t3.id "
            "FROM t1, (SELECT 1 AS id) AS b "
            "LEFT JOIN (SELECT DISTINCT t2.id FROM t2) AS c ON b.id = c.id "
            "RIGHT JOIN t3 ON FALSE"
        )
        self._assert_duckdb_equiv(
            sql,
            expected_rows=[(1, 1), (1, 2), (1, 3), (2, 1), (2, 2), (2, 3)],
            check_full_optimize=False,
        )
        elim = eliminate_joins(sqlglot.parse_one(sql, read="duckdb"))
        joins = elim.find(exp.Select).args["joins"]
        self.assertEqual([j.alias_or_name for j in joins], ["b", "t3"])

    def test_non_comma_join_preserved_before_natural_and_using_live_duckdb(self) -> None:
        # Before F2, eliminating `CROSS JOIN b` / `LEFT JOIN b` before unexpanded NATURAL/USING
        # silently dropped join keys (wrong rows) or crashed with Binder Error.
        for sql, expected in [
            (
                "SELECT t1.id, t3.z FROM t1 CROSS JOIN (SELECT 1000 AS z) AS b NATURAL JOIN t3",
                [(1, 1000)],
            ),
            (
                "SELECT t1.id, t3.z FROM t1 "
                "LEFT JOIN (SELECT t2.id AS k, 1000 AS z FROM t2 GROUP BY t2.id) AS b "
                "ON t1.id = b.k NATURAL JOIN t3",
                [(1, 1000)],
            ),
            (
                "SELECT t1.id, t3.z FROM t1 "
                "LEFT JOIN (SELECT t2.id AS k, 1000 AS z FROM t2 GROUP BY t2.id) AS b "
                "ON t1.id = b.k JOIN t3 USING (z)",
                [(1, 1000)],
            ),
            (
                "SELECT t1.id FROM t1 CROSS JOIN (SELECT 1000 AS z) AS b NATURAL SEMI JOIN t3",
                [(1,)],
            ),
        ]:
            with self.subTest(sql=sql):
                self._assert_duckdb_equiv(sql, expected_rows=expected, check_full_optimize=False)

    def test_positive_controls_still_eliminated(self) -> None:
        # Comma join followed by another comma join (separate segment) IS still eliminated.
        sql_comma = "SELECT t1.id, t3.id FROM t1, (SELECT 1 AS k) AS b, t3"
        elim_comma = eliminate_joins(sqlglot.parse_one(sql_comma, read="duckdb"))
        self.assertEqual(
            [j.alias_or_name for j in elim_comma.find(exp.Select).args["joins"]], ["t3"]
        )

        # CROSS JOIN before comma boundary + NATURAL JOIN IS still eliminated.
        sql_cross = "SELECT t1.id, t3.z FROM t1 CROSS JOIN (SELECT 1 AS k) AS b, t2 NATURAL JOIN t3"
        elim_cross = eliminate_joins(sqlglot.parse_one(sql_cross, read="duckdb"))
        self.assertEqual(
            [j.alias_or_name for j in elim_cross.find(exp.Select).args["joins"]], ["t2", "t3"]
        )


if __name__ == "__main__":
    unittest.main()
