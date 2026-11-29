import unittest

import duckdb

import sqlglot
from sqlglot.optimizer import optimize
from sqlglot.optimizer.optimize_joins import optimize_joins


class TestAud23OptimizeJoinsCycle(unittest.TestCase):
    con: duckdb.DuckDBPyConnection

    @classmethod
    def setUpClass(cls) -> None:
        cls.con = duckdb.connect()
        cls.con.execute("CREATE TABLE x (a INT); INSERT INTO x VALUES (1), (2);")
        cls.con.execute("CREATE TABLE y (b INT, c INT); INSERT INTO y VALUES (10, 100), (20, 200);")
        cls.con.execute(
            "CREATE TABLE w (c INT, d INT); INSERT INTO w VALUES (100, 1000), (200, 2000);"
        )
        cls.con.execute("CREATE TABLE u (d INT, e INT); INSERT INTO u VALUES (1000, 5), (2000, 6);")
        cls.con.execute(
            "CREATE TABLE z (b INT, d INT, e INT);"
            "INSERT INTO z VALUES (10, 1000, 5), (20, 2000, 6);"
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls.con.close()

    SCHEMA = {
        "x": {"a": "INT"},
        "y": {"b": "INT", "c": "INT"},
        "w": {"c": "INT", "d": "INT"},
        "u": {"d": "INT", "e": "INT"},
        "z": {"b": "INT", "d": "INT", "e": "INT"},
    }

    def _assert_duckdb_equiv(self, sql: str) -> None:
        orig_rows = sorted(self.con.execute(sql).fetchall())

        oj_sql = optimize_joins(sqlglot.parse_one(sql, read="duckdb")).sql("duckdb")
        self.assertEqual(sorted(self.con.execute(oj_sql).fetchall()), orig_rows)

        opt_sql = optimize(
            sqlglot.parse_one(sql, read="duckdb"), schema=self.SCHEMA, dialect="duckdb"
        ).sql("duckdb")
        self.assertEqual(sorted(self.con.execute(opt_sql).fetchall()), orig_rows)

    def test_cross_join_extraction_does_not_create_3node_cycle_live_duckdb(self) -> None:
        # Before AUD2-3, moving `y.b = z.b` from `z` to `y` created `y -> z -> w -> y`
        # and crashed optimize_joins() / optimize() with `ValueError: Cycle error`.
        sql = (
            "SELECT x.a, y.b, w.c, z.d "
            "FROM x "
            "CROSS JOIN y "
            "JOIN w ON y.c = w.c "
            "JOIN z ON w.d = z.d AND y.b = z.b"
        )
        self._assert_duckdb_equiv(sql)

    def test_cross_join_extraction_does_not_create_4node_cycle_live_duckdb(self) -> None:
        sql = (
            "SELECT x.a, y.b, w.c, u.e, z.d "
            "FROM x "
            "CROSS JOIN y "
            "JOIN w ON y.c = w.c "
            "JOIN u ON w.d = u.d "
            "JOIN z ON u.e = z.e AND y.b = z.b"
        )
        self._assert_duckdb_equiv(sql)

    def test_multiple_cross_joins_cycle_and_acyclic_control_live_duckdb(self) -> None:
        # Two cross joins where extracting both would create a mutual cycle.
        sql_multi = (
            "SELECT x.a, y.b, w.c, z.d "
            "FROM x "
            "CROSS JOIN y "
            "CROSS JOIN w "
            "JOIN u ON y.c = u.d OR w.d = u.d "
            "JOIN z ON u.e = z.e AND y.b = z.b AND w.d = z.d"
        )
        self._assert_duckdb_equiv(sql_multi)

        # Acyclic control: `FROM x CROSS JOIN y JOIN z ON x.a = z.b AND y.b = z.b` still reorders!
        sql_acyclic = "SELECT x.a, y.b, z.d FROM x CROSS JOIN y JOIN z ON x.a = z.b AND y.b = z.b"
        oj = optimize_joins(sqlglot.parse_one(sql_acyclic, read="duckdb"))
        self.assertEqual(
            oj.sql("duckdb"),
            "SELECT x.a, y.b, z.d FROM x JOIN z ON x.a = z.b AND TRUE JOIN y ON y.b = z.b",
        )


if __name__ == "__main__":
    unittest.main()
