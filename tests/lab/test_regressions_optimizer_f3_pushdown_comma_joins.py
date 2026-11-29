import sqlite3
import unittest

import duckdb

import sqlglot
from sqlglot import exp
from sqlglot.optimizer.helpers import is_comma_join
from sqlglot.optimizer.optimize_joins import optimize_joins
from sqlglot.optimizer.pushdown_predicates import pushdown_predicates


class TestF3PushdownCommaJoinsLiveDuckDB(unittest.TestCase):
    con: duckdb.DuckDBPyConnection

    @classmethod
    def setUpClass(cls) -> None:
        cls.con = duckdb.connect()
        cls.con.execute("CREATE TABLE a (aid INT, z INT); INSERT INTO a VALUES (1, 999), (2, 888);")
        cls.con.execute(
            "CREATE TABLE a_id (aid INT, id INT); INSERT INTO a_id VALUES (1, 100), (2, 200);"
        )
        cls.con.execute(
            "CREATE TABLE a_x (aid INT, x INT); INSERT INTO a_x VALUES (1, 100), (2, 200);"
        )
        cls.con.execute(
            "CREATE TABLE b (id INT, y INT); INSERT INTO b VALUES (1, 10), (2, 20), (3, 10);"
        )
        cls.con.execute("CREATE TABLE b_x (x INT, y INT); INSERT INTO b_x VALUES (1, 10), (2, 20);")
        cls.con.execute(
            "CREATE TABLE c (id INT, z INT); INSERT INTO c VALUES (1, 1000), (2, 2000), (4, 4000);"
        )
        cls.con.execute(
            "CREATE TABLE d (id INT, z INT, w INT);"
            "INSERT INTO d VALUES (1, 1000, 50), (2, 2000, 60);"
        )
        cls.con.execute(
            "CREATE TABLE d_z (z INT, w INT); INSERT INTO d_z VALUES (1000, 50), (2000, 60);"
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls.con.close()

    def _assert_duckdb_equivalent(
        self,
        sql: str,
        *,
        run_optimize_joins: bool = False,
        expected_rows: list[tuple[object, ...]] | None = None,
    ) -> exp.Expr:
        orig_rows = sorted(self.con.execute(sql).fetchall(), key=str)
        if expected_rows is not None:
            self.assertEqual(orig_rows, sorted(expected_rows, key=str))

        tree = sqlglot.parse_one(sql, dialect="duckdb")
        rewritten = pushdown_predicates(tree, dialect="duckdb")
        if run_optimize_joins:
            rewritten = optimize_joins(rewritten)

        rewritten_sql = rewritten.sql("duckdb")
        rewritten_rows = sorted(self.con.execute(rewritten_sql).fetchall(), key=str)
        self.assertEqual(
            rewritten_rows,
            orig_rows,
            f"DuckDB mismatch!\nORIG: {sql}\nREWRITTEN: {rewritten_sql}",
        )
        return rewritten

    def test_comma_join_before_natural_join_silent_row_loss(self) -> None:
        # Before F3, `, b` became `JOIN b ON b.y = 10`, bringing `a.z` into `NATURAL JOIN c`
        # and silently returning 0 rows instead of 2 rows.
        sql = "SELECT a.aid, a.z, b.y, c.z FROM a, b NATURAL JOIN c WHERE b.y = 10"
        rewritten = self._assert_duckdb_equivalent(
            sql,
            expected_rows=[(1, 999, 10, 1000), (2, 888, 10, 1000)],
        )
        self.assertTrue(is_comma_join(rewritten.find(exp.Select).args["joins"][0]))
        self.assertTrue(
            is_comma_join(optimize_joins(rewritten.copy()).find(exp.Select).args["joins"][0])
        )

    def test_comma_join_before_natural_left_join_silent_null_corruption(self) -> None:
        # Before F3, `c.z` silently turned into NULL for every matched row.
        sql = "SELECT a.aid, a.z, b.y, c.z FROM a, b NATURAL LEFT JOIN c WHERE b.y = 10"
        rewritten = self._assert_duckdb_equivalent(
            sql,
            expected_rows=[
                (1, 999, 10, 1000),
                (1, 999, 10, None),
                (2, 888, 10, 1000),
                (2, 888, 10, None),
            ],
        )
        self.assertTrue(is_comma_join(rewritten.find(exp.Select).args["joins"][0]))

    def test_comma_join_before_natural_join_shared_key_binder_error(self) -> None:
        sql = "SELECT a.aid, a.id, b.y, c.z FROM a_id AS a, b NATURAL JOIN c WHERE b.y = 10"
        rewritten = self._assert_duckdb_equivalent(
            sql,
            expected_rows=[(1, 100, 10, 1000), (2, 200, 10, 1000)],
        )
        self.assertTrue(is_comma_join(rewritten.find(exp.Select).args["joins"][0]))

    def test_comma_join_before_using_and_left_using(self) -> None:
        for join_sql, expected in [
            (
                "SELECT a.aid, b.y, c.z FROM a_id AS a, b JOIN c USING (id) WHERE b.y = 10",
                [(1, 10, 1000), (2, 10, 1000)],
            ),
            (
                "SELECT a.aid, b.y, c.z FROM a_id AS a, b LEFT JOIN c USING (id) WHERE b.y = 10",
                [(1, 10, 1000), (1, 10, None), (2, 10, 1000), (2, 10, None)],
            ),
        ]:
            with self.subTest(sql=join_sql):
                rewritten = self._assert_duckdb_equivalent(
                    join_sql, run_optimize_joins=True, expected_rows=expected
                )
                joins = rewritten.find(exp.Select).args["joins"]
                self.assertTrue(is_comma_join(joins[0]))

    def test_comma_join_two_hop_tighter_follower(self) -> None:
        # 2-hop NATURAL JOIN and USING JOIN followers must lock the leading comma join,
        # while same-segment predicates can still push into the intermediate explicit JOIN.
        sql_nat = (
            "SELECT a.aid, a.z, b.y, c.z, d_z.w "
            "FROM a, b JOIN c ON b.id = c.id NATURAL JOIN d_z "
            "WHERE b.y = 10 AND c.z = 1000"
        )
        rewritten_nat = self._assert_duckdb_equivalent(
            sql_nat,
            expected_rows=[(1, 999, 10, 1000, 50), (2, 888, 10, 1000, 50)],
        )
        joins_nat = rewritten_nat.find(exp.Select).args["joins"]
        self.assertTrue(is_comma_join(joins_nat[0]))
        self.assertIn("c.z = 1000", joins_nat[1].args["on"].sql("duckdb"))

        sql_using = (
            "SELECT a.aid, b.y, c.z, d.w "
            "FROM a_id AS a, b_x AS b JOIN c ON b.x = c.id JOIN d USING (id) "
            "WHERE b.y = 10"
        )
        rewritten_using = self._assert_duckdb_equivalent(
            sql_using,
            run_optimize_joins=True,
            expected_rows=[(1, 10, 1000, 50), (2, 10, 1000, 50)],
        )
        self.assertTrue(is_comma_join(rewritten_using.find(exp.Select).args["joins"][0]))

    def test_comma_join_before_unqualified_on_follower(self) -> None:
        # Merging `, b` exposes `a.x` into `ON x = c.id`, crashing DuckDB with Ambiguous column.
        sql = "SELECT a.aid, b.y, c.z FROM a_x AS a, b_x AS b JOIN c ON x = c.id WHERE b.y = 10"
        rewritten = self._assert_duckdb_equivalent(
            sql,
            run_optimize_joins=True,
            expected_rows=[(1, 10, 1000), (2, 10, 1000)],
        )
        self.assertTrue(is_comma_join(rewritten.find(exp.Select).args["joins"][0]))

        sql_corr = (
            "SELECT a.aid, b.y, c.z "
            "FROM a_x AS a, b_x AS b JOIN c ON EXISTS (SELECT 1 FROM d WHERE d.id = x) AND b.x = c.id "
            "WHERE b.y = 10"
        )
        rewritten_corr = self._assert_duckdb_equivalent(
            sql_corr,
            run_optimize_joins=True,
            expected_rows=[(1, 10, 1000), (2, 10, 1000)],
        )
        self.assertTrue(is_comma_join(rewritten_corr.find(exp.Select).args["joins"][0]))

        # Correlated join sources (LATERAL, UNNEST, TVF) with unqualified `x` must also lock `, b`.
        for correlated_sql, expected in [
            (
                "SELECT a.aid, b.y, c.v "
                "FROM a_x AS a, b_x AS b CROSS JOIN LATERAL (SELECT x AS v) AS c "
                "WHERE b.y = 10",
                [(1, 10, 1), (2, 10, 1)],
            ),
            (
                "SELECT a.aid, b.y, c.v "
                "FROM a_x AS a, b_x AS b LEFT JOIN LATERAL (SELECT x AS v) AS c ON TRUE "
                "WHERE b.y = 10",
                [(1, 10, 1), (2, 10, 1)],
            ),
            (
                "SELECT a.aid, b.y, c.v "
                "FROM a_x AS a, b_x AS b CROSS JOIN UNNEST([x]) AS c(v) "
                "WHERE b.y = 10",
                [(1, 10, 1), (2, 10, 1)],
            ),
            (
                "SELECT a.aid, b.y, c.v "
                "FROM a_x AS a, b_x AS b CROSS JOIN RANGE(x) AS c(v) "
                "WHERE b.y = 10",
                [(1, 10, 0), (2, 10, 0)],
            ),
        ]:
            with self.subTest(sql=correlated_sql):
                rewritten_lat = self._assert_duckdb_equivalent(
                    correlated_sql, run_optimize_joins=True, expected_rows=expected
                )
                self.assertTrue(is_comma_join(rewritten_lat.find(exp.Select).args["joins"][0]))

        # Qualified LATERAL control leaves `, b` unlocked and pushes `b.y = 10`.
        sql_qual_lat = (
            "SELECT a.aid, b.y, c.v "
            "FROM a_x AS a, b_x AS b CROSS JOIN LATERAL (SELECT b.x AS v) AS c "
            "WHERE b.y = 10"
        )
        rewritten_qual_lat = self._assert_duckdb_equivalent(
            sql_qual_lat, run_optimize_joins=True, expected_rows=[(1, 10, 1), (2, 10, 1)]
        )
        self.assertFalse(is_comma_join(rewritten_qual_lat.find(exp.Select).args["joins"][0]))

    def test_dnf_on_locked_comma_join(self) -> None:
        sql = (
            "SELECT a.aid, a.z, b.y, c.z "
            "FROM a, b NATURAL JOIN c "
            "WHERE (b.y = 10 AND a.aid = 1) OR (b.y = 20 AND a.aid = 2)"
        )
        rewritten = self._assert_duckdb_equivalent(
            sql,
            expected_rows=[(1, 999, 10, 1000), (2, 888, 20, 2000)],
        )
        self.assertTrue(is_comma_join(rewritten.find(exp.Select).args["joins"][0]))

    def test_comma_join_after_right_join_before_natural_join(self) -> None:
        sql = (
            "SELECT a2.aid, a.z, b.y, c.z "
            "FROM a RIGHT JOIN a_id AS a2 ON a.aid = a2.aid, b NATURAL JOIN c "
            "WHERE b.y = 10"
        )
        rewritten = self._assert_duckdb_equivalent(
            sql,
            expected_rows=[(1, 999, 10, 1000), (2, 888, 10, 1000)],
        )
        self.assertTrue(is_comma_join(rewritten.find(exp.Select).args["joins"][1]))


class TestF3PushdownCommaJoinsVisibility(unittest.TestCase):
    def test_cross_comma_predicate_blocked_from_explicit_join_cnf(self) -> None:
        # In ANSI SQL (Postgres/MySQL/Oracle), `a` is out of scope inside `b JOIN c ON ...`.
        sql = (
            "SELECT a.aid, b.y, c.z "
            "FROM a, b JOIN c ON b.id = c.id "
            "WHERE a.aid = c.id AND b.y = c.z AND c.z = 1000"
        )
        rewritten = pushdown_predicates(sqlglot.parse_one(sql))
        select = rewritten.find(exp.Select)
        join_c_on = select.args["joins"][1].args["on"].sql()
        where_sql = select.args["where"].sql()

        self.assertNotIn("a.aid", join_c_on)
        self.assertIn("b.y = c.z", join_c_on)
        self.assertIn("c.z = 1000", join_c_on)
        self.assertIn("a.aid = c.id", where_sql)

    def test_cross_comma_predicate_blocked_from_explicit_join_dnf(self) -> None:
        # Cross-comma DNF must NOT push into explicit JOIN c.
        sql_cross = (
            "SELECT a.aid, b.y, c.z "
            "FROM a, b JOIN c ON b.id = c.id "
            "WHERE (a.aid = 1 AND c.z = 1000) OR (a.aid = 2 AND c.z = 2000)"
        )
        rewritten_cross = pushdown_predicates(sqlglot.parse_one(sql_cross))
        self.assertNotIn(
            "a.aid", rewritten_cross.find(exp.Select).args["joins"][1].args["on"].sql()
        )

        # Same-group DNF CAN push into explicit JOIN c.
        sql_same = (
            "SELECT a.aid, b.y, c.z "
            "FROM a, b JOIN c ON b.id = c.id "
            "WHERE (b.y = 10 AND c.z = 1000) OR (b.y = 20 AND c.z = 2000)"
        )
        rewritten_same = pushdown_predicates(sqlglot.parse_one(sql_same))
        self.assertIn("b.y = 10", rewritten_same.find(exp.Select).args["joins"][1].args["on"].sql())

    def test_cross_comma_blocked_with_multiple_commas_parens_and_subquery(self) -> None:
        sql_multi = (
            "SELECT a.aid, b.y, c.z, d.w "
            "FROM a, b, c JOIN d ON c.id = d.id "
            "WHERE b.id = d.id AND c.z = d.w"
        )
        rewritten_multi = pushdown_predicates(sqlglot.parse_one(sql_multi))
        select_multi = rewritten_multi.find(exp.Select)
        self.assertNotIn("b.id", select_multi.args["joins"][2].args["on"].sql())
        self.assertIn("c.z = d.w", select_multi.args["joins"][2].args["on"].sql())
        self.assertIn("b.id = d.id", select_multi.args["where"].sql())

        sql_paren = (
            "SELECT a.aid, b.y, c.z, d.w "
            "FROM a, (b JOIN c ON b.id = c.id) JOIN d ON b.id = d.id "
            "WHERE a.aid = d.id"
        )
        rewritten_paren = pushdown_predicates(sqlglot.parse_one(sql_paren))
        select_paren = rewritten_paren.find(exp.Select)
        self.assertNotIn("a.aid", select_paren.args["joins"][1].args["on"].sql())
        self.assertIn("a.aid = d.id", select_paren.args["where"].sql())

        sql_subq = (
            "SELECT a.aid, b.y, c.z "
            "FROM a, b JOIN c ON b.id = c.id "
            "WHERE EXISTS (SELECT 1 FROM d WHERE d.id = a.aid AND d.w = c.z)"
        )
        rewritten_subq = pushdown_predicates(sqlglot.parse_one(sql_subq))
        select_subq = rewritten_subq.find(exp.Select)
        self.assertNotIn("EXISTS", select_subq.args["joins"][1].args["on"].sql())
        self.assertIn("EXISTS", select_subq.args["where"].sql())

    def test_cross_locked_comma_blocked_from_later_comma_join(self) -> None:
        # Because `, b` is locked by NATURAL / RIGHT JOIN and stays a comma join even after
        # optimize_joins, pushing `a.aid = d.id` into `, d` would permanently reference `a`
        # across the comma boundary.
        for sql in [
            "SELECT a.aid, b.y, c.z, d.w FROM a, b NATURAL JOIN c, d WHERE a.aid = d.id",
            "SELECT a.aid, b.y, c.z, d.w FROM a, b RIGHT JOIN c ON b.id = c.id, d WHERE a.aid = d.id",
        ]:
            with self.subTest(sql=sql):
                rewritten = optimize_joins(pushdown_predicates(sqlglot.parse_one(sql)))
                select = rewritten.find(exp.Select)
                self.assertTrue(is_comma_join(select.args["joins"][0]))
                self.assertIsNone(select.args["joins"][2].args.get("on"))
                self.assertIn("a.aid = d.id", select.args["where"].sql())

        # Same locked-group predicate (`b.y = d.id`) CAN still push into `, d`.
        sql_same_locked = "SELECT a.aid, b.y, c.z, d.w FROM a, b NATURAL JOIN c, d WHERE b.y = d.id"
        rewritten_same = pushdown_predicates(sqlglot.parse_one(sql_same_locked))
        select_same = rewritten_same.find(exp.Select)
        self.assertTrue(is_comma_join(select_same.args["joins"][0]))
        self.assertIn("b.y = d.id", select_same.args["joins"][2].args["on"].sql())

    def test_pure_comma_joins_and_qualified_unlocked_comma_join_still_push(self) -> None:
        # Pure comma joins (TPC-H / TPC-DS pattern) still push regardless of predicate order.
        sql_pure = (
            "SELECT a.aid, b.y, c.z "
            "FROM a, b, c "
            "WHERE b.id = c.id AND a.aid = c.id AND a.aid = b.id"
        )
        rewritten_pure = pushdown_predicates(sqlglot.parse_one(sql_pure))
        select_pure = rewritten_pure.find(exp.Select)
        self.assertIn("a.aid = b.id", select_pure.args["joins"][0].args["on"].sql())
        join_c_on = select_pure.args["joins"][1].args["on"].sql()
        self.assertIn("b.id = c.id", join_c_on)
        self.assertIn("a.aid = c.id", join_c_on)

        # Qualified explicit follower leaves `, b` unlocked; both predicates push onto `b`.
        sql_qualified = (
            "SELECT a.aid, b.y, c.z FROM a, b JOIN c ON b.id = c.id WHERE b.y = 10 AND a.aid = b.id"
        )
        rewritten_q = pushdown_predicates(sqlglot.parse_one(sql_qualified))
        join_b_on = rewritten_q.find(exp.Select).args["joins"][0].args["on"].sql()
        self.assertIn("b.y = 10", join_b_on)
        self.assertIn("a.aid = b.id", join_b_on)

    def test_sqlite_live_equivalence(self) -> None:
        con = sqlite3.connect(":memory:")
        try:
            con.execute("CREATE TABLE a (aid INT, z INT)")
            con.execute("INSERT INTO a VALUES (1, 999), (2, 888)")
            con.execute("CREATE TABLE b (id INT, y INT)")
            con.execute("INSERT INTO b VALUES (1, 10), (2, 20)")
            con.execute("CREATE TABLE c (id INT, z INT)")
            con.execute("INSERT INTO c VALUES (1, 1000), (2, 2000)")

            for sql in [
                "SELECT a.aid, b.y, c.z FROM a, b JOIN c ON b.id = c.id WHERE a.aid = c.id AND c.z = 1000",
                "SELECT a.aid, b.y, c.z FROM a, b, c WHERE b.id = c.id AND a.aid = c.id",
                (
                    "SELECT a.aid, b.y, c.z FROM a, b JOIN c ON b.id = c.id "
                    "WHERE (a.aid = 1 AND c.z = 1000) OR (a.aid = 2 AND c.z = 2000)"
                ),
            ]:
                with self.subTest(sql=sql):
                    orig = sorted(con.execute(sql).fetchall())
                    pushed_sql = pushdown_predicates(
                        sqlglot.parse_one(sql, dialect="sqlite"), dialect="sqlite"
                    ).sql("sqlite")
                    pushed = sorted(con.execute(pushed_sql).fetchall())
                    self.assertEqual(pushed, orig)
        finally:
            con.close()


if __name__ == "__main__":
    unittest.main()
