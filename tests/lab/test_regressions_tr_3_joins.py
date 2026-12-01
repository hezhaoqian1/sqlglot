from __future__ import annotations

import sqlite3
import unittest

import duckdb

import sqlglot
from sqlglot import exp, transforms
from sqlglot.errors import ErrorLevel, UnsupportedError


class TestRegressionsTR3Joins(unittest.TestCase):
    def setUp(self) -> None:
        self.duck = duckdb.connect()
        self.sqlite = sqlite3.connect(":memory:")

    def tearDown(self) -> None:
        self.duck.close()
        self.sqlite.close()

    def _exec_both(self, ddl_and_dml: str) -> None:
        self.duck.execute(ddl_and_dml)
        self.sqlite.executescript(ddl_and_dml)

    def _assert_full_outer_parity(self, query: str, ordered: bool = True) -> str:
        expected = self.duck.execute(query).fetchall()
        # Apply eliminate_full_outer_join directly and render to DuckDB + SQLite
        rewritten = transforms.eliminate_full_outer_join(sqlglot.parse_one(query, read="postgres"))
        duck_sql = rewritten.sql("duckdb")
        sqlite_sql = rewritten.sql("sqlite")
        duck_actual = self.duck.execute(duck_sql).fetchall()
        sqlite_actual = self.sqlite.execute(sqlite_sql).fetchall()
        if ordered:
            self.assertEqual(duck_actual, expected, f"DuckDB mismatch: {duck_sql}")
            self.assertEqual(sqlite_actual, expected, f"SQLite mismatch: {sqlite_sql}")
        else:
            self.assertCountEqual(duck_actual, expected, f"DuckDB mismatch: {duck_sql}")
            self.assertCountEqual(sqlite_actual, expected, f"SQLite mismatch: {sqlite_sql}")
        return rewritten.sql("mysql")

    def test_1_eliminate_full_outer_join_agg_group_distinct_window_order_and_chain(self) -> None:
        self._exec_both(
            """
            CREATE TABLE t0 (id INT, flag INT);
            CREATE TABLE t1 (id INT, g INT, v INT);
            CREATE TABLE t2 (id INT, g INT, v INT);
            CREATE TABLE t3 (id INT);
            INSERT INTO t0 VALUES (1, 1), (9, 1);
            INSERT INTO t1 VALUES (1, 10, 5), (2, 10, 7), (3, 20, 11);
            INSERT INTO t2 VALUES (2, 10, 100), (4, 20, 200);
            INSERT INTO t3 VALUES (1), (2), (4);
            """
        )

        # COUNT(*) previously returned [(3,), (1,)] instead of [(4,)]
        self._assert_full_outer_parity(
            "SELECT COUNT(*) FROM t1 FULL OUTER JOIN t2 ON t1.id = t2.id"
        )
        # GROUP BY + SUM + HAVING + ORDER BY (both alias and expression forms)
        self._assert_full_outer_parity(
            "SELECT COALESCE(t1.g, t2.g) AS grp, SUM(COALESCE(t1.v, 0) + COALESCE(t2.v, 0)) AS s "
            "FROM t1 FULL OUTER JOIN t2 ON t1.id = t2.id "
            "GROUP BY grp HAVING SUM(COALESCE(t1.v, 0)) > 0 ORDER BY grp"
        )
        self._assert_full_outer_parity(
            "SELECT COALESCE(t1.g, t2.g) AS g, COUNT(*) AS cnt "
            "FROM t1 FULL OUTER JOIN t2 ON t1.id = t2.id "
            "WHERE COALESCE(t1.id, t2.id) >= 2 "
            "GROUP BY COALESCE(t1.g, t2.g) ORDER BY g"
        )
        # Unqualified column inside AggFunc in HAVING/ORDER BY colliding with outer SELECT alias
        self._assert_full_outer_parity(
            "SELECT t0.id, SUM(flag) AS flag FROM t0 FULL OUTER JOIN t2 ON t0.id = t2.id "
            "GROUP BY t0.id HAVING SUM(flag) > 0 ORDER BY t0.id NULLS LAST"
        )
        self._assert_full_outer_parity(
            "SELECT t0.id, SUM(flag) AS flag FROM t0 FULL OUTER JOIN t2 ON t0.id = t2.id "
            "GROUP BY t0.id ORDER BY SUM(flag) DESC NULLS LAST, t0.id NULLS LAST"
        )
        # DISTINCT across branches (must deduplicate, using UNION)
        mysql_distinct = self._assert_full_outer_parity(
            "SELECT DISTINCT COALESCE(t1.g, t2.g) AS g "
            "FROM t1 FULL OUTER JOIN t2 ON t1.id = t2.id ORDER BY g"
        )
        self.assertIn(" UNION ", mysql_distinct)
        self.assertNotIn("UNION ALL", mysql_distinct)
        # Global window function across FULL OUTER JOIN
        self._assert_full_outer_parity(
            "SELECT COALESCE(t1.id, t2.id) AS id, "
            "ROW_NUMBER() OVER (ORDER BY COALESCE(t1.id, t2.id)) AS rn "
            "FROM t1 FULL OUTER JOIN t2 ON t1.id = t2.id ORDER BY rn"
        )
        # Non-trivial ORDER BY (non-selected & duplicate outer aliases)
        self._assert_full_outer_parity(
            "SELECT t1.v FROM t1 FULL OUTER JOIN t2 ON t1.id = t2.id "
            "ORDER BY COALESCE(t2.id, 999), COALESCE(t1.id, 999)"
        )
        self._assert_full_outer_parity(
            "SELECT a.id, b.id FROM t1 AS a FULL OUTER JOIN t2 AS b ON a.id = b.id "
            "ORDER BY COALESCE(a.id, 999), COALESCE(b.id, 999)"
        )
        self._assert_full_outer_parity(
            "SELECT a.id, b.id FROM t1 AS a FULL OUTER JOIN t2 AS b ON a.id = b.id "
            "ORDER BY a.id DESC NULLS LAST, b.id DESC NULLS LAST"
        )
        # Derived table inside FROM must NOT be corrupted when wrapping FULL OUTER JOIN
        self._assert_full_outer_parity(
            "SELECT COUNT(*), SUM(COALESCE(a.v, 0) + COALESCE(t2.v, 0)) "
            "FROM (SELECT t1.id, t1.v FROM t1 WHERE t1.id >= 2) AS a "
            "FULL OUTER JOIN t2 ON a.id = t2.id"
        )
        # Correlated subquery in outer WHERE with aggregation
        self._assert_full_outer_parity(
            "SELECT COUNT(*) FROM t1 FULL OUTER JOIN t2 ON t1.id = t2.id "
            "WHERE EXISTS (SELECT 1 FROM t3 WHERE t3.id = COALESCE(t1.id, t2.id))"
        )
        # Preceding JOIN before FULL OUTER JOIN: anti-join MUST include preceding JOIN
        self._assert_full_outer_parity(
            "SELECT t0.id, t1.id, t2.id FROM t0 JOIN t1 ON t0.id = t1.id "
            "FULL OUTER JOIN t2 ON t1.id = t2.id",
            ordered=False,
        )
        # NATURAL FULL OUTER JOIN must not crash with TypeError
        nat = sqlglot.parse_one("SELECT * FROM t1 NATURAL FULL OUTER JOIN t2", read="postgres")
        self.assertEqual(
            transforms.eliminate_full_outer_join(nat).sql("postgres"),
            "SELECT * FROM t1 NATURAL FULL OUTER JOIN t2",
        )
        # FULL OUTER JOIN followed by RIGHT JOIN must raise UnsupportedError (not silently duplicate rows)
        with self.assertRaises(UnsupportedError):
            sqlglot.transpile(
                "SELECT t1.id, t2.id, t3.id FROM t1 FULL OUTER JOIN t2 ON t1.id = t2.id "
                "RIGHT JOIN t3 ON t2.id = t3.id",
                read="postgres",
                write="mysql",
                unsupported_level=ErrorLevel.RAISE,
            )
        # copy=False non-mutation check
        tree = sqlglot.parse_one(
            "WITH c AS (SELECT 1 AS id) SELECT COUNT(*) FROM c FULL OUTER JOIN t2 ON c.id = t2.id",
            read="postgres",
        )
        before = repr(tree)
        out1 = tree.sql("mysql", copy=False)
        out2 = tree.sql("mysql", copy=False)
        self.assertEqual(out2, out1)
        self.assertEqual(repr(tree), before)

    def test_2_eliminate_semi_and_anti_joins_right_using_and_outer_join_order(self) -> None:
        self._exec_both(
            """
            CREATE TABLE a (id INT, v TEXT);
            CREATE TABLE b (id INT, v TEXT);
            CREATE TABLE c (id INT, v TEXT);
            CREATE TABLE d (id INT);
            INSERT INTO a VALUES (1, 'a1'), (2, 'a2'), (NULL, 'an');
            INSERT INTO b VALUES (1, 'b1'), (3, 'b3'), (NULL, 'bn');
            INSERT INTO c VALUES (1, 'c1'), (2, 'c2'), (3, 'c3');
            INSERT INTO d VALUES (2);
            """
        )

        # SEMI / ANTI followed by RIGHT JOIN must NOT hoist EXISTS to outer WHERE (previously dropped rows)
        for duck_q in (
            "SELECT a.id, c.id FROM a SEMI JOIN b ON a.id = b.id RIGHT JOIN c ON a.id = c.id ORDER BY c.id",
            "SELECT a.id, c.id FROM a ANTI JOIN b ON a.id = b.id RIGHT JOIN c ON a.id = c.id ORDER BY c.id",
            "SELECT a.id, c.id FROM a SEMI JOIN c AS c0 ON a.id = c0.id ANTI JOIN d ON a.id = d.id RIGHT JOIN c ON a.id = c.id ORDER BY c.id",
            "SELECT a.id FROM a SEMI JOIN b USING (id) ORDER BY a.id NULLS LAST",
            "SELECT a.id FROM a ANTI JOIN b USING (id) ORDER BY a.id NULLS LAST",
        ):
            with self.subTest(duck_q=duck_q):
                expected = self.duck.execute(duck_q).fetchall()
                sqlite_sql = sqlglot.transpile(duck_q, read="duckdb", write="sqlite")[0]
                self.assertEqual(self.sqlite.execute(sqlite_sql).fetchall(), expected, sqlite_sql)

        # RIGHT SEMI / RIGHT ANTI JOIN must return rows from the RIGHT table (`b`), NOT `a`
        rsemi_sql = sqlglot.transpile(
            "SELECT b.id, b.v FROM a RIGHT SEMI JOIN b ON a.id = b.id ORDER BY b.id",
            read="spark",
            write="sqlite",
        )[0]
        self.assertEqual(self.sqlite.execute(rsemi_sql).fetchall(), [(1, "b1")], rsemi_sql)

        ranti_sql = sqlglot.transpile(
            "SELECT b.id, b.v FROM a RIGHT ANTI JOIN b ON a.id = b.id ORDER BY b.id NULLS LAST",
            read="spark",
            write="sqlite",
        )[0]
        self.assertEqual(
            self.sqlite.execute(ranti_sql).fetchall(), [(3, "b3"), (None, "bn")], ranti_sql
        )

        # RIGHT SEMI JOIN with preceding JOIN
        rsemi_chain = sqlglot.transpile(
            "SELECT c.id FROM a JOIN b ON a.id = b.id RIGHT SEMI JOIN c ON b.id = c.id ORDER BY c.id",
            read="spark",
            write="sqlite",
        )[0]
        self.assertEqual(self.sqlite.execute(rsemi_chain).fetchall(), [(1,)], rsemi_chain)

        # RIGHT SEMI JOIN followed by RIGHT JOIN
        rsemi_right = sqlglot.transpile(
            "SELECT b.id, c.id FROM a RIGHT SEMI JOIN b ON a.id = b.id RIGHT JOIN c ON b.id = c.id ORDER BY c.id",
            read="spark",
            write="sqlite",
        )[0]
        self.assertEqual(
            self.sqlite.execute(rsemi_right).fetchall(),
            [(1, 1), (None, 2), (None, 3)],
            rsemi_right,
        )

        # copy=False non-mutation check
        tree = sqlglot.parse_one(
            "SELECT a.id FROM a LEFT SEMI JOIN b USING (id)", read="clickhouse"
        )
        before = repr(tree)
        out1 = tree.sql("sqlite", copy=False)
        out2 = tree.sql("sqlite", copy=False)
        self.assertEqual(out2, out1)
        self.assertEqual(repr(tree), before)

    def test_3_eliminate_join_marks_aliases_side_case_topo_and_atomicity(self) -> None:
        self._exec_both(
            """
            CREATE TABLE t1 (id INT, x INT, d TEXT);
            CREATE TABLE t2 (id INT, x INT, c TEXT);
            CREATE TABLE t3 (id INT, z TEXT);
            INSERT INTO t1 VALUES (1, 10, 'd1'), (2, 20, 'd2');
            INSERT INTO t2 VALUES (1, 10, 'c1'), (3, 30, 'c3');
            INSERT INTO t3 VALUES (1, 'z1');
            """
        )

        # 1. Aliased FROM table moved to LEFT JOIN must NOT duplicate `b` as `CROSS JOIN t2 AS b`
        q_alias = "SELECT a.id, b.id FROM t1 a, t2 b WHERE a.id (+) = b.id ORDER BY b.id"
        rw_alias = transforms.eliminate_join_marks(sqlglot.parse_one(q_alias, read="oracle"))
        self.assertEqual(
            rw_alias.sql("postgres"),
            "SELECT a.id, b.id FROM t2 AS b LEFT JOIN t1 AS a ON a.id = b.id ORDER BY b.id",
        )
        # Verify AST uses side="LEFT" (not kind="LEFT")
        left_join = rw_alias.find(exp.Join)
        self.assertIsNotNone(left_join)
        assert left_join is not None
        self.assertEqual(left_join.side, "LEFT")
        self.assertEqual(left_join.kind, "")
        self.assertEqual(self.duck.execute(rw_alias.sql("duckdb")).fetchall(), [(1, 1), (None, 3)])
        self.assertEqual(
            self.sqlite.execute(rw_alias.sql("sqlite")).fetchall(), [(1, 1), (None, 3)]
        )

        # 2. Case-insensitive table alias lookup must NOT invert LEFT JOIN direction
        q_case = "SELECT T1.d, T2.c FROM t1, t2 WHERE T1.x = T2.x (+) ORDER BY T1.id"
        rw_case = transforms.eliminate_join_marks(sqlglot.parse_one(q_case, read="oracle"))
        self.assertEqual(
            rw_case.sql("postgres"),
            "SELECT T1.d, T2.c FROM t1 LEFT JOIN t2 ON T1.x = T2.x ORDER BY T1.id",
        )
        self.assertEqual(
            self.duck.execute(rw_case.sql("duckdb")).fetchall(), [("d1", "c1"), ("d2", None)]
        )
        self.assertEqual(
            self.sqlite.execute(rw_case.sql("sqlite")).fetchall(), [("d1", "c1"), ("d2", None)]
        )

        # 3. Topological LEFT JOIN ordering when WHERE lists chained outer joins in reverse order
        q_topo = "SELECT t1.id, t2.id, t3.z FROM t1, t2, t3 WHERE t2.id = t3.id(+) AND t1.id = t2.id(+) ORDER BY t1.id"
        rw_topo = transforms.eliminate_join_marks(sqlglot.parse_one(q_topo, read="oracle"))
        self.assertEqual(
            rw_topo.sql("postgres"),
            "SELECT t1.id, t2.id, t3.z FROM t1 LEFT JOIN t2 ON t1.id = t2.id LEFT JOIN t3 ON t2.id = t3.id ORDER BY t1.id",
        )
        self.assertEqual(
            self.duck.execute(rw_topo.sql("duckdb")).fetchall(), [(1, 1, "z1"), (2, None, None)]
        )
        self.assertEqual(
            self.sqlite.execute(rw_topo.sql("sqlite")).fetchall(), [(1, 1, "z1"), (2, None, None)]
        )

        # 4. Atomic failure: invalid join marks must raise AssertionError WITHOUT mutating input AST
        for bad_sql in (
            "SELECT * FROM t1, t2 WHERE t1.id(+) = t2.id AND t2.id(+) = t1.id",
            "SELECT * FROM t3, t1, t2 WHERE t1.id(+) = t2.id AND t2.id(+) = t1.id",
            "SELECT * FROM t1, t2 WHERE t1.id = t99.id(+)",
            "SELECT * FROM t1, t2 WHERE t1.id(+) = t2.id(+)",
        ):
            with self.subTest(bad_sql=bad_sql):
                tree = sqlglot.parse_one(bad_sql, read="oracle")
                before = repr(tree)
                with self.assertRaises(AssertionError):
                    transforms.eliminate_join_marks(tree)
                self.assertEqual(repr(tree), before)

        # 5. Direct call transforms derived-table join marks too, and does not mutate caller AST
        q_nested = (
            "SELECT t1.id, sub.id FROM t1, "
            "(SELECT t2.id FROM t2, t3 WHERE t2.id = t3.id(+)) sub "
            "WHERE t1.id = sub.id(+) ORDER BY t1.id"
        )
        nested_tree = sqlglot.parse_one(q_nested, read="oracle")
        before_nested = repr(nested_tree)
        rw_nested = transforms.eliminate_join_marks(nested_tree)
        self.assertEqual(repr(nested_tree), before_nested)
        self.assertNotIn("(+)", rw_nested.sql("oracle"))
        self.assertEqual(self.duck.execute(rw_nested.sql("duckdb")).fetchall(), [(1, 1), (2, None)])
        self.assertEqual(
            self.sqlite.execute(rw_nested.sql("sqlite")).fetchall(), [(1, 1), (2, None)]
        )


if __name__ == "__main__":
    unittest.main()
