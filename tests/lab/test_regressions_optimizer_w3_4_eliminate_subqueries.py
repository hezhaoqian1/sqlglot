import sqlite3
import unittest

import duckdb

import sqlglot
from sqlglot.optimizer import optimize
from sqlglot.optimizer.eliminate_subqueries import eliminate_subqueries


class TestW34EliminateSubqueriesLiveDB(unittest.TestCase):
    duck: duckdb.DuckDBPyConnection
    lite: sqlite3.Connection

    SCHEMA = {
        "x": {"id": "INT", "v": "INT"},
        "r": {"id": "INT"},
    }

    @classmethod
    def setUpClass(cls) -> None:
        cls.duck = duckdb.connect()
        cls.duck.execute(
            "CREATE TABLE x (id INT, v INT); INSERT INTO x VALUES (1, 10), (2, 20), (3, 30), (4, 40);"
            "CREATE TABLE r (id INT); INSERT INTO r VALUES (99);"
        )
        cls.lite = sqlite3.connect(":memory:")
        cls.lite.executescript(
            "CREATE TABLE x (id INT, v INT); INSERT INTO x VALUES (1, 10), (2, 20), (3, 30), (4, 40);"
            "CREATE TABLE r (id INT); INSERT INTO r VALUES (99);"
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls.duck.close()
        cls.lite.close()

    def _assert_duckdb_equiv(self, sql: str, expected_rows: list[tuple[object, ...]]) -> str:
        orig_rows = sorted(self.duck.execute(sql).fetchall(), key=str)
        self.assertEqual(orig_rows, sorted(expected_rows, key=str))
        opt_sql = optimize(
            sqlglot.parse_one(sql, read="duckdb"), schema=self.SCHEMA, dialect="duckdb"
        ).sql("duckdb")
        opt_rows = sorted(self.duck.execute(opt_sql).fetchall(), key=str)
        self.assertEqual(
            opt_rows,
            orig_rows,
            f"DuckDB optimize() mismatch!\nORIG: {sql}\nOPT : {opt_sql}",
        )
        return opt_sql

    def _assert_sqlite_equiv(self, sql: str, expected_rows: list[tuple[object, ...]]) -> str:
        orig_rows = sorted(self.lite.execute(sql).fetchall(), key=str)
        self.assertEqual(orig_rows, sorted(expected_rows, key=str))
        opt_sql = optimize(
            sqlglot.parse_one(sql, read="sqlite"), schema=self.SCHEMA, dialect="sqlite"
        ).sql("sqlite")
        opt_rows = sorted(self.lite.execute(opt_sql).fetchall(), key=str)
        self.assertEqual(
            opt_rows,
            orig_rows,
            f"SQLite optimize() mismatch!\nORIG: {sql}\nOPT : {opt_sql}",
        )
        return opt_sql

    def test_recursive_cte_derived_tables_and_nested_with_recursive_live_db(self) -> None:
        # Derived table inside top-level WITH RECURSIVE referencing `r` must not hoist before `r`.
        for sql in (
            "WITH RECURSIVE r AS ("
            "SELECT 1 AS n UNION ALL "
            "SELECT sub.n + 1 AS n FROM (SELECT DISTINCT r.n AS n FROM r WHERE r.n < 3) AS sub"
            ") SELECT r.n FROM r",
            "WITH RECURSIVE r AS ("
            "SELECT 1 AS n UNION ALL "
            "SELECT sub.n + 1 AS n FROM (SELECT r.n AS n FROM r WHERE r.n < 3 GROUP BY r.n) AS sub"
            ") SELECT r.n FROM r",
        ):
            with self.subTest(sql=sql):
                self._assert_duckdb_equiv(sql, [(1,), (2,), (3,)])

        # Nested WITH RECURSIVE inside derived table (must keep RECURSIVE and not hoist `d` before `r`)
        for sql in (
            "SELECT sub.n FROM ("
            "WITH RECURSIVE r AS (SELECT 1 AS n UNION ALL SELECT r.n + 1 AS n FROM r WHERE r.n < 3) "
            "SELECT r.n FROM r"
            ") AS sub",
            "SELECT outer_q.n FROM ("
            "WITH RECURSIVE r AS (SELECT 1 AS n UNION ALL SELECT r.n + 1 AS n FROM r WHERE r.n < 3) "
            "SELECT d.n FROM (SELECT DISTINCT r.n AS n FROM r) AS d"
            ") AS outer_q",
        ):
            with self.subTest(sql=sql):
                self._assert_duckdb_equiv(sql, [(1,), (2,), (3,)])
                self._assert_sqlite_equiv(sql, [(1,), (2,), (3,)])

        # Nested WITH RECURSIVE whose name `r` collides with outer base table `r`
        colliding_sql = (
            "SELECT r.id, sub.n FROM r, ("
            "WITH RECURSIVE r AS (SELECT 1 AS n UNION ALL SELECT r.n + 1 AS n FROM r WHERE r.n < 3) "
            "SELECT r.n FROM r"
            ") AS sub"
        )
        self._assert_duckdb_equiv(colliding_sql, [(99, 1), (99, 2), (99, 3)])
        self._assert_sqlite_equiv(colliding_sql, [(99, 1), (99, 2), (99, 3)])

    def test_tablesample_and_column_aliases_preserved_live_duckdb(self) -> None:
        # TABLESAMPLE on derived table must not be dropped (previously returned [(4,)] instead of [(0,)]).
        self._assert_duckdb_equiv(
            "SELECT COUNT(*) FROM (SELECT x.id FROM x) AS s TABLESAMPLE RESERVOIR (0 ROWS)",
            [(0,)],
        )
        # TABLESAMPLE on reference to nested CTE must also be preserved when hoisting the CTE.
        self._assert_duckdb_equiv(
            "SELECT q.c FROM ("
            "WITH c AS (SELECT x.id FROM x) "
            "SELECT COUNT(*) AS c FROM c TABLESAMPLE RESERVOIR (0 ROWS)"
            ") AS q",
            [(0,)],
        )
        # Direct eliminate_subqueries preserves column alias lists on derived tables (e.g. UNION AS s(c1)).
        union_alias_sql = "SELECT s.c1 FROM (SELECT 1 UNION SELECT 2) AS s(c1)"
        eliminated = eliminate_subqueries(sqlglot.parse_one(union_alias_sql, read="duckdb")).sql(
            "duckdb"
        )
        self.assertEqual(sorted(self.duck.execute(eliminated).fetchall()), [(1,), (2,)])

        # Nested CTEs with column alias lists preserve `(a, b)` and do not falsely deduplicate
        for cte_alias_sql, expected in (
            (
                "SELECT q.a, q.b FROM (WITH c(a, b) AS (SELECT 1, 2) SELECT c.a, c.b FROM c) AS q",
                [(1, 2)],
            ),
            (
                "SELECT q.a FROM (WITH c(a) AS (SELECT 1 UNION SELECT 2) SELECT c.a FROM c) AS q",
                [(1,), (2,)],
            ),
            (
                "SELECT q.a, q.p FROM ("
                "WITH c1(a, b) AS (SELECT 1, 2), c2(p, q) AS (SELECT 1, 2) "
                "SELECT c1.a, c2.p FROM c1 JOIN c2 ON c1.a = c2.p"
                ") AS q",
                [(1, 1)],
            ),
            (
                "WITH c1(a, b) AS (SELECT 1, 2) "
                "SELECT c1.a, d.x FROM c1 JOIN (SELECT 1 AS x, 2 AS y) AS d ON c1.a = d.x",
                [(1, 1)],
            ),
        ):
            with self.subTest(cte_alias_sql=cte_alias_sql):
                elim_duck = eliminate_subqueries(
                    sqlglot.parse_one(cte_alias_sql, read="duckdb")
                ).sql("duckdb")
                self.assertEqual(sorted(self.duck.execute(elim_duck).fetchall()), expected)
                elim_lite = eliminate_subqueries(
                    sqlglot.parse_one(cte_alias_sql, read="sqlite")
                ).sql("sqlite")
                self.assertEqual(sorted(self.lite.execute(elim_lite).fetchall()), expected)

        # Nested CTE shadowing outer table `x` referenced in SEMI/ANTI JOIN must update the join table
        self._assert_duckdb_equiv(
            "SELECT x.id, q.id FROM x, ("
            "WITH x AS (SELECT 1 AS id) "
            "SELECT y.id FROM (SELECT 1 AS id UNION ALL SELECT 2 AS id) AS y "
            "ANTI JOIN x ON y.id = x.id"
            ") AS q",
            [(1, 2), (2, 2), (3, 2), (4, 2)],
        )
        self._assert_duckdb_equiv(
            "SELECT x.id, q.id FROM x, ("
            "WITH x AS (SELECT 1 AS id) "
            "SELECT y.id FROM (SELECT 1 AS id UNION ALL SELECT 2 AS id) AS y "
            "SEMI JOIN x ON y.id = x.id"
            ") AS q",
            [(1, 1), (2, 1), (3, 1), (4, 1)],
        )

    def test_correlated_derived_tables_and_nested_ctes_not_hoisted_live_duckdb(self) -> None:
        # Correlated derived table inside scalar subquery
        self._assert_duckdb_equiv(
            "SELECT x.id, (SELECT sub.v FROM (SELECT DISTINCT x.v + 1 AS v) AS sub) AS res FROM x",
            [(1, 11), (2, 21), (3, 31), (4, 41)],
        )
        # Correlated derived table inside LATERAL
        self._assert_duckdb_equiv(
            "SELECT x.id, l.v FROM x, "
            "LATERAL (SELECT sub.v FROM (SELECT DISTINCT x.v + 1 AS v) AS sub) AS l",
            [(1, 11), (2, 21), (3, 31), (4, 41)],
        )
        # Correlated nested CTE + derived table reading from it inside scalar subquery
        self._assert_duckdb_equiv(
            "SELECT x.id, ("
            "WITH c AS (SELECT DISTINCT x.v + 1 AS v) "
            "SELECT d.v FROM (SELECT DISTINCT c.v AS v FROM c) AS d"
            ") AS res FROM x",
            [(1, 11), (2, 21), (3, 31), (4, 41)],
        )


if __name__ == "__main__":
    unittest.main()
