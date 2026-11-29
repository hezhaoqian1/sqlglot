import unittest

import duckdb

import sqlglot
from sqlglot.optimizer import optimize


class TestW31UnnestSubqueriesLiveDuckDB(unittest.TestCase):
    con: duckdb.DuckDBPyConnection

    SCHEMA = {
        "x": {"id": "INT", "k": "INT", "v": "INT"},
        "y": {"id": "INT", "k": "INT", "v": "INT", "grp": "INT"},
        "a": {"id": "INT"},
    }

    @classmethod
    def setUpClass(cls) -> None:
        cls.con = duckdb.connect()
        cls.con.execute(
            "CREATE TABLE x (id INT, k INT, v INT);"
            "INSERT INTO x VALUES (1, 1, 10), (2, 1, NULL), (3, 2, 5), (4, 3, 20);"
            "CREATE TABLE y (id INT, k INT, v INT, grp INT);"
            "INSERT INTO y VALUES (1, 1, 10, 1), (2, 1, 0, 1), (3, 2, 5, 1), (4, 2, 20, 2);"
            "CREATE TABLE a (id INT);"
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls.con.close()

    def _assert_duckdb_equiv(self, sql: str, expected_rows: list[tuple[object, ...]]) -> str:
        orig_rows = sorted(self.con.execute(sql).fetchall(), key=str)
        self.assertEqual(orig_rows, sorted(expected_rows, key=str))
        opt_sql = optimize(
            sqlglot.parse_one(sql, read="duckdb"), schema=self.SCHEMA, dialect="duckdb"
        ).sql("duckdb")
        opt_rows = sorted(self.con.execute(opt_sql).fetchall(), key=str)
        self.assertEqual(
            opt_rows,
            orig_rows,
            f"optimize() mismatch!\nORIG: {sql}\nOPT : {opt_sql}",
        )
        return opt_sql

    def test_uncorrelated_in_wrapping_and_window_dedup_live_duckdb(self) -> None:
        # Windowed aggregate in IN must NOT be treated as a 1-row scalar aggregate (prevent fanout).
        self._assert_duckdb_equiv(
            "SELECT x.id FROM x WHERE x.v IN (SELECT SUM(y.v) OVER (ORDER BY y.id) AS s FROM y)",
            [(1,)],
        )
        # Ungrouped HAVING on empty table returns 1 row; injecting GROUP BY lost it.
        self._assert_duckdb_equiv(
            "SELECT x.id FROM x WHERE x.id IN (SELECT 1 FROM a HAVING COUNT(*) = 0)",
            [(1,)],
        )
        # Ungrouped ORDER BY COUNT(*) on empty table also returns 1 row.
        self._assert_duckdb_equiv(
            "SELECT x.id FROM x WHERE x.id IN (SELECT 1 FROM a ORDER BY COUNT(*))",
            [(1,)],
        )
        # Window function, QUALIFY, DISTINCT ON, ORDER BY ungrouped, and SRF in IN must wrap in _q.
        self._assert_duckdb_equiv(
            "SELECT x.id FROM x WHERE x.id IN (SELECT ROW_NUMBER() OVER (ORDER BY y.id) AS rn FROM y)",
            [(1,), (2,), (3,), (4,)],
        )
        self._assert_duckdb_equiv(
            "SELECT x.id FROM x WHERE x.id IN ("
            "SELECT y.id FROM y QUALIFY ROW_NUMBER() OVER (ORDER BY y.v) = 1"
            ")",
            [(2,)],
        )
        self._assert_duckdb_equiv(
            "SELECT x.id FROM x WHERE x.v IN ("
            "SELECT DISTINCT ON (y.grp) y.v FROM y ORDER BY y.grp, y.id"
            ")",
            [(1,), (4,)],
        )
        self._assert_duckdb_equiv(
            "SELECT x.id FROM x WHERE x.id IN (SELECT y.id FROM y ORDER BY y.v)",
            [(1,), (2,), (3,), (4,)],
        )
        self._assert_duckdb_equiv(
            "SELECT x.id FROM x WHERE x.v IN (SELECT UNNEST([y.v, y.v]) FROM y)",
            [(1,), (3,), (4,)],
        )
        # GROUP BY ROLLUP can emit duplicate NULL rows if not wrapped.
        self._assert_duckdb_equiv(
            "SELECT x.id FROM x WHERE x.v IN (SELECT y.v FROM y GROUP BY ROLLUP (y.v))",
            [(1,), (3,), (4,)],
        )
        # SRFs in ORDER BY (ungrouped scalar agg and grouped IN) must wrap to avoid 2x fanout.
        self._assert_duckdb_equiv(
            "SELECT x.id FROM x WHERE x.id IN (SELECT COUNT(*) FROM y ORDER BY UNNEST([1, 2]))",
            [(4,)],
        )
        self._assert_duckdb_equiv(
            "SELECT x.id FROM x WHERE x.v IN (SELECT y.v FROM y GROUP BY y.v ORDER BY UNNEST([1, 2]))",
            [(1,), (3,), (4,)],
        )

    def test_correlated_exists_srf_order_agg_and_named_window_live_duckdb(self) -> None:
        # Empty-array UNNEST in EXISTS (in SELECT, ORDER BY, or DISTINCT ON) yields 0 rows.
        self._assert_duckdb_equiv(
            "SELECT x.id FROM x WHERE EXISTS ("
            "SELECT UNNEST(CAST([] AS INT[])) FROM y WHERE y.k = x.k"
            ")",
            [],
        )
        self._assert_duckdb_equiv(
            "SELECT x.id FROM x WHERE EXISTS ("
            "SELECT 1 FROM y WHERE y.k = x.k ORDER BY UNNEST(CAST([] AS INT[]))"
            ")",
            [],
        )
        self._assert_duckdb_equiv(
            "SELECT x.id FROM x WHERE EXISTS ("
            "SELECT 1 FROM y WHERE y.k = x.k GROUP BY y.k ORDER BY UNNEST(CAST([] AS INT[]))"
            ")",
            [],
        )
        self._assert_duckdb_equiv(
            "SELECT x.id FROM x WHERE EXISTS ("
            "SELECT DISTINCT ON (UNNEST(CAST([] AS INT[]))) 1 FROM y WHERE y.k = x.k"
            ")",
            [],
        )
        self._assert_duckdb_equiv(
            "SELECT x.id FROM x WHERE EXISTS ("
            "SELECT COUNT(*) FROM a WHERE a.id = x.id ORDER BY UNNEST(CAST([] AS INT[]))"
            ")",
            [],
        )
        # Non-empty UNNEST in EXISTS
        self._assert_duckdb_equiv(
            "SELECT x.id FROM x WHERE EXISTS (SELECT UNNEST([y.v]) FROM y WHERE y.k = x.k)",
            [(1,), (2,), (3,)],
        )
        # ORDER BY COUNT(*), DISTINCT ON (COUNT(*)), and constant-only GROUP BY ALL on empty table
        # turn EXISTS into an ungrouped 1-row aggregate (always TRUE).
        self._assert_duckdb_equiv(
            "SELECT x.id FROM x WHERE EXISTS (SELECT 1 FROM a WHERE a.id = x.id ORDER BY COUNT(*))",
            [(1,), (2,), (3,), (4,)],
        )
        self._assert_duckdb_equiv(
            "SELECT x.id FROM x WHERE EXISTS ("
            "SELECT DISTINCT ON (COUNT(*)) 1 FROM a WHERE a.id = x.id"
            ")",
            [(1,), (2,), (3,), (4,)],
        )
        self._assert_duckdb_equiv(
            "SELECT x.id FROM x WHERE EXISTS ("
            "SELECT 1, COUNT(*) FROM a WHERE a.id = x.id GROUP BY ALL"
            ")",
            [(1,), (2,), (3,), (4,)],
        )
        self._assert_duckdb_equiv(
            "SELECT x.id FROM x WHERE EXISTS ("
            "SELECT 1 + 2, COUNT(*) FROM a WHERE a.id = x.id GROUP BY ALL"
            ")",
            [(1,), (2,), (3,), (4,)],
        )
        self._assert_duckdb_equiv(
            "SELECT x.id FROM x WHERE EXISTS ("
            "SELECT 1 FROM a WHERE a.id = x.id GROUP BY ALL ORDER BY COUNT(*)"
            ")",
            [(1,), (2,), (3,), (4,)],
        )
        self._assert_duckdb_equiv(
            "SELECT x.id FROM x WHERE EXISTS ("
            "SELECT (SELECT 1), COUNT(*) FROM a WHERE a.id = x.id GROUP BY ALL"
            ")",
            [(1,), (2,), (3,), (4,)],
        )
        # Control: subquery referencing input column under GROUP BY ALL DOES infer a grouping key.
        self._assert_duckdb_equiv(
            "SELECT x.id FROM x WHERE EXISTS ("
            "SELECT (SELECT a.id), COUNT(*) FROM a WHERE a.id = x.id GROUP BY ALL"
            ")",
            [],
        )
        # Named WINDOW clause in EXISTS must be cleared alongside expressions so GROUP BY is valid.
        self._assert_duckdb_equiv(
            "SELECT x.id FROM x WHERE EXISTS ("
            "SELECT ROW_NUMBER() OVER w FROM y WHERE y.k = x.k WINDOW w AS (ORDER BY y.v)"
            ")",
            [(1,), (2,), (3,)],
        )

    def test_correlated_in_and_scalar_clauses_live_duckdb(self) -> None:
        # Correlated IN with window, QUALIFY, DISTINCT ON, ORDER BY, and SRF
        self._assert_duckdb_equiv(
            "SELECT x.id FROM x WHERE x.id IN ("
            "SELECT ROW_NUMBER() OVER (ORDER BY y.id) AS rn FROM y WHERE y.k = x.k"
            ")",
            [(1,), (2,)],
        )
        self._assert_duckdb_equiv(
            "SELECT x.id FROM x WHERE x.v IN ("
            "SELECT y.v FROM y WHERE y.k = x.k QUALIFY ROW_NUMBER() OVER (ORDER BY y.id) = 1"
            ")",
            [(1,), (3,)],
        )
        self._assert_duckdb_equiv(
            "SELECT x.id FROM x WHERE x.v IN ("
            "SELECT DISTINCT ON (y.grp) y.v FROM y WHERE y.k = x.k ORDER BY y.grp, y.id"
            ")",
            [(1,), (3,)],
        )
        self._assert_duckdb_equiv(
            "SELECT x.id FROM x WHERE x.v IN (SELECT y.v FROM y WHERE y.k = x.k ORDER BY y.id)",
            [(1,), (3,)],
        )
        self._assert_duckdb_equiv(
            "SELECT x.id FROM x WHERE x.v IN (SELECT UNNEST([y.v]) FROM y WHERE y.k = x.k)",
            [(1,), (3,)],
        )
        # Correlated scalar subquery with SRF, GROUP BY + QUALIFY, ORDER BY, and DISTINCT ON
        self._assert_duckdb_equiv(
            "SELECT x.id, (SELECT UNNEST([y.v]) FROM y WHERE y.id = x.id) AS u "
            "FROM x WHERE x.id = 1",
            [(1, 10)],
        )
        self._assert_duckdb_equiv(
            "SELECT x.id, ("
            "SELECT y.v FROM y WHERE y.k = x.k GROUP BY y.v "
            "QUALIFY ROW_NUMBER() OVER (ORDER BY y.v) = 1"
            ") AS u FROM x",
            [(1, 0), (2, 0), (3, 5), (4, None)],
        )
        self._assert_duckdb_equiv(
            "SELECT x.id, (SELECT y.v FROM y WHERE y.id = x.id ORDER BY y.k) AS u FROM x",
            [(1, 10), (2, 0), (3, 5), (4, 20)],
        )
        self._assert_duckdb_equiv(
            "SELECT x.id, ("
            "SELECT DISTINCT ON (y.grp) y.v FROM y WHERE y.id = x.id ORDER BY y.grp, y.id"
            ") AS u FROM x",
            [(1, 10), (2, 0), (3, 5), (4, 20)],
        )


if __name__ == "__main__":
    unittest.main()
