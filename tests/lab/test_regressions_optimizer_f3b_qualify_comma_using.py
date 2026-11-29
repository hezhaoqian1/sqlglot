import unittest

import duckdb

import sqlglot
from sqlglot.errors import OptimizeError
from sqlglot.optimizer import optimize
from sqlglot.optimizer.qualify import qualify


class TestF3bQualifyCommaUsingLiveDuckDB(unittest.TestCase):
    con: duckdb.DuckDBPyConnection

    SCHEMA = {
        "a": {"id": "INT", "x": "INT"},
        "b": {"id": "INT", "k": "INT", "y": "INT"},
        "b2": {"k": "INT", "y": "INT"},
        "c": {"id": "INT", "k": "INT", "x": "INT", "z": "INT"},
        "d": {"id": "INT", "w": "INT"},
        "d2": {"w": "INT"},
    }

    @classmethod
    def setUpClass(cls) -> None:
        cls.con = duckdb.connect()
        cls.con.execute("CREATE TABLE a (id INT, x INT); INSERT INTO a VALUES (1, 100), (2, 200);")
        cls.con.execute(
            "CREATE TABLE b (id INT, k INT, y INT);INSERT INTO b VALUES (1, 10, 10), (3, 30, 30);"
        )
        cls.con.execute("CREATE TABLE b2 (k INT, y INT); INSERT INTO b2 VALUES (10, 10), (30, 30);")
        cls.con.execute(
            "CREATE TABLE c (id INT, k INT, x INT, z INT);"
            "INSERT INTO c VALUES (1, 10, 999, 1000), (3, 30, 888, 3000);"
        )
        cls.con.execute("CREATE TABLE d (id INT, w INT); INSERT INTO d VALUES (1, 1), (3, 3);")
        cls.con.execute("CREATE TABLE d2 (w INT); INSERT INTO d2 VALUES (1), (2);")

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

        qual_sql = qualify(
            sqlglot.parse_one(sql, read="duckdb"), schema=self.SCHEMA, dialect="duckdb"
        ).sql("duckdb")
        qual_rows = sorted(self.con.execute(qual_sql).fetchall(), key=str)
        self.assertEqual(
            qual_rows,
            orig_rows,
            f"qualify() mismatch!\nORIG: {sql}\nQUAL: {qual_sql}",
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

    def test_comma_before_natural_and_using_joins_live_duckdb(self) -> None:
        # Before F3b, `FROM a, b NATURAL JOIN c` joined on `a.x = c.x` -> 0 rows instead of 4!
        self._assert_duckdb_equiv(
            "SELECT a.id, a.x, b.y, c.z FROM a, b NATURAL JOIN c",
            expected_rows=[
                (1, 100, 10, 1000),
                (1, 100, 30, 3000),
                (2, 200, 10, 1000),
                (2, 200, 30, 3000),
            ],
        )
        # Before F3b, `FROM a, b JOIN c USING (id)` joined `a.id = c.id` -> 2 wrong rows!
        self._assert_duckdb_equiv(
            "SELECT a.id AS aid, b.y, c.z FROM a, b JOIN c USING (id)",
            expected_rows=[
                (1, 10, 1000),
                (1, 30, 3000),
                (2, 10, 1000),
                (2, 30, 3000),
            ],
        )

    def test_multi_hop_and_chained_using_after_comma_live_duckdb(self) -> None:
        self._assert_duckdb_equiv(
            "SELECT a.id, b2.y, c.z, d.w FROM a, b2 JOIN c ON b2.k = c.k NATURAL JOIN d",
            expected_rows=[
                (1, 10, 1000, 1),
                (1, 30, 3000, 3),
                (2, 10, 1000, 1),
                (2, 30, 3000, 3),
            ],
        )
        self._assert_duckdb_equiv(
            "SELECT a.id, b2.y, c.z, d.w FROM a, b2 JOIN c ON b2.k = c.k JOIN d USING (id)",
            expected_rows=[
                (1, 10, 1000, 1),
                (1, 30, 3000, 3),
                (2, 10, 1000, 1),
                (2, 30, 3000, 3),
            ],
        )
        self._assert_duckdb_equiv(
            "SELECT a.id, b.y, c.z, d.w FROM a, b JOIN c USING (id) JOIN d USING (id)",
            expected_rows=[
                (1, 10, 1000, 1),
                (1, 30, 3000, 3),
                (2, 10, 1000, 1),
                (2, 30, 3000, 3),
            ],
        )

    def test_star_expansion_preserves_independent_comma_groups_live_duckdb(self) -> None:
        # Before F3b, `SELECT * FROM b JOIN c USING (id), a` dropped `a.id` (7 cols vs 8 cols)!
        self._assert_duckdb_equiv("SELECT * FROM b JOIN c USING (id), a")
        # Two independent comma-separated USING/NATURAL groups with overlapping key `id`.
        self._assert_duckdb_equiv("SELECT * FROM a JOIN d USING (id), b JOIN c USING (id)")
        self._assert_duckdb_equiv("SELECT * FROM a NATURAL JOIN d, b NATURAL JOIN c")
        self._assert_duckdb_equiv("SELECT * FROM a, b SEMI JOIN c USING (id)")
        self._assert_duckdb_equiv("SELECT * FROM a, (b JOIN c USING (id))")

    def test_resolver_comma_group_on_disambiguation_and_errors(self) -> None:
        # `x` exists in `a` and `c` (not `b`); inside `(b JOIN c ON x = c.x)`, `x` resolves to `c.x`.
        self._assert_duckdb_equiv(
            "SELECT a.id, b.y, c.z FROM a, b JOIN c ON x = c.x",
        )
        # `b2` lacks `id`; `USING (id)` must NOT silently bind to pre-comma table `a.id`.
        with self.assertRaises(OptimizeError):
            qualify(
                sqlglot.parse_one("SELECT a.id FROM a, b2 JOIN c USING (id)", read="duckdb"),
                schema=self.SCHEMA,
                dialect="duckdb",
            )
        # Ambiguous bare `id` across two independent comma-separated USING groups in ORDER BY.
        with self.assertRaises(OptimizeError):
            qualify(
                sqlglot.parse_one(
                    "SELECT a.x FROM a JOIN d USING (id), b JOIN c USING (id) ORDER BY id",
                    read="duckdb",
                ),
                schema=self.SCHEMA,
                dialect="duckdb",
            )

    def test_bare_using_column_visibility_in_join_on_live_duckdb(self) -> None:
        # `id` in `a JOIN d2 ON id = d2.w` must bind to `a.id`, NOT `COALESCE(b.id, c.id)`.
        self._assert_duckdb_equiv(
            "SELECT a.id, b.y, c.z, d2.w FROM b JOIN c USING (id), a JOIN d2 ON id = d2.w",
            expected_rows=[(1, 10, 1000, 1), (1, 30, 3000, 1), (2, 10, 1000, 2), (2, 30, 3000, 2)],
        )
        # Forward comma-separated USING must not produce forward table refs in earlier JOIN ON.
        self._assert_duckdb_equiv(
            "SELECT a.id, b.y, c.z, d2.w FROM a JOIN d2 ON id = d2.w, b JOIN c USING (id)",
            expected_rows=[(1, 10, 1000, 1), (1, 30, 3000, 1), (2, 10, 1000, 2), (2, 30, 3000, 2)],
        )
        # Forward same-group USING must not produce forward table refs in earlier JOIN ON.
        self._assert_duckdb_equiv(
            "SELECT a.id, d2.w FROM a JOIN d2 ON id = d2.w JOIN b USING (id)",
            expected_rows=[(1, 1)],
        )
        # Mid-chain USING: ON sees only already-joined `a` and `b`, never later `c`.
        self._assert_duckdb_equiv(
            "SELECT a.id, d2.w FROM a JOIN b USING (id) JOIN d2 ON id = d2.w JOIN c USING (id)",
            expected_rows=[(1, 1)],
        )
        # Multiple comma-separated USING groups: ON inside group 2 resolves to group 2's COALESCE.
        self._assert_duckdb_equiv(
            "SELECT a.x, d.w, b.y, c.z, d2.w "
            "FROM a JOIN d USING (id), b JOIN c USING (id) JOIN d2 ON id = d2.w",
            expected_rows=[(100, 1, 10, 1000, 1)],
        )
        # Ambiguity in group 2 (`a` and `d` both have `id`) must NOT be masked by group 1's USING.
        with self.assertRaises(OptimizeError):
            qualify(
                sqlglot.parse_one(
                    "SELECT a.x, b.y, c.z FROM b JOIN c USING (id), a JOIN d ON id = d.id",
                    read="duckdb",
                ),
                schema=self.SCHEMA,
                dialect="duckdb",
            )

    def test_cross_apply_and_outer_apply_not_treated_as_comma_join(self) -> None:
        # CROSS APPLY / OUTER APPLY preserve preceding table `a` in scope, so `x` is ambiguous
        # between `a.x` and `c.x` and must NOT silently resolve to `c.x = c.x`.
        for apply_kw in ("CROSS APPLY", "OUTER APPLY"):
            with self.subTest(apply_kw=apply_kw):
                sql = (
                    f"SELECT a.id, c.z FROM a {apply_kw} (SELECT a.id AS aid) AS s "
                    f"JOIN c ON x = c.x"
                )
                with self.assertRaises(OptimizeError):
                    qualify(
                        sqlglot.parse_one(sql, read="tsql"),
                        schema=self.SCHEMA,
                        dialect="tsql",
                    )


if __name__ == "__main__":
    unittest.main()
