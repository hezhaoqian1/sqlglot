import unittest

import duckdb

import sqlglot
from sqlglot.optimizer import optimize
from sqlglot.optimizer.merge_subqueries import merge_subqueries


class TestW33MergeSubqueriesJoinBoundariesLiveDuckDB(unittest.TestCase):
    con: duckdb.DuckDBPyConnection

    SCHEMA = {
        "a": {"id": "INT", "k": "INT", "tag": "INT"},
        "a_empty": {"id": "INT"},
        "b": {"id": "INT"},
        "c": {"id": "INT"},
        "d": {"id": "INT", "k": "INT", "v": "INT", "tag": "INT"},
    }

    @classmethod
    def setUpClass(cls) -> None:
        cls.con = duckdb.connect()
        cls.con.execute(
            "CREATE TABLE a (id INT, k INT, tag INT); INSERT INTO a VALUES (1, 1, 100);"
            "CREATE TABLE a_empty (id INT);"
            "CREATE TABLE b (id INT); INSERT INTO b VALUES (1);"
            "CREATE TABLE c (id INT); INSERT INTO c VALUES (1), (2);"
            "CREATE TABLE d (id INT, k INT, v INT, tag INT); "
            "INSERT INTO d VALUES (1, 1, 42, 200), (2, 2, 50, 200), (3, 3, 60, 200);"
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls.con.close()

    def _assert_optimize_equiv(self, sql: str, expected_rows: list[tuple[object, ...]]) -> str:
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

    def test_inner_comma_join_not_spliced_before_outer_explicit_joins_live_duckdb(self) -> None:
        # RIGHT JOIN and FULL JOIN after inner comma join lost 100% of rows when a_empty is empty.
        self._assert_optimize_equiv(
            "SELECT d.id, q.cid FROM ("
            "SELECT a_empty.id, c.id AS cid FROM a_empty, b RIGHT JOIN c ON b.id = c.id"
            ") AS q RIGHT JOIN d ON q.cid = d.id",
            [(1, None), (2, None), (3, None)],
        )
        self._assert_optimize_equiv(
            "SELECT d.id, q.cid FROM ("
            "SELECT a_empty.id, c.id AS cid FROM a_empty, b RIGHT JOIN c ON b.id = c.id"
            ") AS q FULL JOIN d ON q.cid = d.id",
            [(1, None), (2, None), (3, None)],
        )
        # CROSS JOIN followed by RIGHT JOIN in outer also binds tighter than inner comma join.
        self._assert_optimize_equiv(
            "SELECT d.id, q.cid FROM ("
            "SELECT a_empty.id, c.id AS cid FROM a_empty, b RIGHT JOIN c ON b.id = c.id"
            ") AS q CROSS JOIN (SELECT 1 AS one) AS k RIGHT JOIN d ON q.cid = d.id",
            [(1, None), (2, None), (3, None)],
        )
        # Inner comma join + outer INNER/LEFT JOIN must not splice into `a, b JOIN d ON a.id = d.id`
        # (invalid FROM-clause reference in PostgreSQL and MySQL).
        pg_opt = optimize(
            sqlglot.parse_one(
                "SELECT q.id, d.id FROM ("
                "SELECT a.id, c.id AS cid FROM a, b RIGHT JOIN c ON b.id = c.id"
                ") AS q LEFT JOIN d ON q.id = d.id",
                read="postgres",
            ),
            schema=self.SCHEMA,
            dialect="postgres",
        ).sql("postgres")
        self.assertIn('FROM "q" AS "q" LEFT JOIN', pg_opt)

        # Positive controls:
        # 1. Outer comma join IS associative with inner comma join and still merges.
        merged_comma = merge_subqueries(
            sqlglot.parse_one(
                "SELECT q.id, d.id FROM (SELECT a.id, c.id AS cid FROM a, b RIGHT JOIN c ON b.id = c.id) AS q, d",
                read="duckdb",
            )
        ).sql("duckdb")
        self.assertNotIn("AS q", merged_comma)
        # 2. Inner explicit join (no comma join) + outer RIGHT JOIN still merges.
        merged_explicit = merge_subqueries(
            sqlglot.parse_one(
                "SELECT d.id, q.bid FROM (SELECT a.id, b.id AS bid FROM a JOIN b ON a.id = b.id) AS q "
                "RIGHT JOIN d ON q.bid = d.id",
                read="duckdb",
            )
        ).sql("duckdb")
        self.assertNotIn("AS q", merged_explicit)

    def test_parenthesized_from_subquery_with_inner_joins_live_duckdb(self) -> None:
        # Splicing inner joins out of `FROM (q RIGHT JOIN d)` put inner joins after RIGHT JOIN d,
        # crashing DuckDB with `Referenced table "b"/"c" not found`.
        self._assert_optimize_equiv(
            "SELECT d.id, q.bid FROM ("
            "(SELECT a.id, b.id AS bid FROM a JOIN b ON a.id = b.id) AS q "
            "RIGHT JOIN d ON q.bid = d.id"
            ")",
            [(1, 1), (2, None), (3, None)],
        )
        self._assert_optimize_equiv(
            "SELECT d.id, q.cid FROM ("
            "(SELECT a_empty.id, c.id AS cid FROM a_empty, b RIGHT JOIN c ON b.id = c.id) AS q "
            "RIGHT JOIN d ON q.cid = d.id"
            ")",
            [(1, None), (2, None), (3, None)],
        )

    def test_unexpanded_natural_and_using_joins_block_merge_live_duckdb(self) -> None:
        cases = [
            # Aliased USING key on LHS and RHS
            ("SELECT q.k, d.v FROM (SELECT a.id AS k FROM a) AS q JOIN d USING (k)", [(1, 42)]),
            ("SELECT q.k, d.v FROM d JOIN (SELECT a.id AS k FROM a) AS q USING (k)", [(1, 42)]),
            # Aliased NATURAL JOIN key on LHS and RHS
            ("SELECT q.k, d.v FROM (SELECT a.id AS k FROM a) AS q NATURAL JOIN d", [(1, 42)]),
            ("SELECT q.k, d.v FROM d NATURAL JOIN (SELECT a.id AS k FROM a) AS q", [(1, 42)]),
            # Hidden column `tag` (a.tag=100 vs d.tag=200) must not leak into NATURAL JOIN
            ("SELECT q.k, d.v FROM (SELECT a.k FROM a) AS q NATURAL JOIN d", [(1, 42)]),
        ]
        for sql, expected in cases:
            with self.subTest(sql=sql):
                self.assertEqual(sorted(self.con.execute(sql).fetchall(), key=str), expected)
                merged = merge_subqueries(sqlglot.parse_one(sql, read="duckdb")).sql("duckdb")
                self.assertEqual(
                    sorted(self.con.execute(merged).fetchall(), key=str),
                    expected,
                    f"merge_subqueries() mismatch!\nORIG  : {sql}\nMERGED: {merged}",
                )


if __name__ == "__main__":
    unittest.main()
