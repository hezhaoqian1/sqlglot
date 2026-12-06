import sqlite3
import unittest

import duckdb

import sqlglot
from sqlglot import exp, parse_one
from sqlglot.errors import ParseError
from sqlglot.optimizer.eliminate_subqueries import eliminate_subqueries
from sqlglot.optimizer.pushdown_predicates import pushdown_predicates


class TestAuditFix4OptimizerAndParser(unittest.TestCase):
    def setUp(self) -> None:
        self.dcon = duckdb.connect()
        self.scon = sqlite3.connect(":memory:")

    def tearDown(self) -> None:
        self.dcon.close()
        self.scon.close()

    def test_bug2_eliminate_subqueries_case_insensitive_recursive_cte_live_duckdb_and_sqlite(
        self,
    ) -> None:
        # 2a: Inner WITH RECURSIVE `a` referenced as uppercase `A` inside derived table `d1`
        # must NOT be hoisted past the inner recursive CTE to read the outer CTE `a`.
        sql_2a = """
        WITH a AS (SELECT 1 AS x)
        SELECT outer_sub.x
        FROM (
            WITH RECURSIVE a AS (
                SELECT 2 AS x
                UNION ALL
                SELECT x + 1 FROM a WHERE x < 3
            )
            SELECT d1.x FROM (SELECT x FROM A) AS d1
        ) AS outer_sub
        """
        opt_2a = eliminate_subqueries(parse_one(sql_2a)).sql()
        orig_duck = self.dcon.execute(sql_2a).fetchall()
        opt_duck = self.dcon.execute(opt_2a).fetchall()
        self.assertEqual(orig_duck, [(2,), (3,)])
        self.assertEqual(opt_duck, orig_duck)

        orig_sqlite = self.scon.execute(sql_2a).fetchall()
        opt_sqlite = self.scon.execute(opt_2a).fetchall()
        self.assertEqual(orig_sqlite, [(2,), (3,)])
        self.assertEqual(opt_sqlite, orig_sqlite)

        # 2b: Derived table referencing enclosing recursive CTE with different casing (`R` vs `r`)
        # must NOT be hoisted before the recursive CTE (crashes with missing table `R`).
        sql_2b = """
        WITH RECURSIVE r AS (
            SELECT 1 AS n
            UNION ALL
            SELECT d.n + 1 FROM (SELECT n FROM R WHERE n < 3) AS d
        )
        SELECT * FROM r
        """
        opt_2b_tree = eliminate_subqueries(parse_one(sql_2b))
        opt_2b = opt_2b_tree.sql()
        self.assertEqual([cte.alias for cte in opt_2b_tree.find_all(exp.CTE)], ["r"])
        orig_2b_duck = self.dcon.execute(sql_2b).fetchall()
        opt_2b_duck = self.dcon.execute(opt_2b).fetchall()
        self.assertEqual(orig_2b_duck, [(1,), (2,), (3,)])
        self.assertEqual(opt_2b_duck, orig_2b_duck)

        # 2c: Nested ClickHouse scalar CTE (`WITH (SELECT 1) AS x`) must NOT lose `scalar=True`
        # during hoisting.
        sql_2c = "SELECT * FROM (WITH (SELECT 1) AS x SELECT x) AS d"
        opt_2c_tree = eliminate_subqueries(parse_one(sql_2c, read="clickhouse"))
        scalar_ctes = [cte for cte in opt_2c_tree.find_all(exp.CTE) if cte.args.get("scalar")]
        self.assertEqual(len(scalar_ctes), 1)
        self.assertIn("WITH (SELECT 1) AS x", opt_2c_tree.sql("clickhouse"))

        # 2d: MATERIALIZED / NOT MATERIALIZED CTEs must NOT be deduplicated against CTEs with
        # differing materialization hints.
        sql_2d_mat = (
            "WITH c AS (SELECT 1 AS x) "
            "SELECT * FROM (WITH c2 AS MATERIALIZED (SELECT 1 AS x) SELECT x FROM c2) AS d"
        )
        opt_2d_mat = eliminate_subqueries(parse_one(sql_2d_mat, read="postgres")).sql("postgres")
        self.assertIn("AS MATERIALIZED", opt_2d_mat)

        sql_2d_not_mat = (
            "WITH c AS MATERIALIZED (SELECT 1 AS x) "
            "SELECT * FROM (WITH c2 AS NOT MATERIALIZED (SELECT 1 AS x) SELECT x FROM c2) AS d"
        )
        opt_2d_not_mat = eliminate_subqueries(parse_one(sql_2d_not_mat, read="postgres")).sql(
            "postgres"
        )
        self.assertIn("AS NOT MATERIALIZED", opt_2d_not_mat)

        # Positive control: two plain non-materialized identical CTEs still deduplicate.
        sql_pos = (
            "WITH c AS (SELECT 1 AS x) "
            "SELECT * FROM (WITH c2 AS (SELECT 1 AS x) SELECT x FROM c2) AS d"
        )
        opt_pos = eliminate_subqueries(parse_one(sql_pos, read="postgres"))
        self.assertEqual(len(list(opt_pos.find_all(exp.CTE))), 2)

    def test_bug3_pushdown_predicates_derived_table_unqualified_correlation_live_duckdb(
        self,
    ) -> None:
        self.dcon.execute("CREATE TABLE a(id INT); INSERT INTO a VALUES (1), (2);")
        self.dcon.execute("CREATE TABLE b(id INT, x INT); INSERT INTO b VALUES (1, 10), (2, 1);")
        self.dcon.execute(
            "CREATE TABLE c(id INT, c_only INT); INSERT INTO c VALUES (1, 100), (2, 200);"
        )
        self.dcon.execute("CREATE TABLE u(k INT, v INT); INSERT INTO u VALUES (100, 5), (200, 5);")
        self.dcon.execute("CREATE TABLE w(v INT); INSERT INTO w VALUES (4);")

        # Unqualified outer-correlated column `c_only` inside a derived table inside a scalar
        # subquery MUST block pushing the predicate into `JOIN b` (before `JOIN c`).
        sql_bug = """
        SELECT a.id, b.x, c.c_only
        FROM a
        JOIN b ON a.id = b.id
        JOIN c ON b.id = c.id
        WHERE b.x > (SELECT d.v FROM (SELECT MAX(u.v) AS v FROM u WHERE u.k = c_only) AS d)
        """
        opt_tree = pushdown_predicates(parse_one(sql_bug, read="duckdb"), dialect="duckdb")
        opt_sql = opt_tree.sql("duckdb")
        joins = list(opt_tree.find_all(exp.Join))
        self.assertEqual(len(joins), 2)
        self.assertIsNone(joins[0].args["on"].find(exp.Subquery))

        orig_rows = self.dcon.execute(sql_bug).fetchall()
        opt_rows = self.dcon.execute(opt_sql).fetchall()
        self.assertEqual(orig_rows, [(1, 10, 100)])
        self.assertEqual(opt_rows, orig_rows)

        # Positive control 1: fully-qualified uncorrelated derived table inside scalar subquery
        # still pushes into `JOIN b`.
        sql_uncorr = """
        SELECT a.id, b.x, c.c_only
        FROM a
        JOIN b ON a.id = b.id
        JOIN c ON b.id = c.id
        WHERE b.x > (SELECT d.v FROM (SELECT MAX(u.v) AS v FROM u) AS d)
        """
        opt_uncorr_tree = pushdown_predicates(
            parse_one(sql_uncorr, read="duckdb"), dialect="duckdb"
        )
        joins_uncorr = list(opt_uncorr_tree.find_all(exp.Join))
        self.assertIsNotNone(joins_uncorr[0].args["on"].find(exp.Subquery))
        self.assertEqual(
            self.dcon.execute(opt_uncorr_tree.sql("duckdb")).fetchall(),
            self.dcon.execute(sql_uncorr).fetchall(),
        )

        # Positive control 2: qualified reference to preceding lateral sibling `u` inside the
        # subquery's own derived table is local to the subquery (not external).
        sql_lateral_local = """
        SELECT a.id, b.x, c.c_only
        FROM a
        JOIN b ON a.id = b.id
        JOIN c ON b.id = c.id
        WHERE b.x > (
            SELECT MAX(d.v)
            FROM u
            JOIN (SELECT MAX(u.v + w.v) AS v FROM w) AS d ON TRUE
        )
        """
        opt_lat_tree = pushdown_predicates(
            parse_one(sql_lateral_local, read="duckdb"), dialect="duckdb"
        )
        joins_lat = list(opt_lat_tree.find_all(exp.Join))
        self.assertIsNotNone(joins_lat[0].args["on"].find(exp.Subquery))
        self.assertEqual(
            self.dcon.execute(opt_lat_tree.sql("duckdb")).fetchall(),
            self.dcon.execute(sql_lateral_local).fetchall(),
        )

    def test_bug4_parser_column_dot_comments_preserved(self) -> None:
        cases = [
            ("SELECT t /* c0 */\n/* c1 */ . a FROM t", ["c0", "c1"]),
            ("SELECT d /* c0 */\n/* c1 */ . t . a FROM d.t", ["c0", "c1"]),
            (
                "SELECT c /* c0 */\n/* c1 */ . d /* c2 */\n/* c3 */ . t . a FROM c.d.t",
                ["c0", "c1", "c2", "c3"],
            ),
            ("SELECT t /* c0 */\n/* c1 */ . f() FROM t", ["c0", "c1"]),
            ("SELECT t /* c0 */\n/* c1 */ . f() OVER () FROM t", ["c0", "c1"]),
            ("SELECT a.t /* c0 */\n/* c1 */ . f() OVER () FROM t", ["c0", "c1"]),
        ]
        for sql, expected_tokens in cases:
            with self.subTest(sql=sql):
                fast_sql = parse_one(sql).sql()
                slow_sql = parse_one(sql, max_nodes=100).sql()
                for marker in expected_tokens:
                    self.assertEqual(fast_sql.count(marker), 1)
                    self.assertEqual(slow_sql.count(marker), 1)
                self.assertEqual(fast_sql, slow_sql)

    def test_bug5_parser_max_nodes_enforced_for_simple_columns(self) -> None:
        for sql in (
            "SELECT c1, c2, c3, c4, c5, c6, c7, c8, c9, c10 FROM t",
            "SELECT t.c1, t.c2, t.c3, t.c4, t.c5, t.c6 FROM t",
            "SELECT d.t.c1, d.t.c2, d.t.c3, d.t.c4, d.t.c5, d.t.c6 FROM d.t",
        ):
            with self.subTest(sql=sql):
                with self.assertRaises(ParseError) as ctx:
                    sqlglot.parse_one(sql, max_nodes=5)
                self.assertIn("Maximum number of AST nodes (5) exceeded", str(ctx.exception))

        # Positive control: parsing within max_nodes still succeeds.
        self.assertEqual(
            sqlglot.parse_one("SELECT c1, t.c2 FROM t", max_nodes=20).sql(),
            "SELECT c1, t.c2 FROM t",
        )


if __name__ == "__main__":
    unittest.main()
