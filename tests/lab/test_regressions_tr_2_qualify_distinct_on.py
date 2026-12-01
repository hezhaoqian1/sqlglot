from __future__ import annotations

import sqlite3
import unittest

import duckdb

import sqlglot
from sqlglot import exp, transforms


class TestRegressionsTR2QualifyDistinctOn(unittest.TestCase):
    def setUp(self) -> None:
        self.duck = duckdb.connect()
        self.sqlite = sqlite3.connect(":memory:")

    def tearDown(self) -> None:
        self.duck.close()
        self.sqlite.close()

    def _exec_both(self, ddl_and_dml: str) -> None:
        self.duck.execute(ddl_and_dml)
        self.sqlite.executescript(ddl_and_dml)

    def _assert_duck_sqlite_parity(self, query: str, read: str = "duckdb") -> str:
        expected = self.duck.execute(query).fetchall()
        sqlite_sql = sqlglot.transpile(query, read=read, write="sqlite")[0]
        actual = self.sqlite.execute(sqlite_sql).fetchall()
        self.assertEqual(actual, expected, f"SQL mismatch for {query!r} -> {sqlite_sql!r}")
        return sqlite_sql

    def test_1_eliminate_qualify_literals_table_star_and_duplicate_aliases(self) -> None:
        self._exec_both(
            """
            CREATE TABLE t (a INT, b INT);
            INSERT INTO t VALUES (1, 10), (2, 20), (3, 30);
            CREATE TABLE t1 (id INT, a INT);
            CREATE TABLE t2 (id INT, a INT);
            INSERT INTO t1 VALUES (1, 100), (2, 200);
            INSERT INTO t2 VALUES (1, 5), (2, 15);
            """
        )

        # String literal '1 + 2' was previously parsed as SQL expression 1 + 2 -> 3
        self._assert_duck_sqlite_parity(
            "SELECT '1 + 2', a FROM t QUALIFY ROW_NUMBER() OVER (ORDER BY a) = 1"
        )
        # String literal 'a, b' previously raised ParseError; NULL/int also aliased safely
        self._assert_duck_sqlite_parity(
            "SELECT 'a, b', 1, NULL, a FROM t QUALIFY ROW_NUMBER() OVER (ORDER BY a) = 1"
        )
        # Table-qualified star t.* must not become invalid `t.* AS _c`
        q_star = "SELECT t.* FROM t QUALIFY ROW_NUMBER() OVER (ORDER BY t.a) = 1"
        pg_star = sqlglot.transpile(q_star, read="duckdb", write="postgres")[0]
        self.assertNotIn("t.* AS", pg_star)
        self.assertEqual(
            pg_star,
            "SELECT * FROM (SELECT t.*, ROW_NUMBER() OVER (ORDER BY t.a) AS _w FROM t) AS _t WHERE _w = 1",
        )
        # Star combined with unaliased expression aliases inner expr without duplicating in outer
        pg_star_expr = sqlglot.transpile(
            "SELECT t.*, a + 1 FROM t QUALIFY ROW_NUMBER() OVER (ORDER BY a) = 1",
            read="duckdb",
            write="postgres",
        )[0]
        self.assertEqual(
            pg_star_expr,
            "SELECT * FROM (SELECT t.*, a + 1 AS _c, ROW_NUMBER() OVER (ORDER BY a) AS _w FROM t) AS _t WHERE _w = 1",
        )

        # Duplicate explicit / implicit / case-insensitive aliases must preserve distinct values
        for q in (
            "SELECT a, b AS a FROM t QUALIFY ROW_NUMBER() OVER (ORDER BY a) = 1",
            "SELECT a, b AS A FROM t QUALIFY ROW_NUMBER() OVER (ORDER BY a) = 1",
            "SELECT t1.a, t2.a FROM t1 JOIN t2 ON t1.id = t2.id QUALIFY ROW_NUMBER() OVER (ORDER BY t1.id) = 1",
        ):
            with self.subTest(q=q):
                self._assert_duck_sqlite_parity(q)

    def test_2_eliminate_qualify_scope_alias_precedence_agg_and_qualified_cols(self) -> None:
        self._exec_both(
            """
            CREATE TABLE s1 (id INT, score INT, a INT);
            CREATE TABLE s2 (id INT, score INT, a INT);
            INSERT INTO s1 VALUES (1, 100, 1), (2, 10, 2), (3, 50, 3);
            INSERT INTO s2 VALUES (1, 5, 9), (2, 50, 2), (3, 20, 7);
            CREATE TABLE grp (d INT, v INT);
            INSERT INTO grp VALUES (1, 4), (1, 8), (2, 3), (2, 2), (3, 20);
            CREATE TABLE sub_a (c1 INT, c2 INT, c3 INT);
            CREATE TABLE sub_b (c1 INT, c2 INT);
            INSERT INTO sub_a VALUES (10, 1, 2), (10, 1, 3), (1, 2, 2);
            INSERT INTO sub_b VALUES (5, 1), (10, 1);
            CREATE TABLE tw (a INT, _w INT);
            INSERT INTO tw VALUES (1, 0), (2, 1), (3, 1);
            CREATE TABLE tc (a INT, b INT, _c INT, _col INT);
            INSERT INTO tc VALUES (1, 10, 0, 100), (1, 30, 1, 50), (2, 20, 1, 80), (2, 5, 0, 90);
            """
        )

        # Qualified column t2.score must not be overwritten by alias `s1.score AS score`
        self._assert_duck_sqlite_parity(
            "SELECT s1.id, s1.score AS score, s2.score AS s2_score "
            "FROM s1 JOIN s2 ON s1.id = s2.id "
            "QUALIFY ROW_NUMBER() OVER (ORDER BY s2.score) = 1"
        )
        # Binary alias expansion inside unary/binary expression must parenthesize `(a + score) * -1`
        self._assert_duck_sqlite_parity(
            "SELECT id, a + score AS z FROM s1 QUALIFY ROW_NUMBER() OVER (ORDER BY z * -1) = 1"
        )
        # Subquery in QUALIFY must not leak inner columns into grouped outer query
        self._assert_duck_sqlite_parity(
            "SELECT c2, SUM(c3) OVER (PARTITION BY c2) AS r FROM sub_a "
            "WHERE c3 < 4 GROUP BY c2, c3 HAVING SUM(c1) > 3 "
            "QUALIFY r IN (SELECT MIN(c1) FROM sub_b GROUP BY c2 HAVING MIN(c1) > 3)"
        )
        # Alias expansion inside window must not rewrite columns inside child scalar subqueries
        pg_sub = sqlglot.transpile(
            "SELECT s1.id + 1 AS score FROM s1 "
            "QUALIFY ROW_NUMBER() OVER (ORDER BY (SELECT MIN(score) FROM s2)) = 1",
            read="duckdb",
            write="postgres",
        )[0]
        self.assertIn("(SELECT MIN(score) FROM s2)", pg_sub)
        # Non-window aggregate in QUALIFY must be projected into inner subquery
        self._assert_duck_sqlite_parity(
            "SELECT d FROM grp GROUP BY d "
            "QUALIFY ROW_NUMBER() OVER (ORDER BY SUM(v) DESC) <= 2 AND SUM(v) > 10"
        )
        # Qualified columns in QUALIFY predicate (including join name collision with selected col)
        self._assert_duck_sqlite_parity(
            "SELECT s1.a FROM s1 JOIN s2 ON s1.id = s2.id "
            "QUALIFY ROW_NUMBER() OVER (ORDER BY s1.id) <= 3 AND s2.a > 5"
        )
        # Table column literally named `_w` or `_c` must not be shadowed by synthetic aliases
        self._assert_duck_sqlite_parity(
            "SELECT a FROM tw QUALIFY _w = 1 AND ROW_NUMBER() OVER (ORDER BY a) <= 2"
        )
        self._assert_duck_sqlite_parity(
            "SELECT a + 1 FROM tc QUALIFY _c = 1 AND ROW_NUMBER() OVER (ORDER BY a, b) <= 2"
        )
        # Synthetic `_col` alias in DISTINCT ON must not shadow table column `_col` in outer ORDER BY
        self._assert_duck_sqlite_parity(
            "SELECT DISTINCT ON (_col) b + 1 FROM tc ORDER BY _col DESC LIMIT 1",
            read="postgres",
        )
        # SELECT DISTINCT + QUALIFY + ORDER BY qualified compound expression
        self._assert_duck_sqlite_parity(
            "SELECT DISTINCT s1.a FROM s1 QUALIFY ROW_NUMBER() OVER (ORDER BY s1.a) <= 2 "
            "ORDER BY s1.a + 1 DESC"
        )

    def test_3_eliminate_distinct_on_ordinals_aliases_literals_and_duplicates(self) -> None:
        self._exec_both(
            """
            CREATE TABLE d (a INT, b INT, v INT);
            INSERT INTO d VALUES (1, 10, 100), (1, 30, 50), (2, 20, 80), (2, 5, 90);
            """
        )

        # Positional ordinals in DISTINCT ON and ORDER BY must resolve before OVER (...)
        for q in (
            "SELECT DISTINCT ON (1) a, b FROM d ORDER BY 1, 2 DESC",
            "SELECT DISTINCT ON (a) a, b FROM d ORDER BY 1, 2 DESC",
            # Swapped aliases: ordinal 1 refers to `b` and must not double-expand via `a AS b`
            "SELECT DISTINCT ON (1) b AS a, a AS b FROM d ORDER BY 1, 2 DESC",
            # SELECT alias in DISTINCT ON
            "SELECT DISTINCT ON (k) a + b AS k, v FROM d ORDER BY k, v DESC",
            # Duplicate explicit aliases (exact & case-insensitive) with unambiguous table-qualified DISTINCT ON
            "SELECT DISTINCT ON (d.a) d.a, d.b AS a FROM d ORDER BY d.a, d.b DESC",
            "SELECT DISTINCT ON (d.a) d.a, d.b AS A FROM d ORDER BY d.a, d.b DESC",
            "SELECT DISTINCT ON (a) a AS x, b AS x FROM d ORDER BY a, b DESC",
            # Duplicate outer aliases + LIMIT: outer ORDER BY must qualify `_t.a` (not resolve to alias `a_2 AS a`)
            "SELECT DISTINCT ON (d.a) d.a, d.b AS a FROM d ORDER BY d.a, d.b DESC LIMIT 1",
            "SELECT DISTINCT ON (d.a) d.a, d.b AS a FROM d ORDER BY d.a DESC, d.b DESC LIMIT 1",
            # Swapped aliases in DISTINCT ON + ORDER BY + LIMIT must not flip outer ORDER BY
            "SELECT DISTINCT ON (a) b AS a, a AS b FROM d ORDER BY a, b DESC LIMIT 1",
            # Unaliased literals must get safe `_col` aliases (not `"1 + 2"`)
            "SELECT DISTINCT ON (a) '1 + 2', 1, a FROM d ORDER BY a, b DESC",
        ):
            with self.subTest(q=q):
                self._assert_duck_sqlite_parity(q, read="postgres")

        # Swapped aliases and duplicate outer aliases in QUALIFY + ORDER BY + LIMIT
        for q in (
            "SELECT b AS a, a AS b FROM d QUALIFY ROW_NUMBER() OVER (ORDER BY v) <= 2 ORDER BY a DESC LIMIT 1",
            "SELECT d.a, d.b AS a FROM d QUALIFY ROW_NUMBER() OVER (ORDER BY d.a, d.b) <= 2 ORDER BY d.a, d.b DESC LIMIT 1",
            "SELECT DISTINCT ON (d.a) d.a, d.b AS a FROM d QUALIFY ROW_NUMBER() OVER (PARTITION BY d.a ORDER BY d.b) <= 2 ORDER BY d.a, d.b DESC LIMIT 1",
        ):
            with self.subTest(q=q):
                self._assert_duck_sqlite_parity(q)

        # Verify BigQuery-safe alias naming for string literals in DISTINCT ON
        bq = sqlglot.transpile(
            "SELECT DISTINCT ON (a) '1 + 2', 1, a FROM d ORDER BY a",
            read="postgres",
            write="bigquery",
        )[0]
        self.assertNotIn("`1 + 2`", bq)
        self.assertIn("AS _col", bq)

        # Verify AST parent integrity: inner Alias's alias identifier must keep its own parent
        out_ast = transforms.eliminate_distinct_on(
            sqlglot.parse_one("SELECT DISTINCT ON (a) a AS x, b FROM d ORDER BY a, b DESC")
        )
        inner_subq = out_ast.find(exp.Subquery)
        self.assertIsNotNone(inner_subq)
        assert inner_subq is not None
        for inner_alias in inner_subq.this.selects:
            if isinstance(inner_alias, exp.Alias):
                self.assertIs(inner_alias.args["alias"].parent, inner_alias)

    def test_4_distinct_on_plus_qualify_and_with_cte_hoisting(self) -> None:
        self._exec_both(
            """
            CREATE TABLE dq (g INT, v INT);
            INSERT INTO dq VALUES (1, 10), (1, 20), (1, 30), (2, 5), (2, 15);
            """
        )

        # QUALIFY executes BEFORE DISTINCT ON across all target dialects (previously returned [])
        q_both = (
            "SELECT DISTINCT ON (g) g, v FROM dq "
            "QUALIFY ROW_NUMBER() OVER (PARTITION BY g ORDER BY v) > 1 "
            "ORDER BY g, v"
        )
        self._assert_duck_sqlite_parity(q_both)
        # Verify BigQuery/Snowflake/MySQL/Oracle/TSQL also eliminate QUALIFY before DISTINCT ON
        for target in ("mysql", "oracle", "tsql", "bigquery", "snowflake"):
            with self.subTest(target=target):
                out = sqlglot.transpile(q_both, read="duckdb", write=target)[0]
                self.assertNotIn("QUALIFY", out.upper())
                self.assertIn("_w > 1", out)
                self.assertIn("_row_number = 1", out)

        # Unselected qualified DISTINCT ON column + QUALIFY + LIMIT
        self._assert_duck_sqlite_parity(
            "SELECT DISTINCT ON (dq.g) dq.v FROM dq "
            "QUALIFY ROW_NUMBER() OVER (PARTITION BY dq.g ORDER BY dq.v) > 1 "
            "ORDER BY dq.g, dq.v DESC LIMIT 2"
        )

        # WITH CTE must be hoisted to outer query so outer WHERE can reference it (and valid in T-SQL/Oracle)
        q_cte_qualify = (
            "WITH cte AS (SELECT g, v FROM dq WHERE v >= 10) "
            "SELECT g, v FROM cte "
            "QUALIFY ROW_NUMBER() OVER (PARTITION BY g ORDER BY v DESC) = 1 "
            "AND g IN (SELECT g FROM cte)"
        )
        sqlite_cte = self._assert_duck_sqlite_parity(q_cte_qualify)
        self.assertTrue(sqlite_cte.startswith("WITH cte AS"))

        q_cte_both = (
            "WITH cte AS (SELECT g, v FROM dq) "
            "SELECT DISTINCT ON (cte.g) cte.g, cte.v FROM cte "
            "QUALIFY ROW_NUMBER() OVER (PARTITION BY cte.g ORDER BY cte.v) > 1 "
            "ORDER BY cte.g, cte.v DESC LIMIT 2"
        )
        sqlite_cte_both = self._assert_duck_sqlite_parity(q_cte_both)
        self.assertTrue(sqlite_cte_both.startswith("WITH cte AS"))

    def test_5_copy_false_non_mutation_and_malformed_ast_guards(self) -> None:
        for q, read in (
            ("SELECT a, b FROM t QUALIFY ROW_NUMBER() OVER (ORDER BY a) = 1", "duckdb"),
            ("SELECT DISTINCT ON (a) a, b FROM t ORDER BY a, b DESC LIMIT 1", "postgres"),
            (
                "SELECT DISTINCT ON (g) g, v FROM t QUALIFY ROW_NUMBER() OVER (ORDER BY v) > 1 ORDER BY g, v",
                "duckdb",
            ),
        ):
            with self.subTest(q=q):
                tree = sqlglot.parse_one(q, read=read)
                before = repr(tree)
                out1 = tree.sql("sqlite", copy=False)
                out2 = tree.sql("sqlite", copy=False)
                self.assertEqual(out2, out1)
                self.assertEqual(repr(tree), before)

        # Malformed empty Qualify / empty DISTINCT ON () must not crash
        empty_qualify = exp.select("a").from_("t")
        empty_qualify.set("qualify", exp.Qualify())
        self.assertIs(transforms.eliminate_qualify(empty_qualify), empty_qualify)

        empty_distinct_on = exp.select("a").from_("t")
        empty_distinct_on.set("distinct", exp.Distinct(on=exp.Tuple(expressions=[])))
        self.assertIs(transforms.eliminate_distinct_on(empty_distinct_on), empty_distinct_on)


if __name__ == "__main__":
    unittest.main()
