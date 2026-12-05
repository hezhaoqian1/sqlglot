from __future__ import annotations

import sqlite3
import unittest

import duckdb

import sqlglot
from sqlglot import exp
from sqlglot.optimizer import optimize
from sqlglot.optimizer.eliminate_joins import eliminate_joins, join_condition
from sqlglot.optimizer.eliminate_subqueries import eliminate_subqueries
from sqlglot.optimizer.qualify import qualify


class TestOptElim1CteOrderAndJoins(unittest.TestCase):
    def setUp(self) -> None:
        self.con = duckdb.connect()
        self.con.execute("CREATE TABLE t AS SELECT 1 AS a, 10 AS b UNION ALL SELECT 2, 20")
        self.con.execute(
            "CREATE TABLE v AS SELECT 1 AS a, 100 AS b "
            "UNION ALL SELECT 2, 200 UNION ALL SELECT 3, 300"
        )
        self.con.execute("CREATE TABLE w AS SELECT 1 AS a, 1000 AS b UNION ALL SELECT 2, 2000")
        # Physical table named `b` with disjoint data to catch silent wrong-table reads if
        # an earlier CTE illegally forward-references a later CTE named `b`.
        self.con.execute("CREATE TABLE b AS SELECT 999 AS a")

        self.schema: dict[str, dict[str, str]] = {
            "t": {"a": "INT", "b": "INT"},
            "v": {"a": "INT", "b": "INT"},
            "w": {"a": "INT", "b": "INT"},
            "b": {"a": "INT"},
        }

        self.scon = sqlite3.connect(":memory:")
        self.scon.execute("CREATE TABLE t (a INT, b INT)")
        self.scon.executemany("INSERT INTO t VALUES (?, ?)", [(1, 10), (2, 20)])
        self.scon.execute("CREATE TABLE v (a INT, b INT)")
        self.scon.executemany("INSERT INTO v VALUES (?, ?)", [(1, 100), (2, 200), (3, 300)])
        self.scon.execute("CREATE TABLE w (a INT, b INT)")
        self.scon.executemany("INSERT INTO w VALUES (?, ?)", [(1, 1000), (2, 2000)])
        self.scon.execute("CREATE TABLE b (a INT)")
        self.scon.execute("INSERT INTO b VALUES (999)")

    def tearDown(self) -> None:
        self.con.close()
        self.scon.close()

    def _assert_duckdb_equiv(
        self, sql: str, *, schema: dict[str, dict[str, str]] | None = None
    ) -> str:
        use_schema = self.schema if schema is None else schema
        orig_rows = sorted(self.con.execute(sql).fetchall(), key=str)
        opt_sql = optimize(
            sqlglot.parse_one(sql, read="duckdb"), schema=use_schema, dialect="duckdb"
        ).sql("duckdb")
        opt_rows = sorted(self.con.execute(opt_sql).fetchall(), key=str)
        self.assertEqual(opt_rows, orig_rows, f"orig={sql}\nopt={opt_sql}")
        return opt_sql

    def _assert_sqlite_equiv(self, sql: str) -> str:
        orig_rows = sorted(self.scon.execute(sql).fetchall(), key=str)
        opt_sql = optimize(
            sqlglot.parse_one(sql, read="sqlite"), schema=self.schema, dialect="sqlite"
        ).sql("sqlite")
        opt_rows = sorted(self.scon.execute(opt_sql).fetchall(), key=str)
        self.assertEqual(opt_rows, orig_rows, f"orig={sql}\nopt={opt_sql}")
        return opt_sql

    def test_item1_no_forward_cte_dedup_live_duckdb_and_sqlite(self) -> None:
        # Previously: sub inside earlier CTE `a` was deduplicated against later CTE `b`,
        # producing illegal forward reference `WITH a AS (... FROM b ...), b AS (...)`
        # (silent wrong result when physical table `b` exists, Catalog Error otherwise).
        sql_derived = (
            "WITH "
            "  a AS ("
            "    SELECT sub.a, COUNT(*) AS cnt "
            "    FROM (SELECT t.a FROM t GROUP BY t.a) AS sub "
            "    GROUP BY sub.a"
            "  ), "
            "  b AS (SELECT t.a FROM t GROUP BY t.a) "
            "SELECT a.a, a.cnt, b.a AS ba FROM a JOIN b ON a.a = b.a"
        )
        opt_duck = self._assert_duckdb_equiv(sql_derived)
        self.assertNotIn('FROM "b" AS "sub"', opt_duck)
        self._assert_sqlite_equiv(sql_derived)

        # Also test in a fresh DuckDB connection WITHOUT physical table `b` (previously Catalog Error)
        con_no_b = duckdb.connect()
        try:
            con_no_b.execute("CREATE TABLE t AS SELECT 1 AS a, 10 AS b UNION ALL SELECT 2, 20")
            orig = sorted(con_no_b.execute(sql_derived).fetchall())
            opt_no_b = optimize(
                sqlglot.parse_one(sql_derived, read="duckdb"),
                schema={"t": {"a": "INT", "b": "INT"}},
                dialect="duckdb",
            ).sql("duckdb")
            self.assertEqual(sorted(con_no_b.execute(opt_no_b).fetchall()), orig)
        finally:
            con_no_b.close()

        # Nested CTE inside earlier CTE `a` matching later root CTE `b`
        sql_nested_cte = (
            "WITH "
            "  a AS ("
            "    WITH inner_c AS (SELECT t.a FROM t GROUP BY t.a) "
            "    SELECT inner_c.a, COUNT(*) AS cnt FROM inner_c GROUP BY inner_c.a"
            "  ), "
            "  b AS (SELECT t.a FROM t GROUP BY t.a) "
            "SELECT a.a, a.cnt, b.a AS ba FROM a JOIN b ON a.a = b.a"
        )
        self._assert_duckdb_equiv(sql_nested_cte)
        self._assert_sqlite_equiv(sql_nested_cte)

        # Sibling derived tables inside `a` still deduplicate against each other without forward-ref to `b`
        sql_siblings = (
            "WITH "
            "  a AS ("
            "    SELECT s1.a "
            "    FROM (SELECT t.a FROM t GROUP BY t.a) AS s1 "
            "    JOIN (SELECT t.a FROM t GROUP BY t.a) AS s2 ON s1.a = s2.a"
            "  ), "
            "  b AS (SELECT t.a FROM t GROUP BY t.a) "
            "SELECT a.a, b.a AS ba FROM a JOIN b ON a.a = b.a"
        )
        opt_sib = self._assert_duckdb_equiv(sql_siblings)
        self.assertNotIn('FROM "b" AS "s1"', opt_sib)
        self.assertIn('JOIN "s1" AS "s2"', opt_sib)

        # Positive controls: LATER CTE `b` and root query STILL deduplicate against EARLIER CTE `a`
        sql_later_dedup = (
            "WITH "
            "  a AS (SELECT t.a FROM t GROUP BY t.a), "
            "  b AS ("
            "    SELECT sub.a, COUNT(*) AS cnt "
            "    FROM (SELECT t.a FROM t GROUP BY t.a) AS sub "
            "    GROUP BY sub.a"
            "  ) "
            "SELECT a.a, b.cnt FROM a JOIN b ON a.a = b.a"
        )
        opt_later = self._assert_duckdb_equiv(sql_later_dedup)
        self.assertIn('FROM "a" AS "sub"', opt_later)

        sql_root_dedup = (
            "WITH a AS (SELECT t.a FROM t GROUP BY t.a) "
            "SELECT sub.a, a.a AS aa "
            "FROM (SELECT t.a FROM t GROUP BY t.a) AS sub "
            "JOIN a ON sub.a = a.a"
        )
        opt_root = self._assert_duckdb_equiv(sql_root_dedup)
        self.assertIn('FROM "a" AS "sub"', opt_root)

    def test_item2_eliminate_joins_table_column_and_nondeterministic_on(self) -> None:
        # Previously: join_condition ignored exp.TableColumn (`d['a']`), misclassifying it as an
        # independent source_key and deleting the row-multiplying LEFT JOIN (6 rows -> 2 rows).
        sql_tc = (
            "SELECT t.a FROM t "
            "LEFT JOIN (SELECT DISTINCT v.a AS a FROM v) AS d "
            "ON d.a = CAST(d['a'] AS INT)"
        )
        opt_tc = self._assert_duckdb_equiv(sql_tc)
        self.assertIn("LEFT JOIN", opt_tc)

        # Reversed operand order: TableColumn on LHS, Column on RHS
        sql_tc_rev = (
            "SELECT t.a FROM t "
            "LEFT JOIN (SELECT DISTINCT v.a AS a FROM v) AS d "
            "ON CAST(d['a'] AS INT) = d.a"
        )
        opt_tc_rev = self._assert_duckdb_equiv(sql_tc_rev)
        self.assertIn("LEFT JOIN", opt_tc_rev)

        # DNF OR condition with TableColumn
        sql_tc_dnf = (
            "SELECT t.a FROM t "
            "LEFT JOIN (SELECT DISTINCT v.a AS a FROM v) AS d "
            "ON (d.a = CAST(d['a'] AS INT) AND t.a = 1) "
            "OR (d.a = CAST(d['a'] AS INT) AND t.a = 2)"
        )
        opt_tc_dnf = self._assert_duckdb_equiv(sql_tc_dnf)
        self.assertIn("LEFT JOIN", opt_tc_dnf)

        # TableColumn inside a subquery in ON
        sql_tc_subq = (
            "SELECT t.a FROM t "
            "LEFT JOIN (SELECT DISTINCT v.a AS a FROM v) AS d "
            "ON d.a = (SELECT w.a FROM w WHERE CAST(d AS TEXT) != '' LIMIT 1)"
        )
        opt_tc_subq = self._assert_duckdb_equiv(sql_tc_subq)
        self.assertIn("LEFT JOIN", opt_tc_subq)

        # Direct unit check of join_condition & standalone eliminate_joins with TableColumn
        qualified_tc = qualify(
            sqlglot.parse_one(
                "SELECT t.a FROM t LEFT JOIN (SELECT DISTINCT v.a AS a FROM v) AS d ON d.a = d['a']",
                read="duckdb",
            ),
            schema=self.schema,
            dialect="duckdb",
        )
        join_node = qualified_tc.find(exp.Join)
        assert join_node is not None
        source_keys, join_keys, _ = join_condition(join_node)
        self.assertEqual(source_keys, [])
        self.assertEqual(join_keys, [])
        self.assertIn("LEFT JOIN", eliminate_joins(qualified_tc).sql("duckdb"))

        # Nondeterministic source_key (RANDOM / UUID / subquery RANDOM / TABLESAMPLE) must NOT eliminate LEFT JOIN
        for sql_nd in (
            "SELECT t.a FROM t LEFT JOIN (SELECT DISTINCT v.a AS a FROM v) AS d "
            "ON d.a = CAST(FLOOR(RANDOM() * 2) + 1 AS INT)",
            "SELECT t.a FROM t LEFT JOIN (SELECT DISTINCT v.a AS a FROM v) AS d "
            "ON CAST(FLOOR(RANDOM() * 2) + 1 AS INT) = d.a",
            "SELECT t.a FROM t LEFT JOIN (SELECT DISTINCT v.a AS a FROM v) AS d "
            "ON d.a = (SELECT w.a FROM w ORDER BY RANDOM() LIMIT 1)",
            "SELECT t.a FROM t LEFT JOIN (SELECT DISTINCT CAST(v.a AS TEXT) AS a FROM v) AS d "
            "ON d.a = CAST(UUID() AS TEXT)",
        ):
            opt_nd = optimize(
                sqlglot.parse_one(sql_nd, read="duckdb"), schema=self.schema, dialect="duckdb"
            ).sql("duckdb")
            self.assertIn("LEFT JOIN", opt_nd, sql_nd)
            self.con.execute(opt_nd).fetchall()

        # Positive control: deterministic LEFT JOIN on distinct derived table is STILL eliminated
        sql_pos = "SELECT t.a FROM t LEFT JOIN (SELECT DISTINCT v.a AS a FROM v) AS d ON d.a = t.a"
        opt_pos = self._assert_duckdb_equiv(sql_pos)
        self.assertNotIn("LEFT JOIN", opt_pos)

    def test_item3_fromless_order_by_subquery_not_hoisted_live_duckdb_and_sqlite(self) -> None:
        # Counterexamples: derived table and CTE inside FROM-less query's ORDER BY referencing alias `x`
        sql_der = (
            "SELECT 1 AS x "
            "ORDER BY (SELECT d.val FROM (SELECT -x + v.b AS val FROM v LIMIT 1) AS d)"
        )
        self._assert_duckdb_equiv(sql_der)
        self._assert_sqlite_equiv(sql_der)

        sql_cte = (
            "SELECT 1 AS x "
            "ORDER BY (WITH c AS (SELECT -x + v.b AS val FROM v LIMIT 1) SELECT c.val FROM c)"
        )
        self._assert_duckdb_equiv(sql_cte)
        self._assert_sqlite_equiv(sql_cte)

        # Nested, wrapper-ORDER-BY, CTE-hosted, multi-level, and chained-CTE variants
        for sql in (
            "SELECT q.x FROM ("
            "  SELECT 1 AS x "
            "  ORDER BY (SELECT d.val FROM (SELECT -x + v.b AS val FROM v LIMIT 1) AS d)"
            ") AS q",
            "SELECT q.x FROM ("
            "  (SELECT 1 AS x) "
            "  ORDER BY (SELECT d.val FROM (SELECT -x + v.b AS val FROM v LIMIT 1) AS d)"
            ") AS q",
            "(SELECT 1 AS x) "
            "ORDER BY (SELECT d.val FROM (SELECT -x + v.b AS val FROM v LIMIT 1) AS d)",
            "WITH q AS ("
            "  SELECT 1 AS x "
            "  ORDER BY (SELECT d.val FROM (SELECT -x + v.b AS val FROM v LIMIT 1) AS d)"
            ") SELECT q.x FROM q",
            "SELECT 1 AS x "
            "ORDER BY (SELECT d.val FROM (SELECT v.b AS val FROM v ORDER BY -x LIMIT 1) AS d)",
            "SELECT 1 AS x "
            "ORDER BY ("
            "  SELECT d.val FROM (SELECT (SELECT -x + w.b FROM w LIMIT 1) AS val FROM v LIMIT 1) AS d"
            ")",
            "SELECT 1 AS x "
            "ORDER BY ("
            "  SELECT d.val FROM ("
            "    SELECT d2.val FROM (SELECT -x + v.b AS val FROM v LIMIT 1) AS d2"
            "  ) AS d"
            ")",
            "SELECT 1 AS x "
            "ORDER BY ("
            "  WITH c1 AS (SELECT -x + v.b AS val FROM v LIMIT 1), "
            "       c2 AS (SELECT c1.val FROM c1) "
            "  SELECT c2.val FROM c2"
            ")",
        ):
            self._assert_duckdb_equiv(sql)

        # Positive controls: independent derived tables in FROM-less ORDER BY STILL hoist cleanly
        es_qualified = eliminate_subqueries(
            sqlglot.parse_one(
                "SELECT 1 AS x ORDER BY (SELECT d.val FROM (SELECT v.b AS val FROM v LIMIT 1) AS d)",
                read="duckdb",
            )
        ).sql("duckdb")
        self.assertTrue(es_qualified.startswith("WITH d AS"), es_qualified)

        es_non_matching = eliminate_subqueries(
            sqlglot.parse_one(
                "SELECT 1 AS x ORDER BY (SELECT d.val FROM (SELECT b AS val FROM v LIMIT 1) AS d)",
                read="duckdb",
            )
        ).sql("duckdb")
        self.assertTrue(es_non_matching.startswith("WITH d AS"), es_non_matching)

    def test_item3_fromless_other_clauses_select_alias_not_hoisted_live_duckdb_and_sqlite(
        self,
    ) -> None:
        # HAVING referencing outer SELECT alias `x`: live DuckDB + live SQLite
        sql_having = (
            "SELECT 1 AS x GROUP BY x "
            "HAVING (SELECT d.val FROM (SELECT -x + v.b AS val FROM v LIMIT 1) AS d) > 0"
        )
        es_having_duck = eliminate_subqueries(sqlglot.parse_one(sql_having, read="duckdb")).sql(
            "duckdb"
        )
        self.assertFalse(es_having_duck.startswith("WITH "), es_having_duck)
        self.assertEqual(
            self.con.execute(es_having_duck).fetchall(),
            self.con.execute(sql_having).fetchall(),
        )

        es_having_sqlite = eliminate_subqueries(sqlglot.parse_one(sql_having, read="sqlite")).sql(
            "sqlite"
        )
        self.assertFalse(es_having_sqlite.startswith("WITH "), es_having_sqlite)
        self.assertEqual(
            self.scon.execute(es_having_sqlite).fetchall(),
            self.scon.execute(sql_having).fetchall(),
        )

        # Lateral SELECT, WHERE, QUALIFY, and DISTINCT ON referencing FROM-less SELECT alias `x`
        for sql in (
            "SELECT 1 AS x, (SELECT d.val FROM (SELECT -x + v.b AS val FROM v LIMIT 1) AS d) AS y",
            "SELECT 1 AS x "
            "WHERE (SELECT d.val FROM (SELECT -x + v.b AS val FROM v LIMIT 1) AS d) > 0",
            "SELECT 1 AS x, ROW_NUMBER() OVER () AS rn "
            "QUALIFY (SELECT d.val FROM (SELECT -x + v.b AS val FROM v LIMIT 1) AS d) > 0",
            "SELECT DISTINCT ON ("
            "  (SELECT d.val FROM (SELECT -x + v.b AS val FROM v LIMIT 1) AS d)"
            ") 1 AS x",
        ):
            es_sql = eliminate_subqueries(sqlglot.parse_one(sql, read="duckdb")).sql("duckdb")
            self.assertFalse(es_sql.startswith("WITH "), f"hoisted: {es_sql}")
            self.assertEqual(
                self.con.execute(es_sql).fetchall(),
                self.con.execute(sql).fetchall(),
                f"orig={sql}\nes={es_sql}",
            )

        # Positive controls: HAVING and SELECT with qualified `v.b` still hoist cleanly
        for sql_pos in (
            "SELECT 1 AS x GROUP BY x "
            "HAVING (SELECT d.val FROM (SELECT v.b AS val FROM v LIMIT 1) AS d) > 0",
            "SELECT 1 AS x, (SELECT d.val FROM (SELECT v.b AS val FROM v LIMIT 1) AS d) AS y",
        ):
            es_pos = eliminate_subqueries(sqlglot.parse_one(sql_pos, read="duckdb")).sql("duckdb")
            self.assertTrue(es_pos.startswith("WITH d AS"), es_pos)
            self.assertEqual(
                self.con.execute(es_pos).fetchall(),
                self.con.execute(sql_pos).fetchall(),
            )


if __name__ == "__main__":
    unittest.main()
