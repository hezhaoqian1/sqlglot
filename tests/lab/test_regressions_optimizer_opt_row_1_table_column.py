from __future__ import annotations

import unittest

import duckdb

import sqlglot
from sqlglot import exp
from sqlglot.optimizer import optimize
from sqlglot.optimizer.helpers import enclosing_semi_join, external_table_column_names
from sqlglot.optimizer.merge_subqueries import merge_subqueries
from sqlglot.optimizer.qualify import qualify
from sqlglot.optimizer.scope import build_scope
from sqlglot.optimizer.unnest_subqueries import unnest_subqueries


class TestOptRow1TableColumn(unittest.TestCase):
    maxDiff = None

    SCHEMA: dict[str, dict[str, str]] = {
        "t": {"a": "INT", "b": "INT", "c": "INT"},
        "u": {"a": "INT", "x": "INT"},
        "v": {"a": "INT", "y": "INT"},
    }

    def setUp(self) -> None:
        self.con = duckdb.connect()
        self.con.execute(
            "CREATE TABLE t (a INT, b INT, c INT); INSERT INTO t VALUES (1, 10, 100), (2, 20, 200);"
        )
        self.con.execute(
            "CREATE TABLE u (a INT, x INT); INSERT INTO u VALUES (1, 100), (2, 200), (3, 300);"
        )
        self.con.execute(
            "CREATE TABLE v (a INT, y INT); INSERT INTO v VALUES (1, 1000), (2, 2000);"
        )

    def tearDown(self) -> None:
        self.con.close()

    def _assert_duckdb_equiv(self, sql: str) -> exp.Expr:
        expected = self.con.execute(sql).fetchall()
        optimized = optimize(
            sqlglot.parse_one(sql, read="duckdb"),
            schema=self.SCHEMA,
            dialect="duckdb",
        )
        actual = self.con.execute(optimized.sql("duckdb")).fetchall()
        self.assertEqual(
            actual,
            expected,
            f"DuckDB mismatch!\nORIG: {sql}\nOPT:  {optimized.sql('duckdb')}",
        )
        return optimized

    def test_direct_and_shadowed_table_column_duckdb(self) -> None:
        cases = [
            "SELECT to_json(sub) AS j FROM (SELECT a, b FROM t) AS sub ORDER BY sub.a",
            "WITH sub AS (SELECT a, b FROM t) SELECT to_json(sub) AS j FROM sub ORDER BY sub.a",
            "WITH sub AS (SELECT a, b FROM t) SELECT to_json(s) AS j FROM sub AS s ORDER BY s.a",
            "SELECT sub AS row_s FROM (SELECT a, b FROM t) AS sub ORDER BY sub.a",
            "SELECT to_json(t) AS j FROM (SELECT a FROM t) AS t ORDER BY t.a",
            (
                "WITH sub AS ("
                "SELECT a, b FROM t UNION ALL SELECT a, x FROM u WHERE a = 3"
                ") SELECT to_json(sub) AS j FROM sub ORDER BY sub.a"
            ),
            (
                "SELECT sub.a FROM (SELECT a, b FROM t) AS sub "
                "WHERE CAST(to_json(sub) AS VARCHAR) LIKE '%\"b\":20%' ORDER BY sub.a"
            ),
            (
                "SELECT sub.a FROM (SELECT a, b FROM t) AS sub "
                "ORDER BY CAST(to_json(sub) AS VARCHAR) DESC"
            ),
            (
                "SELECT to_json(sub) AS j, COUNT(*) AS cnt "
                "FROM (SELECT a, b FROM t) AS sub GROUP BY ALL ORDER BY j"
            ),
            (
                "SELECT t.a, sub.j FROM t "
                "JOIN (SELECT t.a, to_json(t) AS j FROM t) AS sub ON t.a = sub.a ORDER BY t.a"
            ),
            (
                "SELECT t.a, sub.row_u FROM t "
                "LEFT JOIN (SELECT u.a, u AS row_u FROM u WHERE u.a = 999) AS sub "
                "ON t.a = sub.a ORDER BY t.a"
            ),
        ]
        for sql in cases:
            with self.subTest(sql=sql):
                self._assert_duckdb_equiv(sql)

    def test_correlated_lateral_and_left_join_table_column_duckdb(self) -> None:
        cases = [
            (
                "SELECT sub.a, (SELECT to_json(sub)) AS j "
                "FROM (SELECT a, b FROM t) AS sub ORDER BY sub.a"
            ),
            (
                "SELECT sub.a, (SELECT (SELECT to_json(sub))) AS j "
                "FROM (SELECT a, b FROM t) AS sub ORDER BY sub.a"
            ),
            (
                "SELECT sub.a, d.j FROM (SELECT a, b FROM t) AS sub "
                "CROSS JOIN LATERAL (SELECT to_json(sub) AS j) AS d ORDER BY sub.a"
            ),
            (
                "SELECT sub.a, d1.j FROM (SELECT a, b FROM t) AS sub "
                "CROSS JOIN LATERAL ("
                "SELECT d2.j FROM u "
                "CROSS JOIN LATERAL (SELECT CAST(to_json(sub) AS VARCHAR) AS j) AS d2 LIMIT 1"
                ") AS d1 ORDER BY sub.a"
            ),
            (
                "SELECT x.j FROM (SELECT a, b FROM t) AS sub "
                "CROSS JOIN LATERAL UNNEST([to_json(sub)]) AS x(j) ORDER BY x.j"
            ),
            (
                "SELECT sub.a, ("
                "SELECT x.j FROM u "
                "CROSS JOIN LATERAL UNNEST([CAST(to_json(sub) AS VARCHAR)]) AS x(j) LIMIT 1"
                ") AS j FROM (SELECT a, b FROM t) AS sub ORDER BY sub.a"
            ),
            (
                "SELECT t.a, to_json(sub) AS j FROM t "
                "LEFT JOIN (SELECT a, MAX(x) AS mx FROM u GROUP BY a) AS sub "
                "ON t.a = sub.a ORDER BY t.a"
            ),
            (
                "SELECT t.a, (SELECT to_json(sub)) AS j FROM t "
                "LEFT JOIN (SELECT a, MAX(x) AS mx FROM u GROUP BY a) AS sub "
                "ON t.a = sub.a ORDER BY t.a"
            ),
            (
                "SELECT t.a, (SELECT (SELECT CAST(to_json(u_sub) AS VARCHAR))) AS j FROM t "
                "LEFT JOIN (SELECT a, MAX(x) AS mx FROM u GROUP BY a) AS u_sub "
                "ON t.a = u_sub.a ORDER BY t.a"
            ),
            (
                "WITH sub AS (SELECT a, b FROM t) "
                "SELECT d.j FROM (SELECT a, x FROM u) AS sub "
                "CROSS JOIN LATERAL (SELECT CAST(to_json(sub) AS VARCHAR) AS j) AS d "
                "ORDER BY d.j"
            ),
            (
                "SELECT t.a, u.x FROM t JOIN u ON t.a = u.a "
                "WHERE EXISTS (SELECT 1 WHERE CAST(to_json(t) AS VARCHAR) LIKE '%\"b\":20%') "
                "ORDER BY t.a"
            ),
            (
                "SELECT sub.a, ("
                "SELECT to_json(sub) FROM (SELECT a, x FROM u WHERE a = 1) AS sub"
                ") AS inner_j FROM (SELECT a, b FROM t) AS sub ORDER BY sub.a"
            ),
        ]
        for sql in cases:
            with self.subTest(sql=sql):
                self._assert_duckdb_equiv(sql)

    def test_eliminate_and_merge_external_table_column_duckdb(self) -> None:
        cases = [
            (
                "WITH sub AS (SELECT a, b FROM t) "
                "SELECT sub.a, (SELECT d.j FROM (SELECT to_json(sub) AS j) AS d) AS j "
                "FROM sub ORDER BY sub.a"
            ),
            (
                "SELECT outer_t.a, ("
                "SELECT CAST(to_json(outer_t) AS VARCHAR) || ':' || CAST(d.x AS VARCHAR) "
                "FROM (SELECT outer_t.x FROM u AS outer_t WHERE outer_t.a = 1) AS d LIMIT 1"
                ") AS j FROM t AS outer_t ORDER BY outer_t.a"
            ),
            (
                "SELECT outer_t.a, ("
                "SELECT (SELECT CAST(to_json(outer_t) AS VARCHAR)) || ':' || CAST(d.x AS VARCHAR) "
                "FROM (SELECT outer_t.x FROM u AS outer_t WHERE outer_t.a = 1) AS d LIMIT 1"
                ") AS j FROM t AS outer_t ORDER BY outer_t.a"
            ),
            (
                "SELECT outer_t.a, ("
                "SELECT CAST(d.j AS VARCHAR) || ':' || "
                "(SELECT CAST(outer_t.x AS VARCHAR) FROM u AS outer_t LIMIT 1) "
                "FROM (SELECT to_json(outer_t) AS j, u.x FROM u WHERE u.a = 1) AS d LIMIT 1"
                ") AS j FROM t AS outer_t ORDER BY outer_t.a"
            ),
            (
                "SELECT outer_t.a, ("
                "SELECT (SELECT CAST(d.j AS VARCHAR) FROM u AS outer_t LIMIT 1) "
                "FROM (SELECT to_json(outer_t) AS j FROM u WHERE u.a = 1) AS d LIMIT 1"
                ") AS j FROM t AS outer_t ORDER BY outer_t.a"
            ),
        ]
        for sql in cases:
            with self.subTest(sql=sql):
                self._assert_duckdb_equiv(sql)

    def test_unnest_pushdown_and_join_reorder_table_column_duckdb(self) -> None:
        cases = [
            (
                "SELECT sub.a FROM (SELECT a, b FROM t) AS sub "
                "WHERE EXISTS ("
                "SELECT 1 FROM u WHERE u.a = sub.a "
                "AND CAST(to_json(sub) AS VARCHAR) LIKE '%\"b\":20%'"
                ") ORDER BY sub.a"
            ),
            (
                "SELECT sub.a FROM (SELECT a, b FROM t) AS sub "
                "WHERE CAST(to_json(sub) AS VARCHAR) IN (SELECT CAST(to_json(sub) AS VARCHAR)) "
                "ORDER BY sub.a"
            ),
            (
                "SELECT sub.a FROM (SELECT a, b FROM t) AS sub "
                "WHERE sub.a IN ("
                "SELECT u.a FROM u WHERE CAST(to_json(sub) AS VARCHAR) LIKE '%\"b\":20%'"
                ") ORDER BY sub.a"
            ),
            (
                "SELECT sub.a FROM (SELECT a, b FROM t) AS sub "
                "WHERE sub.a IN ("
                "SELECT u.a FROM u WHERE CAST(to_json(sub) AS VARCHAR) LIKE '%\"b\":20%' "
                "UNION ALL SELECT u.a FROM u WHERE u.x = 999"
                ") ORDER BY sub.a"
            ),
            (
                "SELECT sub.a, to_json(sub) AS j FROM (SELECT a, b FROM t) AS sub "
                "WHERE sub.a = 1 OR CAST(to_json(sub) AS VARCHAR) LIKE '%\"b\":20%' "
                "ORDER BY sub.a"
            ),
            (
                "SELECT u.a, to_json(sub) AS j FROM u "
                "JOIN (SELECT a, b FROM t) AS sub ON u.a = sub.a "
                "WHERE u.x = 100 OR CAST(to_json(sub) AS VARCHAR) LIKE '%\"b\":20%' "
                "ORDER BY u.a"
            ),
            (
                "SELECT v.a, to_json(sub) AS j FROM v "
                "JOIN u ON v.a = u.a "
                "JOIN (SELECT a, b FROM t) AS sub ON u.a = sub.a "
                "WHERE u.x = 100 OR CAST(to_json(sub) AS VARCHAR) LIKE '%\"b\":20%' "
                "ORDER BY v.a"
            ),
            (
                "SELECT sub.a, to_json(sub) AS j FROM (SELECT a, b FROM t) AS sub "
                "WHERE (SELECT CAST(to_json(sub) AS VARCHAR)) LIKE '%\"b\":20%' ORDER BY sub.a"
            ),
            (
                "SELECT sub.a, to_json(sub) AS j FROM (SELECT a, b FROM t) AS sub "
                "WHERE (sub.a = 1 AND CAST(to_json(sub) AS VARCHAR) LIKE '%\"b\":10%') "
                "OR (sub.a = 2 AND CAST(to_json(sub) AS VARCHAR) LIKE '%\"b\":20%') "
                "ORDER BY sub.a"
            ),
            (
                "SELECT t.a, CAST(to_json(sub) AS VARCHAR) AS j FROM t "
                "RIGHT JOIN (SELECT a, x FROM u) AS sub ON t.a = sub.a "
                "WHERE CAST(to_json(sub) AS VARCHAR) LIKE '%\"x\":300%' ORDER BY sub.a"
            ),
            (
                "SELECT t.a, CAST(to_json(sub) AS VARCHAR) AS j FROM t "
                "JOIN (SELECT a, x FROM u) AS sub "
                "ON t.a = sub.a AND CAST(to_json(sub) AS VARCHAR) LIKE '%\"x\":200%' "
                "ORDER BY t.a"
            ),
            (
                "SELECT t.a, u.x, v.y FROM t "
                "JOIN u ON u.a = t.a "
                "JOIN v ON CAST(to_json(u) AS VARCHAR) LIKE '%\"x\":100%' AND v.a = 1"
            ),
            (
                "SELECT t.a, u.x, v.y FROM t "
                "JOIN u ON u.a = t.a "
                "JOIN v ON v.a = 1 AND EXISTS ("
                "SELECT 1 WHERE CAST(to_json(u) AS VARCHAR) LIKE '%\"x\":100%'"
                ")"
            ),
            (
                "SELECT t.a, u.x, v.y FROM t "
                "CROSS JOIN u "
                "JOIN v ON v.a = t.a "
                "AND CAST(to_json(u) AS VARCHAR) <> CAST(to_json(v) AS VARCHAR) "
                "ORDER BY t.a, u.x, v.y"
            ),
        ]
        for sql in cases:
            with self.subTest(sql=sql):
                self._assert_duckdb_equiv(sql)

    def test_having_and_qualify_table_column_duckdb(self) -> None:
        cases = [
            (
                "SELECT sub.a, COUNT(*) AS cnt FROM (SELECT a, b FROM t) AS sub "
                "GROUP BY sub.a, sub "
                "HAVING CAST(to_json(sub) AS VARCHAR) LIKE '%\"b\":20%' ORDER BY sub.a"
            ),
            (
                "SELECT sub.a, COUNT(*) AS c FROM (SELECT a, b FROM t) AS sub "
                "GROUP BY sub.a "
                "HAVING MAX(CAST(to_json(sub) AS VARCHAR)) LIKE '%\"b\":20%'"
            ),
            (
                "SELECT sub.a, ROW_NUMBER() OVER (ORDER BY sub.a) AS rn "
                "FROM (SELECT a, b FROM t) AS sub "
                "QUALIFY CAST(to_json(sub) AS VARCHAR) LIKE '%\"b\":20%'"
            ),
            (
                "SELECT sub.a, ("
                "SELECT COUNT(*) FROM u HAVING CAST(to_json(sub) AS VARCHAR) LIKE '%\"b\":20%'"
                ") AS c FROM (SELECT a, b FROM t) AS sub ORDER BY sub.a"
            ),
            (
                "SELECT sub.a, ("
                "SELECT (SELECT COUNT(*) FROM u "
                "HAVING CAST(to_json(sub) AS VARCHAR) LIKE '%\"b\":20%')"
                ") AS c FROM (SELECT a, b FROM t) AS sub ORDER BY sub.a"
            ),
            (
                "SELECT sub.a, ("
                "SELECT u.x FROM u WHERE u.a = sub.a "
                "QUALIFY ROW_NUMBER() OVER (ORDER BY u.x) = 1 "
                "AND CAST(to_json(sub) AS VARCHAR) LIKE '%\"b\":20%'"
                ") AS x FROM (SELECT a, b FROM t) AS sub ORDER BY sub.a"
            ),
            (
                "SELECT sub.a, d.c FROM (SELECT a, b FROM t) AS sub "
                "CROSS JOIN LATERAL ("
                "SELECT COUNT(*) AS c FROM u HAVING CAST(to_json(sub) AS VARCHAR) LIKE '%\"b\":20%'"
                ") AS d ORDER BY sub.a"
            ),
            (
                "SELECT sub.a, ("
                "SELECT d.c FROM ("
                "SELECT COUNT(*) AS c FROM u HAVING CAST(to_json(sub) AS VARCHAR) LIKE '%\"b\":20%'"
                ") AS d"
                ") AS c FROM (SELECT a, b FROM t) AS sub ORDER BY sub.a"
            ),
            (
                "SELECT CAST(to_json(sub) AS VARCHAR) AS j, COUNT(*) AS c "
                "FROM (SELECT a, b FROM t) AS sub GROUP BY j HAVING j LIKE '%\"b\":20%'"
            ),
            (
                "SELECT sub.a, COUNT(*) AS sub FROM (SELECT a, b FROM t) AS sub "
                "GROUP BY sub.a HAVING sub > 0 ORDER BY sub.a"
            ),
            (
                "SELECT sub.sub, COUNT(*) AS c FROM (SELECT a AS sub, b FROM t) AS sub "
                "GROUP BY sub.sub HAVING sub > 1 ORDER BY sub.sub"
            ),
            (
                "SELECT sub.a, COUNT(*) AS c FROM (SELECT a, b FROM t) AS sub "
                "GROUP BY sub.a "
                "HAVING LEN(LIST_FILTER([1, 2, 3], lambda sub: sub = 2)) > 0 ORDER BY sub.a"
            ),
        ]
        for sql in cases:
            with self.subTest(sql=sql):
                self._assert_duckdb_equiv(sql)

    def test_postgres_dialect_table_column_plans(self) -> None:
        sql_same_alias = "SELECT row_to_json(t) AS j FROM (SELECT a FROM t) AS t"
        opt_same_alias = optimize(
            sqlglot.parse_one(sql_same_alias, read="postgres"),
            schema=self.SCHEMA,
            dialect="postgres",
        )
        self.assertEqual(
            opt_same_alias.sql("postgres"),
            'WITH "t_2" AS (SELECT "t"."a" AS "a" FROM "t" AS "t") '
            'SELECT ROW_TO_JSON("t") AS "j" FROM "t_2" AS "t"',
        )

        sql_corr_left_join = (
            "SELECT t.a, (SELECT row_to_json(sub)) AS j FROM t "
            "LEFT JOIN (SELECT a, MAX(x) AS mx FROM u GROUP BY a) AS sub ON t.a = sub.a"
        )
        opt_corr_left_join = optimize(
            sqlglot.parse_one(sql_corr_left_join, read="postgres"),
            schema=self.SCHEMA,
            dialect="postgres",
        )
        self.assertIn('MAX("u"."x") AS "mx"', opt_corr_left_join.sql("postgres"))
        self.assertIn('LEFT JOIN "sub" AS "sub"', opt_corr_left_join.sql("postgres"))

        sql_having_corr = (
            "SELECT sub.a, (SELECT COUNT(*) FROM u HAVING row_to_json(sub)::text LIKE '%b%') "
            "FROM (SELECT a, b FROM t) AS sub"
        )
        opt_having_corr = optimize(
            sqlglot.parse_one(sql_having_corr, read="postgres"),
            schema=self.SCHEMA,
            dialect="postgres",
        )
        self.assertIn('"t"."b" AS "b"', opt_having_corr.sql("postgres"))

        sql_join_order = (
            "SELECT t.a, u.x, v.y FROM t JOIN u ON u.a = t.a "
            "JOIN v ON row_to_json(u)::text LIKE '%x%' AND v.a = 1"
        )
        opt_join_order = optimize(
            sqlglot.parse_one(sql_join_order, read="postgres"),
            schema=self.SCHEMA,
            dialect="postgres",
        )
        opt_join_sql = opt_join_order.sql("postgres")
        self.assertLess(opt_join_sql.index('AS "u"'), opt_join_sql.index('JOIN "v" AS "v"'))

        sql_or_pred = (
            "SELECT sub.a, row_to_json(sub) AS j FROM (SELECT a, b FROM t) AS sub "
            "WHERE sub.a = 1 OR sub IS NOT NULL"
        )
        opt_or_pred = optimize(
            sqlglot.parse_one(sql_or_pred, read="postgres"),
            schema=self.SCHEMA,
            dialect="postgres",
        )
        self.assertEqual(
            opt_or_pred.sql("postgres"),
            'WITH "sub" AS (SELECT "t"."a" AS "a", "t"."b" AS "b" FROM "t" AS "t") '
            'SELECT "sub"."a" AS "a", ROW_TO_JSON("sub") AS "j" '
            'FROM "sub" AS "sub" WHERE "sub"."a" = 1 OR "sub" IS NOT NULL',
        )

    def test_positive_controls_preserve_optimizations(self) -> None:
        # 1. Normal derived table without TableColumn still prunes unused columns and merges.
        opt_plain = self._assert_duckdb_equiv(
            "SELECT sub.a FROM (SELECT a, b, c FROM t) AS sub ORDER BY sub.a"
        )
        self.assertIsNone(opt_plain.args.get("with_"))
        self.assertNotIn('"b"', opt_plain.sql("duckdb"))

        # 2. Normal unique LEFT JOIN without TableColumn is still eliminated.
        opt_left = self._assert_duckdb_equiv(
            "SELECT t.a FROM t "
            "LEFT JOIN (SELECT a, MAX(x) AS mx FROM u GROUP BY a) AS sub "
            "ON t.a = sub.a ORDER BY t.a"
        )
        self.assertEqual(list(opt_left.find_all(exp.Join)), [])

        # 3. Non-TableColumn CNF conjunct still pushes down into sub while TableColumn stays out.
        opt_cnf = self._assert_duckdb_equiv(
            "SELECT sub.a, to_json(sub) AS j FROM (SELECT a, b FROM t) AS sub "
            "WHERE sub.a >= 1 AND CAST(to_json(sub) AS VARCHAR) LIKE '%\"b\":20%' ORDER BY sub.a"
        )
        cte = opt_cnf.find(exp.CTE)
        self.assertIsNotNone(cte)
        assert cte is not None
        self.assertIn('"t"."a" >= 1', cte.this.sql("duckdb"))

        # 4. Internal TableColumn inside IN subquery still unnests into a LEFT JOIN.
        opt_unnest = self._assert_duckdb_equiv(
            "SELECT t.a FROM t "
            "WHERE t.a IN (SELECT u.a FROM u WHERE CAST(to_json(u) AS VARCHAR) LIKE '%\"x\":200%') "
            "ORDER BY t.a"
        )
        self.assertEqual(list(opt_unnest.find_all(exp.In)), [])
        self.assertTrue(list(opt_unnest.find_all(exp.Join)))

        # 5. Unrelated sibling derived table still merges even when another source uses TableColumn.
        opt_sibling = self._assert_duckdb_equiv(
            "SELECT sub.a, sub2.x FROM (SELECT a, b FROM t) AS sub "
            "JOIN (SELECT a, x FROM u) AS sub2 ON sub.a = sub2.a "
            "WHERE CAST(to_json(sub) AS VARCHAR) LIKE '%\"b\":20%' ORDER BY sub.a"
        )
        self.assertIn('JOIN "u" AS "u"', opt_sibling.sql("duckdb"))

        # 6. Shadowed inner TableColumn does not prevent pruning/merging outer derived table.
        opt_shadow = self._assert_duckdb_equiv(
            "SELECT sub.a, ("
            "SELECT to_json(sub) FROM (SELECT a, x FROM u WHERE a = 1) AS sub"
            ") AS inner_j FROM (SELECT a, b FROM t) AS sub ORDER BY sub.a"
        )
        self.assertIn('FROM "t" AS "t"', opt_shadow.sql("duckdb"))
        self.assertNotIn('"b"', opt_shadow.sql("duckdb"))

    def test_exists_group_by_all_and_decorrelate_other_key_local_table_column_duckdb(self) -> None:
        cases = [
            (
                "SELECT t.a FROM t WHERE EXISTS ("
                "SELECT u AS j, COUNT(*) AS c FROM u "
                "WHERE u.a = t.a AND u.a = 999 GROUP BY ALL"
                ") ORDER BY t.a"
            ),
            (
                "SELECT t.a FROM t WHERE EXISTS ("
                "SELECT CAST(u AS VARCHAR) AS j, COUNT(*) AS c FROM u "
                "WHERE u.a = t.a AND u.a = 999 GROUP BY ALL"
                ") ORDER BY t.a"
            ),
            (
                "SELECT t.a FROM t WHERE EXISTS ("
                "SELECT to_json(u) AS j, COUNT(*) AS c FROM u "
                "WHERE u.a = t.a AND u.a = 999 GROUP BY ALL"
                ") ORDER BY t.a"
            ),
            (
                "SELECT t.a FROM t WHERE EXISTS ("
                "SELECT 1 FROM u "
                "WHERE u.a = t.a + LENGTH(CAST(to_json(u) AS VARCHAR)) "
                "- LENGTH(CAST(to_json(u) AS VARCHAR))"
                ") ORDER BY t.a"
            ),
        ]
        for sql in cases:
            with self.subTest(sql=sql):
                self._assert_duckdb_equiv(sql)

    def test_having_outer_column_vs_table_alias_precedence(self) -> None:
        cases = [
            (
                "SELECT (SELECT COUNT(*) FROM v HAVING MAX(sub) > 100) AS c "
                "FROM (SELECT a, b FROM t) AS sub "
                "JOIN (SELECT a, x AS sub FROM u) AS w ON sub.a = w.a"
            ),
            (
                "SELECT sub.a, ("
                "SELECT (SELECT COUNT(*) FROM v HAVING MAX(sub) > 100) "
                "FROM (SELECT a, x AS sub FROM u) AS mid "
                "WHERE mid.a = sub.a LIMIT 1"
                ") AS c FROM (SELECT a, b FROM t) AS sub ORDER BY sub.a"
            ),
        ]
        for sql in cases:
            with self.subTest(sql=sql):
                self._assert_duckdb_equiv(sql)

        # On BigQuery (TABLE_ALIASES_SHADOW_COLUMN_NAMES=True), same-scope table alias wins.
        bq_sql = (
            "SELECT sub.a, ("
            "SELECT COUNT(*) FROM v "
            "HAVING MAX(CAST(TO_JSON_STRING(sub) AS STRING)) LIKE '%b%'"
            ") AS c "
            "FROM (SELECT a, b FROM t) AS sub "
            "JOIN (SELECT a, x AS sub FROM u) AS w ON sub.a = w.a"
        )
        qualified_bq = qualify(
            sqlglot.parse_one(bq_sql, read="bigquery"),
            schema=self.SCHEMA,
            dialect="bigquery",
        )
        self.assertEqual([tc.name for tc in qualified_bq.find_all(exp.TableColumn)], ["sub"])

    def test_rename_inner_sources_semi_join_and_derived_table_duckdb(self) -> None:
        cases = [
            (
                "SELECT t.a, sub.b FROM u AS t JOIN ("
                "SELECT t.a, t.b FROM t WHERE EXISTS ("
                "SELECT 1 FROM v SEMI JOIN v AS t ON v.a = t.a "
                "WHERE CAST(to_json(t) AS VARCHAR) LIKE '%\"b\":20%'"
                ")"
                ") AS sub ON t.a = sub.a ORDER BY t.a"
            ),
            (
                "SELECT t.a, sub.b FROM u AS t JOIN ("
                "SELECT t.a, t.b FROM t WHERE EXISTS ("
                "SELECT 1 FROM v SEMI JOIN v AS t "
                "ON v.a = t.a AND CAST(to_json(t) AS VARCHAR) LIKE '%\"y\":2000%'"
                ")"
                ") AS sub ON t.a = sub.a ORDER BY t.a"
            ),
            (
                "SELECT t.a, sub.j FROM u AS t JOIN ("
                "SELECT t.a, ("
                "SELECT d.j FROM v AS t "
                "JOIN (SELECT CAST(to_json(t) AS VARCHAR) AS j FROM v LIMIT 1) AS d ON TRUE "
                "LIMIT 1"
                ") AS j FROM t"
                ") AS sub ON t.a = sub.a ORDER BY t.a"
            ),
            (
                "SELECT t.a, sub.b FROM u AS t JOIN ("
                "SELECT t.a, t.b FROM t WHERE EXISTS ("
                "SELECT 1 FROM (SELECT CAST(to_json(t) AS VARCHAR) AS j FROM v LIMIT 1) AS d "
                "JOIN v AS t ON TRUE "
                "WHERE d.j LIKE '%\"b\":20%'"
                ")"
                ") AS sub ON t.a = sub.a ORDER BY t.a"
            ),
        ]
        for sql in cases:
            with self.subTest(sql=sql):
                self._assert_duckdb_equiv(sql)

    def test_semi_join_this_and_correlated_cte_table_column(self) -> None:
        # Live DuckDB: SEMI JOIN LATERAL whose own alias matches outer TableColumn.
        self._assert_duckdb_equiv(
            "SELECT t.a FROM t JOIN (SELECT a, b FROM t) AS sub ON t.a = sub.a "
            "WHERE EXISTS ("
            "SELECT 1 FROM v "
            "SEMI JOIN LATERAL (SELECT CAST(to_json(sub) AS VARCHAR) AS j) AS sub "
            "ON sub.j LIKE '%\"b\":20%' "
            "WHERE v.a = t.a"
            ") ORDER BY t.a"
        )
        # Live DuckDB: non-lateral derived table preceding same-named sibling in EXISTS.
        self._assert_duckdb_equiv(
            "SELECT t.a FROM (SELECT a, b FROM t) AS t WHERE EXISTS ("
            "SELECT 1 FROM (SELECT CAST(to_json(t) AS VARCHAR) AS j FROM v) AS d "
            "JOIN u AS t ON TRUE "
            "WHERE d.j LIKE '%\"b\":20%'"
            ") ORDER BY t.a"
        )
        # Live DuckDB: derived table after same-named non-semi sibling inside JOIN ON EXISTS
        # must bind to the preceding sibling rather than leaking a cyclic join dependency.
        opt_no_cycle = self._assert_duckdb_equiv(
            "SELECT t.a, v.y, u.x FROM t "
            "JOIN v ON v.a = t.a AND EXISTS ("
            "SELECT 1 FROM v AS u "
            "JOIN (SELECT CAST(to_json(u) AS VARCHAR) AS j FROM v LIMIT 1) AS d ON TRUE "
            "WHERE d.j IS NOT NULL"
            ") "
            "JOIN u ON u.a = v.a ORDER BY t.a"
        )
        self.assertEqual(
            self.con.execute(opt_no_cycle.sql("duckdb")).fetchall(),
            [(1, 1000, 100), (2, 2000, 200)],
        )

        # enclosing_semi_join must only match nodes inside join.args["on"], not join.this.
        ast_semi = sqlglot.parse_one(
            "SELECT 1 FROM v SEMI JOIN LATERAL (SELECT TO_JSON(sub) AS j) AS sub ON sub.j = 'x'",
            read="duckdb",
        )
        for col in list(ast_semi.find_all(exp.Column)):
            if not col.table and col.name == "sub":
                col.replace(exp.TableColumn(this=col.this))
        semi_scope = build_scope(ast_semi)
        self.assertIsNotNone(semi_scope)
        assert semi_scope is not None
        semi_tc = next(ast_semi.find_all(exp.TableColumn))
        self.assertIsNone(enclosing_semi_join(semi_tc, semi_scope))
        self.assertEqual(external_table_column_names(semi_scope), {"sub"})

        # Correlated CTE inside EXISTS referencing outer TableColumn (including when EXISTS
        # shadows the same alias in its own FROM) must block merge_subqueries and unnest_subqueries.
        for sql in (
            (
                "SELECT sub.a FROM (SELECT t.a AS a, t.b AS b FROM t AS t) AS sub "
                "WHERE EXISTS ("
                "WITH c AS (SELECT TO_JSON(sub) AS j) SELECT 1 FROM c WHERE c.j LIKE '%20%'"
                ")"
            ),
            (
                "SELECT sub.a FROM (SELECT t.a AS a, t.b AS b FROM t AS t) AS sub "
                "WHERE EXISTS ("
                "WITH c AS (SELECT TO_JSON(sub) AS j) "
                "SELECT 1 FROM u AS sub JOIN c ON c.j LIKE '%20%'"
                ")"
            ),
        ):
            with self.subTest(sql=sql):
                ast_cte = sqlglot.parse_one(sql, read="duckdb")
                for col in list(ast_cte.find_all(exp.Column)):
                    if not col.table and col.name == "sub":
                        col.replace(exp.TableColumn(this=col.this))
                merged = merge_subqueries(ast_cte.copy())
                self.assertIn(
                    "(SELECT t.a AS a, t.b AS b FROM t AS t) AS sub", merged.sql("duckdb")
                )
                unnested = unnest_subqueries(ast_cte.copy())
                self.assertTrue(list(unnested.find_all(exp.Exists)))


if __name__ == "__main__":
    unittest.main()
