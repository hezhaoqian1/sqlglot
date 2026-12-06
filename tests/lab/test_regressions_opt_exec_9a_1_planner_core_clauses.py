import unittest

import duckdb

import sqlglot
from sqlglot import exp
from sqlglot.errors import ExecuteError
from sqlglot.executor import execute


class TestOptExec9a1PlannerCoreClauses(unittest.TestCase):
    def setUp(self) -> None:
        self.con = duckdb.connect()
        self.con.execute(
            """
            CREATE TABLE t1 (id INT, k INT, v INT, s VARCHAR);
            INSERT INTO t1 VALUES
                (1, 1, 10, 'a'),
                (2, 1, 20, 'b'),
                (3, 2, 30, 'c'),
                (4, 2, NULL, 'd'),
                (5, NULL, 50, NULL);
            CREATE TABLE t2 (id INT, k INT, w INT);
            INSERT INTO t2 VALUES
                (10, 1, 100),
                (11, 2, 200),
                (12, 3, 300);
            """
        )
        self.tables = {
            "t1": [
                {"id": 1, "k": 1, "v": 10, "s": "a"},
                {"id": 2, "k": 1, "v": 20, "s": "b"},
                {"id": 3, "k": 2, "v": 30, "s": "c"},
                {"id": 4, "k": 2, "v": None, "s": "d"},
                {"id": 5, "k": None, "v": 50, "s": None},
            ],
            "t2": [
                {"id": 10, "k": 1, "w": 100},
                {"id": 11, "k": 2, "w": 200},
                {"id": 12, "k": 3, "w": 300},
            ],
        }
        self.schema = {
            "t1": {"id": "INT", "k": "INT", "v": "INT", "s": "VARCHAR"},
            "t2": {"id": "INT", "k": "INT", "w": "INT"},
        }

    def tearDown(self) -> None:
        self.con.close()

    def test_six_silently_dropped_clauses_fail_loud(self) -> None:
        cases = [
            (
                "qualify_window",
                "SELECT id FROM t1 QUALIFY ROW_NUMBER() OVER (PARTITION BY k ORDER BY id) = 1",
                "duckdb",
            ),
            ("qualify_scalar", "SELECT id FROM t1 QUALIFY id > 2", "duckdb"),
            (
                "distinct_on",
                "SELECT DISTINCT ON (k) id, k FROM t1 ORDER BY k NULLS LAST, id",
                "duckdb",
            ),
            (
                "union_all_by_name",
                "SELECT id, k FROM t1 UNION ALL BY NAME SELECT k, w FROM t2",
                "duckdb",
            ),
            (
                "intersect_by_name",
                "SELECT id, k FROM t1 INTERSECT BY NAME SELECT id, k FROM t2",
                "duckdb",
            ),
            (
                "except_by_name",
                "SELECT id, k FROM t1 EXCEPT BY NAME SELECT id, k FROM t2",
                "duckdb",
            ),
            (
                "left_union_all_by_name",
                "SELECT id, k FROM t1 LEFT UNION ALL BY NAME SELECT k, w FROM t2",
                "duckdb",
            ),
            ("positional_join", "SELECT t1.id, t2.w FROM t1 POSITIONAL JOIN t2", "duckdb"),
            ("limit_percent", "SELECT id FROM t1 ORDER BY id LIMIT 40 PERCENT", "duckdb"),
            ("limit_with_ties", "SELECT id FROM t1 ORDER BY k LIMIT 2 WITH TIES", "duckdb"),
            (
                "fetch_with_ties",
                "SELECT id FROM t1 ORDER BY k FETCH FIRST 2 ROWS WITH TIES",
                "postgres",
            ),
            ("limit_by", "SELECT id, k FROM t1 ORDER BY id LIMIT 1 BY k", "clickhouse"),
            (
                "limit_offset_by",
                "SELECT id, k FROM t1 ORDER BY id LIMIT 1 OFFSET 1 BY k",
                "clickhouse",
            ),
            ("top_percent", "SELECT TOP 10 PERCENT id FROM t1", "tsql"),
            ("top_with_ties", "SELECT TOP 2 WITH TIES id FROM t1 ORDER BY k", "tsql"),
            (
                "fetch_percent",
                "SELECT id FROM t1 ORDER BY id FETCH FIRST 10 PERCENT ROWS ONLY",
                "duckdb",
            ),
            ("fetch_omitted_count", "SELECT id FROM t1 FETCH FIRST ROW ONLY", "postgres"),
            ("tablesample_table", "SELECT id FROM t1 TABLESAMPLE SYSTEM (0 PERCENT)", "duckdb"),
            (
                "tablesample_subquery",
                "SELECT id FROM (SELECT id FROM t1) AS s TABLESAMPLE SYSTEM (0 PERCENT)",
                "duckdb",
            ),
            ("using_sample_select", "SELECT id FROM t1 USING SAMPLE 10%", "duckdb"),
            (
                "tablesample_join_rhs",
                "SELECT t1.id, t2.w FROM t1 JOIN t2 TABLESAMPLE SYSTEM (0 PERCENT) ON t1.k = t2.k",
                "duckdb",
            ),
            (
                "tablesample_in_subquery",
                "SELECT id FROM t1 WHERE id IN (SELECT id FROM t2 TABLESAMPLE SYSTEM (0 PERCENT))",
                "duckdb",
            ),
            (
                "qualify_exists_subquery",
                "SELECT id FROM t1 WHERE EXISTS (SELECT 1 FROM t2 QUALIFY id > 10)",
                "duckdb",
            ),
            (
                "non_int_limit",
                "SELECT id FROM t1 ORDER BY id LIMIT (SELECT 1)",
                "duckdb",
            ),
            (
                "negative_offset",
                "SELECT id FROM t1 ORDER BY id LIMIT 2 OFFSET -1",
                "duckdb",
            ),
            (
                "subquery_wrapper_limit_percent",
                "(SELECT id FROM t1) LIMIT 40 PERCENT",
                "duckdb",
            ),
            (
                "derived_subquery_wrapper_limit",
                "SELECT id FROM ((SELECT id FROM t1) LIMIT 2) AS s",
                "duckdb",
            ),
            (
                "union_limit_percent",
                "SELECT id FROM t1 UNION ALL SELECT id FROM t2 LIMIT 40 PERCENT",
                "duckdb",
            ),
            (
                "exists_subquery_limit_0",
                "SELECT id FROM t1 WHERE EXISTS ((SELECT id FROM t2) LIMIT 0)",
                "duckdb",
            ),
            (
                "exists_subquery_qualify",
                "SELECT id FROM t1 WHERE EXISTS ((SELECT id FROM t2) QUALIFY id > 999)",
                "duckdb",
            ),
            (
                "exists_subquery_using_sample",
                "SELECT id FROM t1 WHERE EXISTS ((SELECT id FROM t2) USING SAMPLE 0 PERCENT)",
                "duckdb",
            ),
            (
                "exists_subquery_limit_percent",
                "SELECT id FROM t1 WHERE EXISTS ((SELECT id FROM t2) LIMIT 40 PERCENT)",
                "duckdb",
            ),
            (
                "in_subquery_limit_1",
                "SELECT id FROM t1 WHERE k IN ((SELECT k FROM t2 ORDER BY k) LIMIT 1)",
                "duckdb",
            ),
            (
                "in_subquery_offset_2",
                "SELECT id FROM t1 WHERE k IN ((SELECT k FROM t2 ORDER BY k) OFFSET 2)",
                "duckdb",
            ),
            (
                "all_subquery_limit_1",
                "SELECT id FROM t1 WHERE k = ALL ((SELECT k FROM t2 ORDER BY k) LIMIT 1)",
                "duckdb",
            ),
            (
                "scalar_subquery_limit_1",
                "SELECT ((SELECT id FROM t2 ORDER BY id) LIMIT 1) AS x FROM t1",
                "duckdb",
            ),
            (
                "subquery_wrapper_where",
                "(SELECT id FROM t1) WHERE id > 2",
                "duckdb",
            ),
        ]
        for label, sql, dialect in cases:
            with self.subTest(label=label, sql=sql):
                with self.assertRaises(ExecuteError, msg=f"Expected ExecuteError for: {sql}"):
                    execute(sql, schema=self.schema, tables=self.tables, dialect=dialect)

        # Direct AST with negative numeric Literal (not exp.Neg) must also fail loud.
        neg_lit = exp.Literal(this="-1", is_string=False)
        neg_fetch = sqlglot.parse_one(
            "SELECT id FROM t1 ORDER BY id FETCH FIRST 1 ROWS ONLY", read="postgres"
        )
        neg_fetch.set("limit", exp.Fetch(direction="FIRST", count=neg_lit.copy()))
        neg_ast_cases = [
            (
                "ast_negative_limit",
                exp.select("id").from_("t1").order_by("id").limit(neg_lit.copy()),
            ),
            (
                "ast_negative_offset",
                exp.select("id").from_("t1").order_by("id").offset(neg_lit.copy()),
            ),
            ("ast_negative_fetch", neg_fetch),
        ]
        for label, expr in neg_ast_cases:
            with self.subTest(label=label):
                with self.assertRaises(ExecuteError, msg=f"Expected ExecuteError for {label}"):
                    execute(expr, schema=self.schema, tables=self.tables, dialect="duckdb")

    def test_supported_core_clauses_still_match_duckdb(self) -> None:
        cases = [
            "SELECT DISTINCT k FROM t1 ORDER BY k NULLS LAST",
            "SELECT id, k FROM t1 UNION ALL SELECT id, k FROM t2 ORDER BY id",
            "SELECT t1.id, t2.w FROM t1 LEFT JOIN t2 ON t1.k = t2.k ORDER BY t1.id",
            "SELECT id FROM t1 ORDER BY id LIMIT 2 OFFSET 1",
            "SELECT id FROM t1 ORDER BY id LIMIT ALL",
            "SELECT id FROM t1 ORDER BY id FETCH FIRST 2 ROWS ONLY",
            "SELECT id FROM t1 ORDER BY id OFFSET 1 ROW FETCH NEXT 2 ROWS ONLY",
            "SELECT k, COUNT(*) AS c FROM t1 GROUP BY k HAVING COUNT(*) >= 2 ORDER BY k",
            "WITH c AS (SELECT id, k FROM t1 WHERE k IS NOT NULL) SELECT id FROM c ORDER BY id",
        ]
        for sql in cases:
            with self.subTest(sql=sql):
                expected = self.con.execute(sql).fetchall()
                actual = [
                    tuple(row)
                    for row in execute(
                        sql, schema=self.schema, tables=self.tables, dialect="duckdb"
                    ).rows
                ]
                self.assertEqual(actual, expected, sql)

        # Dialect-specific valid LIMIT/TOP forms must remain supported.
        expected_lim_off = self.con.execute(
            "SELECT id FROM t1 ORDER BY id LIMIT 2 OFFSET 1"
        ).fetchall()
        mysql_rows = [
            tuple(row)
            for row in execute(
                "SELECT id FROM t1 ORDER BY id LIMIT 1, 2",
                schema=self.schema,
                tables=self.tables,
                dialect="mysql",
            ).rows
        ]
        self.assertEqual(mysql_rows, expected_lim_off)

        expected_top2 = self.con.execute("SELECT id FROM t1 ORDER BY id LIMIT 2").fetchall()
        tsql_rows = [
            tuple(row)
            for row in execute(
                "SELECT TOP 2 id FROM t1 ORDER BY id",
                schema=self.schema,
                tables=self.tables,
                dialect="tsql",
            ).rows
        ]
        self.assertEqual(tsql_rows, expected_top2)


if __name__ == "__main__":
    unittest.main()
