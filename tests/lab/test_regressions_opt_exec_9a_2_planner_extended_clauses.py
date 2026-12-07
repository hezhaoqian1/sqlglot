import unittest

import duckdb

import sqlglot
from sqlglot import exp
from sqlglot.errors import ExecuteError
from sqlglot.executor import execute
from sqlglot.planner import Plan


class TestOptExec9a2PlannerExtendedClauses(unittest.TestCase):
    def setUp(self) -> None:
        self.con = duckdb.connect()
        self.con.execute(
            """
            CREATE TABLE t1 (id INT, k INT, v INT, arr INT[]);
            INSERT INTO t1 VALUES
                (1, 1, 10, [1, 2]),
                (2, 1, NULL, [3]),
                (3, 1, 30, [4, 5]),
                (4, 2, NULL, [6]),
                (5, 2, 50, [7]);
            CREATE TABLE t2 (id INT, k INT, w INT);
            INSERT INTO t2 VALUES
                (10, 1, 100),
                (11, 2, 200);
            """
        )
        self.tables = {
            "t1": [
                {"id": 1, "k": 1, "v": 10, "arr": [1, 2]},
                {"id": 2, "k": 1, "v": None, "arr": [3]},
                {"id": 3, "k": 1, "v": 30, "arr": [4, 5]},
                {"id": 4, "k": 2, "v": None, "arr": [6]},
                {"id": 5, "k": 2, "v": 50, "arr": [7]},
            ],
            "t2": [
                {"id": 10, "k": 1, "w": 100},
                {"id": 11, "k": 2, "w": 200},
            ],
        }
        self.schema = {
            "t1": {"id": "INT", "k": "INT", "v": "INT", "arr": "INT[]"},
            "t2": {"id": "INT", "k": "INT", "w": "INT"},
        }

    def tearDown(self) -> None:
        self.con.close()

    def test_extended_unsupported_clauses_fail_loud(self) -> None:
        cases = [
            (
                "recursive_cte",
                "WITH RECURSIVE r AS (SELECT 1 AS n UNION ALL SELECT n + 1 FROM r WHERE n < 3) SELECT n FROM r",
                "duckdb",
            ),
            ("rollup", "SELECT k, COUNT(*) AS c FROM t1 GROUP BY ROLLUP (k)", "duckdb"),
            ("cube", "SELECT k, COUNT(*) AS c FROM t1 GROUP BY CUBE (k)", "duckdb"),
            (
                "grouping_sets",
                "SELECT k, COUNT(*) AS c FROM t1 GROUP BY GROUPING SETS ((k), ())",
                "duckdb",
            ),
            (
                "with_totals",
                "SELECT k, COUNT(*) AS c FROM t1 GROUP BY k WITH TOTALS",
                "clickhouse",
            ),
            ("asof_join", "SELECT t1.id, t2.w FROM t1 ASOF JOIN t2 ON t1.k >= t2.k", "duckdb"),
            (
                "clickhouse_asof_join",
                "SELECT t1.id, t2.w FROM t1 ASOF JOIN t2 ON t1.k = t2.k AND t1.id >= t2.id",
                "clickhouse",
            ),
            (
                "clickhouse_any_left_join",
                "SELECT t1.id, t2.w FROM t1 ANY LEFT JOIN t2 ON t1.k = t2.k",
                "clickhouse",
            ),
            (
                "clickhouse_scalar_cte",
                "WITH 1 AS x SELECT id FROM t1",
                "clickhouse",
            ),
            ("paste_join", "SELECT t1.id, t2.w FROM t1 PASTE JOIN t2", "clickhouse"),
            ("array_join", "SELECT id FROM t1 ARRAY JOIN arr AS x", "clickhouse"),
            (
                "lateral_join",
                "SELECT t1.id, d.x FROM t1 CROSS JOIN LATERAL (SELECT t1.v + 1 AS x) AS d",
                "duckdb",
            ),
            (
                "cross_apply",
                "SELECT t1.id, d.x FROM t1 CROSS APPLY (SELECT t1.v + 1 AS x) AS d",
                "tsql",
            ),
            (
                "outer_apply",
                "SELECT t1.id, d.x FROM t1 OUTER APPLY (SELECT t1.v + 1 AS x) AS d",
                "tsql",
            ),
            (
                "lateral_view",
                "SELECT id, x FROM t1 LATERAL VIEW EXPLODE(arr) lv AS x",
                "hive",
            ),
            ("prewhere", "SELECT id FROM t1 PREWHERE id > 2", "clickhouse"),
            ("pivot", "SELECT * FROM t1 PIVOT (SUM(v) FOR k IN (1, 2))", "duckdb"),
            ("unpivot", "SELECT * FROM t1 UNPIVOT (val FOR col IN (k, v))", "duckdb"),
            ("order_with_fill", "SELECT id FROM t1 ORDER BY id WITH FILL", "clickhouse"),
            (
                "parenthesized_join",
                "SELECT t1.id, t2.w FROM t1 INNER JOIN (t2 INNER JOIN t1 AS t3 ON t2.k = t3.k) ON t1.k = t2.k",
                "duckdb",
            ),
            (
                "match_condition",
                "SELECT t1.id, t2.w FROM t1 ASOF JOIN t2 MATCH_CONDITION (t1.k >= t2.k) ON t1.id = t2.id",
                "snowflake",
            ),
            (
                "subquery_wrapper_prewhere",
                "(SELECT id FROM t1) PREWHERE id > 2",
                "clickhouse",
            ),
            (
                "exists_subquery_prewhere",
                "SELECT id FROM t1 WHERE EXISTS ((SELECT id FROM t2) PREWHERE id > 999)",
                "clickhouse",
            ),
        ]
        for label, sql, dialect in cases:
            with self.subTest(label=label, sql=sql):
                with self.assertRaises(ExecuteError, msg=f"Expected ExecuteError for: {sql}"):
                    execute(sql, schema=self.schema, tables=self.tables, dialect=dialect)

        # Direct Plan() without optimize() must also reject GROUP BY ALL, raw USING join,
        # and unparenthesized ANSI nested joins stored in Join.args["joins"].
        direct_plan_cases = [
            ("group_by_all", "SELECT k, COUNT(*) AS c FROM t1 GROUP BY ALL", "duckdb"),
            ("raw_using_join", "SELECT t1.id, t2.w FROM t1 JOIN t2 USING (k)", "duckdb"),
            ("raw_natural_join", "SELECT t1.id, t2.w FROM t1 NATURAL JOIN t2", "duckdb"),
            ("raw_array_join", "SELECT id, x FROM t1 ARRAY JOIN arr AS x", "clickhouse"),
            (
                "ansi_nested_join",
                "SELECT t1.id, t2.w FROM t1 INNER JOIN t2 INNER JOIN t1 AS t3 ON t2.k = t3.k ON t1.k = t2.k",
                "duckdb",
            ),
            (
                "from_parenthesized_join",
                "SELECT t1.id, t2.w FROM (t1 INNER JOIN t2 ON t1.k = t2.k)",
                "duckdb",
            ),
            (
                "duckdb_simplified_pivot",
                "PIVOT t1 ON k USING SUM(v)",
                "duckdb",
            ),
            (
                "derived_simplified_pivot",
                "SELECT * FROM (PIVOT t1 ON k USING SUM(v)) AS p",
                "duckdb",
            ),
            (
                "recursive_forward_cte",
                "WITH RECURSIVE a AS (SELECT id FROM b), b AS (SELECT id FROM t1) SELECT id FROM a",
                "duckdb",
            ),
            (
                "connect_by",
                "SELECT id FROM t1 START WITH id = 1 CONNECT BY PRIOR id = k",
                "oracle",
            ),
            (
                "match_recognize",
                "SELECT * FROM t1 MATCH_RECOGNIZE (ORDER BY id MEASURES A.id AS a_id PATTERN (A) DEFINE A AS A.v > 0)",
                "snowflake",
            ),
        ]
        for label, sql, dialect in direct_plan_cases:
            with self.subTest(direct_plan=label, sql=sql):
                with self.assertRaises(ExecuteError, msg=f"Expected ExecuteError for: {sql}"):
                    Plan(sqlglot.parse_one(sql, read=dialect))

        # Programmatic From.args["joins"] and Join.args["nearest"] must also fail loud.
        from_with_joins = exp.select("id").from_(exp.table_("t1"))
        from_with_joins.args["from_"].set(
            "joins", [exp.Join(this=exp.table_("t2"), on=exp.condition("t1.k = t2.k"))]
        )
        with self.subTest(direct_plan="from_args_joins"):
            with self.assertRaises(ExecuteError):
                Plan(from_with_joins)

        nearest_join = exp.select("t1.id").from_("t1").join("t2", on="t1.k = t2.k")
        nearest_join.args["joins"][0].set("nearest", True)
        with self.subTest(direct_plan="nearest_join"):
            with self.assertRaises(ExecuteError):
                Plan(nearest_join)

        paren_rollup = (
            exp.select("k", "COUNT(*) AS c")
            .from_("t1")
            .group_by(exp.Paren(this=exp.Rollup(expressions=[exp.column("k")])))
        )
        with self.subTest(direct_plan="paren_rollup"):
            with self.assertRaises(ExecuteError):
                Plan(paren_rollup)

        exists_pivot = (
            exp.select("id")
            .from_("t1")
            .where(
                exp.Exists(this=sqlglot.parse_one("PIVOT t2 ON k USING COUNT(*)", read="duckdb"))
            )
        )
        with self.subTest(direct_plan="exists_simplified_pivot"):
            with self.assertRaises(ExecuteError):
                execute(exists_pivot, schema=self.schema, tables=self.tables, dialect="duckdb")

    def test_inner_ignore_and_respect_nulls_with_filter_match_duckdb(self) -> None:
        # Pair BigQuery/SQLGlot inner IGNORE/RESPECT NULLS syntax against equivalent live DuckDB SQL.
        cases = [
            (
                "SELECT k, ARRAY_AGG(v IGNORE NULLS) FILTER (WHERE id >= 2) AS a FROM t1 GROUP BY k ORDER BY k",
                "SELECT k, ARRAY_AGG(v) FILTER (WHERE id >= 2 AND v IS NOT NULL) AS a FROM t1 GROUP BY k ORDER BY k",
                "bigquery",
            ),
            (
                "SELECT k, ARRAY_AGG(v RESPECT NULLS) FILTER (WHERE id >= 2) AS a FROM t1 GROUP BY k ORDER BY k",
                "SELECT k, ARRAY_AGG(v) FILTER (WHERE id >= 2) AS a FROM t1 GROUP BY k ORDER BY k",
                "bigquery",
            ),
            (
                "SELECT k, ARRAY_AGG(v IGNORE NULLS) AS a FROM t1 GROUP BY k ORDER BY k",
                "SELECT k, ARRAY_AGG(v) FILTER (WHERE v IS NOT NULL) AS a FROM t1 GROUP BY k ORDER BY k",
                "bigquery",
            ),
            (
                "SELECT k, ARRAY_AGG(v + 1 IGNORE NULLS) AS a FROM t1 GROUP BY k ORDER BY k",
                "SELECT k, ARRAY_AGG(v + 1) FILTER (WHERE v IS NOT NULL) AS a FROM t1 GROUP BY k ORDER BY k",
                "bigquery",
            ),
            (
                "SELECT k, ARRAY_AGG(v RESPECT NULLS) AS a FROM t1 GROUP BY k ORDER BY k",
                "SELECT k, ARRAY_AGG(v) AS a FROM t1 GROUP BY k ORDER BY k",
                "bigquery",
            ),
            (
                "SELECT k, ARRAY_AGG(v + 1 IGNORE NULLS) FILTER (WHERE id >= 2) AS a FROM t1 GROUP BY k ORDER BY k",
                "SELECT k, ARRAY_AGG(v + 1) FILTER (WHERE id >= 2 AND v IS NOT NULL) AS a FROM t1 GROUP BY k ORDER BY k",
                "bigquery",
            ),
            (
                "SELECT k, ARRAY_AGG(v + 1 RESPECT NULLS) FILTER (WHERE id >= 2) AS a FROM t1 GROUP BY k ORDER BY k",
                "SELECT k, ARRAY_AGG(v + 1) FILTER (WHERE id >= 2) AS a FROM t1 GROUP BY k ORDER BY k",
                "bigquery",
            ),
            (
                "SELECT k, ARRAY_AGG(DISTINCT v IGNORE NULLS) FILTER (WHERE id >= 2) AS a FROM t1 GROUP BY k ORDER BY k",
                "SELECT k, ARRAY_AGG(DISTINCT v) FILTER (WHERE id >= 2 AND v IS NOT NULL) AS a FROM t1 GROUP BY k ORDER BY k",
                "bigquery",
            ),
            (
                "SELECT k, ARRAY_AGG(DISTINCT v + 1 IGNORE NULLS) FILTER (WHERE id >= 2) AS a FROM t1 GROUP BY k ORDER BY k",
                "SELECT k, ARRAY_AGG(DISTINCT v + 1) FILTER (WHERE id >= 2 AND v IS NOT NULL) AS a FROM t1 GROUP BY k ORDER BY k",
                "bigquery",
            ),
            (
                "SELECT k, ARRAY_AGG(DISTINCT v IGNORE NULLS) AS a FROM t1 GROUP BY k ORDER BY k",
                "SELECT k, ARRAY_AGG(DISTINCT v) FILTER (WHERE v IS NOT NULL) AS a FROM t1 GROUP BY k ORDER BY k",
                "bigquery",
            ),
            (
                "SELECT k, ARRAY_AGG(v + 1 IGNORE NULLS) AS a, ARRAY_AGG(v + 1 RESPECT NULLS) AS b FROM t1 GROUP BY k ORDER BY k",
                "SELECT k, ARRAY_AGG(v + 1) FILTER (WHERE v IS NOT NULL) AS a, ARRAY_AGG(v + 1) AS b FROM t1 GROUP BY k ORDER BY k",
                "bigquery",
            ),
        ]
        for sql, duck_sql, dialect in cases:
            with self.subTest(sql=sql):
                expected = self.con.execute(duck_sql).fetchall()
                actual = [
                    tuple(row)
                    for row in execute(
                        sql, schema=self.schema, tables=self.tables, dialect=dialect
                    ).rows
                ]
                self.assertEqual(actual, expected, sql)

        # Non-self-referencing WITH RECURSIVE remains supported (matches DuckDB).
        non_rec_sql = "WITH RECURSIVE r AS (SELECT id, v FROM t1 WHERE v IS NOT NULL) SELECT id, v FROM r ORDER BY id"
        self.assertEqual(
            [
                tuple(row)
                for row in execute(
                    non_rec_sql, schema=self.schema, tables=self.tables, dialect="duckdb"
                ).rows
            ],
            self.con.execute(non_rec_sql).fetchall(),
        )


if __name__ == "__main__":
    unittest.main()
