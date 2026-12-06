import sqlite3
import unittest

import duckdb

import sqlglot
from sqlglot import parse_one
from sqlglot.optimizer.annotate_types import annotate_types
from sqlglot.optimizer.eliminate_ctes import eliminate_ctes
from sqlglot.optimizer.pushdown_projections import pushdown_projections


class TestAuditFix6OptimizerDuckdbHive(unittest.TestCase):
    def setUp(self) -> None:
        self.dcon = duckdb.connect()
        self.scon = sqlite3.connect(":memory:")

    def tearDown(self) -> None:
        self.dcon.close()
        self.scon.close()

    def test_bug1_pushdown_projections_case_insensitive_recursive_cte_live_duckdb_and_sqlite(
        self,
    ) -> None:
        sql = """
        WITH RECURSIVE r AS (
            SELECT 1 AS a, 2 AS b
            UNION ALL
            SELECT R.a + 1 AS a, R.b + 1 AS b FROM R WHERE R.b < 5
        )
        SELECT r.a FROM r
        """
        opt_sql = pushdown_projections(parse_one(sql)).sql()
        self.assertEqual(self.dcon.execute(opt_sql).fetchall(), self.dcon.execute(sql).fetchall())
        self.assertEqual(self.scon.execute(opt_sql).fetchall(), self.scon.execute(sql).fetchall())
        self.assertEqual(self.dcon.execute(opt_sql).fetchall(), [(1,), (2,), (3,), (4,)])

    def test_bug2_clickhouse_scalar_cte_preserved_in_eliminate_ctes_and_pushdown_projections(
        self,
    ) -> None:
        q1 = "WITH (SELECT 1) AS x SELECT x"
        opt1 = eliminate_ctes(parse_one(q1, read="clickhouse")).sql("clickhouse")
        self.assertEqual(opt1, q1)

        q2 = "WITH (SELECT 1) AS x SELECT a FROM t GROUP BY a HAVING a > x"
        opt2 = pushdown_projections(parse_one(q2, read="clickhouse")).sql("clickhouse")
        self.assertIn("WITH (SELECT 1) AS x", opt2)

        # Scalar CTE referencing an upstream regular CTE must keep the upstream CTE and used column
        q3 = (
            "WITH base AS (SELECT 1 AS a, 2 AS b), (SELECT MAX(base.a) FROM base) AS x "
            "SELECT t.c FROM t GROUP BY t.c HAVING t.c > x"
        )
        opt3_elim = eliminate_ctes(parse_one(q3, read="clickhouse")).sql("clickhouse")
        self.assertIn("base AS", opt3_elim)
        self.assertIn("(SELECT MAX(base.a) FROM base) AS x", opt3_elim)

        opt3_proj = pushdown_projections(parse_one(q3, read="clickhouse")).sql("clickhouse")
        self.assertIn("base AS", opt3_proj)
        self.assertIn("(SELECT MAX(base.a) FROM base) AS x", opt3_proj)

    def test_bug3_duckdb_outer_join_without_on_preserves_semantics_live_duckdb(self) -> None:
        self.dcon.execute("CREATE TABLE a(id INT); INSERT INTO a VALUES (1), (2);")
        self.dcon.execute("CREATE TABLE b(id INT, x INT); INSERT INTO b VALUES (1, 10);")

        q_left_lat = (
            "SELECT a.id, d.x FROM a LEFT JOIN LATERAL (SELECT b.x FROM b WHERE b.id = a.id) AS d"
        )
        duck_sql = sqlglot.transpile(q_left_lat, read="postgres", write="duckdb")[0]
        self.assertIn("LEFT JOIN LATERAL", duck_sql)
        self.assertIn("ON TRUE", duck_sql)
        self.assertEqual(
            sorted(self.dcon.execute(duck_sql).fetchall()),
            [(1, 10), (2, None)],
        )

        # Comma LATERAL and T-SQL CROSS/OUTER APPLY must NOT get spurious JOIN ... ON TRUE
        self.assertEqual(
            sqlglot.transpile(
                "SELECT a.id, d.x FROM a, LATERAL (SELECT b.x FROM b WHERE b.id = a.id) AS d",
                read="postgres",
                write="duckdb",
            )[0],
            "SELECT a.id, d.x FROM a, LATERAL (SELECT b.x FROM b WHERE b.id = a.id) AS d",
        )
        for apply_kw, expected_join in (
            ("CROSS APPLY", "INNER JOIN LATERAL"),
            ("OUTER APPLY", "LEFT JOIN LATERAL"),
        ):
            with self.subTest(apply=apply_kw):
                apply_duck = sqlglot.transpile(
                    f"SELECT a.id, d.x FROM a {apply_kw} (SELECT b.x FROM b WHERE b.id = a.id) AS d",
                    read="tsql",
                    write="duckdb",
                )[0]
                self.assertIn(expected_join, apply_duck)
                self.assertNotIn("JOIN INNER JOIN", apply_duck)
                self.assertNotIn("JOIN LEFT JOIN", apply_duck)

        # LEFT OUTER / INNER JOIN without ON on plain tables still emits DuckDB comma join
        # (preserving Snowflake cross-join pin) without mutating the AST under copy=False.
        for sql in (
            "SELECT * FROM a LEFT OUTER JOIN b",
            "SELECT * FROM a RIGHT JOIN b",
            "SELECT * FROM a FULL OUTER JOIN b",
            "SELECT * FROM a INNER JOIN b",
        ):
            with self.subTest(sql=sql):
                tree = parse_one(sql)
                before = repr(tree)
                self.assertEqual(tree.sql("duckdb", copy=False), "SELECT * FROM a, b")
                self.assertEqual(repr(tree), before)
                self.assertEqual(tree.sql("postgres"), sql)

    def test_bug4a_hive_float_non_integer_param_no_crash_and_immutability(self) -> None:
        for sql in ("CAST(x AS FLOAT(MAX))", "CAST(x AS FLOAT(10.5))", "CAST(x AS FLOAT(p))"):
            with self.subTest(sql=sql):
                tree = parse_one(sql)
                before = repr(tree)
                out = tree.sql("hive", copy=False)
                self.assertIn("FLOAT", out)
                self.assertEqual(repr(tree), before)

        # Integer FLOAT(N) precision still maps cleanly to FLOAT (<=32) / DOUBLE (>32) without mutation
        for sql, expected_hive in (
            ("CAST(x AS FLOAT(24))", "CAST(x AS FLOAT)"),
            ("CAST(x AS FLOAT(53))", "CAST(x AS DOUBLE)"),
            ("CAST(x AS VARCHAR)", "CAST(x AS STRING)"),
            ("CAST(x AS TEXT(10))", "CAST(x AS VARCHAR(10))"),
            ("CAST(x AS TIMESTAMP(3))", "CAST(x AS TIMESTAMP)"),
        ):
            with self.subTest(hive_dtype=sql):
                tree = parse_one(sql)
                before = repr(tree)
                self.assertEqual(tree.sql("hive", copy=False), expected_hive)
                self.assertEqual(repr(tree), before)

    def test_bug4b_duckdb_copy_false_immutability(self) -> None:
        # 1. timefromparts_sql (both overflow=True Snowflake and default MAKE_TIME paths)
        for sql, dialect in (
            ("SELECT TIME_FROM_PARTS(1, 2, 3, 4)", "snowflake"),
            ("SELECT TIME_FROM_PARTS(1, 2, 3, 4)", "postgres"),
        ):
            with self.subTest(timefromparts=(dialect, sql)):
                tree = parse_one(sql, read=dialect)
                before = repr(tree)
                _ = tree.sql("duckdb", copy=False)
                self.assertEqual(repr(tree), before)

        # 2. tablesample_sql (discrete sample size with non-RESERVOIR method)
        sample_tree = parse_one("SELECT * FROM t TABLESAMPLE BERNOULLI (10 ROWS)")
        sample_before = repr(sample_tree)
        self.assertIn("RESERVOIR", sample_tree.sql("duckdb", copy=False))
        self.assertEqual(repr(sample_tree), sample_before)

        # 3. trim_sql with non-text typed arg (triggers _cast_to_varchar replacement)
        trim_tree = annotate_types(parse_one("SELECT TRIM(123, '1')"), dialect="duckdb")
        trim_before = repr(trim_tree)
        self.assertIn("CAST(123 AS TEXT)", trim_tree.sql("duckdb", copy=False))
        self.assertEqual(repr(trim_tree), trim_before)


if __name__ == "__main__":
    unittest.main()
