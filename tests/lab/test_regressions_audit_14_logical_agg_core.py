import sqlite3
import unittest

import duckdb

import sqlglot
from sqlglot import exp
from sqlglot.optimizer.annotate_types import annotate_types


class TestAudit14LogicalAggCore(unittest.TestCase):
    def setUp(self) -> None:
        self.duck = duckdb.connect(":memory:")
        self.sqlite = sqlite3.connect(":memory:")

    def tearDown(self) -> None:
        self.duck.close()
        self.sqlite.close()

    def test_order_inside_logical_agg_unwrapped_all_dialects(self) -> None:
        cases = [
            ("sqlite", "SELECT MAX(x > 0) FROM t", "SELECT MIN(x > 0) FROM t"),
            ("mysql", "SELECT MAX(x > 0) FROM t", "SELECT MIN(x > 0) FROM t"),
            ("doris", "SELECT MAX(x > 0) FROM t", "SELECT MIN(x > 0) FROM t"),
            ("starrocks", "SELECT MAX(x > 0) FROM t", "SELECT MIN(x > 0) FROM t"),
            ("singlestore", "SELECT MAX(x > 0) FROM t", "SELECT MIN(x > 0) FROM t"),
            ("hive", "SELECT MAX(x > 0) FROM t", "SELECT MIN(x > 0) FROM t"),
            ("clickhouse", "SELECT maxOrNull(x > 0) FROM t", "SELECT minOrNull(x > 0) FROM t"),
            (
                "oracle",
                "SELECT MAX(CASE WHEN x > 0 THEN 1 WHEN NOT (x > 0) THEN 0 END) FROM t",
                "SELECT MIN(CASE WHEN x > 0 THEN 1 WHEN NOT (x > 0) THEN 0 END) FROM t",
            ),
            (
                "teradata",
                "SELECT MAX(CASE WHEN x > 0 THEN 1 WHEN NOT (x > 0) THEN 0 END) FROM t",
                "SELECT MIN(CASE WHEN x > 0 THEN 1 WHEN NOT (x > 0) THEN 0 END) FROM t",
            ),
            (
                "dremio",
                "SELECT MAX(CASE WHEN x > 0 THEN 1 WHEN NOT (x > 0) THEN 0 END) FROM t",
                "SELECT MIN(CASE WHEN x > 0 THEN 1 WHEN NOT (x > 0) THEN 0 END) FROM t",
            ),
            (
                "tsql",
                "SELECT CAST(MAX(CASE WHEN x > 0 THEN 1 WHEN NOT (x > 0) THEN 0 END) AS BIT) FROM t",
                "SELECT CAST(MIN(CASE WHEN x > 0 THEN 1 WHEN NOT (x > 0) THEN 0 END) AS BIT) FROM t",
            ),
        ]
        for dialect, exp_or, exp_and in cases:
            with self.subTest(dialect=dialect):
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT BOOL_OR(x > 0 ORDER BY y) FROM t",
                        read="duckdb",
                        write=dialect,
                    )[0],
                    exp_or,
                )
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT BOOL_AND(x > 0 ORDER BY y DESC) FROM t",
                        read="duckdb",
                        write=dialect,
                    )[0],
                    exp_and,
                )

    def test_distinct_with_outer_order_and_ignore_nulls(self) -> None:
        self.assertEqual(
            sqlglot.transpile(
                "SELECT BOOL_OR(DISTINCT x > 0 ORDER BY y) FROM t",
                read="duckdb",
                write="sqlite",
            )[0],
            "SELECT MAX(DISTINCT x > 0) FROM t",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT BOOL_AND(DISTINCT x > 0 IGNORE NULLS ORDER BY y) FROM t",
                read="duckdb",
                write="teradata",
            )[0],
            "SELECT MIN(DISTINCT CASE WHEN x > 0 THEN 1 WHEN NOT (x > 0) THEN 0 END) FROM t",
        )
        # Programmatic unhoisted Order(IgnoreNulls(Distinct(...))) directly covers dialect.py unwrap
        unhoisted = exp.LogicalAnd(
            this=exp.Order(
                this=exp.IgnoreNulls(
                    this=exp.Distinct(
                        expressions=[exp.GT(this=exp.column("x"), expression=exp.Literal.number(0))]
                    )
                ),
                expressions=[exp.Ordered(this=exp.column("y"))],
            )
        )
        self.assertEqual(
            unhoisted.sql("oracle"),
            "MIN(DISTINCT CASE WHEN x > 0 THEN 1 WHEN NOT (x > 0) THEN 0 END)",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT BOOL_OR(DISTINCT x > 0 ORDER BY y) FROM t",
                read="duckdb",
                write="clickhouse",
            )[0],
            "SELECT maxDistinctOrNull(x > 0) FROM t",
        )
        # Empty Order(this=None) guard
        empty_order = exp.LogicalOr(this=exp.Order())
        self.assertEqual(empty_order.sql("oracle"), "MAX()")
        self.assertEqual(empty_order.sql("sqlite"), "MAX()")

    def test_order_unwrap_live_duckdb_vs_sqlite_parity(self) -> None:
        self.duck.execute("CREATE TABLE t (g INT, x INT, y INT)")
        self.sqlite.execute("CREATE TABLE t (g INT, x INT, y INT)")
        rows = [
            (1, 0, 1),
            (1, -2, 2),
            (2, 0, 1),
            (2, 5, 2),
            (3, None, 1),
            (3, None, 2),
            (4, 3, 1),
            (4, None, 2),
        ]
        self.duck.executemany("INSERT INTO t VALUES (?, ?, ?)", rows)
        self.sqlite.executemany("INSERT INTO t VALUES (?, ?, ?)", rows)

        sql = (
            "SELECT g, BOOL_OR(x > 0 ORDER BY y), BOOL_AND(x > 0 ORDER BY y DESC),"
            " BOOL_OR(DISTINCT x > 0 ORDER BY x > 0), BOOL_AND(DISTINCT x > 0 ORDER BY x > 0)"
            " FROM t GROUP BY g ORDER BY g"
        )
        expected = self.duck.execute(sql).fetchall()
        sqlite_sql = sqlglot.transpile(sql, read="duckdb", write="sqlite")[0]
        actual = [
            tuple(r[0:1]) + tuple(None if v is None else bool(v) for v in r[1:])
            for r in self.sqlite.execute(sqlite_sql).fetchall()
        ]
        self.assertEqual(actual, expected)

        # Empty table returns NULL (never 0/FALSE)
        self.duck.execute("CREATE TABLE empty_t (x INT, y INT)")
        self.sqlite.execute("CREATE TABLE empty_t (x INT, y INT)")
        empty_sql = "SELECT BOOL_OR(x > 0 ORDER BY y), BOOL_AND(x > 0 ORDER BY y) FROM empty_t"
        self.assertEqual(self.duck.execute(empty_sql).fetchall(), [(None, None)])
        self.assertEqual(
            self.sqlite.execute(
                sqlglot.transpile(empty_sql, read="duckdb", write="sqlite")[0]
            ).fetchall(),
            [(None, None)],
        )

    def test_non_predicate_boolean_functions_not_compared_to_zero(self) -> None:
        self.assertEqual(
            sqlglot.transpile(
                "SELECT BOOL_OR(JSON_EXISTS(doc, '$.a')) FROM t",
                read="oracle",
                write="oracle",
            )[0],
            "SELECT MAX(CASE WHEN JSON_EXISTS(doc, '$.a') THEN 1"
            " WHEN NOT (JSON_EXISTS(doc, '$.a')) THEN 0 END) FROM t",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT BOOL_OR(STARTS_WITH(s, 'ab')) FROM t",
                read="duckdb",
                write="dremio",
            )[0],
            "SELECT MAX(CASE WHEN STARTS_WITH(s, 'ab') THEN 1"
            " WHEN NOT (STARTS_WITH(s, 'ab')) THEN 0 END) FROM t",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT BOOL_AND(ENDS_WITH(s, 'z')) FROM t",
                read="duckdb",
                write="sqlite",
            )[0],
            "SELECT MIN(LENGTH(s) >= LENGTH('z')"
            " AND SUBSTRING(s, LENGTH(s) - LENGTH('z') + 1) = 'z') FROM t",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT BOOL_OR(CONTAINS(s, 'k')) FROM t",
                read="snowflake",
                write="dremio",
            )[0],
            "SELECT MAX(CASE WHEN CONTAINS(s, 'k') THEN 1"
            " WHEN NOT (CONTAINS(s, 'k')) THEN 0 END) FROM t",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT BOOL_OR(BOOLAND(a, b)) FROM t",
                read="snowflake",
                write="oracle",
            )[0],
            "SELECT MAX(CASE WHEN (ROUND(a) <> 0 AND ROUND(b) <> 0) THEN 1"
            " WHEN NOT (ROUND(a) <> 0 AND ROUND(b) <> 0) THEN 0 END) FROM t",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT BOOL_OR(BOOLOR(a, b)) FROM t",
                read="snowflake",
                write="oracle",
            )[0],
            "SELECT MAX(CASE WHEN (ROUND(a) <> 0 OR ROUND(b) <> 0) THEN 1"
            " WHEN NOT (ROUND(a) <> 0 OR ROUND(b) <> 0) THEN 0 END) FROM t",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT BOOL_OR(BOOLNOT(a)) FROM t",
                read="snowflake",
                write="oracle",
            )[0],
            "SELECT MAX(CASE WHEN ROUND(a) = 0 THEN 1 WHEN NOT (ROUND(a) = 0) THEN 0 END) FROM t",
        )
        # Programmatic JSONBExists
        jb = exp.LogicalOr(
            this=exp.JSONBExists(this=exp.column("doc"), path=exp.Literal.string("a"))
        )
        self.assertNotIn("<> 0", jb.sql("dremio"))

    def test_annotated_boolean_column_dremio_oracle_vs_tsql_and_sqlite(self) -> None:
        expr = sqlglot.parse_one("SELECT BOOL_OR(t.flag) FROM t", read="duckdb")
        annotated = annotate_types(expr.copy(), schema={"t": {"flag": "BOOLEAN"}})

        self.assertEqual(
            annotated.sql("dremio"),
            "SELECT MAX(CASE WHEN t.flag THEN 1 WHEN NOT (t.flag) THEN 0 END) FROM t",
        )
        self.assertEqual(
            annotated.sql("oracle"),
            "SELECT MAX(CASE WHEN t.flag THEN 1 WHEN NOT (t.flag) THEN 0 END) FROM t",
        )
        self.assertEqual(
            annotated.sql("teradata"),
            "SELECT MAX(CASE WHEN t.flag THEN 1 WHEN NOT (t.flag) THEN 0 END) FROM t",
        )
        # T-SQL BIT columns are NOT valid search conditions (Msg 4145) -> keep <> 0 / = 0
        self.assertEqual(
            annotated.sql("tsql"),
            "SELECT CAST(MAX(CASE WHEN t.flag <> 0 THEN 1 WHEN t.flag = 0 THEN 0 END) AS BIT) FROM t",
        )
        # SQLite/MySQL typed BOOL/BOOLEAN columns may store non-0/1 ints -> keep <> 0
        self.assertEqual(annotated.sql("sqlite"), "SELECT MAX(t.flag <> 0) FROM t")
        self.assertEqual(annotated.sql("mysql"), "SELECT MAX(t.flag <> 0) FROM t")
        # Hive native BOOLEAN column skips redundant CAST
        self.assertEqual(annotated.sql("hive"), "SELECT MAX(t.flag) FROM t")

        # Live DuckDB execution of Dremio CASE WHEN on real BOOLEAN column (incl. all-NULL & empty)
        self.duck.execute("CREATE TABLE bt (g INT, flag BOOLEAN)")
        self.duck.executemany(
            "INSERT INTO bt VALUES (?, ?)",
            [(1, False), (1, None), (2, False), (2, True), (3, None)],
        )
        q = annotate_types(
            sqlglot.parse_one(
                "SELECT bt.g, BOOL_OR(bt.flag), BOOL_AND(bt.flag) FROM bt GROUP BY bt.g ORDER BY bt.g",
                read="duckdb",
            ),
            schema={"bt": {"g": "INT", "flag": "BOOLEAN"}},
        )
        dremio_sql = q.sql("dremio")
        self.assertNotIn("<> 0", dremio_sql)
        self.assertEqual(
            [
                (r[0], None if r[1] is None else bool(r[1]), None if r[2] is None else bool(r[2]))
                for r in self.duck.execute(dremio_sql).fetchall()
            ],
            [(1, False, False), (2, True, False), (3, None, None)],
        )

    def test_copy_false_immutability(self) -> None:
        expr = sqlglot.parse_one("SELECT BOOL_OR(DISTINCT x > 0 ORDER BY y) FROM t", read="duckdb")
        agg = expr.find(exp.LogicalOr)
        assert agg is not None
        child = agg.this
        for dialect in ("oracle", "sqlite", "tsql", "clickhouse", "dremio"):
            s1 = expr.sql(dialect=dialect, copy=False)
            s2 = expr.sql(dialect=dialect, copy=False)
            self.assertEqual(s1, s2)
            self.assertIs(child.parent, agg)


if __name__ == "__main__":
    unittest.main()
