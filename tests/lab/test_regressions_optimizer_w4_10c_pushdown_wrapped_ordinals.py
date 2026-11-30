import sqlite3
import unittest

import duckdb

import sqlglot
from sqlglot.optimizer import optimize
from sqlglot.optimizer.journal import Journal, revert
from sqlglot.optimizer.pushdown_projections import (
    projection_reachability,
    prune_projections,
    pushdown_projections,
)
from sqlglot.optimizer.qualify import qualify


class TestRegressionsOptimizerW410cPushdownWrappedOrdinals(unittest.TestCase):
    def test_duckdb_pushdown_preserves_wrapped_order_by_ordinals(self):
        con = duckdb.connect()
        try:
            con.execute(
                "CREATE TABLE t (a INT, b INT, c INT); "
                "INSERT INTO t VALUES (1, 30, 100), (2, 20, 200), (3, 10, 300);"
            )
            schema = {"t": {"a": "INT", "b": "INT", "c": "INT"}}

            cases = [
                ("ORDER BY (1)", "SELECT sub.a FROM (SELECT b, a FROM t ORDER BY (1)) AS sub"),
                ("ORDER BY (2)", "SELECT sub.a FROM (SELECT b, a FROM t ORDER BY (2)) AS sub"),
                ("ORDER BY ((1))", "SELECT sub.a FROM (SELECT b, a FROM t ORDER BY ((1))) AS sub"),
                (
                    "ORDER BY (2) with extra prefix column",
                    "SELECT sub.a FROM (SELECT c, b, a FROM t ORDER BY (2)) AS sub",
                ),
                (
                    "CTE ORDER BY (1)",
                    "WITH sub AS (SELECT b, a FROM t ORDER BY (1)) SELECT sub.a FROM sub",
                ),
                (
                    "CTE ORDER BY (2)",
                    "WITH sub AS (SELECT b, a FROM t ORDER BY (2)) SELECT sub.a FROM sub",
                ),
                (
                    "UNION ALL ORDER BY (1)",
                    "SELECT sub.a FROM (SELECT b, a FROM t UNION ALL SELECT 40, 4 ORDER BY (1)) AS sub",
                ),
                (
                    "UNION ALL ORDER BY (2)",
                    "SELECT sub.a FROM (SELECT b, a FROM t UNION ALL SELECT 40, 4 ORDER BY (2)) AS sub",
                ),
                (
                    "parenthesized subquery ORDER BY (1)",
                    "SELECT sub.a FROM ((SELECT b, a FROM t) ORDER BY (1)) AS sub",
                ),
                (
                    "parenthesized subquery ORDER BY (2)",
                    "SELECT sub.a FROM ((SELECT b, a FROM t) ORDER BY (2)) AS sub",
                ),
            ]

            for label, sql in cases:
                with self.subTest(label=label):
                    orig = con.execute(sql).fetchall()
                    opt_sql = optimize(sql, schema=schema, dialect="duckdb").sql("duckdb")
                    self.assertEqual(con.execute(opt_sql).fetchall(), orig, f"opt: {opt_sql}")
        finally:
            con.close()

    def test_sqlite_pushdown_preserves_wrapped_and_collated_ordinals(self):
        con = sqlite3.connect(":memory:")
        try:
            con.executescript(
                "CREATE TABLE t (a INT, b INT, c INT); "
                "INSERT INTO t VALUES (1, 30, 100), (2, 20, 200), (3, 10, 300);"
            )
            schema = {"t": {"a": "INT", "b": "INT", "c": "INT"}}

            cases = [
                "SELECT sub.a FROM (SELECT b, a FROM t ORDER BY (1)) AS sub",
                "SELECT sub.a FROM (SELECT b, a FROM t ORDER BY (2)) AS sub",
                "SELECT sub.a FROM (SELECT b, a FROM t ORDER BY 1 COLLATE NOCASE) AS sub",
                "SELECT sub.a FROM (SELECT b, a FROM t ORDER BY 2 COLLATE NOCASE) AS sub",
                "SELECT sub.a FROM (SELECT b, a FROM t ORDER BY (2) COLLATE NOCASE) AS sub",
                "SELECT sub.a FROM (SELECT b, a FROM t UNION ALL SELECT 40, 4 ORDER BY 1 COLLATE NOCASE) AS sub",
                "SELECT sub.cnt FROM (SELECT b % 2 AS k, COUNT(*) AS cnt FROM t GROUP BY 1 COLLATE NOCASE) AS sub ORDER BY sub.cnt",
                "SELECT sub.cnt FROM (SELECT a, b % 2 AS k, COUNT(*) AS cnt FROM t GROUP BY 2 COLLATE NOCASE) AS sub ORDER BY sub.cnt",
                "SELECT sub.cnt FROM (SELECT a, b % 2 AS k, COUNT(*) AS cnt FROM t GROUP BY (2) COLLATE NOCASE) AS sub ORDER BY sub.cnt",
                "SELECT sub.cnt FROM (SELECT a, b % 2 AS k, COUNT(*) AS cnt FROM t GROUP BY (2 COLLATE NOCASE)) AS sub ORDER BY sub.cnt",
            ]

            for sql in cases:
                with self.subTest(sql=sql):
                    orig = con.execute(sql).fetchall()
                    opt_sql = optimize(sql, schema=schema, dialect="sqlite").sql("sqlite")
                    self.assertEqual(con.execute(opt_sql).fetchall(), orig, f"opt: {opt_sql}")
        finally:
            con.close()

    def test_pushdown_prunes_trailing_unused_columns_and_reverts_journal(self):
        schema = {"t": {"a": "INT", "b": "INT", "c": "INT"}}

        # Unused columns AFTER the wrapped ORDER BY ordinal are still pruned
        pruned = pushdown_projections(
            qualify(
                sqlglot.parse_one("SELECT sub.a FROM (SELECT a, b, c FROM t ORDER BY (1)) AS sub"),
                schema=schema,
            )
        )
        self.assertEqual(
            pruned.sql(),
            'SELECT "sub"."a" AS "a" FROM (SELECT "t"."a" AS "a" FROM "t" AS "t" ORDER BY (1)) AS "sub"',
        )

        # Non-ordinal arithmetic expression in ORDER BY still allows pruning
        pruned_expr = pushdown_projections(
            qualify(
                sqlglot.parse_one("SELECT sub.a FROM (SELECT b, a FROM t ORDER BY 1 + 0) AS sub"),
                schema=schema,
            )
        )
        self.assertEqual(
            pruned_expr.sql(),
            'SELECT "sub"."a" AS "a" FROM (SELECT "t"."a" AS "a" FROM "t" AS "t" ORDER BY 1 + 0) AS "sub"',
        )

        # Collated GROUP BY ordinal renumbers cleanly and reverts cleanly via Journal
        tree = qualify(
            sqlglot.parse_one(
                "SELECT sub.cnt FROM (SELECT a, b % 2 AS k, COUNT(*) AS cnt FROM t GROUP BY 2 COLLATE NOCASE) AS sub",
                read="sqlite",
            ),
            schema=schema,
            dialect="sqlite",
        )
        before = tree.sql("sqlite")
        reach = projection_reachability(tree, whole_query=False)
        journal: Journal = []
        prune_projections(reach, root=0, journal=journal)
        self.assertEqual(
            tree.sql("sqlite"),
            'SELECT "sub"."cnt" AS "cnt" FROM (SELECT "t"."b" % 2 AS "k", COUNT(*) AS "cnt" FROM "t" AS "t" GROUP BY 1 COLLATE NOCASE) AS "sub"',
        )
        revert(journal)
        self.assertEqual(tree.sql("sqlite"), before)


if __name__ == "__main__":
    unittest.main()
