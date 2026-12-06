from __future__ import annotations

import sqlite3
import unittest

import duckdb

import sqlglot
from sqlglot import exp
from sqlglot.optimizer import optimize
from sqlglot.optimizer.eliminate_subqueries import eliminate_subqueries
from sqlglot.optimizer.scope import build_scope


class TestAuditFix2OptimizerSemiRecursive(unittest.TestCase):
    def test_audit1_semi_join_external_columns_and_live_duckdb_parity(self) -> None:
        # Direct Scope.external_columns unit checks
        q_where = sqlglot.parse_one(
            "SELECT 1 FROM w SEMI JOIN b AS d ON w.a = d.a WHERE d.a = 1",
            read="duckdb",
        )
        root = build_scope(q_where)
        assert root is not None
        ext_where = [c.sql("duckdb") for c in root.external_columns]
        self.assertEqual(ext_where, ["d.a"])

        # Nested EXISTS inside SEMI JOIN ON still binds to local semi-join RHS `d`, NOT external
        q_on_sub = sqlglot.parse_one(
            "SELECT 1 FROM w SEMI JOIN b AS d ON w.a = d.a "
            "AND EXISTS (SELECT 1 FROM u WHERE u.a = d.a)",
            read="duckdb",
        )
        root_on = build_scope(q_on_sub)
        assert root_on is not None
        self.assertEqual(root_on.external_columns, [])

        # Nested EXISTS inside WHERE (outside ON) correlates to outer `d`
        q_where_sub = sqlglot.parse_one(
            "SELECT 1 FROM w SEMI JOIN b AS d ON w.a = d.a "
            "WHERE EXISTS (SELECT 1 FROM u WHERE u.a = d.a)",
            read="duckdb",
        )
        root_where_sub = build_scope(q_where_sub)
        assert root_where_sub is not None
        self.assertEqual([c.sql("duckdb") for c in root_where_sub.external_columns], ["d.a"])

        with duckdb.connect() as con:
            con.execute("CREATE TABLE t AS SELECT 1 AS a, 10 AS b UNION ALL SELECT 2, 20")
            con.execute("CREATE TABLE v AS SELECT 1 AS a UNION ALL SELECT 2 AS a")
            con.execute("CREATE TABLE w AS SELECT 1 AS a, 999 AS b UNION ALL SELECT 2, 999")
            con.execute("CREATE TABLE b AS SELECT 1 AS a UNION ALL SELECT 2 AS a")
            con.execute("CREATE TABLE z AS SELECT 1 AS a, 10 AS b UNION ALL SELECT 2, 20")
            con.execute("CREATE TABLE u AS SELECT 1 AS a UNION ALL SELECT 2 AS a")
            con.execute("CREATE TABLE x AS SELECT 1 AS a UNION ALL SELECT 2 AS a")
            con.execute("CREATE TABLE y AS SELECT 1 AS a UNION ALL SELECT 2 AS a")

            schema = {
                "t": {"a": "INT", "b": "INT"},
                "v": {"a": "INT"},
                "w": {"a": "INT", "b": "INT"},
                "b": {"a": "INT"},
                "z": {"a": "INT", "b": "INT"},
                "u": {"a": "INT"},
                "x": {"a": "INT"},
                "y": {"a": "INT"},
            }

            # 1a. eliminate_joins must NOT delete outer LEFT JOIN `d` referenced in WHERE
            q1a = (
                "SELECT t.a FROM t "
                "LEFT JOIN (SELECT DISTINCT v.a AS a FROM v) AS d ON t.a = d.a "
                "WHERE EXISTS (SELECT 1 FROM w SEMI JOIN b AS d ON w.a = d.a WHERE d.a = 1)"
            )
            orig_1a = sorted(con.execute(q1a).fetchall())
            opt_1a = optimize(
                sqlglot.parse_one(q1a, read="duckdb"), schema=schema, dialect="duckdb"
            ).sql("duckdb")
            self.assertEqual(sorted(con.execute(opt_1a).fetchall()), orig_1a)

            # 1a-nested. Outer `d` referenced via doubly-nested EXISTS in WHERE
            q1a_nested = (
                "SELECT t.a FROM t "
                "LEFT JOIN (SELECT DISTINCT v.a AS a FROM v) AS d ON t.a = d.a "
                "WHERE EXISTS ("
                "  SELECT 1 FROM w SEMI JOIN b AS d ON w.a = d.a "
                "  WHERE EXISTS (SELECT 1 FROM u WHERE u.a = d.a AND d.a = 1)"
                ")"
            )
            orig_1a_n = sorted(con.execute(q1a_nested).fetchall())
            opt_1a_n = optimize(
                sqlglot.parse_one(q1a_nested, read="duckdb"), schema=schema, dialect="duckdb"
            ).sql("duckdb")
            self.assertEqual(sorted(con.execute(opt_1a_n).fetchall()), orig_1a_n)

            # Positive control: outer LEFT JOIN `d` truly unused (SEMI JOIN only uses own ON) IS eliminated
            q1a_pos = (
                "SELECT t.a FROM t "
                "LEFT JOIN (SELECT DISTINCT v.a AS a FROM v) AS d ON t.a = d.a "
                "WHERE EXISTS ("
                "  SELECT 1 FROM w SEMI JOIN b AS d ON w.a = d.a "
                "  AND EXISTS (SELECT 1 FROM u WHERE u.a = d.a)"
                ")"
            )
            orig_pos = sorted(con.execute(q1a_pos).fetchall())
            opt_pos = optimize(
                sqlglot.parse_one(q1a_pos, read="duckdb"), schema=schema, dialect="duckdb"
            ).sql("duckdb")
            self.assertEqual(sorted(con.execute(opt_pos).fetchall()), orig_pos)
            self.assertNotIn("LEFT JOIN", opt_pos)

            # 1b. unnest_subqueries must NOT hoist correlated scalar subquery as uncorrelated
            q1b = (
                "SELECT t.a FROM t "
                "WHERE t.b = ("
                "  SELECT MAX(z.b) FROM z SEMI JOIN w AS t ON z.a = t.a WHERE z.b = t.b"
                ")"
            )
            orig_1b = sorted(con.execute(q1b).fetchall())
            opt_1b = optimize(
                sqlglot.parse_one(q1b, read="duckdb"), schema=schema, dialect="duckdb"
            ).sql("duckdb")
            self.assertEqual(sorted(con.execute(opt_1b).fetchall()), orig_1b)

            # 1b with `w` lacking column `b` (also exercises qualify_columns)
            schema_w_no_b = {**schema, "w": {"a": "INT"}}
            opt_1b_no_b = optimize(
                sqlglot.parse_one(q1b, read="duckdb"), schema=schema_w_no_b, dialect="duckdb"
            ).sql("duckdb")
            self.assertEqual(sorted(con.execute(opt_1b_no_b).fetchall()), orig_1b)

            # 1c. merge_subqueries must not leave dangling correlated WHERE references
            q1c = (
                "SELECT x.a FROM x "
                "JOIN (SELECT y.a AS k FROM y) AS c ON x.a = c.k "
                "WHERE EXISTS (SELECT 1 FROM z SEMI JOIN w AS c ON z.a = c.a WHERE z.a = c.k)"
            )
            orig_1c = sorted(con.execute(q1c).fetchall())
            opt_1c = optimize(
                sqlglot.parse_one(q1c, read="duckdb"), schema=schema, dialect="duckdb"
            ).sql("duckdb")
            self.assertEqual(sorted(con.execute(opt_1c).fetchall()), orig_1c)

    def test_audit3_recursive_cte_not_deduplicated_against_derived_table(self) -> None:
        # 3a. SQLite WITH RECURSIVE + LIMIT/OFFSET: fixpoint [(2,)] != 1-step [(3,)]
        q3a = (
            "WITH RECURSIVE a AS ("
            "  SELECT 1 AS n UNION ALL SELECT n + 1 FROM a WHERE n < 3 LIMIT 1 OFFSET 1"
            ") "
            "SELECT sub.n FROM ("
            "  SELECT 1 AS n UNION ALL SELECT n + 1 FROM a WHERE n < 3 LIMIT 1 OFFSET 1"
            ") AS sub"
        )
        with sqlite3.connect(":memory:") as scon:
            orig_3a = scon.execute(q3a).fetchall()
            self.assertEqual(orig_3a, [(3,)])
            opt_3a = optimize(sqlglot.parse_one(q3a, read="sqlite"), dialect="sqlite").sql("sqlite")
            self.assertEqual(scon.execute(opt_3a).fetchall(), orig_3a)

        # 3b. DuckDB WITH RECURSIVE USING KEY (k): fixpoint [(1, 30)] != 1-step [(1, 10)]
        q3b = (
            "WITH RECURSIVE a USING KEY (k) AS ("
            "  SELECT 1 AS k, 10 AS v UNION SELECT 1 AS k, v + 10 FROM a WHERE v < 30"
            ") "
            "SELECT sub.k, sub.v FROM ("
            "  SELECT 1 AS k, 10 AS v UNION SELECT 1 AS k, v + 10 FROM a WHERE v < 30"
            ") AS sub ORDER BY sub.v"
        )
        with duckdb.connect() as dcon:
            orig_3b = dcon.execute(q3b).fetchall()
            self.assertEqual(orig_3b, [(1, 10)])
            opt_3b = optimize(sqlglot.parse_one(q3b, read="duckdb"), dialect="duckdb").sql("duckdb")
            self.assertEqual(dcon.execute(opt_3b).fetchall(), orig_3b)

            # 3c. Positive control: non-recursive base CTE inside WITH RECURSIVE still deduplicates
            dcon.execute("CREATE TABLE t AS SELECT 1 AS a UNION ALL SELECT 2 AS a")
            q3c = (
                "WITH RECURSIVE "
                "  base AS (SELECT t.a FROM t GROUP BY t.a), "
                "  rec AS (SELECT a FROM base UNION ALL SELECT a + 1 FROM rec WHERE a < 3) "
                "SELECT sub.a, rec.a AS ra "
                "FROM (SELECT t.a FROM t GROUP BY t.a) AS sub "
                "JOIN rec ON sub.a = rec.a ORDER BY sub.a, rec.a"
            )
            orig_3c = dcon.execute(q3c).fetchall()
            elim_3c = eliminate_subqueries(sqlglot.parse_one(q3c, read="duckdb"))
            with_clause = elim_3c.args.get("with_")
            assert isinstance(with_clause, exp.With)
            self.assertEqual(len(with_clause.expressions), 2)
            opt_3c = optimize(
                sqlglot.parse_one(q3c, read="duckdb"),
                schema={"t": {"a": "INT"}},
                dialect="duckdb",
            ).sql("duckdb")
            self.assertEqual(dcon.execute(opt_3c).fetchall(), orig_3c)


if __name__ == "__main__":
    unittest.main()
