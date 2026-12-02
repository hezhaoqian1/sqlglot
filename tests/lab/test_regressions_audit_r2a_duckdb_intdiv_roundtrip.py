import unittest

import duckdb
import sqlglot
from sqlglot import exp
from sqlglot.optimizer import optimize
from sqlglot.optimizer.annotate_types import annotate_types


class TestAuditR2aDuckDBIntDivRoundtrip(unittest.TestCase):
    """TDD regressions for AUDIT-2 (DuckDB native // float-division self-roundtrip)."""

    def test_duckdb_intdiv_self_roundtrip_and_optimize_live(self):
        con = duckdb.connect()
        con.execute("CREATE TABLE t (a DOUBLE, b INT, c INT)")
        con.execute("INSERT INTO t VALUES (7.5, 2, 7), (-7.5, 2, -7), (7.0, 2, 7)")

        # Raw self-roundtrip without annotate_types
        for q in (
            "SELECT 7.5 // 2",
            "SELECT -7.5 // 2",
            "SELECT 7 // 2.0",
            "SELECT 7.5 // 2.0",
            "SELECT 7 // 2",
            "SELECT -7 // 2",
            "SELECT (7.5 + 0.5) // 2",
            "SELECT 7.5 // (2 // 2)",
            "SELECT -7.5 // 2 + 1",
        ):
            with self.subTest(mode="roundtrip", q=q):
                rt = sqlglot.transpile(q, read="duckdb", write="duckdb")[0]
                self.assertIn("//", rt)
                self.assertEqual(con.execute(rt).fetchall(), con.execute(q).fetchall())

        # Annotated & optimized DuckDB queries with typed DOUBLE / INT columns
        schema = {"t": {"a": "DOUBLE", "b": "INT", "c": "INT"}}
        for q in (
            "SELECT t.a // t.b FROM t ORDER BY t.a",
            "SELECT t.c // t.b FROM t ORDER BY t.c",
            "SELECT CAST(t.c AS DOUBLE) // t.b FROM t ORDER BY t.c",
        ):
            with self.subTest(mode="optimize", q=q):
                opt = optimize(
                    sqlglot.parse_one(q, read="duckdb"), schema=schema, dialect="duckdb"
                ).sql("duckdb")
                self.assertIn("//", opt)
                self.assertEqual(con.execute(opt).fetchall(), con.execute(q).fetchall())

        # Upstream AST type contract: DuckDB `a // b` remains exp.IntDiv
        ast = sqlglot.parse_one("a // b", read="duckdb")
        ast.assert_is(exp.IntDiv)
        self.assertTrue(ast.args.get("typed"))

    def test_cross_dialect_truncating_div_to_duckdb_still_truncates_live(self):
        con = duckdb.connect()

        cases = [
            ("postgres", "SELECT DIV(7.5, 2)", 3),
            ("postgres", "SELECT DIV(-7.5, 2)", -3),
            ("mysql", "SELECT 7.5 DIV 2", 3),
            ("mysql", "SELECT -7.5 DIV 2", -3),
        ]
        for src, q, expected in cases:
            with self.subTest(src=src, q=q):
                ast = sqlglot.parse_one(q, read=src)
                self.assertFalse(ast.find(exp.IntDiv).args.get("typed"))
                duck_sql = ast.sql("duckdb")
                self.assertIn("TRUNC(", duck_sql)
                self.assertEqual(con.execute(duck_sql).fetchone()[0], expected)

        # Annotated Postgres DIV(a, b) & MySQL a DIV b with DOUBLE column still lower to CAST(TRUNC(...))
        ann_pg = annotate_types(
            sqlglot.parse_one("SELECT DIV(t.a, t.b) FROM t", read="postgres"),
            schema={"t": {"a": "DOUBLE", "b": "INT"}},
            dialect="postgres",
        )
        self.assertEqual(
            ann_pg.sql("duckdb"), "SELECT CAST(CAST(TRUNC(t.a / t.b) AS BIGINT) AS DECIMAL) FROM t"
        )
        ann_mysql = annotate_types(
            sqlglot.parse_one("SELECT t.a DIV t.b FROM t", read="mysql"),
            schema={"t": {"a": "DOUBLE", "b": "INT"}},
            dialect="mysql",
        )
        self.assertEqual(ann_mysql.sql("duckdb"), "SELECT CAST(TRUNC(t.a / t.b) AS BIGINT) FROM t")


if __name__ == "__main__":
    unittest.main()
