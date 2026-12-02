import sqlite3
import unittest

import duckdb
import sqlglot
from sqlglot import exp
from sqlglot.optimizer import optimize


class TestAuditR2bSQLiteModRoundtrip(unittest.TestCase):
    """TDD regressions for AUDIT-3 (SQLite native % truncating-modulo roundtrip & optimize)."""

    def test_sqlite_percent_self_roundtrip_and_optimize_live(self):
        sq = sqlite3.connect(":memory:")
        sq.execute("CREATE TABLE t (r REAL, i INTEGER)")
        sq.execute("INSERT INTO t VALUES (1.5, 2), (-1.5, 2), (5.7, 2), (-7.5, 2)")

        # Raw SQLite % self-roundtrip must preserve % (truncates operands to int before mod)
        for q in (
            "SELECT 1.5 % 2",
            "SELECT -1.5 % 2",
            "SELECT 5.7 % 2.5",
            "SELECT -7.5 % 2",
            "SELECT 7 % -2.5",
            "SELECT 7 % 2",
            "SELECT -7 % 2",
        ):
            with self.subTest(mode="roundtrip", q=q):
                rt = sqlglot.transpile(q, read="sqlite", write="sqlite")[0]
                self.assertIn("%", rt)
                self.assertNotIn("MOD(", rt)
                self.assertEqual(sq.execute(rt).fetchall(), sq.execute(q).fetchall())

        # SQLite MOD() must stay MOD() (IEEE-754 float remainder)
        for q in (
            "SELECT MOD(1.5, 2)",
            "SELECT MOD(-7.5, 2)",
            "SELECT MOD(5.7, 2.5)",
        ):
            with self.subTest(mode="mod_func", q=q):
                ast = sqlglot.parse_one(q, read="sqlite")
                self.assertFalse(ast.find(exp.Mod).args.get("truncating"))
                rt = ast.sql("sqlite")
                self.assertIn("MOD(", rt)
                self.assertEqual(sq.execute(rt).fetchall(), sq.execute(q).fetchall())

        # optimize() with REAL column must preserve native SQLite % AND not dedupe % with MOD()
        schema = {"t": {"r": "REAL", "i": "INTEGER"}}
        for q in (
            "SELECT t.r % 2 FROM t ORDER BY t.r",
            "SELECT t.r % t.i FROM t ORDER BY t.r",
            "SELECT t.r FROM t WHERE t.r % 2 = 1 AND MOD(t.r, 2) = 1 ORDER BY t.r",
            "SELECT t.r FROM t WHERE t.r % 2 = 1 AND MOD(t.r, 2) <> 1 ORDER BY t.r",
        ):
            with self.subTest(mode="optimize", q=q):
                opt = optimize(
                    sqlglot.parse_one(q, read="sqlite"), schema=schema, dialect="sqlite"
                ).sql("sqlite")
                self.assertEqual(sq.execute(opt).fetchall(), sq.execute(q).fetchall())

    def test_cross_dialect_float_mod_to_sqlite_still_uses_mod_live(self):
        ddb = duckdb.connect()
        sq = sqlite3.connect(":memory:")

        for src, q in (
            ("duckdb", "SELECT 1.5 % 2"),
            ("duckdb", "SELECT -7.5 % 2"),
            ("duckdb", "SELECT 7 % -2.5"),
            ("postgres", "SELECT 1.5 % 2"),
            ("postgres", "SELECT MOD(5.7, 2.5)"),
            ("mysql", "SELECT 1.5 % 2"),
        ):
            with self.subTest(src=src, q=q):
                ast = sqlglot.parse_one(q, read=src)
                self.assertFalse(ast.find(exp.Mod).args.get("truncating"))
                sqlite_sql = ast.sql("sqlite")
                self.assertIn("MOD(", sqlite_sql)
                if src == "duckdb":
                    self.assertAlmostEqual(
                        float(sq.execute(sqlite_sql).fetchone()[0]),
                        float(ddb.execute(q).fetchone()[0]),
                        places=9,
                    )


if __name__ == "__main__":
    unittest.main()
