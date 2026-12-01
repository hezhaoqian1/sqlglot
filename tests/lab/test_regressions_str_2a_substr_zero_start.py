import sqlite3
import unittest

import duckdb

import sqlglot
from sqlglot import exp


class TestRegressionsStr2aSubstrZeroStart(unittest.TestCase):
    def test_zero_start_and_negative_length_live_duckdb_and_sqlite_parity(self) -> None:
        dcon = duckdb.connect()
        scon = sqlite3.connect(":memory:")
        try:
            for con in (dcon, scon):
                con.execute("CREATE TABLE t (id INT, s TEXT, p INT, n INT)")
                con.execute(
                    "INSERT INTO t VALUES "
                    "(1, 'abcde', 0, 2), "
                    "(2, 'abcde', 1, 2), "
                    "(3, 'abcde', -2, 2), "
                    "(4, 'abcde', 3, -1), "
                    "(5, 'abcde', 0, -5), "
                    "(6, 'abcde', 2, 0), "
                    "(7, 'abcde', NULL, 2), "
                    "(8, 'abcde', 1, NULL)"
                )

            expected_rows = [
                (1, "ab"),  # start=0 treated as 1 (NOT DuckDB/SQLite's 'a'!)
                (2, "ab"),
                (3, "de"),
                (4, ""),  # negative length returns '' (NOT DuckDB/SQLite's backward 'b'!)
                (5, ""),
                (6, ""),
                (7, None),
                (8, None),
            ]

            for src in ("bigquery", "oracle", "hive", "spark2", "spark", "databricks", "snowflake"):
                for fn in ("SUBSTR", "SUBSTRING"):
                    # Dynamic columns p, n
                    q_dyn = f"SELECT id, {fn}(s, p, n) FROM t ORDER BY id"
                    tree_dyn = sqlglot.parse_one(q_dyn, read=src)
                    sub_dyn = tree_dyn.find(exp.Substring)
                    self.assertIsNotNone(sub_dyn)
                    assert sub_dyn is not None
                    self.assertTrue(sub_dyn.args.get("zero_start"))

                    duck_dyn = tree_dyn.sql("duckdb")
                    sqlite_dyn = tree_dyn.sql("sqlite")
                    self.assertEqual(dcon.execute(duck_dyn).fetchall(), expected_rows)
                    self.assertEqual(scon.execute(sqlite_dyn).fetchall(), expected_rows)

                    # Literal start=0, length=2 -> clean literal 1 (not bloated CASE), returns 'ab'
                    q_lit0 = f"SELECT {fn}('abcde', 0, 2)"
                    duck_lit0 = sqlglot.transpile(q_lit0, read=src, write="duckdb")[0]
                    sqlite_lit0 = sqlglot.transpile(q_lit0, read=src, write="sqlite")[0]
                    self.assertEqual(duck_lit0, "SELECT SUBSTRING('abcde', 1, 2)")
                    self.assertEqual(sqlite_lit0, "SELECT SUBSTRING('abcde', 1, 2)")
                    self.assertEqual(dcon.execute(duck_lit0).fetchone(), ("ab",))
                    self.assertEqual(scon.execute(sqlite_lit0).fetchone(), ("ab",))

                    # Literal start=3, length=-1 -> clean literal 0, returns '' (not 'b')
                    q_neglen = f"SELECT {fn}('abcde', 3, -1)"
                    duck_neglen = sqlglot.transpile(q_neglen, read=src, write="duckdb")[0]
                    sqlite_neglen = sqlglot.transpile(q_neglen, read=src, write="sqlite")[0]
                    self.assertEqual(duck_neglen, "SELECT SUBSTRING('abcde', 3, 0)")
                    self.assertEqual(sqlite_neglen, "SELECT SUBSTRING('abcde', 3, 0)")
                    self.assertEqual(dcon.execute(duck_neglen).fetchone(), ("",))
                    self.assertEqual(scon.execute(sqlite_neglen).fetchone(), ("",))

                    # Parenthesized literals (0) and (-2)
                    q_paren = f"SELECT {fn}('abcde', (0), 2), {fn}('abcde', 3, (-2))"
                    duck_paren = sqlglot.transpile(q_paren, read=src, write="duckdb")[0]
                    sqlite_paren = sqlglot.transpile(q_paren, read=src, write="sqlite")[0]
                    self.assertEqual(dcon.execute(duck_paren).fetchone(), ("ab", ""))
                    self.assertEqual(scon.execute(sqlite_paren).fetchone(), ("ab", ""))
        finally:
            dcon.close()
            scon.close()

    def test_copy_false_does_not_corrupt_ast_parents(self) -> None:
        for src in ("spark", "snowflake", "bigquery", "oracle", "hive"):
            tree = sqlglot.parse_one("SELECT SUBSTR(s, p, n) FROM t", read=src)
            sub = tree.find(exp.Substring)
            assert sub is not None
            start_node = sub.args["start"]
            length_node = sub.args["length"]
            before = repr(tree)

            for target in ("duckdb", "sqlite"):
                first = tree.sql(dialect=target, copy=False)
                second = tree.sql(dialect=target, copy=False)
                self.assertEqual(first, second)
                self.assertEqual(repr(tree), before)
                self.assertIs(start_node.parent, sub)
                self.assertIs(length_node.parent, sub)

    def test_non_zero_start_dialects_preserve_native_semantics(self) -> None:
        # DuckDB/SQLite/Postgres native SUBSTRING('abcde', 0, 2) must NOT be rewritten to 1
        dcon = duckdb.connect()
        scon = sqlite3.connect(":memory:")
        try:
            for src in ("duckdb", "sqlite", "postgres"):
                duck_sql = sqlglot.transpile(
                    "SELECT SUBSTRING('abcde', 0, 2)", read=src, write="duckdb"
                )[0]
                sqlite_sql = sqlglot.transpile(
                    "SELECT SUBSTRING('abcde', 0, 2)", read=src, write="sqlite"
                )[0]
                self.assertEqual(duck_sql, "SELECT SUBSTRING('abcde', 0, 2)")
                self.assertEqual(sqlite_sql, "SELECT SUBSTRING('abcde', 0, 2)")
                self.assertEqual(dcon.execute(duck_sql).fetchone(), ("a",))
                self.assertEqual(scon.execute(sqlite_sql).fetchone(), ("a",))

            # Malformed 1-arg Substring renders cleanly without crashing
            malformed = exp.Substring(this=exp.column("s"), zero_start=True)
            self.assertEqual(malformed.sql("duckdb"), "SUBSTRING(s)")
            self.assertEqual(malformed.sql("sqlite"), "SUBSTRING(s)")
        finally:
            dcon.close()
            scon.close()


if __name__ == "__main__":
    unittest.main()
