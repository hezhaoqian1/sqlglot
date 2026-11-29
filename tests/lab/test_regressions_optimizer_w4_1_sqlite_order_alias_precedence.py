import sqlite3
import unittest

from sqlglot import parse_one
from sqlglot.errors import OptimizeError
from sqlglot.optimizer import optimize


class TestW41SQLiteOrderAliasPrecedence(unittest.TestCase):
    def test_sqlite_live_order_by_alias_vs_source_equivalence(self):
        con = sqlite3.connect(":memory:")
        try:
            con.execute("CREATE TABLE t (id INT, v INT, g INT, s TEXT)")
            con.executemany(
                "INSERT INTO t VALUES (?, ?, ?, ?)",
                [(1, 30, 1, "c"), (2, 10, 1, "A"), (3, 20, 2, "b")],
            )
            con.execute("CREATE TABLE u (uid INT, v INT)")
            con.executemany("INSERT INTO u VALUES (?, ?)", [(1, 10), (2, 20), (3, 30)])
            con.execute("CREATE TABLE w (wid INT, v INT)")
            con.executemany("INSERT INTO w VALUES (?, ?)", [(1, 100), (2, 200), (3, 300)])

            schema = {
                "t": {"id": "INT", "v": "INT", "g": "INT", "s": "TEXT"},
                "u": {"uid": "INT", "v": "INT"},
                "w": {"wid": "INT", "v": "INT"},
            }

            queries = [
                # Compound ORDER BY prefers base source (was silently reversed after subquery merge)
                "SELECT id AS v FROM (SELECT id, -v AS v FROM t) AS s ORDER BY v + 0",
                "SELECT s.v AS m FROM (SELECT -t.v AS v FROM t ORDER BY v + 1) AS s",
                "SELECT id AS v FROM t ORDER BY v * -1",
                "SELECT id AS v FROM t ORDER BY +v",
                "SELECT id AS v FROM t ORDER BY -v",
                "SELECT v AS id, id AS v FROM t ORDER BY v + 0",
                "SELECT SUM(v) AS v FROM t GROUP BY id ORDER BY v * -1",
                "SELECT -id AS v FROM t GROUP BY id ORDER BY SUM(v)",
                # USING join + compound ORDER BY resolves merged USING key (previously crashed)
                "SELECT t.id AS v FROM t JOIN u USING (v) ORDER BY v * -1",
                # Standalone alias, parenthesized alias, and single/chained COLLATE prefer alias
                "SELECT id AS v FROM t ORDER BY v",
                "SELECT id AS v FROM t ORDER BY (v)",
                "SELECT v AS id, id AS v FROM t ORDER BY v",
                "SELECT CASE id WHEN 1 THEN 'a' WHEN 2 THEN 'C' ELSE 'b' END AS s FROM t ORDER BY s COLLATE NOCASE",
                "SELECT CASE id WHEN 1 THEN 'a' WHEN 2 THEN 'C' ELSE 'b' END AS s FROM t ORDER BY (s COLLATE NOCASE)",
                "SELECT CASE id WHEN 1 THEN 'a' WHEN 2 THEN 'C' ELSE 'b' END AS s FROM t ORDER BY (s) COLLATE NOCASE",
                "SELECT CASE id WHEN 1 THEN 'a' WHEN 2 THEN 'C' ELSE 'b' END AS s FROM t ORDER BY ((s) COLLATE BINARY) COLLATE NOCASE",
                # Expression inside COLLATE prefers base source
                "SELECT CASE id WHEN 1 THEN 'a' WHEN 2 THEN 'C' ELSE 'b' END AS s FROM t ORDER BY (s || '') COLLATE NOCASE",
                # Ambiguous base column shadowed by alias: bare & COLLATE stay alias
                "SELECT t.id AS v FROM t JOIN u ON t.id = u.uid ORDER BY v",
                "SELECT t.id AS v FROM t JOIN u ON t.id = u.uid ORDER BY v COLLATE NOCASE",
                # Non-base alias in compound expression still resolves to alias
                "SELECT id * 10 AS z FROM t ORDER BY z * -1",
                "SELECT s || '!' AS z FROM t ORDER BY z COLLATE NOCASE",
            ]

            for sql in queries:
                optimized = optimize(
                    parse_one(sql, read="sqlite"), schema=schema, dialect="sqlite"
                ).sql("sqlite")
                with self.subTest(sql=sql):
                    self.assertEqual(
                        con.execute(sql).fetchall(),
                        con.execute(optimized).fetchall(),
                        msg=f"OPT: {optimized}",
                    )

            # Ambiguous compound ORDER BY over JOIN / USING + extra table raises in both SQLite and SQLGlot
            for bad_sql in (
                "SELECT t.id AS v FROM t JOIN u ON t.id = u.uid ORDER BY v + 0",
                "SELECT t.id AS v FROM t JOIN u USING (v) JOIN w ON t.id = w.wid ORDER BY v * -1",
            ):
                with self.subTest(bad_sql=bad_sql):
                    with self.assertRaises(sqlite3.OperationalError):
                        con.execute(bad_sql).fetchall()
                    with self.assertRaises(OptimizeError):
                        optimize(parse_one(bad_sql, read="sqlite"), schema=schema, dialect="sqlite")
        finally:
            con.close()
