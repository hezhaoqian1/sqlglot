import unittest

import duckdb

from sqlglot import parse_one
from sqlglot.optimizer import optimize
from sqlglot.optimizer.eliminate_ctes import eliminate_ctes
from sqlglot.optimizer.eliminate_subqueries import eliminate_subqueries


class TestAUD32ModifierWrappedSubqueries(unittest.TestCase):
    def test_duckdb_live_modifier_wrapped_derived_tables_and_ctes(self):
        con = duckdb.connect()
        try:
            con.execute("CREATE TABLE a (id INT, x INT)")
            con.execute("INSERT INTO a VALUES (1, 100), (2, 200), (3, 50)")
            con.execute("CREATE TABLE b (id INT, y INT)")
            con.execute("INSERT INTO b VALUES (1, 10), (2, 20), (3, 30)")
            schema = {"a": {"id": "INT", "x": "INT"}, "b": {"id": "INT", "y": "INT"}}

            queries = [
                # Parenthesized modifier-bearing derived tables
                "SELECT * FROM ((SELECT a.id FROM a) ORDER BY id DESC LIMIT 1) AS s",
                "SELECT * FROM ((SELECT a.id FROM a) LIMIT 1) AS s",
                "SELECT * FROM ((SELECT a.id FROM a) OFFSET 1) AS s",
                "SELECT * FROM (((SELECT a.id FROM a)) ORDER BY id DESC LIMIT 1) AS s",
                "SELECT * FROM ((SELECT a.id FROM a) ORDER BY id DESC LIMIT 2 OFFSET 1) AS s",
                "SELECT * FROM (((SELECT a.id FROM a) ORDER BY id DESC LIMIT 2) OFFSET 1) AS s",
                "SELECT * FROM (((SELECT a.id FROM a) UNION ALL (SELECT a.id FROM a)) ORDER BY id DESC LIMIT 2) AS s",
                "SELECT * FROM ((SELECT a.id FROM a) ORDER BY id DESC LIMIT 1) AS s WHERE s.id > 0",
                "SELECT * FROM ((SELECT a.id FROM a) ORDER BY id DESC LIMIT 1) AS s WHERE s.id = 1",
                "SELECT * FROM ((SELECT a.id FROM a) ORDER BY id DESC LIMIT 1) AS s(k)",
                "SELECT * FROM ((SELECT a.id FROM a) ORDER BY id DESC LIMIT 1) AS s UNION ALL SELECT * FROM ((SELECT a.id FROM a) ORDER BY id ASC LIMIT 1) AS t",
                "SELECT * FROM b JOIN ((SELECT a.id FROM a) ORDER BY id DESC LIMIT 1) AS s ON b.id = s.id",
                "SELECT * FROM (SELECT * FROM ((SELECT a.id FROM a) ORDER BY id DESC LIMIT 1) AS s) AS t",
                "WITH c AS (SELECT * FROM ((SELECT a.id FROM a) ORDER BY id DESC LIMIT 1) AS s) SELECT * FROM c",
                # Parenthesized modifier-bearing CTEs (top-level, nested, aliased columns, filtered, unused)
                "WITH c AS ((SELECT a.id FROM a) ORDER BY id DESC LIMIT 1) SELECT * FROM c",
                "WITH c AS ((SELECT a.id FROM a) ORDER BY id DESC LIMIT 1) SELECT * FROM c WHERE c.id = 1",
                "WITH c AS ((SELECT a.id FROM a) ORDER BY id DESC LIMIT 1) SELECT * FROM b JOIN c ON b.id = c.id",
                "WITH c AS ((SELECT a.id FROM a) ORDER BY id DESC LIMIT 1) SELECT * FROM b JOIN c ON b.id = c.id AND c.id = 1",
                "WITH c(k) AS ((SELECT a.id FROM a) ORDER BY id DESC LIMIT 1) SELECT * FROM c",
                "SELECT * FROM (WITH c AS ((SELECT a.id FROM a) ORDER BY id DESC LIMIT 1) SELECT * FROM c) AS s",
                "SELECT * FROM (WITH c(k) AS ((SELECT a.id FROM a) ORDER BY id DESC LIMIT 1) SELECT * FROM c) AS s",
                "WITH unused AS ((SELECT a.id FROM a) ORDER BY id DESC LIMIT 1) SELECT a.id FROM a ORDER BY a.id",
                # pushdown_projections: wrapper ORDER BY referencing unprojected alias/column/ordinal (Select & UNION)
                "SELECT s.x FROM ((SELECT a.id AS k, a.x FROM a) ORDER BY k DESC LIMIT 1) AS s",
                "WITH c AS ((SELECT a.id AS k, a.x FROM a) ORDER BY k DESC LIMIT 1) SELECT c.x FROM c",
                "SELECT s.x FROM ((SELECT -a.id AS id, a.x FROM a) ORDER BY id DESC LIMIT 1) AS s",
                "WITH c AS ((SELECT -a.id AS id, a.x FROM a) ORDER BY id DESC LIMIT 1) SELECT c.x FROM c",
                "SELECT s.x FROM ((SELECT a.id, a.x FROM a) ORDER BY 1 DESC LIMIT 1) AS s",
                "WITH c AS ((SELECT a.id, a.x FROM a) ORDER BY 1 DESC LIMIT 1) SELECT c.x FROM c",
                "SELECT s.x FROM (((SELECT a.id, a.x FROM a) UNION ALL (SELECT a.id, a.x FROM a)) ORDER BY id DESC LIMIT 1) AS s",
                "WITH c AS (((SELECT a.id, a.x FROM a) UNION ALL (SELECT a.id, a.x FROM a)) ORDER BY id DESC LIMIT 1) SELECT c.x FROM c",
                "WITH c AS (((SELECT a.id, a.x FROM a) UNION ALL (SELECT a.id, a.x FROM a)) ORDER BY 1 DESC LIMIT 1) SELECT c.x FROM c",
                # pushdown_predicates: wrapper ORDER BY containing Window function
                "SELECT s.id FROM ((SELECT a.id, a.x FROM a) ORDER BY CASE WHEN ROW_NUMBER() OVER (ORDER BY id) = 2 THEN 0 ELSE 1 END, id) AS s WHERE s.id >= 2 LIMIT 1",
                "WITH c AS ((SELECT a.id, a.x FROM a) ORDER BY CASE WHEN ROW_NUMBER() OVER (ORDER BY id) = 2 THEN 0 ELSE 1 END, id) SELECT c.id FROM c WHERE c.id >= 2 LIMIT 1",
                # scope.walk_in_scope: parenthesized join & predicate/scalar modifier-wrapped subqueries
                "SELECT s.id, b.y FROM (((SELECT a.id FROM a) ORDER BY id DESC LIMIT 1) AS s JOIN b ON s.id = b.id)",
                "SELECT a.id FROM a WHERE a.id IN ((SELECT b.id FROM b) ORDER BY id DESC LIMIT 1) ORDER BY a.id",
                "SELECT a.id FROM a WHERE a.id = ((SELECT b.id FROM b) ORDER BY id DESC LIMIT 1) ORDER BY a.id",
                "SELECT a.id FROM a WHERE a.id IN ((SELECT b.id FROM b WHERE b.id >= a.id) ORDER BY id DESC LIMIT 1) ORDER BY a.id",
                "SELECT a.id, ((SELECT b.y FROM b WHERE b.id <= a.id) ORDER BY y DESC LIMIT 1) AS my FROM a ORDER BY a.id",
                # Pure redundant parens without modifiers still optimize and execute identically
                "SELECT * FROM (((SELECT a.id FROM a))) AS s ORDER BY s.id",
                "WITH c AS (((SELECT a.id FROM a))) SELECT * FROM c ORDER BY c.id",
                "SELECT * FROM ((SELECT a.id FROM a) AS s JOIN b ON s.id = b.id) ORDER BY s.id",
                "SELECT * FROM ((SELECT a.id FROM a) AS s RIGHT JOIN b ON s.id = b.id) ORDER BY b.id",
            ]

            for sql in queries:
                expected = con.execute(sql).fetchall()
                elim_sql = eliminate_subqueries(parse_one(sql, read="duckdb")).sql("duckdb")
                opt_sql = optimize(
                    parse_one(sql, read="duckdb"), schema=schema, dialect="duckdb"
                ).sql("duckdb")
                with self.subTest(sql=sql):
                    self.assertEqual(
                        con.execute(elim_sql).fetchall(), expected, msg=f"ES: {elim_sql}"
                    )
                    self.assertEqual(
                        con.execute(opt_sql).fetchall(), expected, msg=f"OPT: {opt_sql}"
                    )

            # Standalone eliminate_ctes removes an unused modifier-wrapped CTE cleanly
            unused_sql = "WITH unused AS ((SELECT a.id FROM a) ORDER BY id DESC LIMIT 1) SELECT a.id FROM a ORDER BY a.id"
            cleaned = eliminate_ctes(parse_one(unused_sql, read="duckdb")).sql("duckdb")
            self.assertEqual(cleaned, "SELECT a.id FROM a ORDER BY a.id")
            self.assertEqual(con.execute(cleaned).fetchall(), con.execute(unused_sql).fetchall())
        finally:
            con.close()
