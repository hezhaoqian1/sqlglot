import unittest

import duckdb

from sqlglot import ErrorLevel, exp, parse_one
from sqlglot.errors import ParseError
from sqlglot.optimizer.scope import build_scope, traverse_scope
from sqlglot.optimizer.simplify import gen


class TestParserPar11DmlJoins(unittest.TestCase):
    def _exec_dml(self, sql: str) -> list[tuple[object, ...]]:
        con = duckdb.connect()
        try:
            for stmt in (
                "CREATE TABLE t (id INT, val INT)",
                "INSERT INTO t VALUES (1, 10), (2, 20), (3, 30)",
                "CREATE TABLE u (id INT, mult INT)",
                "INSERT INTO u VALUES (1, 3), (2, 5)",
                "CREATE TABLE w (id INT, bonus INT)",
                "INSERT INTO w VALUES (1, 7), (2, 9)",
            ):
                con.execute(stmt)
            con.execute(sql)
            return con.execute("SELECT id, val FROM t ORDER BY id").fetchall()
        finally:
            con.close()

    def test_duckdb_live_update_from_and_delete_using_joins(self) -> None:
        queries = (
            "UPDATE t SET val = v.x * u.mult FROM (VALUES (1, 100)) AS v(id, x) JOIN u ON v.id = u.id WHERE t.id = v.id",
            "UPDATE t SET val = v.x * COALESCE(u.mult, 1) FROM (VALUES (1, 100), (3, 50)) AS v(id, x) LEFT JOIN u ON v.id = u.id WHERE t.id = v.id",
            "UPDATE t SET val = v.x * u.mult FROM (VALUES (1, 100)) AS v(id, x), u WHERE t.id = v.id AND v.id = u.id",
            "UPDATE t SET val = v.x * u.mult + w.bonus FROM (VALUES (1, 100)) AS v(id, x), (VALUES (1, 2)) AS v2(id, k) JOIN u ON v2.id = u.id JOIN w ON u.id = w.id WHERE t.id = v.id",
            "UPDATE t SET val = v.x * u.mult FROM UNNEST([1, 2]) AS v(x) JOIN u ON v.x = u.id WHERE t.id = v.x",
            "UPDATE t SET val = v.x * u.mult FROM UNNEST([1, 2]) AS v(x), u WHERE t.id = v.x AND v.x = u.id",
            "UPDATE t SET val = v.x * u.mult FROM LATERAL (SELECT 1 AS x) AS v JOIN u ON v.x = u.id WHERE t.id = v.x",
            "UPDATE t SET val = v.x * COALESCE(u.mult, 1) + COALESCE(w.bonus, 0) FROM (VALUES (1, 100)) AS v(id, x) LEFT JOIN u CROSS JOIN w ON v.id = u.id WHERE t.id = v.id AND w.id = 1",
            "UPDATE t SET val = v.x * s.mult FROM (VALUES (1, 100)) AS v(id, x) JOIN (SELECT u.id, u.mult FROM u) AS s ON v.id = s.id WHERE t.id = v.id",
            "DELETE FROM t USING (VALUES (1)) AS v(id) JOIN u ON v.id = u.id WHERE t.id = v.id",
            "DELETE FROM t USING (VALUES (1), (3)) AS v(id) LEFT JOIN u ON v.id = u.id WHERE t.id = v.id",
            "DELETE FROM t USING (VALUES (1)) AS v(id) JOIN u ON v.id = u.id, w WHERE t.id = v.id AND u.id = w.id",
            "DELETE FROM t USING UNNEST([1]) AS v(id) JOIN u ON v.id = u.id WHERE t.id = v.id",
            "DELETE FROM t USING (VALUES (1)) AS v(id), (VALUES (1)) AS v2(id) JOIN u ON v2.id = u.id WHERE t.id = v.id",
            "DELETE FROM t USING (VALUES (1)) AS v(id) JOIN u ON v.id = u.id, (VALUES (1)) AS v2(id) JOIN w ON v2.id = w.id WHERE t.id = v.id",
            "DELETE FROM t USING LATERAL (SELECT 1 AS id) AS v JOIN u ON v.id = u.id WHERE t.id = v.id",
            "DELETE FROM t USING (VALUES (1)) AS v(id) LEFT JOIN u CROSS JOIN w ON v.id = u.id WHERE t.id = v.id",
        )
        for sql in queries:
            with self.subTest(sql=sql):
                orig = self._exec_dml(sql)
                parsed = parse_one(sql, read="duckdb", error_level=ErrorLevel.RAISE)
                rt = parsed.sql("duckdb")
                self.assertEqual(rt, sql)
                self.assertEqual(self._exec_dml(rt), orig)
                pretty = parsed.sql("duckdb", pretty=True)
                self.assertEqual(self._exec_dml(pretty), orig)

    def test_scope_traversal_and_ast_backwards_compatibility(self) -> None:
        # Joined tables inside From.args["joins"] and Delete.args["joins"] are discovered by traverse_scope
        upd = parse_one(
            "UPDATE t SET val = v.x * s.mult FROM (VALUES (1, 100)) AS v(id, x) JOIN (SELECT u.id, u.mult FROM u) AS s ON v.id = s.id JOIN w ON s.id = w.id WHERE t.id = v.id",
            read="duckdb",
            error_level=ErrorLevel.RAISE,
        )
        upd_sources = {name for scope in traverse_scope(upd) for name in scope.sources}
        self.assertTrue({"u", "s", "w"}.issubset(upd_sources))

        dele = parse_one(
            "DELETE FROM t USING (VALUES (1)) AS v(id) LEFT JOIN (VALUES (1)) AS v2(id) CROSS JOIN u ON v.id = v2.id WHERE t.id = v.id",
            read="duckdb",
            error_level=ErrorLevel.RAISE,
        )
        dele_sources = {name for scope in traverse_scope(dele) for name in scope.sources}
        self.assertIn("u", dele_sources)

        # Standard Table / Subquery UPDATE FROM and multi-VALUES comma DELETE USING keep existing AST shape
        std_upd = parse_one("UPDATE t SET val = a.x FROM a JOIN u ON a.id = u.id", read="postgres")
        self.assertIsNone(std_upd.args["from_"].args.get("joins"))
        self.assertEqual(len(std_upd.args["from_"].this.args["joins"]), 1)

        std_del = parse_one(
            "DELETE FROM t USING (VALUES (1)) AS t1(c), (VALUES (1), (2)) AS t2(c) WHERE t.c = t1.c AND t.c = t2.c",
            read="duckdb",
        )
        self.assertIsNone(std_del.args.get("joins"))
        self.assertEqual(len(std_del.args["using"]), 2)

    def test_cross_dialect_dml_joins_and_mysql_transpilation(self) -> None:
        for dialect, sql in (
            (
                "postgres",
                "UPDATE t SET val = v.x FROM (VALUES (1, 100)) AS v(id, x) JOIN u ON v.id = u.id WHERE t.id = v.id RETURNING *",
            ),
            (
                "postgres",
                "DELETE FROM t USING (VALUES (1)) AS v(id) JOIN u ON v.id = u.id WHERE t.id = v.id RETURNING *",
            ),
            (
                "snowflake",
                "UPDATE t SET val = v.x FROM (VALUES (1, 100)) AS v(id, x) JOIN u ON v.id = u.id WHERE t.id = v.id",
            ),
            (
                "snowflake",
                "DELETE FROM t USING (VALUES (1)) AS v(id) JOIN u ON v.id = u.id WHERE t.id = v.id",
            ),
            (
                "databricks",
                "UPDATE t SET val = s.x FROM STREAM s JOIN u ON s.id = u.id WHERE t.id = s.id",
            ),
            (
                "databricks",
                "DELETE FROM t USING STREAM s JOIN u ON s.id = u.id WHERE t.id = s.id",
            ),
            (
                "tsql",
                "UPDATE t SET val = v.x FROM (VALUES (1, 100)) AS v(id, x) JOIN u ON v.id = u.id WHERE t.id = v.id",
            ),
            (
                "teradata",
                "UPDATE t FROM (VALUES (1, 100)) AS v(id, x) JOIN u ON v.id = u.id SET val = v.x WHERE t.id = v.id",
            ),
            (
                "clickhouse",
                "UPDATE t SET val = b.x FROM b FINAL JOIN u ON b.id = u.id WHERE t.id = b.id",
            ),
        ):
            with self.subTest(dialect=dialect, sql=sql):
                parsed = parse_one(sql, read=dialect, error_level=ErrorLevel.RAISE)
                self.assertEqual(parsed.sql(dialect), sql)

        # Postgres UPDATE ... FROM (VALUES ...) JOIN u transpiles to MySQL JOIN syntax without mutating AST
        pg = parse_one(
            "UPDATE t SET val = v.x * u.mult FROM (VALUES (1, 100)) AS v(id, x) JOIN u ON v.id = u.id WHERE t.id = v.id",
            read="postgres",
            error_level=ErrorLevel.RAISE,
        )
        self.assertEqual(
            pg.sql("mysql"),
            "UPDATE t JOIN (SELECT 1 AS id, 100 AS x) AS v ON TRUE JOIN u ON v.id = u.id SET t.val = v.x * u.mult WHERE t.id = v.id",
        )
        self.assertEqual(
            pg.sql("postgres"),
            "UPDATE t SET val = v.x * u.mult FROM (VALUES (1, 100)) AS v(id, x) JOIN u ON v.id = u.id WHERE t.id = v.id",
        )

        # Programmatic exp.From parse_one(..., into=exp.From) preserves joins, Gen hash, and Select scope
        from_expr = parse_one(
            "FROM (VALUES (1, 100)) AS v(id, x) JOIN u ON v.id = u.id",
            read="postgres",
            into=exp.From,
            error_level=ErrorLevel.RAISE,
        )
        from_expr_other = parse_one(
            "FROM (VALUES (1, 100)) AS v(id, x) JOIN w ON v.id = w.id",
            read="postgres",
            into=exp.From,
            error_level=ErrorLevel.RAISE,
        )
        self.assertEqual(
            from_expr.sql("postgres"),
            "FROM (VALUES (1, 100)) AS v(id, x) JOIN u ON v.id = u.id",
        )
        self.assertNotEqual(gen(from_expr), gen(from_expr_other))
        sel_scope = build_scope(exp.Select(expressions=[exp.Star()], from_=from_expr.copy()))
        self.assertIsNotNone(sel_scope)
        assert sel_scope is not None
        self.assertTrue({"v", "u"}.issubset(sel_scope.sources))

        # NATURAL JOIN in UPDATE ... FROM does not gain bogus ON TRUE when transpiled to MySQL
        nat_pg = parse_one(
            "UPDATE t SET val = v.x FROM (VALUES (1, 100)) AS v(id, x) NATURAL JOIN u",
            read="postgres",
            error_level=ErrorLevel.RAISE,
        )
        self.assertNotIn("NATURAL JOIN u ON TRUE", nat_pg.sql("mysql"))

    def test_comments_and_malformed_dml_joins(self) -> None:
        commented = parse_one(
            "UPDATE t SET val = v.x FROM /* c1 */ (VALUES (1, 100)) AS v(id, x) JOIN /* c2 */ u ON v.id = u.id",
            read="duckdb",
            error_level=ErrorLevel.RAISE,
        )
        out = commented.sql("duckdb")
        self.assertIn("/* c1 */", out)
        self.assertIn("/* c2 */", out)

        for sql in (
            "UPDATE t SET val = 1 FROM (VALUES (1)) AS v(id) JOIN",
            "DELETE FROM t USING (VALUES (1)) AS v(id) JOIN",
        ):
            with self.subTest(sql=sql):
                with self.assertRaises(ParseError):
                    parse_one(sql, read="duckdb", error_level=ErrorLevel.RAISE)
                ignored = parse_one(sql, read="duckdb", error_level=ErrorLevel.IGNORE)
                self.assertTrue(ignored.sql("duckdb"))


if __name__ == "__main__":
    unittest.main()
