import unittest

import duckdb

from sqlglot import ErrorLevel, exp, parse_one
from sqlglot.errors import ParseError
from sqlglot.optimizer import optimize
from sqlglot.optimizer.scope import build_scope


class TestParserPar10FromFirstJoins(unittest.TestCase):
    def setUp(self) -> None:
        self.con = duckdb.connect()
        for stmt in (
            "CREATE TABLE t (x INT, y INT)",
            "INSERT INTO t VALUES (1, 10), (2, 20)",
            "CREATE TABLE u (x INT, z INT)",
            "INSERT INTO u VALUES (1, 100), (3, 300)",
        ):
            self.con.execute(stmt)
        self.schema = {"t": {"x": "INT", "y": "INT"}, "u": {"x": "INT", "z": "INT"}}

    def tearDown(self) -> None:
        self.con.close()

    def _exec_sorted(self, sql: str) -> list[tuple[object, ...]]:
        rows = self.con.execute(sql).fetchall()
        return sorted(rows, key=lambda r: tuple("" if v is None else str(v) for v in r))

    def test_from_first_ast_equals_standard_select_and_optimizes(self) -> None:
        pairs = (
            (
                "FROM t JOIN u ON t.x = u.x SELECT t.x, u.z",
                "SELECT t.x, u.z FROM t JOIN u ON t.x = u.x",
            ),
            (
                "FROM t JOIN u ON t.x = u.x WHERE u.z = 100",
                "SELECT * FROM t JOIN u ON t.x = u.x WHERE u.z = 100",
            ),
            (
                "FROM t JOIN u ON t.x = u.x SELECT t.x, u.z WHERE u.z = 100",
                "SELECT t.x, u.z FROM t JOIN u ON t.x = u.x WHERE u.z = 100",
            ),
            (
                "FROM (VALUES (1)) a(x) JOIN u ON a.x = u.x SELECT a.x, u.z",
                "SELECT a.x, u.z FROM (VALUES (1)) a(x) JOIN u ON a.x = u.x",
            ),
            (
                "FROM UNNEST([1, 2]) AS a(x) JOIN u ON a.x = u.x SELECT a.x, u.z",
                "SELECT a.x, u.z FROM UNNEST([1, 2]) AS a(x) JOIN u ON a.x = u.x",
            ),
        )
        for from_first, standard in pairs:
            with self.subTest(sql=from_first):
                ast_ff = parse_one(from_first, read="duckdb", error_level=ErrorLevel.RAISE)
                ast_std = parse_one(standard, read="duckdb", error_level=ErrorLevel.RAISE)
                self.assertEqual(ast_ff, ast_std)
                self.assertEqual(len(ast_ff.args["joins"]), 1)
                self.assertIsNone(ast_ff.args["from_"].this.args.get("joins"))

                scope = build_scope(ast_ff)
                assert scope is not None
                self.assertIn("u", scope.sources)

                orig = self._exec_sorted(from_first)
                opt_sql = optimize(ast_ff.copy(), schema=self.schema, dialect="duckdb").sql(
                    "duckdb"
                )
                self.assertEqual(self._exec_sorted(opt_sql), orig)

    def test_duckdb_live_from_first_values_unnest_lateral_joins(self) -> None:
        queries = (
            "FROM (VALUES (1)) a(x) JOIN (VALUES (1)) b(x) USING (x) SELECT a.x",
            "FROM (VALUES (1)) a(x) JOIN (VALUES (1)) b(x) ON a.x = b.x SELECT a.x",
            "FROM (VALUES (1)) a(x) LEFT JOIN u USING (x) SELECT a.x, u.z",
            "FROM (VALUES (1)) a(x), (VALUES (2)) b(x) SELECT a.x, b.x",
            "FROM (VALUES (1)) a(x) CROSS JOIN u SELECT a.x, u.z",
            "FROM (VALUES (1)) a(x), LATERAL (SELECT a.x + 1 AS y) AS b SELECT a.x, b.y",
            "FROM UNNEST([1, 2]) AS a(x) JOIN u ON a.x = u.x SELECT a.x, u.z",
            "FROM t CROSS JOIN LATERAL (SELECT t.x + 1 AS y) AS s SELECT t.x, s.y",
            "FROM (FROM t JOIN u ON t.x = u.x) AS s JOIN u AS u2 ON s.x = u2.x SELECT s.x, u2.z",
            "FROM (t JOIN u ON t.x = u.x) SELECT t.x, u.z",
            "SELECT t.x FROM t WHERE EXISTS (FROM u JOIN t AS t2 ON u.x = t2.x WHERE u.x = t.x)",
            "FROM t JOIN u ON t.x = u.x SELECT t.x UNION ALL FROM u JOIN t ON u.x = t.x SELECT u.x",
        )
        for sql in queries:
            with self.subTest(sql=sql):
                orig = self._exec_sorted(sql)
                parsed = parse_one(sql, read="duckdb", error_level=ErrorLevel.RAISE)
                roundtrip = parsed.sql("duckdb")
                self.assertEqual(self._exec_sorted(roundtrip), orig)

    def test_bigquery_implicit_unnest_and_pipe_syntax(self) -> None:
        # BigQuery implicit UNNEST in FROM-first must convert `t.arr AS a` just like standard SELECT
        ff = parse_one("FROM t, t.arr AS a SELECT a", read="bigquery", error_level=ErrorLevel.RAISE)
        std = parse_one(
            "SELECT a FROM t, t.arr AS a", read="bigquery", error_level=ErrorLevel.RAISE
        )
        self.assertEqual(ff, std)
        self.assertEqual(ff.sql("bigquery"), "SELECT a FROM t CROSS JOIN UNNEST(t.arr) AS a")

        # BigQuery pipe syntax with FROM-first join keeps join on Select.args["joins"]
        piped = parse_one(
            "FROM x JOIN y ON x.id = y.id |> WHERE y.id = 1",
            read="bigquery",
            error_level=ErrorLevel.RAISE,
        )
        self.assertEqual(len(piped.args["joins"]), 1)
        self.assertIsNone(piped.args["from_"].this.args.get("joins"))
        self.assertEqual(
            piped.sql("bigquery"), "SELECT * FROM x JOIN y ON x.id = y.id WHERE y.id = 1"
        )

    def test_hive_multitable_inserts_and_malformed_safe(self) -> None:
        for sql in (
            "FROM a JOIN b ON a.k = b.k LEFT JOIN c ON a.k = c.k INSERT OVERWRITE TABLE t SELECT a.k, c.v",
            "FROM (SELECT k, v FROM x) AS s JOIN b ON s.k = b.k INSERT OVERWRITE TABLE t SELECT s.k",
            "FROM a LATERAL VIEW EXPLODE(arr) e AS v INSERT OVERWRITE TABLE t SELECT v",
        ):
            with self.subTest(sql=sql):
                parsed = parse_one(sql, read="hive", error_level=ErrorLevel.RAISE)
                self.assertIsInstance(parsed, exp.MultitableInserts)
                self.assertEqual(parsed.sql("hive"), sql)

        # Malformed FROM INSERT under IGNORE must not crash
        malformed = parse_one(
            "FROM INSERT INTO t SELECT 1", read="hive", error_level=ErrorLevel.IGNORE
        )
        self.assertIsNotNone(malformed)

        # Multitable insert with source lacking joins/laterals in arg_types must raise under RAISE
        for sql in (
            "FROM (VALUES (1)) a(x) JOIN b ON a.x = b.x INSERT OVERWRITE TABLE t SELECT a.x",
            "FROM (VALUES (1)) a(x) LATERAL VIEW EXPLODE(arr) e AS v INSERT OVERWRITE TABLE t SELECT a.x",
        ):
            with self.subTest(hive_invalid=sql):
                with self.assertRaises(ParseError):
                    parse_one(sql, read="hive", error_level=ErrorLevel.RAISE)
                recovered = parse_one(sql, read="hive", error_level=ErrorLevel.IGNORE)
                self.assertIsNotNone(recovered)

    def test_from_first_rejects_trailing_table_values_paren_and_preserves_comments(self) -> None:
        # Trailing VALUES / TABLE / ( after FROM ... must raise ParseError instead of silently dropping FROM
        for sql in (
            "FROM t JOIN u ON t.x = 1 VALUES (1)",
            "FROM t JOIN u ON t.x = 1 TABLE v",
            "SELECT * FROM (FROM t JOIN u ON t.x = 1 (SELECT 1))",
        ):
            with self.subTest(invalid_sql=sql):
                with self.assertRaises(ParseError):
                    parse_one(sql, read="duckdb", error_level=ErrorLevel.RAISE)

        # FROM comment preserved on implicit SELECT * FROM-first query
        commented = parse_one(
            "FROM /* c1 */ t JOIN u ON t.x = u.x", read="duckdb", error_level=ErrorLevel.RAISE
        )
        self.assertIn("/* c1 */", commented.sql("duckdb"))
        self.assertEqual(len(commented.args["joins"]), 1)


if __name__ == "__main__":
    unittest.main()
