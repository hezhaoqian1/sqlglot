import unittest

import duckdb

from sqlglot import ErrorLevel, exp, parse_one
from sqlglot.errors import ParseError


class TestParserPar8NestedJoins(unittest.TestCase):
    def setUp(self) -> None:
        self.con = duckdb.connect()
        for stmt in (
            "CREATE TABLE a (x INT)",
            "INSERT INTO a VALUES (1), (2)",
            "CREATE TABLE b (x INT)",
            "INSERT INTO b VALUES (1), (2)",
            "CREATE TABLE c (x INT)",
            "INSERT INTO c VALUES (2), (3)",
            "CREATE TABLE d (x INT)",
            "INSERT INTO d VALUES (2), (4)",
        ):
            self.con.execute(stmt)

    def tearDown(self) -> None:
        self.con.close()

    def _exec_sorted(self, sql: str) -> list[tuple[object, ...]]:
        rows = self.con.execute(sql).fetchall()
        return sorted(rows, key=lambda r: tuple("" if v is None else str(v) for v in r))

    def test_duckdb_live_nested_unconditioned_and_asof_joins(self) -> None:
        queries = (
            "SELECT a.x, b.x, c.x FROM a LEFT JOIN b CROSS JOIN c ON a.x = b.x",
            "SELECT a.x, b.x, c.x FROM a LEFT JOIN b NATURAL JOIN c ON a.x = b.x",
            "SELECT a.x, b.x, c.x FROM a LEFT JOIN b NATURAL LEFT JOIN c ON a.x = b.x",
            "SELECT a.x, b.x, c.x FROM a LEFT JOIN b POSITIONAL JOIN c ON a.x = b.x",
            "SELECT a.x, b.x, c.x FROM a INNER JOIN b CROSS JOIN c ON a.x = b.x",
            "SELECT a.x, b.x, c.x FROM a RIGHT JOIN b CROSS JOIN c ON a.x = b.x",
            "SELECT a.x, b.x, c.x FROM a FULL JOIN b CROSS JOIN c ON a.x = b.x",
            "SELECT a.x, b.x, c.x FROM a JOIN b CROSS JOIN c ON a.x = b.x",
            "SELECT a.x, b.x, c.x FROM a LEFT JOIN b NATURAL JOIN c USING (x)",
            "SELECT a.x, b.x, c.x, d.x FROM a LEFT JOIN (b INNER JOIN c ON b.x = c.x) CROSS JOIN d ON a.x = b.x",
            "SELECT a.x, b.x, c.x, d.x FROM a LEFT JOIN b INNER JOIN c ON b.x = c.x CROSS JOIN d ON a.x = b.x",
            "SELECT a.x, b.x, c.x, d.x FROM a LEFT JOIN b CROSS JOIN c INNER JOIN d ON c.x = d.x ON a.x = b.x",
            "SELECT a.x, b.x, c.x, d.x FROM a LEFT JOIN b CROSS JOIN c CROSS JOIN d ON a.x = b.x",
            "SELECT a.x, b.x, c.x, d.x FROM a LEFT JOIN b LEFT JOIN c CROSS JOIN d ON b.x = c.x ON a.x = b.x",
            "SELECT a.x, b.x, c.x FROM a ASOF JOIN b INNER JOIN c ON b.x = c.x ON a.x >= b.x",
            "SELECT a.x, b.x, c.x FROM a ASOF JOIN b CROSS JOIN c ON a.x >= b.x",
            "SELECT a.x, b.x, s.x FROM a LEFT JOIN b CROSS JOIN (SELECT b1.x FROM b AS b1, c AS c1 WHERE b1.x = c1.x) AS s ON a.x = b.x",
            "SELECT a.x, b.x, s.x FROM a LEFT JOIN b INNER JOIN (SELECT b1.x FROM b AS b1, c AS c1 WHERE b1.x = c1.x) AS s ON b.x = s.x ON a.x = b.x",
            "SELECT a.x, b.x, c.x FROM a LEFT JOIN b INNER JOIN c ON b.x = c.x AND EXISTS (SELECT 1 FROM a AS a1, d AS d1 WHERE a1.x = d1.x) ON a.x = b.x",
        )
        for sql in queries:
            with self.subTest(sql=sql):
                orig = self._exec_sorted(sql)
                parsed = parse_one(sql, read="duckdb", error_level=ErrorLevel.RAISE)
                self.assertEqual(len(parsed.args["joins"]), 1)
                outer_join = parsed.args["joins"][0]
                self.assertTrue(outer_join.args.get("on") or outer_join.args.get("using"))
                self.assertTrue(outer_join.this.args.get("joins"))
                roundtrip = parsed.sql("duckdb")
                self.assertEqual(self._exec_sorted(roundtrip), orig)

    def test_cross_dialect_nested_joins_and_apply(self) -> None:
        # Spark must not inject ON TRUE on LEFT JOIN when inner join is CROSS or NATURAL
        for sql in (
            "SELECT a.x, b.x, c.x FROM a LEFT JOIN b CROSS JOIN c ON a.x = b.x",
            "SELECT a.x, b.x, c.x FROM a LEFT JOIN b NATURAL JOIN c ON a.x = b.x",
        ):
            with self.subTest(dialect="spark", sql=sql):
                parsed = parse_one(sql, read="spark", error_level=ErrorLevel.RAISE)
                self.assertEqual(parsed.sql("spark"), sql)
                self.assertEqual(len(parsed.args["joins"]), 1)
                self.assertEqual(len(parsed.args["joins"][0].this.args["joins"]), 1)

        # T-SQL nested CROSS APPLY / OUTER APPLY must not steal outer ON or emit `JOIN CROSS APPLY`
        for sql in (
            "SELECT a.x, b.x, c.x FROM a LEFT JOIN b CROSS APPLY (SELECT b.x) AS c ON a.x = b.x",
            "SELECT a.x, b.x, c.x FROM a LEFT JOIN b OUTER APPLY (SELECT b.x) AS c ON a.x = b.x",
        ):
            with self.subTest(dialect="tsql", sql=sql):
                parsed = parse_one(sql, read="tsql", error_level=ErrorLevel.RAISE)
                self.assertEqual(parsed.sql("tsql"), sql)
                self.assertEqual(len(parsed.args["joins"]), 1)
                inner = parsed.args["joins"][0].this.args["joins"][0]
                self.assertIsInstance(inner.this, exp.Lateral)
                self.assertIsNone(inner.args.get("on"))

        # Postgres CROSS JOIN LATERAL & JOIN LATERAL
        for sql in (
            "SELECT a.x, b.x, c.x FROM a LEFT JOIN b CROSS JOIN LATERAL (SELECT b.x) AS c ON a.x = b.x",
            "SELECT a.x, b.x, c.x FROM a LEFT JOIN b JOIN LATERAL (SELECT b.x) AS c ON TRUE ON a.x = b.x",
        ):
            with self.subTest(dialect="postgres", sql=sql):
                parsed = parse_one(sql, read="postgres", error_level=ErrorLevel.RAISE)
                self.assertEqual(parsed.sql("postgres"), sql)
                self.assertEqual(len(parsed.args["joins"]), 1)

        # ClickHouse GLOBAL LEFT JOIN, GLOBAL CROSS JOIN, PASTE JOIN, ARRAY JOIN
        for sql in (
            "SELECT a.x, b.x, c.x FROM a GLOBAL LEFT JOIN b CROSS JOIN c ON a.x = b.x",
            "SELECT a.x, b.x, c.x FROM a LEFT JOIN b GLOBAL CROSS JOIN c ON a.x = b.x",
            "SELECT a.x, b.x, c.x FROM a LEFT JOIN b PASTE JOIN c ON a.x = b.x",
            "SELECT a.x, b.x FROM a LEFT JOIN b ARRAY JOIN arr ON a.x = b.x",
        ):
            with self.subTest(dialect="clickhouse", sql=sql):
                parsed = parse_one(sql, read="clickhouse", error_level=ErrorLevel.RAISE)
                self.assertEqual(parsed.sql("clickhouse"), sql)
                self.assertEqual(len(parsed.args["joins"]), 1)
                self.assertEqual(len(parsed.args["joins"][0].this.args["joins"]), 1)

        # Snowflake ASOF MATCH_CONDITION does not greedily nest following joins
        sf_flat = parse_one(
            "SELECT * FROM a ASOF JOIN b MATCH_CONDITION (a.x >= b.x) INNER JOIN c ON b.x = c.x",
            read="snowflake",
            error_level=ErrorLevel.RAISE,
        )
        self.assertEqual(len(sf_flat.args["joins"]), 2)

        sf_nested = parse_one(
            "SELECT * FROM a LEFT JOIN b ASOF JOIN c MATCH_CONDITION (b.x >= c.x) ON b.x = c.x ON a.x = b.x",
            read="snowflake",
            error_level=ErrorLevel.RAISE,
        )
        self.assertEqual(len(sf_nested.args["joins"]), 1)
        self.assertEqual(len(sf_nested.args["joins"][0].this.args["joins"]), 1)

    def test_comma_precedence_and_toplevel_controls(self) -> None:
        # Unparenthesized comma cannot nest inside LEFT JOIN ... ON
        with self.assertRaises(ParseError):
            parse_one("SELECT * FROM a LEFT JOIN b, c ON a.x = b.x", read="postgres")

        # Parenthesized comma join inside LEFT JOIN ... ON remains valid
        paren_comma = parse_one(
            "SELECT * FROM a LEFT JOIN (b, c) ON a.x = b.x",
            read="postgres",
            error_level=ErrorLevel.RAISE,
        )
        self.assertEqual(
            paren_comma.sql("postgres"), "SELECT * FROM a LEFT JOIN (b, c) ON a.x = b.x"
        )

        # Top-level controls must remain unchanged (MySQL CROSS JOIN ON, NATURAL JOIN ON TRUE, flat chains)
        for sql, dialect, expected_joins, expected_sql in (
            ("SELECT 1 FROM a CROSS JOIN b ON a.x = b.x", "mysql", 1, None),
            ("SELECT 1 FROM a CROSS JOIN b ON a.x = b.x", "", 1, None),
            ("SELECT * FROM a NATURAL JOIN b ON TRUE", "", 1, None),
            ("SELECT * FROM a CROSS JOIN b LEFT JOIN c ON a.x = c.x", "duckdb", 2, None),
            ("SELECT * FROM a NATURAL JOIN b LEFT JOIN c ON a.x = c.x", "duckdb", 2, None),
            (
                "SELECT * FROM a JOIN b CROSS JOIN c",
                "mysql",
                2,
                "SELECT * FROM a CROSS JOIN b CROSS JOIN c",
            ),
            (
                "SELECT * FROM a ARRAY JOIN arr1 ON a.id IN (SELECT id FROM b)",
                "clickhouse",
                1,
                None,
            ),
        ):
            with self.subTest(dialect=dialect or "sqlglot", sql=sql):
                parsed = parse_one(sql, read=dialect, error_level=ErrorLevel.RAISE)
                self.assertEqual(len(parsed.args["joins"]), expected_joins)
                self.assertEqual(parsed.sql(dialect), expected_sql or sql)

    def test_comments_and_malformed_nested_joins_safe(self) -> None:
        commented = parse_one(
            "SELECT * FROM a LEFT JOIN /* c1 */ b CROSS JOIN /* c2 */ c ON a.x = b.x /* c3 */",
            read="duckdb",
            error_level=ErrorLevel.RAISE,
        )
        self.assertEqual(len(commented.args["joins"]), 1)
        out = commented.sql("duckdb")
        self.assertIn("/* c1 */", out)
        self.assertIn("/* c2 */", out)
        self.assertIn("/* c3 */", out)

        # Malformed unconditioned/incomplete joins under IGNORE must not crash or wipe inner joins
        for sql in (
            "SELECT * FROM a LEFT JOIN",
            "SELECT * FROM a LEFT JOIN )",
            "SELECT * FROM a LEFT JOIN (b INNER JOIN c ON b.x = c.x)",
        ):
            with self.subTest(sql=sql):
                parsed = parse_one(sql, read="duckdb", error_level=ErrorLevel.IGNORE)
                self.assertTrue(parsed.sql("duckdb"))
        incomplete_paren = parse_one(
            "SELECT * FROM a LEFT JOIN (b INNER JOIN c ON b.x = c.x)",
            read="duckdb",
            error_level=ErrorLevel.IGNORE,
        )
        self.assertEqual(len(incomplete_paren.args["joins"][0].this.this.args["joins"]), 1)

    def test_nested_joins_on_lateral_values_unnest_final(self) -> None:
        # Outer join targets without "joins" in their own arg_types (Values, Unnest,
        # Lateral, Final) attach nested joins onto exp.Join.args["joins"] so they
        # neither pollute UDTF child scopes nor emit mangled `(VALUES ...) CROSS JOIN c AS b(x)`.
        for sql in (
            "SELECT a.x, b.x, c.x FROM a LEFT JOIN LATERAL (SELECT a.x) AS b CROSS JOIN c ON a.x = b.x",
            "SELECT a.x, b.x, c.x FROM a LEFT JOIN (VALUES (1), (2)) AS b(x) CROSS JOIN c ON a.x = b.x",
            "SELECT a.x, b.x, c.x FROM a LEFT JOIN UNNEST([1, 2]) AS b(x) CROSS JOIN c ON a.x = b.x",
            "SELECT a.x, b.x, c.x FROM a LEFT JOIN (VALUES (1), (2)) AS b(x) INNER JOIN c ON b.x = c.x ON a.x = b.x",
        ):
            with self.subTest(dialect="duckdb", sql=sql):
                orig = self._exec_sorted(sql)
                parsed = parse_one(sql, read="duckdb", error_level=ErrorLevel.RAISE)
                self.assertEqual(len(parsed.args["joins"]), 1)
                outer = parsed.args["joins"][0]
                self.assertNotIn("joins", outer.this.args)
                self.assertEqual(len(outer.args["joins"]), 1)
                out = parsed.sql("duckdb")
                self.assertEqual(out, sql)
                self.assertEqual(self._exec_sorted(out), orig)

        ch_sql = "SELECT * FROM a LEFT JOIN b FINAL CROSS JOIN c ON a.x = b.x"
        ch_parsed = parse_one(ch_sql, read="clickhouse", error_level=ErrorLevel.RAISE)
        self.assertEqual(len(ch_parsed.args["joins"]), 1)
        self.assertNotIn("joins", ch_parsed.args["joins"][0].this.args)
        self.assertEqual(len(ch_parsed.args["joins"][0].args["joins"]), 1)
        self.assertEqual(ch_parsed.sql("clickhouse"), ch_sql)

    def test_speculative_nested_join_retreat_does_not_duplicate_errors(self) -> None:
        for dialect, sql in (
            ("spark", "SELECT * FROM a LEFT JOIN b LEFT JOIN c INNER JOIN d ON MAP('a')"),
            ("spark", "SELECT * FROM a ASOF JOIN b INNER JOIN c ON MAP('a')"),
            ("postgres", "SELECT * FROM a LEFT JOIN b INNER JOIN c ON (1 = 1"),
        ):
            with self.subTest(dialect=dialect, sql=sql):
                with self.assertRaises(ParseError) as ctx:
                    parse_one(sql, read=dialect, error_level=ErrorLevel.RAISE)
                self.assertEqual(len(ctx.exception.errors), 1)

    def test_duckdb_join_by_type_and_nearest_nested_joins(self) -> None:
        for sql, expected_inner_kind in (
            (
                "SELECT a.x, b.x, c.x FROM a LEFT JOIN b JOIN BY (TYPE CROSS_JOIN) c ON a.x = b.x",
                "CROSS",
            ),
            (
                "SELECT a.x, b.x, c.x FROM a LEFT JOIN b JOIN BY (TYPE POSITIONAL_JOIN) c ON a.x = b.x",
                "POSITIONAL",
            ),
            (
                "SELECT a.x, b.x, c.x FROM a JOIN BY (TYPE LEFT_JOIN) b CROSS JOIN c ON a.x = b.x",
                "CROSS",
            ),
        ):
            with self.subTest(sql=sql):
                parsed = parse_one(sql, read="duckdb", error_level=ErrorLevel.RAISE)
                self.assertEqual(len(parsed.args["joins"]), 1)
                outer = parsed.args["joins"][0]
                self.assertIsNotNone(outer.args.get("on"))
                self.assertEqual(len(outer.this.args["joins"]), 1)
                self.assertEqual(outer.this.args["joins"][0].kind, expected_inner_kind)

        nearest = parse_one(
            "SELECT a.x, b.x, c.x FROM a LEFT JOIN b JOIN c NEAREST 1 BY DISTANCE x ON a.x = b.x",
            read="duckdb",
            error_level=ErrorLevel.RAISE,
        )
        self.assertEqual(len(nearest.args["joins"]), 1)
        self.assertIsNotNone(nearest.args["joins"][0].args.get("on"))
        self.assertIsNotNone(nearest.args["joins"][0].this.args["joins"][0].args.get("nearest"))


if __name__ == "__main__":
    unittest.main()
