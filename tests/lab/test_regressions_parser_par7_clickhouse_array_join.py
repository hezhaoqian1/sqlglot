import unittest

from sqlglot import ErrorLevel, exp, parse_one
from sqlglot.optimizer.scope import build_scope


class TestParserPar7ClickHouseArrayJoin(unittest.TestCase):
    def test_array_join_subquery_preserves_inner_tables(self) -> None:
        cases = (
            ("SELECT * FROM a ARRAY JOIN (SELECT arr FROM b) AS x", ["a", "b"]),
            ("SELECT * FROM a LEFT ARRAY JOIN (SELECT arr FROM b) AS x", ["a", "b"]),
            ("SELECT * FROM a ARRAY JOIN (SELECT arr FROM db.b AS t) AS x", ["a", "db.b AS t"]),
            ("SELECT * FROM a ARRAY JOIN ((SELECT arr FROM b)) AS x", ["a", "b"]),
            (
                "SELECT * FROM a ARRAY JOIN (SELECT arr FROM b UNION ALL SELECT arr FROM c) AS x",
                ["a", "b", "c"],
            ),
            ("SELECT * FROM a ARRAY JOIN [1, (SELECT x FROM b)]", ["a", "b"]),
            ("SELECT * FROM a ARRAY JOIN [1, (SELECT x FROM b)] AS x", ["a", "b"]),
            (
                "SELECT * FROM a ARRAY JOIN arrayMap(x -> x + (SELECT count() FROM b), arr)",
                ["a", "b"],
            ),
            (
                "SELECT * FROM a ARRAY JOIN arrayMap(x -> x + (SELECT count() FROM b), arr) AS m",
                ["a", "b"],
            ),
            ("SELECT * FROM a ARRAY JOIN arr1[(SELECT idx FROM b)]", ["a", "b"]),
            (
                "SELECT * FROM a ARRAY JOIN arr1, (SELECT arr FROM b) AS x, a.arr2 AS foo",
                ["a", "b"],
            ),
            (
                "SELECT * FROM a LEFT ARRAY JOIN (SELECT arr FROM b) AS x, arr1 AS a1",
                ["a", "b"],
            ),
            (
                "SELECT * FROM a ARRAY JOIN (SELECT arr FROM b) AS x WHERE id IN (SELECT id FROM c)",
                ["a", "b", "c"],
            ),
            (
                "SELECT * FROM a ARRAY JOIN (WITH c AS (SELECT arr FROM b) SELECT arr FROM c) AS x",
                ["a", "c", "b"],
            ),
            (
                "SELECT * FROM a ARRAY JOIN arr1 ON a.id IN (SELECT id FROM b)",
                ["a", "b"],
            ),
        )
        for sql, expected_tables in cases:
            with self.subTest(sql=sql):
                parsed = parse_one(sql, read="clickhouse")
                tables = [t.sql("clickhouse") for t in parsed.find_all(exp.Table)]
                self.assertEqual(tables, expected_tables)
                self.assertEqual(parsed.sql("clickhouse"), sql)

        # Verify From inside ARRAY JOIN subquery keeps exp.Table and builds valid Scope
        parsed = parse_one(
            "SELECT * FROM a ARRAY JOIN (SELECT arr FROM db.b AS t) AS x", read="clickhouse"
        )
        subq = parsed.find(exp.Subquery)
        self.assertIsNotNone(subq)
        inner_from = subq.find(exp.From)
        self.assertIsNotNone(inner_from)
        self.assertIsInstance(inner_from.this, exp.Table)
        root_scope = build_scope(parsed)
        self.assertIsNotNone(root_scope)
        sub_scopes = root_scope.derived_table_scopes + root_scope.subquery_scopes
        self.assertTrue(any("t" in s.sources for s in sub_scopes))

    def test_array_join_direct_columns_brackets_and_parenthesized_columns_converted(self) -> None:
        # Plain, qualified, 3-part, aliased, array-literal, function, bracket, and parenthesized column operands
        p1 = parse_one(
            "SELECT * FROM arrays_test ARRAY JOIN arr1, arrays_test.arr2 AS foo, a.b.c AS bar, ['a', 'b'] AS elem, splitByString(',', s) AS sp",
            read="clickhouse",
        )
        self.assertEqual([t.sql("clickhouse") for t in p1.find_all(exp.Table)], ["arrays_test"])
        join1 = p1.args["joins"][0]
        self.assertIsInstance(join1.this, exp.Column)
        self.assertIsInstance(join1.expressions[0], exp.Alias)
        self.assertIsInstance(join1.expressions[0].this, exp.Column)
        self.assertIsInstance(join1.expressions[1], exp.Alias)
        self.assertIsInstance(join1.expressions[1].this, exp.Column)
        self.assertIsInstance(join1.expressions[2], exp.Alias)
        self.assertIsInstance(join1.expressions[2].this, exp.Array)
        self.assertIsInstance(join1.expressions[3], exp.Alias)
        self.assertIsInstance(join1.expressions[3].this, exp.Split)

        # Bracket over column (including nested brackets and subquery index) converts only target column
        p2 = parse_one("SELECT * FROM a ARRAY JOIN arr1[1][2]", read="clickhouse")
        self.assertEqual([t.sql("clickhouse") for t in p2.find_all(exp.Table)], ["a"])
        self.assertIsInstance(p2.args["joins"][0].this.this.this, exp.Column)

        p3 = parse_one("SELECT * FROM a ARRAY JOIN arr1[(SELECT idx FROM b)]", read="clickhouse")
        j3 = p3.args["joins"][0]
        self.assertIsInstance(j3.this, exp.Bracket)
        self.assertIsInstance(j3.this.this, exp.Column)
        self.assertEqual([t.sql("clickhouse") for t in p3.find_all(exp.Table)], ["a", "b"])

        # Parenthesized column operands (arr1), ((arr1)), (arr1[1]) still convert to Column
        for sql in (
            "SELECT * FROM a ARRAY JOIN (arr1) AS x",
            "SELECT * FROM a ARRAY JOIN ((arr1)) AS x",
            "SELECT * FROM a ARRAY JOIN (arr1[1]) AS x",
        ):
            with self.subTest(sql=sql):
                parsed = parse_one(sql, read="clickhouse")
                self.assertEqual([t.sql("clickhouse") for t in parsed.find_all(exp.Table)], ["a"])
                self.assertIsNotNone(parsed.args["joins"][0].find(exp.Column))

        # Parenthesized JOIN inside ARRAY JOIN must not drop Table.args["joins"]
        paren_join = parse_one(
            "SELECT * FROM a ARRAY JOIN (b JOIN c ON b.id = c.id)", read="clickhouse"
        )
        self.assertEqual(
            [t.name for t in paren_join.find_all(exp.Table)],
            ["a", "b", "c"],
        )
        self.assertEqual(
            paren_join.sql("clickhouse"),
            "SELECT * FROM a ARRAY JOIN (b JOIN c ON b.id = c.id)",
        )

        # Comments attached to converted Table operands must be preserved
        for sql, expected_comments in (
            ("SELECT * FROM a ARRAY JOIN arr1 /* c1 */", ("/* c1 */",)),
            ("SELECT * FROM a ARRAY JOIN /* c1 */ arr1 /* c2 */ AS x", ("/* c1 */", "/* c2 */")),
            ("SELECT * FROM a ARRAY JOIN arr1, arr2 /* c2 */", ("/* c2 */",)),
        ):
            with self.subTest(sql=sql):
                out = parse_one(sql, read="clickhouse").sql("clickhouse")
                for comment in expected_comments:
                    self.assertIn(comment, out)

    def test_malformed_array_join_no_crash(self) -> None:
        for bad in (
            "SELECT * FROM a ARRAY JOIN",
            "SELECT * FROM a LEFT ARRAY JOIN",
            "SELECT * FROM a ARRAY JOIN ()",
            "SELECT * FROM a ARRAY JOIN , arr1",
            "SELECT * FROM a ARRAY JOIN arr1,",
            "SELECT * FROM a ARRAY JOIN () AS x",
        ):
            for level in (ErrorLevel.IGNORE, ErrorLevel.WARN):
                with self.subTest(bad=bad, level=level):
                    parsed = parse_one(bad, read="clickhouse", error_level=level)
                    self.assertIsNotNone(parsed)
                    parsed.sql("clickhouse")


if __name__ == "__main__":
    unittest.main()
