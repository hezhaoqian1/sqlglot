import unittest

from sqlglot import ErrorLevel, exp, parse_one
from sqlglot.errors import ParseError
from sqlglot.optimizer import optimize


class TestParserPar6ClickHouseJoins(unittest.TestCase):
    def test_outer_with_strictness_modifier_all_orders(self) -> None:
        for global_ in ("", "GLOBAL "):
            for side in ("LEFT", "RIGHT", "FULL"):
                for strictness in ("ANY", "ALL", "ASOF", "SEMI", "ANTI"):
                    expected = f"SELECT * FROM a {global_}{side} {strictness} JOIN b ON a.id = b.id"
                    variants = (
                        f"SELECT * FROM a {global_}{side} OUTER {strictness} JOIN b ON a.id = b.id",
                        f"SELECT * FROM a {global_}{strictness} {side} OUTER JOIN b ON a.id = b.id",
                        f"SELECT * FROM a {global_}{side} {strictness} OUTER JOIN b ON a.id = b.id",
                        f"SELECT * FROM a {global_}{strictness} {side} JOIN b ON a.id = b.id",
                        expected,
                    )
                    for sql in variants:
                        with self.subTest(sql=sql):
                            parsed = parse_one(sql, read="clickhouse")
                            join = parsed.args["joins"][0]
                            self.assertEqual(join.side, side)
                            self.assertEqual(join.kind, strictness)
                            self.assertEqual(
                                join.args.get("global_"), "GLOBAL" if global_ else None
                            )
                            self.assertEqual(join.method, "")
                            self.assertEqual(parsed.sql("clickhouse"), expected)

    def test_inner_with_strictness_does_not_corrupt_side_or_kind(self) -> None:
        for global_ in ("", "GLOBAL "):
            for strictness in ("ANY", "ALL", "ASOF"):
                expected = f"SELECT * FROM a {global_}{strictness} JOIN b ON a.id = b.id"
                for sql in (
                    f"SELECT * FROM a {global_}INNER {strictness} JOIN b ON a.id = b.id",
                    f"SELECT * FROM a {global_}{strictness} INNER JOIN b ON a.id = b.id",
                    expected,
                ):
                    with self.subTest(sql=sql):
                        parsed = parse_one(sql, read="clickhouse")
                        join = parsed.args["joins"][0]
                        self.assertEqual(join.side, "")
                        self.assertEqual(join.kind, strictness)
                        self.assertEqual(join.args.get("global_"), "GLOBAL" if global_ else None)
                        self.assertEqual(parsed.sql("clickhouse"), expected)

    def test_optimizer_recognizes_inner_asof_and_inner_any_joins(self) -> None:
        schema = {
            "a": {"id": "INT", "ts": "INT"},
            "b": {"id": "INT", "ts": "INT", "val": "INT"},
        }
        # Previously INNER ASOF JOIN and INNER ANY JOIN stored ASOF/ANY in join.side
        # and INNER in join.kind, bypassing merge_subqueries and pushdown_predicates guards.
        for base_sql, inner_sql in (
            (
                "SELECT a.id FROM a ASOF JOIN b ON a.id = b.id AND a.ts >= b.ts WHERE b.val = 1",
                "SELECT a.id FROM a INNER ASOF JOIN b ON a.id = b.id AND a.ts >= b.ts WHERE b.val = 1",
            ),
            (
                "SELECT a.id FROM a ASOF JOIN b ON a.id = b.id AND a.ts >= b.ts WHERE b.val = 1",
                "SELECT a.id FROM a ASOF INNER JOIN b ON a.id = b.id AND a.ts >= b.ts WHERE b.val = 1",
            ),
            (
                "SELECT a.id FROM a ANY JOIN b ON a.id = b.id WHERE b.val = 1",
                "SELECT a.id FROM a INNER ANY JOIN b ON a.id = b.id WHERE b.val = 1",
            ),
            (
                "SELECT a.id FROM a ANY JOIN b ON a.id = b.id WHERE b.val = 1",
                "SELECT a.id FROM a ANY INNER JOIN b ON a.id = b.id WHERE b.val = 1",
            ),
        ):
            with self.subTest(inner_sql=inner_sql):
                opt_base = optimize(
                    parse_one(base_sql, read="clickhouse"), schema=schema, dialect="clickhouse"
                ).sql("clickhouse")
                opt_inner = optimize(
                    parse_one(inner_sql, read="clickhouse"), schema=schema, dialect="clickhouse"
                ).sql("clickhouse")
                self.assertEqual(opt_inner, opt_base)
                # Verify predicate b.val = 1 stays in WHERE, not pushed into ASOF/ANY JOIN ON
                opt_tree = parse_one(opt_inner, read="clickhouse")
                self.assertIsNotNone(opt_tree.args.get("where"))
                join_node = opt_tree.find(exp.Join)
                self.assertIsNotNone(join_node)
                self.assertEqual(join_node.side, "")

    def test_standard_natural_array_paste_cross_and_invalid_combinations(self) -> None:
        # Standard joins preserve exact side/kind/method
        for sql, exp_method, exp_side, exp_kind in (
            ("SELECT * FROM a JOIN b ON a.id = b.id", "", "", ""),
            ("SELECT * FROM a INNER JOIN b ON a.id = b.id", "", "", "INNER"),
            ("SELECT * FROM a LEFT JOIN b ON a.id = b.id", "", "LEFT", ""),
            ("SELECT * FROM a LEFT OUTER JOIN b ON a.id = b.id", "", "LEFT", "OUTER"),
            ("SELECT * FROM a FULL OUTER JOIN b ON a.id = b.id", "", "FULL", "OUTER"),
            ("SELECT * FROM a NATURAL LEFT OUTER JOIN b", "NATURAL", "LEFT", "OUTER"),
            ("SELECT * FROM a NATURAL INNER JOIN b", "NATURAL", "", "INNER"),
            ("SELECT * FROM a CROSS JOIN b", "", "", "CROSS"),
            ("SELECT * FROM a PASTE JOIN b", "", "", "PASTE"),
            ("SELECT * FROM a ARRAY JOIN arr", "", "", "ARRAY"),
            ("SELECT * FROM a LEFT ARRAY JOIN arr", "", "LEFT", "ARRAY"),
        ):
            with self.subTest(sql=sql):
                parsed = parse_one(sql, read="clickhouse")
                join = parsed.args["joins"][0]
                self.assertEqual(join.method, exp_method)
                self.assertEqual(join.side, exp_side)
                self.assertEqual(join.kind, exp_kind)
                self.assertEqual(parsed.sql("clickhouse"), sql)

        # Contradictory or duplicate modifiers must not silently parse as valid joins
        for invalid in (
            "SELECT * FROM a INNER OUTER JOIN b ON a.id = b.id",
            "SELECT * FROM a LEFT INNER JOIN b ON a.id = b.id",
            "SELECT * FROM a INNER LEFT JOIN b ON a.id = b.id",
            "SELECT * FROM a OUTER LEFT JOIN b ON a.id = b.id",
            "SELECT * FROM a OUTER JOIN b ON a.id = b.id",
            "SELECT * FROM a LEFT OUTER OUTER JOIN b ON a.id = b.id",
            "SELECT * FROM a ANY ALL JOIN b ON a.id = b.id",
            "SELECT * FROM a LEFT RIGHT JOIN b ON a.id = b.id",
            "SELECT * FROM a INNER CROSS JOIN b ON a.id = b.id",
            "SELECT * FROM a CROSS INNER JOIN b ON a.id = b.id",
            "SELECT * FROM a LEFT CROSS JOIN b ON a.id = b.id",
            "SELECT * FROM a LEFT OUTER CROSS JOIN b ON a.id = b.id",
            "SELECT * FROM a LEFT PASTE JOIN b",
            "SELECT * FROM a INNER PASTE JOIN b",
            "SELECT * FROM a LEFT OUTER PASTE JOIN b",
            "SELECT * FROM a PASTE LEFT JOIN b",
            "SELECT * FROM a INNER ARRAY JOIN arr",
            "SELECT * FROM a LEFT OUTER ARRAY JOIN arr",
            "SELECT * FROM a RIGHT ARRAY JOIN arr",
            "SELECT * FROM a FULL ARRAY JOIN arr",
            "SELECT * FROM a ARRAY LEFT JOIN arr",
            "SELECT * FROM a LEFT STRAIGHT_JOIN b ON a.id = b.id",
            "SELECT * FROM a GLOBAL NATURAL LEFT JOIN b",
        ):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ParseError):
                    parse_one(invalid, read="clickhouse", error_level=ErrorLevel.RAISE)

    def test_comments_preserved_and_non_join_retreat_safe(self) -> None:
        # Comments on dropped OUTER / INNER tokens must be preserved in source order
        self.assertEqual(
            parse_one(
                "SELECT * FROM a LEFT /* c1 */ OUTER /* c2 */ ANY /* c3 */ JOIN b ON a.id = b.id",
                read="clickhouse",
            ).sql("clickhouse"),
            "SELECT * FROM a /* c1 */ /* c2 */ /* c3 */ LEFT ANY JOIN b ON a.id = b.id",
        )
        self.assertEqual(
            parse_one(
                "SELECT * FROM a INNER /* c1 */ ANY /* c2 */ JOIN b ON a.id = b.id",
                read="clickhouse",
            ).sql("clickhouse"),
            "SELECT * FROM a /* c1 */ /* c2 */ ANY JOIN b ON a.id = b.id",
        )
        self.assertEqual(
            parse_one(
                "SELECT * FROM a ANY /* c1 */ INNER /* c2 */ JOIN b ON a.id = b.id",
                read="clickhouse",
            ).sql("clickhouse"),
            "SELECT * FROM a /* c1 */ /* c2 */ ANY JOIN b ON a.id = b.id",
        )

        # Non-JOIN aliases / keywords retreat cleanly without mutating tokens
        for sql in (
            "SELECT * FROM a AS global",
            "SELECT * FROM a AS inner",
            "SELECT * FROM a AS left",
        ):
            with self.subTest(sql=sql):
                parsed = parse_one(sql, read="clickhouse")
                self.assertFalse(parsed.args.get("joins"))

        for bare in ("SELECT * FROM a INNER", "SELECT * FROM a LEFT"):
            with self.subTest(bare=bare):
                with self.assertRaises(ParseError):
                    parse_one(bare, read="clickhouse", error_level=ErrorLevel.RAISE)
                ignored = parse_one(bare, read="clickhouse", error_level=ErrorLevel.IGNORE)
                self.assertFalse(ignored.args.get("joins"))


if __name__ == "__main__":
    unittest.main()
