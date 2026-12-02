from __future__ import annotations

import typing as t
import unittest

import sqlglot
from sqlglot import Dialect, exp
from sqlglot.generator import Generator


class TestOptPerf3Generator(unittest.TestCase):
    def test_sql_dispatch_key_and_comments(self) -> None:
        gen = Generator(comments=True)
        self.assertEqual(gen.sql(None), "")
        self.assertEqual(gen.sql(""), "")
        self.assertEqual(gen.sql("RAW_SQL"), "RAW_SQL")
        self.assertEqual(gen.sql("RAW_SQL", key="this"), "RAW_SQL")

        # `key=` must still emit comments on the child expression even when caller passes comment=False.
        child = exp.Literal.number(42)
        child.add_comments(["child_c"])
        wrapper = exp.Paren(this=child)
        wrapper.add_comments(["outer_c"])
        self.assertEqual(gen.sql(wrapper, key="this", comment=False), "42 /* child_c */")
        self.assertEqual(gen.sql(wrapper, comment=False), "(42 /* child_c */)")
        self.assertEqual(gen.sql(wrapper, comment=True), "(42 /* child_c */) /* outer_c */")

        gen_no_comments = Generator(comments=False)
        self.assertEqual(gen_no_comments.sql(wrapper), "(42)")

        # Missing key returns empty string.
        self.assertEqual(gen.sql(wrapper, key="nonexistent"), "")

        # Unsupported node raises ValueError.
        with self.assertRaises(ValueError):
            gen.sql(t.cast(t.Any, 123))

    def test_column_parts_all_arities_shadow_and_comments(self) -> None:
        gen = Generator()
        self.assertEqual(gen.column_parts(exp.Column()), "")
        self.assertEqual(gen.column_parts(exp.column("a")), "a")
        self.assertEqual(gen.column_parts(exp.column("a", table="t")), "t.a")
        self.assertEqual(gen.column_parts(exp.column("a", table="t", db="d")), "d.t.a")
        self.assertEqual(
            gen.column_parts(exp.column("a", table="t", db="d", catalog="c")), "c.d.t.a"
        )
        self.assertEqual(gen.column_parts(exp.Column(table=exp.to_identifier("t"))), "t")

        # Comments on individual column parts are preserved.
        tbl = exp.to_identifier("t")
        tbl.add_comments(["tc"])
        col_id = exp.to_identifier("a")
        col_id.add_comments(["cc"])
        self.assertEqual(
            gen.column_parts(exp.Column(this=col_id, table=tbl)),
            "t /* tc */.a /* cc */",
        )

        # Shadowed column drops table qualifier only on dialects where projection aliases shadow sources.
        class ShadowDialect(Dialect):
            PROJECTION_ALIASES_SHADOW_SOURCE_NAMES = True

        shadow_col = exp.Column(
            this=exp.to_identifier("a"), table=exp.to_identifier("t"), shadow=True
        )
        self.assertEqual(ShadowDialect().generator().column_parts(shadow_col), "a")
        self.assertEqual(
            Dialect.get_or_raise("postgres").generator().column_parts(shadow_col), "t.a"
        )

        # BigQuery custom column_parts override still works.
        self.assertEqual(
            sqlglot.parse_one("SELECT a.b.c FROM t", read="bigquery").sql("bigquery"),
            "SELECT a.b.c FROM t",
        )

    def test_identifier_sql_identify_modes_reserved_and_escaping(self) -> None:
        ident = exp.to_identifier("Foo")
        safe_ident = exp.to_identifier("foo")
        self.assertEqual(Generator(identify=False).identifier_sql(ident), "Foo")
        self.assertEqual(Generator(identify=True).identifier_sql(ident), '"Foo"')
        self.assertEqual(Generator(identify="safe").identifier_sql(ident), "Foo")
        self.assertEqual(Generator(identify="safe").identifier_sql(safe_ident), '"foo"')
        self.assertEqual(Generator(identify="unsafe").identifier_sql(ident), '"Foo"')
        self.assertEqual(Generator(identify=False, normalize=True).identifier_sql(ident), "foo")
        self.assertEqual(Generator(identify="safe", normalize=True).identifier_sql(ident), "foo")

        quoted_ident = exp.to_identifier('a"b', quoted=True)
        self.assertEqual(Generator(identify=False).identifier_sql(quoted_ident), '"a""b"')

        multiline_ident = exp.to_identifier("a\nb", quoted=True)
        self.assertEqual(
            Generator(pretty=True).generate(multiline_ident),
            '"a\nb"',
        )

        # Invalid identify argument still raises ValueError.
        with self.assertRaises(ValueError):
            Generator(identify="invalid_mode").identifier_sql(ident)

        # Reserved keyword quoting in dialects with non-empty RESERVED_KEYWORDS.
        duck_gen = Dialect.get_or_raise("duckdb").generator(identify=False)
        self.assertEqual(duck_gen.identifier_sql(exp.to_identifier("select")), '"select"')

        # Snowflake unquoted DUAL and Oracle pseudocolumn ROWNUM preserve custom can_quote.
        self.assertEqual(
            sqlglot.parse_one("SELECT 1 FROM DUAL", read="snowflake").sql(
                "snowflake", identify=True
            ),
            "SELECT 1 FROM DUAL",
        )
        self.assertEqual(
            exp.Pseudocolumn(this=exp.to_identifier("ROWNUM")).sql("oracle", identify=True),
            "ROWNUM",
        )

        # Digit-starting identifier quoting.
        self.assertEqual(
            Dialect.get_or_raise("postgres")
            .generator(identify=False)
            .identifier_sql(exp.to_identifier("1abc")),
            '"1abc"',
        )

    def test_literal_sql_and_escape_str_across_dialects(self) -> None:
        self.assertEqual(Generator().literal_sql(exp.Literal(this="", is_string=True)), "''")
        self.assertEqual(Generator().literal_sql(exp.Literal(this="0", is_string=False)), "0")
        self.assertEqual(Generator().literal_sql(exp.Literal(this=None, is_string=False)), "")
        # Non-str `this` values must safely stringify rather than crashing or returning non-str.
        num_lit = exp.Literal(this=123, is_string=False)
        str_lit = exp.Literal(this=123, is_string=True)
        self.assertEqual(Generator().literal_sql(num_lit), "123")
        self.assertEqual(Generator().generate(num_lit), "123")
        self.assertEqual(Generator().literal_sql(str_lit), "'123'")
        self.assertEqual(Generator().generate(str_lit), "'123'")
        self.assertEqual(
            Dialect.get_or_raise("mysql").generator().literal_sql(str_lit),
            "'123'",
        )

        sample = exp.Literal.string("it's a \\ test\nline2\r\t")
        for dialect_name in ("postgres", "duckdb", "sqlite", "mysql", "bigquery", "snowflake"):
            for pretty in (False, True):
                with self.subTest(dialect=dialect_name, pretty=pretty):
                    d = Dialect.get_or_raise(dialect_name)
                    gen = d.generator(pretty=pretty)
                    out = gen.generate(sample)
                    # Round-trip back into the same dialect preserves exact string value.
                    reparsed = sqlglot.parse_one(out, read=dialect_name)
                    self.assertIsInstance(reparsed, exp.Literal)
                    self.assertEqual(reparsed.this, sample.this)

        # escape_backslash=False leaves backslashes unescaped while still escaping other sequences.
        mysql_gen = Dialect.get_or_raise("mysql").generator()
        self.assertEqual(mysql_gen.escape_str("a\\b\nc", escape_backslash=True), "a\\\\b\\nc")
        self.assertEqual(mysql_gen.escape_str("a\\b\nc", escape_backslash=False), "a\\b\\nc")

        # High bytes in byte strings are escaped via \xNN.
        bq_gen = Dialect.get_or_raise("bigquery").generator()
        self.assertEqual(
            bq_gen.escape_str("a\xff", is_byte_string=True, is_bytes=True),
            "a\\xff",
        )

        # Custom Generator subclass overriding escape_str must NOT be bypassed by _simple_literal_escape.
        class CustomEscapeGenerator(Generator):
            def escape_str(self, text: str, *args, **kwargs) -> str:
                return f"CUSTOM:{super().escape_str(text, *args, **kwargs)}"

        custom_gen = CustomEscapeGenerator()
        self.assertFalse(custom_gen._simple_literal_escape)
        self.assertEqual(custom_gen.sql(exp.Literal.string("hi")), "'CUSTOM:hi'")

    def test_binary_non_chained_chained_is_operator_and_comments(self) -> None:
        gen = Generator()
        # Non-chained
        self.assertEqual(gen.sql(sqlglot.parse_one("a = 1")), "a = 1")
        self.assertEqual(gen.sql(sqlglot.parse_one("a IS NULL")), "a IS NULL")
        self.assertEqual(
            gen.binary(exp.Is(this=exp.column("a"), expression=exp.null(), negate=True), "IS"),
            "a IS NOT NULL",
        )
        self.assertEqual(
            gen.binary(exp.EQ(this=exp.column("a"), expression=exp.Literal.number(1)), ""),
            "a  1",
        )

        # Non-chained with comments
        eq_c = exp.EQ(this=exp.column("a"), expression=exp.Literal.number(1))
        eq_c.add_comments(["op_c"])
        self.assertEqual(gen.binary(eq_c, "="), "a = /* op_c */ 1")
        self.assertEqual(Generator(comments=False).binary(eq_c, "="), "a = 1")

        # Postgres OPERATOR(...)
        pg_op = sqlglot.parse_one("a OPERATOR(pg_catalog.=) b", read="postgres")
        self.assertEqual(pg_op.sql("postgres"), "a OPERATOR(pg_catalog.=) b")
        pg_chained_op = sqlglot.parse_one(
            "a OPERATOR(pg_catalog.+) b OPERATOR(pg_catalog.*) c", read="postgres"
        )
        self.assertEqual(
            pg_chained_op.sql("postgres"),
            "a OPERATOR(pg_catalog.+) b OPERATOR(pg_catalog.*) c",
        )

        # Chained binary where only the outer node has `operator=` must not leak onto inner nodes.
        inner_add = exp.Add(this=exp.column("a"), expression=exp.column("b"))
        outer_add = exp.Add(
            this=inner_add,
            expression=exp.column("c"),
            operator="pg_catalog.+",
        )
        self.assertEqual(
            gen.binary(outer_add, "+"),
            "a + b OPERATOR(pg_catalog.+) c",
        )

        # Chained binary with comments and pretty printing
        chained = sqlglot.parse_one("a + /* c1 */ b + /* c2 */ c + d")
        self.assertEqual(chained.sql(), "a + /* c1 */ b + /* c2 */ c + d")
        self.assertEqual(
            sqlglot.parse_one("a = 1 AND b = 2 AND c = 3").sql(pretty=True),
            "a = 1 AND b = 2 AND c = 3",
        )

        # Chained IS with boolean vs non-boolean
        chained_is = exp.Is(
            this=exp.Is(this=exp.column("a"), expression=exp.null()),
            expression=exp.true(),
            negate=True,
        )
        self.assertEqual(gen.binary(chained_is, "IS"), "a IS NULL IS NOT TRUE")

    def test_expressions_flat_pretty_prefix_empty_and_comments(self) -> None:
        gen = Generator()
        self.assertEqual(gen.expressions(sqls=[]), "")
        self.assertEqual(gen.expressions(sqls=["a", "b", "c"], flat=True), "a, b, c")
        self.assertEqual(gen.expressions(sqls=["a", "", "c"], flat=True), "a, c")

        # Non-pretty preserves exact empty-item handling, including trailing empty item separator.
        self.assertEqual(gen.expressions(sqls=["a", "b", "c"]), "a, b, c")
        self.assertEqual(gen.expressions(sqls=["a", "", "c"]), "a, c")
        self.assertEqual(gen.expressions(sqls=["a", "b", ""]), "a, b, ")
        self.assertEqual(gen.expressions(sqls=[""]), "")
        self.assertEqual(gen.expressions(sqls=["a", "b"], prefix="P "), "P a, P b")

        # Comments on expression items (both regular and WITH_SEPARATED_COMMENTS).
        e1 = exp.column("a")
        e1.add_comments(["c1"])
        e2 = exp.column("b")
        e2.add_comments(["c2"])
        self.assertEqual(gen.expressions(sqls=[e1, e2]), "a /* c1 */, b /* c2 */")

        sep_expr = sqlglot.parse_one("SELECT 1")
        sep_expr.add_comments(["sep_c"])
        self.assertEqual(gen.expressions(sqls=[sep_expr, e2]), "SELECT 1 /* sep_c */, b /* c2 */")

        # Pretty mode: normal, leading_comma, dynamic, new_line, skip_first/skip_last, comments.
        pretty_gen = Generator(pretty=True)
        self.assertEqual(pretty_gen.expressions(sqls=[e1, e2]), "  a, /* c1 */\n  b /* c2 */")
        self.assertEqual(
            pretty_gen.expressions(sqls=["a", "b"], skip_first=True),
            "a,\n  b",
        )
        self.assertEqual(
            pretty_gen.expressions(sqls=["a", "b"], new_line=True, indent=False),
            "\na,\nb\n",
        )
        self.assertEqual(
            Generator(pretty=True, leading_comma=True).expressions(sqls=[e1, e2]),
            "  a /* c1 */\n  , b /* c2 */",
        )
        self.assertEqual(
            Generator(pretty=False, leading_comma=True).expressions(sqls=["a", "b", ""]),
            "a, b, ",
        )

    def test_custom_maybe_comment_override_not_bypassed(self) -> None:
        class CustomCommentGenerator(Generator):
            def __init__(self, *args: t.Any, **kwargs: t.Any) -> None:
                super().__init__(*args, **kwargs)
                self.seen: list[str] = []

            def maybe_comment(
                self,
                sql: str,
                expression: exp.Expr | None = None,
                comments: list[str] | None = None,
                separated: bool = False,
            ) -> str:
                self.seen.append(sql)
                return f"{sql} /* hooked */" if sql else " /* hooked */"

        for pretty in (False, True):
            with self.subTest(pretty=pretty):
                gen = CustomCommentGenerator(pretty=pretty)
                self.assertFalse(gen._default_maybe_comment)

                # sql() invokes overridden maybe_comment even when expression.comments is None.
                gen.seen.clear()
                self.assertEqual(gen.sql(exp.Literal.number(7)), "7 /* hooked */")
                self.assertEqual(gen.seen, ["7"])

                # binary() non-chained invokes overridden maybe_comment on uncommented operator.
                gen.seen.clear()
                eq = exp.EQ(this=exp.column("a"), expression=exp.Literal.number(1))
                out_eq = gen.binary(eq, "=")
                self.assertIn("= /* hooked */", out_eq)
                self.assertIn("=", gen.seen)

                # binary() chained invokes overridden maybe_comment on each operator.
                gen.seen.clear()
                chained = sqlglot.parse_one("a + b + c")
                assert isinstance(chained, exp.Binary)
                out_chained = gen.binary(chained, "+")
                self.assertEqual(out_chained.count("+ /* hooked */"), 2)
                self.assertEqual(gen.seen.count("+"), 2)

                # expressions() invokes overridden maybe_comment on uncommented expression items.
                gen.seen.clear()
                out_exprs = gen.expressions(sqls=[exp.Literal.number(1), exp.Literal.number(2)])
                self.assertEqual(out_exprs.count("/* hooked */"), 2)
                self.assertEqual(gen.seen, ["", ""])

    def test_custom_replace_line_breaks_override_not_bypassed(self) -> None:
        class CustomLineBreakGenerator(Generator):
            def __init__(self, *args: t.Any, **kwargs: t.Any) -> None:
                super().__init__(*args, **kwargs)
                self.calls: list[str] = []

            def _replace_line_breaks(self, string: str) -> str:
                self.calls.append(string)
                return string.replace("\n", "<NL>")

        gen = CustomLineBreakGenerator(pretty=False)
        self.assertFalse(gen._default_replace_line_breaks)
        self.assertFalse(gen._simple_literal_escape)

        # identifier_sql()
        gen.calls.clear()
        self.assertEqual(
            gen.identifier_sql(exp.to_identifier("a\nb", quoted=True)),
            '"a<NL>b"',
        )
        self.assertEqual(gen.calls, ["a\nb"])

        # literal_sql()
        gen.calls.clear()
        self.assertEqual(
            gen.literal_sql(exp.Literal.string("x\ny")),
            "'x<NL>y'",
        )
        self.assertEqual(gen.calls, ["x\ny"])

        # escape_str()
        gen.calls.clear()
        self.assertEqual(gen.escape_str("p\nq"), "p<NL>q")
        self.assertEqual(gen.calls, ["p\nq"])


if __name__ == "__main__":
    unittest.main()
