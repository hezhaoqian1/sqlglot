from __future__ import annotations

import sqlite3
import typing as t
import unittest

import duckdb

from sqlglot import Dialect, exp, parse, parse_one
from sqlglot.errors import ErrorLevel, ParseError
from sqlglot.expressions import core as expr_core
from sqlglot.parser import SENTINEL_NONE, Parser
from sqlglot.tokens import Token, TokenType


def _ast_fingerprint(expr: exp.Expr | None) -> tuple[t.Any, ...] | None:
    if expr is None:
        return None
    nodes = tuple(
        (
            type(node).__name__,
            node.comments,
            tuple(node._meta.items()) if node._meta is not None else None,
            node.arg_key,
            node.index,
        )
        for node in expr.walk()
    )
    return (expr.sql(), nodes)


def _make_slow_parser_class(base_cls: type[Parser]) -> type[Parser]:
    slow_cls = t.cast(
        type[Parser],
        type(
            f"_Slow{base_cls.__name__}",
            (base_cls,),
            {},
        ),
    )
    slow_cls._ALLOW_FAST_PRIMARY_LITERAL = False
    slow_cls._ALLOW_FAST_LITERAL = False
    slow_cls._ALLOW_FAST_EXPR_CSV = False
    slow_cls._ALLOW_FAST_VALUE_CSV = False
    slow_cls._ALLOW_FAST_IN_CSV = False
    slow_cls._SIMPLE_TYPE_MAP = {}
    slow_cls._HAS_CUSTOM_EXPRESSION = True
    slow_cls._HAS_CUSTOM_VALIDATE_EXPRESSION = True
    slow_cls._HAS_CUSTOM_SET_OPERATION = True
    return slow_cls


class TestOptPerf8ParserHotpaths(unittest.TestCase):
    def _assert_fast_matches_slow(
        self,
        sql: str,
        dialect: str | None = None,
        error_level: ErrorLevel = ErrorLevel.RAISE,
    ) -> None:
        d = Dialect.get_or_raise(dialect)
        fast_cls = d.parser_class
        slow_cls = _make_slow_parser_class(fast_cls)

        fast_ast = fast_cls(error_level=error_level, dialect=d).parse(d.tokenize(sql), sql)
        slow_ast = slow_cls(error_level=error_level, dialect=d).parse(d.tokenize(sql), sql)

        self.assertEqual(len(fast_ast), len(slow_ast), f"{dialect}: {sql}")
        for fa, sa in zip(fast_ast, slow_ast):
            self.assertEqual(_ast_fingerprint(fa), _ast_fingerprint(sa), f"{dialect}: {sql}")

    def test_parity_across_all_34_dialects(self) -> None:
        queries = (
            (
                "SELECT a, t.b AS alias_b, 'ok', 42, "
                "CAST(t.x AS DOUBLE PRECISION) AS dval, "
                "SUM(t.v), COUNT(*), SUM(t.v) OVER (PARTITION BY t.g ORDER BY a DESC), "
                "CASE WHEN t.c = 0 AND t.s = 'ok' THEN 'zero' "
                "WHEN t.c = 1 THEN t.d ELSE 'other' END AS label "
                "FROM tbl AS t WHERE t.id = 1 AND t.k >= 2 AND t.code IN (1, 2, 3) "
                "GROUP BY a, t.b, t.x, t.g, t.c, t.s, t.d ORDER BY a DESC"
            ),
            "SELECT a, b FROM t;",
            "SELECT a FROM t; SELECT b FROM u;",
        )
        for dname in sorted(Dialect.classes):
            if dname in ("prql", "dax"):
                continue
            for sql in queries:
                with self.subTest(dialect=dname or "sqlglot", sql=sql[:40]):
                    self._assert_fast_matches_slow(sql, dialect=dname or None)

    def test_comments_semicolons_uescape_and_edge_syntax_parity(self) -> None:
        cases: list[tuple[str | None, str]] = [
            # Comments on every token position in fast-path patterns
            (None, "SELECT /*c1*/ a /*c2*/ AS /*c3*/ b /*c4*/, /*c5*/ t /*c6*/ . /*c7*/ c FROM t"),
            (None, "SELECT a /* c */, b FROM t"),
            (None, "SELECT t.a /* c */ AS b, /* c2 */ t.c AS d FROM t"),
            (None, "SELECT CASE WHEN /*c1*/ t.a = /*c2*/ 1 THEN /*c3*/ 'x' ELSE /*c4*/ t.b END"),
            (None, "SELECT CAST(x AS INT /* type_comment */), CAST(y AS BIGINT) FROM t"),
            (None, "SELECT SUM(/* c */ t.a), COUNT(/* c2 */ *) FROM t"),
            # Semicolons and trailing comments
            (None, "SELECT 1;"),
            (None, "SELECT 1; /* trailing */"),
            (None, ";"),
            (None, "SELECT a FROM t; SELECT b FROM u;"),
            # UESCAPE (Postgres)
            ("postgres", r"""SELECT U&"a\0061" UESCAPE '\' FROM t"""),
            # NO_PAREN_FUNCTION_PARSERS in 1-part, 2-part, SELECT, CASE, WHERE
            (None, "SELECT CURRENT_DATE, CURRENT_TIMESTAMP, CURRENT_USER FROM t"),
            (None, "SELECT CURRENT_DATE AS d, CURRENT_TIMESTAMP AS ts FROM t"),
            (None, "SELECT CASE WHEN a = CURRENT_DATE THEN CURRENT_USER ELSE b END FROM t"),
            ("oracle", "SELECT SYSDATE, USER, t.col FROM t"),
            ("trino", "SELECT CURRENT_PATH, a FROM t"),
            # Oracle CONNECT BY PRIOR
            (
                "oracle",
                "SELECT id, PRIOR id AS pid FROM emp START WITH parent_id IS NULL CONNECT BY PRIOR id = parent_id",
            ),
            # Oracle join markers & Snowflake variant extract
            ("oracle", "SELECT a.x, b.y FROM a, b WHERE a.id = b.id(+)"),
            ("snowflake", "SELECT v:key, v:nested:leaf AS val, a.b FROM t"),
            # Ambiguous LIMIT / OFFSET / WINDOW aliases
            (None, "SELECT a LIMIT 1"),
            (None, "SELECT a OFFSET 2"),
            (None, "SELECT a AS limit, b AS offset FROM t"),
            (None, "SELECT a, SUM(b) OVER w FROM t WINDOW w AS (ORDER BY a)"),
            # AT TIME ZONE and bitwise shifts
            ("postgres", "SELECT ts AT TIME ZONE 'UTC' FROM t WHERE ts AT TIME ZONE 'UTC' = x"),
            ("postgres", "SELECT a << 1, b >> 2 FROM t WHERE a << 1 = 4 AND b >> 1 = 2"),
            # Simple vs complex types + TYPE_CONVERTERS
            ("duckdb", "SELECT CAST(x AS DECIMAL), CAST(y AS TEXT), CAST(z AS INT) FROM t"),
            ("snowflake", "SELECT CAST(x AS DECIMAL), CAST(y AS VARCHAR(10)), CAST(z AS INT)"),
            (
                "postgres",
                "SELECT x::INT, y::BIGINT, z::INT[], CAST(t AS TIMESTAMP WITH TIME ZONE) FROM tbl",
            ),
            ("postgres", "CREATE TABLE tbl (w INT ARRAY[3], z INT[])"),
            ("mysql", "SELECT CAST(x AS INT UNSIGNED), CAST(y AS CHAR(5)) FROM t"),
            ("materialize", "SELECT CAST(x AS INT LIST), CAST(y AS MAP[TEXT => INT]) FROM t"),
            ("bigquery", "SELECT CAST(x AS STRUCT<a INT64, b STRING>), a.b.c.d.e FROM t"),
            # Window & aggregate modifiers
            ("postgres", "SELECT SUM(t.a) FILTER (WHERE t.b > 0), COUNT(*) FROM t"),
            (
                "oracle",
                "SELECT FIRST_VALUE(t.a IGNORE NULLS) OVER (ORDER BY t.b), NTH_VALUE(t.a, 2) FROM LAST OVER (ORDER BY t.b) FROM t",
            ),
            ("duckdb", "SELECT ARRAY_AGG(t.a IGNORE NULLS), SUM(t.a + t.b) FROM t"),
            (
                "tsql",
                "SELECT PERCENTILE_DISC(0.5) WITHIN GROUP (ORDER BY t.a) OVER (PARTITION BY t.b) FROM t",
            ),
            # Trailing commas, EOF, multi-part, quoted identifiers, IN, VALUES
            (None, "SELECT a, b"),
            (None, "SELECT a,"),
            (None, 'SELECT "a"."b" AS "c", db.tbl.col, cat.db.tbl.col FROM t'),
            (None, "SELECT a FROM t WHERE a IN (x, y, 1, 'z')"),
            (None, "INSERT INTO t VALUES (1, 'a', 2), (3, 'b', 4)"),
        ]
        for dialect, sql in cases:
            with self.subTest(dialect=dialect or "sqlglot", sql=sql):
                self._assert_fast_matches_slow(sql, dialect=dialect)

    def test_inline_validation_parity_when_unittest_flag_false(self) -> None:
        orig_unittest = expr_core.UNITTEST
        try:
            expr_core.UNITTEST = False

            # Missing required args across ErrorLevels
            p_fast = Parser(error_level=ErrorLevel.RAISE)
            p_slow = _make_slow_parser_class(Parser)(error_level=ErrorLevel.RAISE)
            p_fast.expression(exp.EQ(this=exp.column("a")))
            p_slow.expression(exp.EQ(this=exp.column("a")))
            self.assertEqual([str(e) for e in p_fast.errors], [str(e) for e in p_slow.errors])
            self.assertEqual(len(p_fast.errors), 1)
            self.assertIn("Required keyword: 'expression' missing", str(p_fast.errors[0]))

            with self.assertRaises(ParseError):
                Parser(error_level=ErrorLevel.IMMEDIATE).expression(exp.EQ(this=exp.column("a")))

            p_ignore = Parser(error_level=ErrorLevel.IGNORE)
            p_ignore.expression(exp.EQ(this=exp.column("a")))
            self.assertEqual(p_ignore.errors, [])

            # Excess function arguments via validate_expression
            p_fn_fast = Parser(error_level=ErrorLevel.WARN)
            p_fn_slow = _make_slow_parser_class(Parser)(error_level=ErrorLevel.WARN)
            d = Dialect.get_or_raise(None)
            p_fn_fast.parse(d.tokenize("SELECT ABS(1, 2)"), "SELECT ABS(1, 2)")
            p_fn_slow.parse(d.tokenize("SELECT ABS(1, 2)"), "SELECT ABS(1, 2)")
            self.assertEqual(
                [str(e) for e in p_fn_fast.errors],
                [str(e) for e in p_fn_slow.errors],
            )
            self.assertEqual(len(p_fn_fast.errors), 1)
            self.assertIn(
                "greater than the maximum number of supported arguments", str(p_fn_fast.errors[0])
            )

            with self.assertRaises(ParseError) as fast_cm:
                Parser(error_level=ErrorLevel.IMMEDIATE).parse(
                    Dialect.get_or_raise(None).tokenize("SELECT ABS(1, 2)"),
                    "SELECT ABS(1, 2)",
                )
            with self.assertRaises(ParseError) as slow_cm:
                _make_slow_parser_class(Parser)(error_level=ErrorLevel.IMMEDIATE).parse(
                    Dialect.get_or_raise(None).tokenize("SELECT ABS(1, 2)"),
                    "SELECT ABS(1, 2)",
                )
            self.assertEqual(str(fast_cm.exception), str(slow_cm.exception))

            # Builtin VarMap custom error_messages is still invoked
            varmap_err = Parser(error_level=ErrorLevel.WARN)
            varmap_err.expression(
                exp.VarMap(
                    keys=exp.array(exp.Literal.string("a"), exp.Literal.string("b")),
                    values=exp.array(exp.Literal.number(1)),
                )
            )
            self.assertTrue(varmap_err.errors)

            # Custom Expr subclass overriding error_messages and update_positions
            calls: list[str] = []

            class CustomExpr(exp.Expression):
                arg_types = {"this": False}

                def error_messages(self, args: t.Sequence[object] | None = None) -> list[str]:
                    calls.append("error_messages")
                    return ["custom_err"]

                def update_positions(
                    self,
                    other: Token | exp.Expr | None = None,
                    line: int | None = None,
                    col: int | None = None,
                    start: int | None = None,
                    end: int | None = None,
                ) -> CustomExpr:
                    calls.append("update_positions")
                    return super().update_positions(other, line=line, col=col, start=start, end=end)

            p_custom = Parser(error_level=ErrorLevel.WARN)
            p_custom.expression(CustomExpr(), token=Token(TokenType.VAR, "x", line=1, col=1))
            self.assertEqual(calls, ["update_positions", "error_messages"])
            self.assertEqual(len(p_custom.errors), 1)
            self.assertIn("custom_err", str(p_custom.errors[0]))
        finally:
            expr_core.UNITTEST = orig_unittest

    def test_max_nodes_enforcement_with_fast_column_alias_csv(self) -> None:
        sql = "SELECT a AS x, b AS y, t.c AS z FROM t"
        d = Dialect.get_or_raise(None)
        with self.assertRaises(ParseError) as cm:
            Parser(max_nodes=3, error_level=ErrorLevel.IMMEDIATE).parse(d.tokenize(sql), sql)
        self.assertIn("Maximum number of AST nodes (3) exceeded", str(cm.exception))

    def test_advance_eof_and_negative_bounds(self) -> None:
        truncated_queries = (
            "CREATE TABLE t (a INT, FOREIGN KEY (a) REFERENCES b ON DELETE",
            "CREATE TABLE t (a INT, FOREIGN KEY (a) REFERENCES b ON DELETE SET",
        )
        for sql in truncated_queries:
            with self.assertRaises(ParseError):
                parse(sql, error_level=ErrorLevel.IMMEDIATE)
            parsed = parse(sql, error_level=ErrorLevel.IGNORE)
            self.assertEqual(len(parsed), 1)
            self.assertIsNotNone(parsed[0])

        d = Dialect.get_or_raise(None)
        p = Parser(dialect=d)
        p._tokens = d.tokenize("SELECT 1")
        p._tokens_size = len(p._tokens)
        p._index = 0
        p._curr = p._tokens[0]
        p._next = p._tokens[1]

        # _advance(-1) at index 0 must not wrap around to tokens[-1]
        p._advance(-1)
        self.assertEqual(p._index, -1)
        self.assertIs(p._curr, SENTINEL_NONE)
        self.assertIs(p._next, SENTINEL_NONE)
        self.assertIs(p._prev, SENTINEL_NONE)
        self.assertEqual(p._prev_comments, [])

        # Advancing past EOF must not raise IndexError
        p._advance(5)
        self.assertEqual(p._index, 4)
        self.assertIs(p._curr, SENTINEL_NONE)
        self.assertIs(p._next, SENTINEL_NONE)
        self.assertIs(p._prev, SENTINEL_NONE)
        self.assertEqual(p._prev_comments, [])

    def test_custom_parser_subclass_overrides_never_bypassed(self) -> None:
        events: list[str] = []
        d = Dialect.get_or_raise(None)

        class CustomAdvanceParser(Parser):
            def _advance(self, times: int = 1) -> None:
                events.append("_advance")
                super()._advance(times)

        self.assertFalse(CustomAdvanceParser._ALLOW_FAST_LITERAL)
        CustomAdvanceParser().parse(
            d.tokenize("SELECT a AS b, 1 FROM t WHERE c = 2"),
            "SELECT a AS b, 1 FROM t WHERE c = 2",
        )
        self.assertIn("_advance", events)

        events.clear()

        class CustomExpressionParser(Parser):
            def expression(
                self,
                instance: t.Any,
                token: Token | None = None,
                comments: list[str] | None = None,
            ) -> t.Any:
                events.append(type(instance).__name__)
                return super().expression(instance, token=token, comments=comments)

        self.assertTrue(CustomExpressionParser._HAS_CUSTOM_EXPRESSION)
        self.assertFalse(CustomExpressionParser._ALLOW_FAST_PRIMARY_LITERAL)
        self.assertFalse(CustomExpressionParser._ALLOW_FAST_LITERAL)
        CustomExpressionParser().parse(
            d.tokenize("SELECT a, t.b, 1, 'x' FROM t"),
            "SELECT a, t.b, 1, 'x' FROM t",
        )
        self.assertIn("Identifier", events)
        self.assertIn("Column", events)
        self.assertIn("Literal", events)

        events.clear()

        class CustomValidateParser(Parser):
            def validate_expression(self, expression: t.Any, args: list | None = None) -> t.Any:
                events.append("validate_expression")
                return super().validate_expression(expression, args)

        self.assertTrue(CustomValidateParser._HAS_CUSTOM_VALIDATE_EXPRESSION)
        CustomValidateParser().parse(d.tokenize("SELECT a AS b FROM t"), "SELECT a AS b FROM t")
        self.assertIn("validate_expression", events)

        events.clear()

        class CustomSetOpParser(Parser):
            def parse_set_operation(
                self, this: exp.Expr | None, intersect_only: bool = False
            ) -> exp.SetOperation | None:
                events.append("parse_set_operation")
                return super().parse_set_operation(this, intersect_only=intersect_only)

        self.assertTrue(CustomSetOpParser._HAS_CUSTOM_SET_OPERATION)
        self.assertFalse(CustomSetOpParser._ALLOW_FAST_LITERAL)
        CustomSetOpParser().parse(d.tokenize("SELECT 1, 2 FROM t"), "SELECT 1, 2 FROM t")
        self.assertIn("parse_set_operation", events)

        events.clear()

        class CustomFactorOperandParser(Parser):
            def _parse_factor_operand(self) -> exp.Expr | None:
                events.append("_parse_factor_operand")
                return super()._parse_factor_operand()

        self.assertFalse(CustomFactorOperandParser._ALLOW_FAST_LITERAL)
        CustomFactorOperandParser().parse(d.tokenize("SELECT 1, 2 FROM t"), "SELECT 1, 2 FROM t")
        self.assertIn("_parse_factor_operand", events)

        events.clear()

        class CustomTypeConverterParser(Parser):
            TYPE_CONVERTERS = {
                **Parser.TYPE_CONVERTERS,
                exp.DType.INT: lambda dtype: exp.DataType.build("BIGINT"),
            }

        self.assertNotIn(TokenType.INT, CustomTypeConverterParser._SIMPLE_TYPE_MAP)
        parsed = CustomTypeConverterParser().parse(
            d.tokenize("SELECT CAST(x AS INT)"), "SELECT CAST(x AS INT)"
        )[0]
        assert parsed is not None
        self.assertEqual(parsed.sql(), "SELECT CAST(x AS BIGINT)")

    def test_live_duckdb_and_sqlite_execution_roundtrip(self) -> None:
        sql = (
            "SELECT t.id AS item_id, t.grp, "
            "CAST(t.val AS DOUBLE PRECISION) AS val_d, "
            "CASE WHEN t.id = 1 AND t.grp = 'a' THEN 'first' "
            "WHEN t.id = 2 THEN 'second' ELSE 'other' END AS bucket, "
            "SUM(t.val) OVER (PARTITION BY t.grp ORDER BY t.id) AS running_sum "
            "FROM items AS t "
            "WHERE t.id IN (1, 2, 3) AND t.val >= 10 "
            "ORDER BY t.id"
        )
        parsed = parse_one(sql, read="postgres")
        self.assertEqual(len(parse(f"{sql};", read="postgres")), 1)

        duck_sql = parsed.sql(dialect="duckdb")
        with duckdb.connect(":memory:") as con:
            con.execute("CREATE TABLE items (id INT, grp VARCHAR, val INT)")
            con.execute("INSERT INTO items VALUES (1, 'a', 10), (2, 'a', 20), (3, 'b', 30)")
            duck_rows = con.execute(duck_sql).fetchall()

        sqlite_sql = parsed.sql(dialect="sqlite")
        with sqlite3.connect(":memory:") as scon:
            scon.execute("CREATE TABLE items (id INT, grp TEXT, val INT)")
            scon.execute("INSERT INTO items VALUES (1, 'a', 10), (2, 'a', 20), (3, 'b', 30)")
            sqlite_rows = scon.execute(sqlite_sql).fetchall()

        expected = [
            (1, "a", 10.0, "first", 10),
            (2, "a", 20.0, "second", 30),
            (3, "b", 30.0, "other", 30),
        ]
        self.assertEqual(duck_rows, expected)
        self.assertEqual(sqlite_rows, expected)
