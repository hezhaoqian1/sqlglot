from __future__ import annotations

import copy
import unittest

import sqlglot
from sqlglot import exp
from sqlglot.tokenizer_core import Token, TokenType


class TestOptPerf1ExprCore(unittest.TestCase):
    def test_copy_and_deepcopy_independence_meta_comments_type(self) -> None:
        expr = sqlglot.parse_one("SELECT a + 1 AS b FROM t /* root_comment */")
        col = expr.find(exp.Column)
        lit = expr.find(exp.Literal)
        assert col is not None and lit is not None

        expr.add_comments(["c1", "c2"])
        col.type = exp.DataType.build("DECIMAL(10, 2)")
        lit.type = exp.DataType.build("INT")

        nested_dict = {"k": [1, 2]}
        nested_list = ["x", {"y": 3}]
        meta_dtype = exp.DataType.build("STRUCT<a INT>")
        col.meta["nonnull"] = True
        col.meta["label"] = "immutable"
        col.meta["ratio"] = 0.5
        col.meta["empty"] = None
        col.meta["nested_dict"] = nested_dict
        col.meta["nested_list"] = nested_list
        col.meta["query_type"] = meta_dtype

        # Also attach mutable meta and comments to a primitive node (Literal).
        lit.add_comments(["lit_c"])
        lit.meta["tags"] = ["a", "b"]

        for cloned in (expr.copy(), copy.deepcopy(expr)):
            self.assertIsNot(cloned, expr)
            self.assertEqual(cloned, expr)

            # Comments are copied, never aliased.
            self.assertIsNot(cloned.comments, expr.comments)
            self.assertEqual(cloned.comments, expr.comments)
            assert cloned.comments is not None
            cloned.comments.append("mutated")
            self.assertNotIn("mutated", expr.comments or [])

            cloned_col = cloned.find(exp.Column)
            cloned_lit = cloned.find(exp.Literal)
            assert cloned_col is not None and cloned_lit is not None

            # _type is deep-copied.
            self.assertIsNot(cloned_col._type, col._type)
            self.assertEqual(cloned_col._type, col._type)
            assert cloned_col._type is not None
            cloned_col._type.set("expressions", [])
            self.assertEqual(col.type, exp.DataType.build("DECIMAL(10, 2)"))

            # _meta dict and mutable values are deep-copied; immutables preserved.
            self.assertIsNot(cloned_col._meta, col._meta)
            self.assertEqual(cloned_col.meta_get("nonnull"), True)
            self.assertEqual(cloned_col.meta_get("label"), "immutable")
            self.assertEqual(cloned_col.meta_get("ratio"), 0.5)
            self.assertIsNone(cloned_col.meta_get("empty"))

            self.assertIsNot(cloned_col.meta["nested_dict"], nested_dict)
            self.assertIsNot(cloned_col.meta["nested_dict"]["k"], nested_dict["k"])
            cloned_col.meta["nested_dict"]["k"].append(99)
            self.assertEqual(nested_dict["k"], [1, 2])

            self.assertIsNot(cloned_col.meta["nested_list"], nested_list)
            cloned_col.meta["nested_list"][1]["y"] = 999
            self.assertEqual(nested_list[1]["y"], 3)

            self.assertIsNot(cloned_col.meta["query_type"], meta_dtype)
            self.assertEqual(cloned_col.meta["query_type"], meta_dtype)

            # Primitive node args, comments, _type, and _meta are also independent.
            self.assertIsNot(cloned_lit.args, lit.args)
            cloned_lit.args["this"] = "999"
            self.assertEqual(lit.args["this"], "1")

            self.assertIsNot(cloned_lit.comments, lit.comments)
            assert cloned_lit.comments is not None
            cloned_lit.comments.append("other")
            self.assertEqual(lit.comments, ["lit_c"])

            self.assertIsNot(cloned_lit.meta["tags"], lit.meta["tags"])
            cloned_lit.meta["tags"].append("c")
            self.assertEqual(lit.meta["tags"], ["a", "b"])

            self.assertIsNot(cloned_lit._type, lit._type)
            self.assertEqual(cloned_lit._type, lit._type)

    def test_copy_mixed_expr_and_non_expr_list_preserves_parent_arg_key_and_index(self) -> None:
        e0 = exp.Literal.number(10)
        e3 = exp.column("x", "t")
        parent = exp.Anonymous(this="MIXED", expressions=[e0, None, "raw", e3])

        # Verify __init__ parent/index wiring first.
        self.assertIs(e0.parent, parent)
        self.assertEqual(e0.arg_key, "expressions")
        self.assertEqual(e0.index, 0)
        self.assertIs(e3.parent, parent)
        self.assertEqual(e3.arg_key, "expressions")
        self.assertEqual(e3.index, 3)

        cloned = parent.copy()
        cloned_list = cloned.args["expressions"]
        self.assertIsNot(cloned_list, parent.args["expressions"])
        self.assertEqual(len(cloned_list), 4)
        self.assertIsNone(cloned_list[1])
        self.assertEqual(cloned_list[2], "raw")

        c0, c3 = cloned_list[0], cloned_list[3]
        self.assertIsNot(c0, e0)
        self.assertIsNot(c3, e3)
        self.assertIs(c0.parent, cloned)
        self.assertEqual(c0.arg_key, "expressions")
        self.assertEqual(c0.index, 0)
        self.assertIs(c3.parent, cloned)
        self.assertEqual(c3.arg_key, "expressions")
        self.assertEqual(c3.index, 3)

        # Non-list child has index None.
        self.assertIs(c3.this.parent, c3)
        self.assertEqual(c3.this.arg_key, "this")
        self.assertIsNone(c3.this.index)

        # Mutating cloned list does not affect original.
        cloned_list.append(exp.Literal.number(99))
        self.assertEqual(len(parent.args["expressions"]), 4)

    def test_copy_preserves_hash_cache_without_wiping_ancestors(self) -> None:
        expr = sqlglot.parse_one("SELECT a, b FROM t WHERE c IN (1, 2, 3, 4, 5)")
        orig_hash = hash(expr)
        orig_nodes = list(expr.walk())
        self.assertTrue(all(n._hash is not None for n in orig_nodes))

        cloned = expr.copy()
        cloned_nodes = list(cloned.walk())
        self.assertEqual(len(cloned_nodes), len(orig_nodes))
        self.assertEqual(cloned._hash, orig_hash)
        for o, c in zip(orig_nodes, cloned_nodes):
            self.assertIsNot(c, o)
            self.assertEqual(c._hash, o._hash)

        # Mutating cloned leaf wipes only cloned ancestor chain, never original.
        cloned_lit = cloned.find(exp.Literal)
        assert cloned_lit is not None
        cloned_lit.set("this", "999")
        self.assertIsNone(cloned._hash)
        self.assertEqual(expr._hash, orig_hash)
        self.assertNotEqual(hash(cloned), orig_hash)

    def test_update_positions_token_and_existing_meta(self) -> None:
        tok = Token(TokenType.NUMBER, "42", line=3, col=12, start=20, end=21)

        # Fresh node (_meta is None): exact 4-key order.
        fresh = exp.Literal.number(42)
        self.assertIsNone(fresh._meta)
        fresh.update_positions(tok)
        self.assertEqual(
            fresh._meta,
            {"line": 3, "col": 12, "start": 20, "end": 21},
        )
        assert fresh._meta is not None
        self.assertEqual(list(fresh._meta.keys()), ["line", "col", "start", "end"])

        # Pre-populated _meta: preserves existing non-position keys in place.
        populated = exp.Literal.number(42)
        populated.meta["nonnull"] = True
        populated.meta["custom"] = "keep"
        populated.update_positions(tok)
        self.assertEqual(
            populated._meta,
            {
                "nonnull": True,
                "custom": "keep",
                "line": 3,
                "col": 12,
                "start": 20,
                "end": 21,
            },
        )

        # Explicit line/col/start/end on fresh vs populated.
        fresh2 = exp.Literal.number(1)
        fresh2.update_positions(line=1, col=2, start=3, end=4)
        self.assertEqual(fresh2._meta, {"line": 1, "col": 2, "start": 3, "end": 4})

        populated2 = exp.Literal.number(1)
        populated2.meta["flag"] = True
        populated2.update_positions(line=5, col=6, start=7, end=8)
        self.assertEqual(
            populated2._meta,
            {"flag": True, "line": 5, "col": 6, "start": 7, "end": 8},
        )

        # Copying positions from another Expr copies only POSITION_META_KEYS.
        target = exp.Literal.number(7)
        target.update_positions(populated)
        self.assertEqual(target._meta, {"line": 3, "col": 12, "start": 20, "end": 21})

    def test_time_unit_and_date_trunc_init_and_copy(self) -> None:
        da = exp.DateAdd(
            this=exp.column("d"),
            expression=exp.Literal.number(1),
            unit=exp.Literal.string("D"),
        )
        self.assertIsInstance(da.unit, exp.Var)
        self.assertEqual(da.unit.name, "DAY")
        self.assertIs(da.unit.parent, da)
        self.assertEqual(da.unit.arg_key, "unit")

        da_copy = da.copy()
        self.assertIsNot(da_copy, da)
        self.assertIsNot(da_copy.unit, da.unit)
        self.assertEqual(da_copy.unit.name, "DAY")
        self.assertIs(da_copy.unit.parent, da_copy)
        self.assertEqual(da_copy.unit.arg_key, "unit")

        interval = exp.Interval(this=exp.Literal.number(2), unit=exp.Literal.string("W"))
        self.assertIsInstance(interval.unit, exp.Var)
        self.assertEqual(interval.unit.name, "WEEK")
        self.assertEqual(interval.copy().unit.name, "WEEK")

        dt = exp.DateTrunc(this=exp.column("d"), unit=exp.Literal.string("q"))
        self.assertIsInstance(dt.unit, exp.Literal)
        self.assertEqual(dt.unit.name, "QUARTER")
        self.assertIs(dt.unit.parent, dt)
        self.assertEqual(dt.unit.arg_key, "unit")

        dt_copy = dt.copy()
        self.assertIsNot(dt_copy, dt)
        self.assertIsNot(dt_copy.unit, dt.unit)
        self.assertEqual(dt_copy.unit.name, "QUARTER")
        self.assertIs(dt_copy.unit.parent, dt_copy)
        self.assertEqual(dt_copy.unit.arg_key, "unit")

        dt_oracle = exp.DateTrunc(
            this=exp.column("d"), unit=exp.Literal.string("q"), unabbreviate=False
        )
        self.assertEqual(dt_oracle.unit.name, "Q")
        self.assertEqual(dt_oracle.copy().unit.name, "Q")

    def test_hash_order_invariance_across_arg_counts(self) -> None:
        # 0-arg
        self.assertEqual(hash(exp.Star()), hash(exp.Star()))
        # 1-arg
        self.assertEqual(
            hash(exp.Not(this=exp.column("a"))),
            hash(exp.Not(this=exp.column("a"))),
        )
        # 2-arg with reversed insertion order in args
        eq1 = exp.EQ(this=exp.column("a"), expression=exp.Literal.number(1))
        eq2 = exp.EQ(expression=exp.Literal.number(1), this=exp.column("a"))
        self.assertEqual(hash(eq1), hash(eq2))
        self.assertEqual(eq1, eq2)
        # 2-arg _hash_raw_args (Literal) with reversed insertion order
        lit1 = exp.Literal(this="42", is_string=False)
        lit2 = exp.Literal(is_string=False, this="42")
        self.assertEqual(hash(lit1), hash(lit2))
        self.assertEqual(lit1, lit2)
        # 3+-arg
        s1 = exp.Select(
            expressions=[exp.column("a")],
            from_=exp.From(this=exp.to_table("t")),
            distinct=exp.Distinct(),
        )
        s2 = exp.Select(
            distinct=exp.Distinct(),
            from_=exp.From(this=exp.to_table("t")),
            expressions=[exp.column("a")],
        )
        self.assertEqual(hash(s1), hash(s2))
        self.assertEqual(s1, s2)

    def test_copy_edge_cases(self) -> None:
        # 1. copy.deepcopy preserves shared identity across container references.
        expr = sqlglot.parse_one("SELECT a FROM t")
        cloned_pair = copy.deepcopy([expr, expr])
        self.assertIsNot(cloned_pair[0], expr)
        self.assertIs(cloned_pair[0], cloned_pair[1])

        # 2. Copying a non-root child resets parent, arg_key, and index to None.
        tree = sqlglot.parse_one("SELECT a, b FROM t")
        child = tree.expressions[1]
        self.assertIs(child.parent, tree)
        self.assertEqual(child.arg_key, "expressions")
        self.assertEqual(child.index, 1)
        child_copy = child.copy()
        self.assertIsNone(child_copy.parent)
        self.assertIsNone(child_copy.arg_key)
        self.assertIsNone(child_copy.index)

        # 3. Nested Expr inside DataType (CAST(-1 AS INTERVAL HOUR)) copies cleanly and independently.
        cast_interval = sqlglot.parse_one("CAST(-1 AS INTERVAL HOUR)")
        cast_copy = cast_interval.copy()
        self.assertEqual(cast_copy, cast_interval)
        self.assertEqual(cast_copy.sql(), cast_interval.sql())
        orig_dt = cast_interval.find(exp.DataType)
        copy_dt = cast_copy.find(exp.DataType)
        assert orig_dt is not None and copy_dt is not None
        self.assertIsNot(copy_dt, orig_dt)
        if isinstance(orig_dt.this, exp.Expr):
            self.assertIsNot(copy_dt.this, orig_dt.this)
            self.assertIs(copy_dt.this.parent, copy_dt)

        # 4. Custom int/str subclasses in _meta are not treated as immutable builtins and get deep-copied.
        class TaggedInt(int):
            tags: list[str]

            def __new__(cls, value: int, tags: list[str]) -> TaggedInt:
                obj = super().__new__(cls, value)
                obj.tags = tags
                return obj

            def __deepcopy__(self, memo: dict[int, object]) -> TaggedInt:
                return TaggedInt(int(self), copy.deepcopy(self.tags, memo))

        class TaggedStr(str):
            tags: list[str]

            def __new__(cls, value: str, tags: list[str]) -> TaggedStr:
                obj = super().__new__(cls, value)
                obj.tags = tags
                return obj

            def __deepcopy__(self, memo: dict[int, object]) -> TaggedStr:
                return TaggedStr(str(self), copy.deepcopy(self.tags, memo))

        node = exp.Literal.number(1)
        ti = TaggedInt(7, ["a"])
        ts = TaggedStr("hi", ["b"])
        node.meta["ti"] = ti
        node.meta["ts"] = ts
        node_copy = node.copy()
        self.assertIsNot(node_copy.meta["ti"], ti)
        self.assertIsNot(node_copy.meta["ts"], ts)
        node_copy.meta["ti"].tags.append("x")
        node_copy.meta["ts"].tags.append("y")
        self.assertEqual(ti.tags, ["a"])
        self.assertEqual(ts.tags, ["b"])


if __name__ == "__main__":
    unittest.main()
