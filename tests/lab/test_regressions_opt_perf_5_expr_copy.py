from __future__ import annotations

import copy
import unittest

import sqlglot
from sqlglot import exp
from sqlglot.expressions.core import Expr, Expression


class _CustomInt(int):
    pass


class TestOptPerf5ExprCopy(unittest.TestCase):
    def _assert_tree_isolated_and_wired(self, orig: Expr, cloned: Expr) -> None:
        self.assertIsNot(cloned, orig)
        self.assertEqual(cloned, orig)
        self.assertIsNone(cloned.parent)
        self.assertIsNone(cloned.arg_key)
        self.assertIsNone(cloned.index)

        orig_nodes = list(orig.walk())
        cloned_nodes = list(cloned.walk())
        self.assertEqual(len(cloned_nodes), len(orig_nodes))

        for o, c in zip(orig_nodes, cloned_nodes):
            self.assertIs(type(c), type(o))
            self.assertIsNot(c, o)
            self.assertIsNot(c.args, o.args)
            self.assertEqual(c._hash, o._hash)

            # Verify all 8 slots are initialized and properly isolated
            if o.comments is None:
                self.assertIsNone(c.comments)
            else:
                self.assertIsNot(c.comments, o.comments)
                self.assertEqual(c.comments, o.comments)

            if o._type is None:
                self.assertIsNone(c._type)
            else:
                self.assertIsNot(c._type, o._type)
                self.assertEqual(c._type, o._type)

            if o._meta is None:
                self.assertIsNone(c._meta)
            else:
                self.assertIsNot(c._meta, o._meta)
                self.assertEqual(c._meta, o._meta)

            # Verify child parent/arg_key/index wiring
            for k, v in c.args.items():
                if isinstance(v, Expr):
                    self.assertIs(v.parent, c)
                    self.assertEqual(v.arg_key, k)
                    self.assertIsNone(v.index)
                elif type(v) is list:
                    for i, item in enumerate(v):
                        if isinstance(item, Expr):
                            self.assertIs(item.parent, c)
                            self.assertEqual(item.arg_key, k)
                            self.assertEqual(item.index, i)

    def test_primitive_leaves_and_null_as_root_and_children(self) -> None:
        leaves: list[Expr] = [
            exp.Literal.number(42),
            exp.Literal.string("hello"),
            exp.Literal(this=123, is_string=False),
            exp.to_identifier("col_a"),
            exp.to_identifier('quoted"id', quoted=True),
            exp.Var(this="DAY"),
            exp.true(),
            exp.false(),
            exp.Null(),
            exp.BitString(this="1010"),
            exp.ByteString(this="abc", is_bytes=True),
            exp.HexString(this="ff"),
            exp.National(this="abc"),
            exp.RawString(this="raw"),
        ]

        for leaf in leaves:
            leaf.add_comments(["c_leaf"])
            leaf.type = exp.DataType.build("INT")
            leaf.meta["line"] = 1
            leaf.meta["col"] = 2
            leaf.meta["start"] = 3
            leaf.meta["end"] = 4
            leaf.meta["nested"] = {"k": [1, 2]}
            leaf.meta["custom_int"] = _CustomInt(7)
            _ = hash(leaf)

            with self.subTest(root_leaf=type(leaf).__name__):
                cloned = leaf.copy()
                self._assert_tree_isolated_and_wired(leaf, cloned)
                assert cloned.comments is not None
                cloned.comments.append("mut")
                self.assertEqual(leaf.comments, ["c_leaf"])
                cloned.meta["nested"]["k"].append(99)
                self.assertEqual(leaf.meta["nested"]["k"], [1, 2])
                self.assertIsNot(cloned.meta["custom_int"], leaf.meta["custom_int"])

        # Same leaves as single children and inside mixed list children
        container = exp.Anonymous(
            this="MIX",
            expressions=[leaves[0].copy(), None, "raw_str", leaves[3].copy(), leaves[8].copy()],
        )
        parent = exp.Alias(this=container, alias=leaves[3].copy())
        _ = hash(parent)
        cloned_parent = parent.copy()
        self._assert_tree_isolated_and_wired(parent, cloned_parent)
        cloned_list = cloned_parent.this.args["expressions"]
        self.assertIsNone(cloned_list[1])
        self.assertEqual(cloned_list[2], "raw_str")

    def test_primitive_with_nested_expr_child_is_deep_copied_and_wired(self) -> None:
        # Identifier(this=Placeholder()) as root
        ph_root = exp.Placeholder(this="p1")
        ident_root = exp.Identifier(this=ph_root)
        cloned_root = ident_root.copy()
        self.assertIsNot(cloned_root, ident_root)
        self.assertIsNot(cloned_root.this, ph_root)
        self.assertIsInstance(cloned_root.this, exp.Placeholder)
        self.assertEqual(cloned_root.this, ph_root)
        self.assertIs(cloned_root.this.parent, cloned_root)
        self.assertEqual(cloned_root.this.arg_key, "this")
        self.assertIsNone(cloned_root.this.index)

        # Identifier(this=Placeholder()) as single child (Column.this) and inside a list
        ph_single = exp.Placeholder(this="p2")
        col = exp.Column(this=exp.Identifier(this=ph_single))
        cloned_col = col.copy()
        self.assertIsNot(cloned_col.this, col.this)
        self.assertIsNot(cloned_col.this.this, ph_single)
        self.assertIs(cloned_col.this.parent, cloned_col)
        self.assertIs(cloned_col.this.this.parent, cloned_col.this)
        self.assertEqual(cloned_col.this.this.arg_key, "this")

        ph_list = exp.Placeholder(this="p3")
        lit_list = exp.Literal(this=exp.Placeholder(this="p4"), is_string=False)
        tuple_expr = exp.Tuple(expressions=[exp.Identifier(this=ph_list), lit_list])
        cloned_tuple = tuple_expr.copy()
        c_ident, c_lit = cloned_tuple.expressions
        self.assertIsNot(c_ident.this, ph_list)
        self.assertIs(c_ident.parent, cloned_tuple)
        self.assertEqual(c_ident.index, 0)
        self.assertIs(c_ident.this.parent, c_ident)
        self.assertIsNot(c_lit.this, lit_list.this)
        self.assertIs(c_lit.parent, cloned_tuple)
        self.assertEqual(c_lit.index, 1)
        self.assertIs(c_lit.this.parent, c_lit)

    def test_primitive_with_extra_expr_or_list_args_is_deep_copied_and_wired(self) -> None:
        # Identifier(this="a", extra=Placeholder("p")) as root, single child, and list child
        ph_root = exp.Placeholder(this="p")
        ident_extra = exp.Identifier(this="a", extra=ph_root)
        cloned_ident = ident_extra.copy()
        self._assert_tree_isolated_and_wired(ident_extra, cloned_ident)
        self.assertIsNot(cloned_ident.args["extra"], ph_root)
        self.assertIs(cloned_ident.args["extra"].parent, cloned_ident)
        self.assertEqual(cloned_ident.args["extra"].arg_key, "extra")
        self.assertIsNone(cloned_ident.args["extra"].index)

        # Literal(this="1", is_string=False, extra=[col("x")]) as root, single child, and list child
        col_x = exp.column("x")
        lit_extra = exp.Literal(this="1", is_string=False, extra=[col_x])
        cloned_lit = lit_extra.copy()
        self._assert_tree_isolated_and_wired(lit_extra, cloned_lit)
        self.assertIsNot(cloned_lit.args["extra"], lit_extra.args["extra"])
        self.assertIsNot(cloned_lit.args["extra"][0], col_x)
        self.assertIs(cloned_lit.args["extra"][0].parent, cloned_lit)
        self.assertEqual(cloned_lit.args["extra"][0].arg_key, "extra")
        self.assertEqual(cloned_lit.args["extra"][0].index, 0)

        # As single children (Column.this for Identifier, Alias.this for Literal)
        single_ident_parent = exp.Column(
            this=exp.Identifier(this="a", extra=exp.Placeholder(this="p1"))
        )
        cloned_single_ident = single_ident_parent.copy()
        self._assert_tree_isolated_and_wired(single_ident_parent, cloned_single_ident)
        self.assertIsNot(
            cloned_single_ident.this.args["extra"], single_ident_parent.this.args["extra"]
        )
        self.assertIs(cloned_single_ident.this.args["extra"].parent, cloned_single_ident.this)
        self.assertEqual(cloned_single_ident.this.args["extra"].arg_key, "extra")

        single_lit_parent = exp.Alias(
            this=exp.Literal(this="1", is_string=False, extra=[exp.column("x")]),
            alias=exp.Identifier(this="b", quoted=True, extra=exp.Placeholder(this="p2")),
        )
        cloned_single_lit = single_lit_parent.copy()
        self._assert_tree_isolated_and_wired(single_lit_parent, cloned_single_lit)
        self.assertIsNot(cloned_single_lit.this.args["extra"], single_lit_parent.this.args["extra"])
        self.assertIsNot(
            cloned_single_lit.this.args["extra"][0], single_lit_parent.this.args["extra"][0]
        )
        self.assertIs(cloned_single_lit.this.args["extra"][0].parent, cloned_single_lit.this)
        self.assertEqual(cloned_single_lit.this.args["extra"][0].arg_key, "extra")
        self.assertEqual(cloned_single_lit.this.args["extra"][0].index, 0)
        self.assertIsNot(
            cloned_single_lit.args["alias"].args["extra"],
            single_lit_parent.args["alias"].args["extra"],
        )
        self.assertIs(
            cloned_single_lit.args["alias"].args["extra"].parent, cloned_single_lit.args["alias"]
        )

        # Inside list children
        tuple_extra = exp.Tuple(
            expressions=[
                exp.Identifier(this="a", extra=exp.Placeholder(this="p3")),
                exp.Literal(this="1", is_string=False, extra=[exp.column("x")]),
            ]
        )
        cloned_tuple = tuple_extra.copy()
        self._assert_tree_isolated_and_wired(tuple_extra, cloned_tuple)
        ci, cl = cloned_tuple.expressions
        self.assertIsNot(ci.args["extra"], tuple_extra.expressions[0].args["extra"])
        self.assertIs(ci.args["extra"].parent, ci)
        self.assertEqual(ci.args["extra"].arg_key, "extra")
        self.assertIsNot(cl.args["extra"], tuple_extra.expressions[1].args["extra"])
        self.assertIsNot(cl.args["extra"][0], tuple_extra.expressions[1].args["extra"][0])
        self.assertIs(cl.args["extra"][0].parent, cl)
        self.assertEqual(cl.args["extra"][0].arg_key, "extra")
        self.assertEqual(cl.args["extra"][0].index, 0)

    def test_custom_primitive_subclass_with_extra_expr_arg(self) -> None:
        class CustomPrimitiveExpr(Expression):
            arg_types = {"this": True, "extra": False}
            is_primitive = True

        self.assertTrue(CustomPrimitiveExpr._fast_copy)
        self.assertTrue(CustomPrimitiveExpr._fast_primitive_copy)

        # Root
        extra_root = exp.Placeholder(this="ep_root")
        node = CustomPrimitiveExpr(this="v", extra=extra_root)
        cloned = node.copy()
        self._assert_tree_isolated_and_wired(node, cloned)
        self.assertIsNot(cloned.args["extra"], extra_root)
        self.assertIs(cloned.args["extra"].parent, cloned)
        self.assertEqual(cloned.args["extra"].arg_key, "extra")

        # Single child & list child (exercises loop node.is_primitive guard)
        parent = exp.Alias(
            this=CustomPrimitiveExpr(this="v1", extra=exp.Placeholder(this="ep1")),
            alias=exp.to_identifier("al"),
        )
        cloned_parent = parent.copy()
        self._assert_tree_isolated_and_wired(parent, cloned_parent)
        self.assertIsNot(cloned_parent.this.args["extra"], parent.this.args["extra"])
        self.assertIs(cloned_parent.this.args["extra"].parent, cloned_parent.this)

        tup = exp.Tuple(
            expressions=[CustomPrimitiveExpr(this="v2", extra=exp.Placeholder(this="ep2"))]
        )
        cloned_tup = tup.copy()
        self._assert_tree_isolated_and_wired(tup, cloned_tup)
        elem = cloned_tup.expressions[0]
        self.assertIsNot(elem.args["extra"], tup.expressions[0].args["extra"])
        self.assertIs(elem.args["extra"].parent, elem)

    def test_empty_comments_list_isolation(self) -> None:
        # Root primitive with empty comments=[]
        lit_root = exp.Literal.number(1)
        lit_root.comments = []
        cloned_root = lit_root.copy()
        self.assertEqual(cloned_root.comments, [])
        self.assertIsNot(cloned_root.comments, lit_root.comments)
        assert cloned_root.comments is not None
        cloned_root.comments.append("x")
        self.assertEqual(lit_root.comments, [])

        # Single-child & list-child inlined Identifier/Literal + parent with empty comments=[]
        ident_single = exp.to_identifier("c")
        ident_single.comments = []
        lit_single = exp.Literal.string("s")
        lit_single.comments = []
        ident_list = exp.to_identifier("i")
        ident_list.comments = []
        lit_list = exp.Literal.number(2)
        lit_list.comments = []

        expr = exp.Alias(
            this=exp.Tuple(expressions=[lit_list, ident_list]),
            alias=ident_single,
        )
        expr.comments = []
        expr.this.comments = []
        lit_alias = exp.Alias(this=lit_single, alias=exp.to_identifier("k"))
        lit_alias.comments = []

        for orig in (expr, lit_alias):
            cloned = orig.copy()
            self._assert_tree_isolated_and_wired(orig, cloned)
            for o_node, c_node in zip(orig.walk(), cloned.walk()):
                if o_node.comments is not None:
                    self.assertIsNot(c_node.comments, o_node.comments)
                    assert c_node.comments is not None
                    c_node.comments.append("x")
                    self.assertEqual(o_node.comments, [])

    def test_date_trunc_time_unit_and_datatype_copy(self) -> None:
        self.assertFalse(exp.DateTrunc._fast_copy)
        self.assertFalse(exp.Interval._fast_copy)
        self.assertFalse(exp.DateAdd._fast_copy)

        dt_unabbrev = exp.DateTrunc(
            unit=exp.Literal.string("Q"),
            this=exp.column("ts"),
            unabbreviate=False,
        )
        cloned_dt = dt_unabbrev.copy()
        self._assert_tree_isolated_and_wired(dt_unabbrev, cloned_dt)
        self.assertEqual(cloned_dt.args["unit"].name, "Q")

        interval_add = sqlglot.parse_one("DATE_ADD(d, INTERVAL 3 DAY) + INTERVAL 1 HOUR")
        interval_add.type = exp.DataType.build("TIMESTAMP")
        _ = hash(interval_add)
        cloned_int = interval_add.copy()
        self._assert_tree_isolated_and_wired(interval_add, cloned_int)
        self.assertEqual(cloned_int.sql(), interval_add.sql())

        # DataType with nested STRUCT/ARRAY children
        dtype = exp.DataType.build("ARRAY<STRUCT<a DECIMAL(10, 2), b VARCHAR(5)>>")
        cloned_dtype = dtype.copy()
        self._assert_tree_isolated_and_wired(dtype, cloned_dtype)

    def test_deepcopy_memo_identity(self) -> None:
        e = sqlglot.parse_one("SELECT a + 1 FROM t")
        res = copy.deepcopy([e, e])
        self.assertIsNot(res[0], e)
        self.assertIs(res[0], res[1])
        self.assertEqual(res[0], e)

        leaf = exp.Literal.number(7)
        res_leaf = copy.deepcopy([leaf, leaf])
        self.assertIsNot(res_leaf[0], leaf)
        self.assertIs(res_leaf[0], res_leaf[1])

    def test_custom_expr_subclasses_overriding_init_or_new(self) -> None:
        class CustomInitExpr(Expression):
            arg_types = {"this": True}

            def __init__(self, **args: object) -> None:
                super().__init__(**args)
                self.custom_flag = "from_init"

        class CustomLiteralSubclass(exp.Literal):
            def __init__(self, **args: object) -> None:
                super().__init__(**args)
                self.lit_tag = "custom_lit"

        class CustomNewExpr(Expression):
            arg_types = {"this": True}
            new_calls = 0

            def __new__(cls, *args: object, **kwargs: object) -> CustomNewExpr:
                cls.new_calls += 1
                return super().__new__(cls)

        self.assertFalse(CustomInitExpr._fast_copy)
        self.assertFalse(CustomLiteralSubclass._fast_copy)
        self.assertFalse(CustomLiteralSubclass._fast_primitive_copy)
        self.assertFalse(CustomNewExpr._fast_copy)

        # As root
        c1 = CustomInitExpr(this=exp.Literal.number(1))
        c1_copy = c1.copy()
        self.assertIsNot(c1_copy, c1)
        self.assertEqual(c1_copy.custom_flag, "from_init")
        self.assertIs(c1_copy.this.parent, c1_copy)

        l1 = CustomLiteralSubclass(this="abc", is_string=True)
        l1_copy = l1.copy()
        self.assertIsNot(l1_copy, l1)
        self.assertEqual(l1_copy.lit_tag, "custom_lit")
        self.assertEqual(l1_copy.args, {"this": "abc", "is_string": True})

        # As single child and inside list child
        wrap = exp.Tuple(
            expressions=[
                CustomInitExpr(this=exp.Literal.number(2)),
                CustomLiteralSubclass(this="xyz", is_string=True),
            ]
        )
        alias_wrap = exp.Alias(
            this=CustomInitExpr(this=wrap),
            alias=CustomLiteralSubclass(this="a", is_string=False),
        )
        cloned_wrap = alias_wrap.copy()
        self.assertEqual(cloned_wrap.this.custom_flag, "from_init")
        self.assertEqual(cloned_wrap.args["alias"].lit_tag, "custom_lit")
        elem0, elem1 = cloned_wrap.this.this.expressions
        self.assertEqual(elem0.custom_flag, "from_init")
        self.assertEqual(elem1.lit_tag, "custom_lit")

        # Custom __new__ is invoked when copying
        before_calls = CustomNewExpr.new_calls
        n1 = CustomNewExpr(this=exp.Literal.number(9))
        self.assertEqual(CustomNewExpr.new_calls, before_calls + 1)
        n1_copy = n1.copy()
        self.assertEqual(CustomNewExpr.new_calls, before_calls + 2)
        self.assertIsNot(n1_copy, n1)
        self.assertIs(n1_copy.this.parent, n1_copy)

    def test_complex_parsed_query_full_tree_invariants(self) -> None:
        sql = """
        WITH cte AS (
            SELECT /* c1 */ a, b + 1 AS b1, CASE WHEN c IN (1, 2, 3, 'x') THEN 'y' ELSE 'z' END AS flag
            FROM db.tbl AS t
            WHERE t.d > CAST('2024-01-01' AS DATE)
        )
        SELECT cte.a, SUM(cte.b1) OVER (PARTITION BY cte.flag ORDER BY cte.a) AS s
        FROM cte
        ORDER BY cte.a DESC
        LIMIT 10
        """
        orig = sqlglot.parse_one(sql)
        _ = hash(orig)
        cloned = orig.copy()
        self._assert_tree_isolated_and_wired(orig, cloned)
        self.assertEqual(cloned.sql(), orig.sql())


if __name__ == "__main__":
    unittest.main()
