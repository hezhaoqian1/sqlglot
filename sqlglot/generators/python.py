from __future__ import annotations

import itertools

from sqlglot import exp, generator
from sqlglot.dialects.dialect import inline_array_sql
from sqlglot.helper import subclasses


def _ordered_py(self, expression):
    this = self.sql(expression, "this")
    desc = "True" if expression.args.get("desc") else "False"
    nulls_first = "True" if expression.args.get("nulls_first") else "False"
    return f"ORDERED({this}, {desc}, {nulls_first})"


def _rename(self, e):
    try:
        values = list(e.args.values())

        if len(values) == 1:
            values = values[0]
            if not isinstance(values, list):
                return self.func(e.key, values)
            return self.func(e.key, *values)

        if isinstance(e, exp.Func) and e.is_var_len_args:
            args = itertools.chain.from_iterable(x if isinstance(x, list) else [x] for x in values)
            return self.func(e.key, *args)

        return self.func(e.key, *values)
    except Exception as ex:
        raise Exception(f"Could not rename {repr(e)}") from ex


def _case_sql(self, expression):
    this = self.sql(expression, "this")
    default = self.sql(expression, "default") or "None"

    if this:
        ifs = ", ".join(
            f"(lambda: {self.sql(e, 'this')}, lambda: {self.sql(e, 'true')})"
            for e in expression.args["ifs"]
        )
        ifs_tuple = f"({ifs},)" if ifs else "()"
        return f"CASE({this}, {ifs_tuple}, lambda: {default})"

    chain = default
    for e in reversed(expression.args["ifs"]):
        true = self.sql(e, "true")
        condition = self.sql(e, "this")
        chain = f"{true} if {condition} else ({chain})"

    return f"({chain})"


def _between_sql(self: generator.Generator, e: exp.Between) -> str:
    if e.args.get("symmetric"):
        return f"BETWEEN({self.sql(e, 'this')}, {self.sql(e, 'low')}, {self.sql(e, 'high')}, True)"
    return self.func("BETWEEN", e.this, e.args.get("low"), e.args.get("high"))


def _datediff_sql(self: generator.Generator, e: exp.DateDiff) -> str:
    unit = e.args.get("unit")
    if isinstance(unit, exp.WeekStart):
        unit_name = f"WEEK({unit.name.upper()})" if unit.this else "WEEK"
        unit_sql = self.sql(exp.Literal.string(unit_name))
    elif isinstance(unit, exp.Var):
        unit_sql = self.sql(exp.Literal.string(unit.name.upper()))
    elif unit is not None:
        unit_sql = self.sql(unit)
    else:
        unit_sql = self.sql(exp.Literal.string("DAY"))
    boundary_arg = e.args.get("date_part_boundary")
    boundary = "None" if boundary_arg is None else ("True" if boundary_arg else "False")
    return f"DATEDIFF({self.sql(e, 'this')}, {self.sql(e, 'expression')}, {unit_sql}, {boundary})"


def _struct_sql(self: generator.Generator, e: exp.Struct) -> str:
    args: list[exp.Expr] = []
    for expr in e.expressions:
        if isinstance(expr, exp.PropertyEQ):
            key = expr.this
            if isinstance(key, exp.Identifier):
                key = exp.Literal.string(key.name)
            args.extend((key, expr.expression))
        else:
            args.append(expr)
    return self.func("STRUCT", *args)


def _lambda_sql(self, e: exp.Lambda) -> str:
    names = {e.name.lower() for e in e.expressions}

    e = e.transform(
        lambda n: (
            exp.var(n.name) if isinstance(n, exp.Identifier) and n.name.lower() in names else n
        )
    ).assert_is(exp.Lambda)

    return f"lambda {self.expressions(e, flat=True)}: {self.sql(e, 'this')}"


def _like_sql(self: generator.Generator, e: exp.Like | exp.ILike) -> str:
    sql = self.func(e.key, e.this, e.expression)

    if e.args.get("negate"):
        sql = f"NOT({sql})"

    return sql


def _escape_sql(self: generator.Generator, e: exp.Escape) -> str:
    this = e.this.unnest()
    if isinstance(this, (exp.Like, exp.ILike)):
        sql = self.func(this.key, this.this, this.expression, e.expression)
        if this.args.get("negate"):
            sql = f"NOT({sql})"
        return sql
    return _rename(self, e)


def _is_sql(self: generator.Generator, e: exp.Is) -> str:
    if isinstance(e.expression, exp.Null):
        if isinstance(e.this, exp.Literal):
            return self.binary(e, "!=" if e.args.get("negate") else "==")
        return self.binary(e, "is not" if e.args.get("negate") else "is")

    sql = self.func("ISBOOL", e.this, e.expression)
    if e.args.get("negate"):
        sql = f"NOT({sql})"
    return sql


def _coalesce_sql(self: generator.Generator, e: exp.Coalesce) -> str:
    args = [arg for arg in (e.this, *e.expressions) if arg is not None]
    lambdas = ", ".join(f"lambda: {self.sql(arg)}" for arg in args)
    return f"COALESCE({lambdas})"


def _if_sql(self: generator.Generator, e: exp.If) -> str:
    false_sql = self.sql(e, "false") or "None"
    return f"IF({self.sql(e, 'this')}, lambda: {self.sql(e, 'true')}, lambda: {false_sql})"


def _unwrap_null_handling(node: exp.Expr | None) -> tuple[exp.Expr | None, bool | None]:
    mode: bool | None = None
    while isinstance(node, (exp.IgnoreNulls, exp.RespectNulls)):
        if mode is None:
            mode = isinstance(node, exp.IgnoreNulls)
        node = node.this
        if node is not None:
            node = node.unnest()
    return node, mode


def _filter_none_gen(arg_sql: str) -> str:
    return f"(_v for _v in {arg_sql} if _v is not None)"


def _distinct_agg_arg_sql(
    self: generator.Generator,
    target: exp.Distinct,
    *,
    cond_sql: str | None = None,
    override_ignore: bool | None = None,
    inner_mode: bool | None = None,
) -> str:
    if len(target.expressions) == 1:
        elem, elem_mode = _unwrap_null_handling(target.expressions[0])
        if inner_mode is None:
            inner_mode = elem_mode
        effective_ignore = override_ignore if override_ignore is not None else bool(inner_mode)
        elem_sql = self.sql(elem) if elem is not None else "None"
        base_sql = f"FILTERAGG({elem_sql}, {cond_sql})" if cond_sql is not None else elem_sql
        if effective_ignore and elem is not None and not isinstance(elem, exp.Star):
            base_sql = _filter_none_gen(base_sql)
        return f"DISTINCT({base_sql})"

    parts = []
    for expr in target.expressions:
        elem, _ = _unwrap_null_handling(expr)
        elem_sql = self.sql(elem) if elem is not None else "None"
        parts.append(f"FILTERAGG({elem_sql}, {cond_sql})" if cond_sql is not None else elem_sql)
    return f"DISTINCT(ZIPNOTNULL({', '.join(parts)}))"


def _filter_sql(self: generator.Generator, e: exp.Filter, null_mode: bool | None = None) -> str:
    if e.this is None:
        return _rename(self, e)

    agg, outer_mode = _unwrap_null_handling(e.this.unnest())
    where = e.expression
    if not isinstance(agg, exp.AggFunc) or not isinstance(where, exp.Where):
        return _rename(self, e)

    cond_sql = self.sql(where, "this")
    override_ignore = null_mode if null_mode is not None else outer_mode
    target, inner_mode = _unwrap_null_handling(agg.this)
    if isinstance(target, exp.Distinct):
        arg_sql = _distinct_agg_arg_sql(
            self,
            target,
            cond_sql=cond_sql,
            override_ignore=override_ignore,
            inner_mode=inner_mode,
        )
    elif target is not None:
        effective_ignore = override_ignore if override_ignore is not None else bool(inner_mode)
        arg_sql = f"FILTERAGG({self.sql(target)}, {cond_sql})"
        if effective_ignore and not isinstance(target, exp.Star):
            arg_sql = _filter_none_gen(arg_sql)
    else:
        arg_sql = f"FILTERAGG(None, {cond_sql})"

    extra = [self.sql(arg) for arg in agg.expressions]
    args = ", ".join([arg_sql, *extra])
    return f"{agg.key.upper()}({args})"


def _div_sql(self: generator.Generator, e: exp.Div) -> str:
    denominator = self.sql(e, "expression")

    if e.args.get("safe"):
        denominator += " or None"

    sql = f"DIV({self.sql(e, 'this')}, {denominator})"

    if e.args.get("typed") and not (
        e.this.is_type(*exp.DataType.REAL_TYPES) or e.expression.is_type(*exp.DataType.REAL_TYPES)
    ):
        sql = f"INT({sql})"

    return sql


def _dpipe_sql(self: generator.Generator, e: exp.DPipe) -> str:
    if e.this.is_type(exp.DataType.Type.ARRAY) or e.expression.is_type(exp.DataType.Type.ARRAY):
        return self.func("ARRAYCONCAT", e.this, e.expression)

    return self.func("SAFECONCAT" if e.args.get("safe") else "CONCAT", e.this, e.expression)


def _distinct_sql(self, e: exp.Distinct) -> str:
    this = self.expressions(e, flat=True)

    if len(e.expressions) == 1:
        return f"DISTINCT({this})"

    return f"DISTINCT(ZIPNOTNULL({this}))"


class PythonGenerator(generator.Generator):
    TRANSFORMS = {
        **{klass: _rename for klass in subclasses(exp.__name__, exp.Binary)},
        **{klass: _rename for klass in exp.ALL_FUNCTIONS},
        exp.Case: _case_sql,
        exp.Alias: lambda self, e: self.sql(e.this),
        exp.Array: inline_array_sql,
        exp.And: lambda self, e: f"AND(lambda: {self.sql(e.left)}, lambda: {self.sql(e.right)})",
        exp.Between: _between_sql,
        exp.BitwiseNot: _rename,
        exp.Boolean: lambda self, e: "True" if e.this else "False",
        exp.Cast: lambda self, e: (
            f"CAST({self.sql(e.this)}, exp.DType."
            f"{e.to.this.name if isinstance(e.to.this, exp.DType) else exp.DType.USERDEFINED.name})"
        ),
        exp.Coalesce: _coalesce_sql,
        exp.Column: lambda self, e: f"scope[{self.sql(e, 'table') or None}][{self.sql(e.this)}]",
        exp.Concat: lambda self, e: self.func(
            "SAFECONCAT" if e.args.get("safe") else "CONCAT", *e.expressions
        ),
        exp.DateDiff: _datediff_sql,
        exp.Distinct: _distinct_sql,
        exp.Div: _div_sql,
        exp.DPipe: _dpipe_sql,
        exp.Escape: _escape_sql,
        exp.Extract: lambda self, e: f"EXTRACT('{e.name.lower()}', {self.sql(e, 'expression')})",
        exp.Filter: _filter_sql,
        exp.If: _if_sql,
        exp.ILike: _like_sql,
        exp.In: lambda self, e: self.func("IN", e.this, *e.expressions),
        exp.Interval: lambda self, e: f"INTERVAL({self.sql(e.this)}, '{self.sql(e.unit)}')",
        exp.Is: _is_sql,
        exp.JSONExtract: lambda self, e: self.func(e.key, e.this, e.expression, *e.expressions),
        exp.JSONPath: lambda self, e: f"[{','.join(self.sql(p) for p in e.expressions[1:])}]",
        exp.JSONPathKey: lambda self, e: f"'{self.sql(e.this)}'",
        exp.JSONPathSubscript: lambda self, e: f"'{e.this}'",
        exp.Lambda: _lambda_sql,
        exp.Like: _like_sql,
        exp.Neg: _rename,
        exp.Not: lambda self, e: self.func("NOT", e.this),
        exp.Null: lambda *_: "None",
        exp.Or: lambda self, e: f"OR(lambda: {self.sql(e.left)}, lambda: {self.sql(e.right)})",
        exp.Ordered: _ordered_py,
        exp.Pos: _rename,
        exp.Star: lambda *_: "1",
        exp.Struct: _struct_sql,
    }

    def _null_handling_sql(
        self, expression: exp.IgnoreNulls | exp.RespectNulls, ignore: bool
    ) -> str:
        if expression.this is None:
            return "None"
        inner, _ = _unwrap_null_handling(expression.this.unnest())
        if inner is None:
            return "None"
        if isinstance(inner, exp.Filter):
            return _filter_sql(self, inner, null_mode=ignore)
        if isinstance(inner, exp.AggFunc):
            extra = [self.sql(arg) for arg in inner.expressions]
            if inner.this is None:
                return self.sql(inner)
            target, _ = _unwrap_null_handling(inner.this)
            if target is None:
                return f"{inner.key.upper()}({', '.join(extra)})"
            if isinstance(target, exp.Distinct):
                arg_sql = _distinct_agg_arg_sql(self, target, override_ignore=ignore)
            else:
                arg_sql = self.sql(target)
                if ignore and not isinstance(target, exp.Star):
                    arg_sql = _filter_none_gen(arg_sql)
            args = ", ".join([arg_sql, *extra])
            return f"{inner.key.upper()}({args})"
        sql = self.sql(inner)
        parent = expression.parent
        if (
            ignore
            and not isinstance(inner, exp.Star)
            and (
                (isinstance(parent, exp.AggFunc) and expression.arg_key == "this")
                or (isinstance(parent, exp.Distinct) and len(parent.expressions) == 1)
            )
        ):
            return _filter_none_gen(sql)
        return sql

    def ignorenulls_sql(self, expression: exp.IgnoreNulls) -> str:
        return self._null_handling_sql(expression, ignore=True)

    def respectnulls_sql(self, expression: exp.RespectNulls) -> str:
        return self._null_handling_sql(expression, ignore=False)

    def slice_sql(self, expression: exp.Slice) -> str:
        step = self.sql(expression, "step")
        sql = f"{self.sql(expression.this)}:{self.sql(expression.expression)}"
        return f"{sql}:{step}" if step else sql
