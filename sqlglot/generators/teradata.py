from __future__ import annotations

import typing as t
from decimal import Decimal

from sqlglot import exp, generator, transforms
from sqlglot.dialects.dialect import (
    count_if_to_count,
    date_trunc_to_trunc_sql,
    logical_agg_to_max_min,
    max_or_greatest,
    min_or_least,
    rename_func,
    strposition_sql,
    to_number_with_nls_param,
)
from sqlglot.parsers.teradata import is_window_aggregate
from collections import defaultdict


def _date_add_sql(
    kind: t.Literal["+", "-"],
) -> t.Callable[[TeradataGenerator, exp.DateAdd | exp.DateSub], str]:
    def func(self: TeradataGenerator, expression: exp.DateAdd | exp.DateSub) -> str:
        this = self.sql(expression, "this")
        unit = expression.args.get("unit")
        value = self._simplify_unless_literal(expression.expression)

        if not isinstance(value, exp.Literal):
            self.unsupported("Cannot add non literal")

        if isinstance(value, exp.Neg):
            kind_to_op = {"+": "-", "-": "+"}
            value = exp.Literal.string(value.this.to_py())
        else:
            kind_to_op = {"+": "+", "-": "-"}
            value.set("is_string", True)

        return f"{this} {kind_to_op[kind]} {self.sql(exp.Interval(this=value, unit=unit))}"

    return func


class TeradataGenerator(generator.Generator):
    DAYOFWEEK_NAME = "DAYOFWEEK"
    EXTRACT_DOW_IS_ZERO_BASED = False
    EXTRACT_ISODOW_SUPPORTED = False
    SELECT_KINDS = ()
    TRY_SUPPORTED = False
    SUPPORTS_UESCAPE = False
    SUPPORTS_DECODE_CASE = False

    AFTER_HAVING_MODIFIER_TRANSFORMS = generator.AFTER_HAVING_MODIFIER_TRANSFORMS
    MOD_OPERATOR = "MOD"
    MOD_PAREN_PARENT_TYPES = (*generator.Generator.MOD_PAREN_PARENT_TYPES, exp.Pow)

    LIMIT_IS_TOP = True
    SET_OP_LIMITS = True
    JOIN_HINTS = False
    TABLE_HINTS = False
    QUERY_HINTS = False
    TABLESAMPLE_KEYWORDS = "SAMPLE"
    LAST_DAY_SUPPORTS_DATE_PART = False
    CAN_IMPLEMENT_ARRAY_ANY = True
    TZ_TO_WITH_TIME_ZONE = True
    ARRAY_SIZE_NAME = "CARDINALITY"
    VARIANCE_NAME = "VAR_SAMP"
    STDDEV_NAME = "STDDEV_SAMP"
    SUPPORTS_CBRT = False
    SUPPORTS_COT = False
    SUPPORTS_PI = False

    TYPE_MAPPING = {
        **generator.Generator.TYPE_MAPPING,
        exp.DType.GEOMETRY: "ST_GEOMETRY",
        exp.DType.DOUBLE: "DOUBLE PRECISION",
        exp.DType.TINYINT: "BYTEINT",
        exp.DType.TIMESTAMPTZ: "TIMESTAMP",
        exp.DType.TIMETZ: "TIME",
    }

    PROPERTIES_LOCATION = {
        **generator.Generator.PROPERTIES_LOCATION,
        exp.OnCommitProperty: exp.Properties.Location.POST_INDEX,
        exp.PartitionedByProperty: exp.Properties.Location.POST_EXPRESSION,
        exp.StabilityProperty: exp.Properties.Location.POST_CREATE,
    }

    TRANSFORMS = {
        **generator.Generator.TRANSFORMS,
        exp.ArgMax: rename_func("MAX_BY"),
        exp.ArgMin: rename_func("MIN_BY"),
        exp.CountIf: count_if_to_count,
        exp.LogicalOr: lambda self, e: logical_agg_to_max_min(
            self, e, case_when=True, predicate_eq_one=True
        ),
        exp.LogicalAnd: lambda self, e: logical_agg_to_max_min(
            self, e, case_when=True, predicate_eq_one=True
        ),
        exp.Max: max_or_greatest,
        exp.Min: min_or_least,
        exp.Pow: lambda self, e: self.binary(e, "**"),
        exp.Rand: lambda self, e: self.func("RANDOM", e.args.get("lower"), e.args.get("upper")),
        exp.Select: transforms.preprocess(
            [transforms.eliminate_distinct_on, transforms.eliminate_semi_and_anti_joins]
        ),
        exp.StrPosition: lambda self, e: strposition_sql(
            self, e, func_name="INSTR", supports_position=True, supports_occurrence=True
        ),
        exp.StrToDate: lambda self, e: (
            f"CAST({self.sql(e, 'this')} AS DATE FORMAT {self.format_time(e)})"
        ),
        exp.ToChar: lambda self, e: self.function_fallback_sql(e),
        exp.ToNumber: to_number_with_nls_param,
        exp.Use: lambda self, e: f"DATABASE {self.sql(e, 'this')}",
        exp.VariancePop: rename_func("VAR_POP"),
        exp.DateTrunc: date_trunc_to_trunc_sql,
        exp.DateAdd: _date_add_sql("+"),
        exp.DateSub: _date_add_sql("-"),
        exp.Quarter: lambda self, e: self.sql(exp.Extract(this="QUARTER", expression=e.this)),
    }

    def ignorenulls_sql(self, expression: exp.IgnoreNulls) -> str:
        inner: exp.Expr | None = expression.this
        while isinstance(inner, (exp.Filter, exp.IgnoreNulls)):
            inner = inner.this
        if isinstance(inner, (exp.LogicalOr, exp.LogicalAnd)):
            return self.sql(expression.this)
        return super().ignorenulls_sql(expression)

    def hexstring_sql(
        self, expression: exp.HexString, binary_function_repr: str | None = None
    ) -> str:
        if expression.args.get("is_character"):
            return f"{self.sql(exp.Literal.string(expression.this))}XC"
        return super().hexstring_sql(expression, binary_function_repr)

    def execute_sql(self, expression: exp.Execute) -> str:
        if expression.args.get("return_status"):
            self.unsupported("Teradata EXECUTE does not support a return status")
        this = self.sql(expression, "this")
        arguments = f"({self.expressions(expression, flat=True)})" if expression.expressions else ""
        return f"EXECUTE {this}{arguments}"

    def currenttime_sql(self, expression: exp.CurrentTime) -> str:
        prefix, suffix = ("(", ")") if expression.this else ("", "")
        return self.func("CURRENT_TIME", expression.this, prefix=prefix, suffix=suffix)

    def currenttimestamp_sql(self, expression: exp.CurrentTimestamp) -> str:
        prefix, suffix = ("(", ")") if expression.this else ("", "")
        return self.func("CURRENT_TIMESTAMP", expression.this, prefix=prefix, suffix=suffix)

    def teradataconversion_sql(self, expression: exp.TeradataConversion) -> str:
        to = self.sql(expression, "to")
        fmt = self.sql(expression, "format")
        fmt = f", FORMAT {fmt}" if fmt else ""
        return f"{self.sql(expression, 'this')} ({to}{fmt})"

    def teradatatitle_sql(self, expression: exp.TeradataTitle) -> str:
        return f"{self.sql(expression, 'this')} (TITLE {self.sql(expression, 'title')})"

    def teradatanamed_sql(self, expression: exp.TeradataNamed) -> str:
        return f"{self.sql(expression, 'this')} (NAMED {self.sql(expression, 'alias')})"

    def cast_sql(self, expression: exp.Cast, safe_prefix: str | None = None) -> str:
        if expression.to.this == exp.DType.UNKNOWN and expression.args.get("format"):
            # We don't actually want to print the unknown type in CAST(<value> AS FORMAT <format>)
            expression.to.pop()

        return super().cast_sql(expression, safe_prefix=safe_prefix)

    def trycast_sql(self, expression: exp.TryCast) -> str:
        return self.cast_sql(expression, safe_prefix="TRY")

    def tablesample_sql(
        self,
        expression: exp.TableSample,
        tablesample_keyword: str | None = None,
    ) -> str:
        sample = expression.args.get("size")
        percent = expression.args.get("percent")
        if percent and percent.is_number:
            fraction = Decimal(percent.to_py()).scaleb(-2)
            # 100 percent keeps its decimal point, otherwise it'd be read back as a row count
            sample = exp.Literal.number(
                format(fraction.normalize() if fraction < 1 else fraction, "f")
            )

        return f" SAMPLE {self.sql(sample) or self.expressions(expression)}"

    def window_sql(self, expression: exp.Window) -> str:
        spec = expression.args.get("spec")

        if (
            spec
            and expression.args.get("order")
            and is_window_aggregate(expression)
            and spec.text("kind").upper() == "ROWS"
            and spec.text("start").upper() == "UNBOUNDED"
            and spec.text("start_side").upper() == "PRECEDING"
            and spec.text("end").upper() == "UNBOUNDED"
            and spec.text("end_side").upper() == "FOLLOWING"
        ):
            # This is the default frame of window aggregates with ORDER BY in Teradata
            copied = expression.copy()
            copied.set("spec", None)
            copied.parent = expression.parent
            copied.arg_key = expression.arg_key
            copied.index = expression.index
            return super().window_sql(copied)

        return super().window_sql(expression)

    def partitionedbyproperty_sql(self, expression: exp.PartitionedByProperty) -> str:
        return f"PARTITION BY {self.sql(expression, 'this')}"

    # FROM before SET in Teradata UPDATE syntax
    # https://docs.teradata.com/r/Enterprise_IntelliFlex_VMware/Teradata-VantageTM-SQL-Data-Manipulation-Language-17.20/Statement-Syntax/UPDATE/UPDATE-Syntax-Basic-Form-FROM-Clause
    def update_sql(self, expression: exp.Update) -> str:
        self._warn_unsupported_arg(expression, "alternative")
        this = self.sql(expression, "this")
        from_sql = self.sql(expression, "from_")
        set_sql = self.expressions(expression, flat=True)
        where_sql = self.sql(expression, "where")
        sql = f"UPDATE {this}{from_sql} SET {set_sql}{where_sql}"
        return self.prepend_ctes(expression, sql)

    def rangen_sql(self, expression: exp.RangeN) -> str:
        this = self.sql(expression, "this")
        expressions_sql = self.expressions(expression)
        each_sql = self.sql(expression, "each")
        each_sql = f" EACH {each_sql}" if each_sql else ""

        return f"RANGE_N({this} BETWEEN {expressions_sql}{each_sql})"

    def lockingstatement_sql(self, expression: exp.LockingStatement) -> str:
        """Generate SQL for LOCKING statement"""
        locking_clause = self.sql(expression, "this")
        query_sql = self.sql(expression, "expression")

        return f"{locking_clause} {query_sql}"

    def createable_sql(self, expression: exp.Create, locations: defaultdict) -> str:
        kind = self.sql(expression, "kind").upper()
        if kind == "TABLE" and locations.get(exp.Properties.Location.POST_NAME):
            this_name = self.sql(expression.this, "this")
            this_properties = self.properties(
                exp.Properties(expressions=locations[exp.Properties.Location.POST_NAME]),
                wrapped=False,
                prefix=",",
            )
            this_schema = self.schema_columns_sql(expression.this)
            return f"{this_name}{this_properties}{self.sep()}{this_schema}"

        return super().createable_sql(expression, locations)

    def extract_sql(self, expression: exp.Extract) -> str:
        this = self.sql(expression, "this")
        if this.upper() != "QUARTER":
            return super().extract_sql(expression)

        to_char = exp.func("to_char", expression.expression, exp.Literal.string("Q"))
        return self.sql(exp.cast(to_char, exp.DType.INT))

    def dayofweekiso_sql(self, expression: exp.DayOfWeekIso) -> str:
        dow = exp.DayOfWeek(this=expression.this.copy()) if expression.this else exp.DayOfWeek()
        zero_based_expr = exp.paren(exp.paren(dow + 5, copy=False) % 7, copy=False)
        if expression.args.get("zero_based"):
            return self.sql(zero_based_expr)
        return self.sql(exp.paren(zero_based_expr + 1, copy=False))

    def interval_sql(self, expression: exp.Interval) -> str:
        multiplier = 0
        unit = expression.text("unit")

        if unit.startswith("WEEK"):
            multiplier = 7
        elif unit.startswith("QUARTER"):
            multiplier = 90

        if multiplier:
            return f"({multiplier} * {super().interval_sql(exp.Interval(this=expression.this, unit=exp.var('DAY')))})"

        return super().interval_sql(expression)

    def log_sql(self, expression: exp.Log) -> str:
        this = expression.this
        expr = expression.expression
        if this is None:
            return self.function_fallback_sql(expression)

        if expr is None:
            return self.func("LOG", this)

        unwrapped: exp.Expr | None = this
        while isinstance(unwrapped, exp.Paren):
            unwrapped = unwrapped.this
        if unwrapped is not None and unwrapped.is_number:
            try:
                base_val = unwrapped.to_py()
            except (ValueError, ArithmeticError):
                base_val = None
            if (isinstance(base_val, int) and base_val == 10) or (
                isinstance(base_val, Decimal) and base_val.is_finite() and base_val == 10
            ):
                return self.func("LOG", expr)

        result: exp.Expr = exp.Div(
            this=exp.Ln(this=expr.copy()),
            expression=exp.Ln(this=this.copy()),
            typed=True,
        )
        if isinstance(
            expression.parent,
            (exp.Mul, exp.Div, exp.IntDiv, exp.Mod, exp.Pow, exp.Unary),
        ):
            result = exp.paren(result, copy=False)
        return self.sql(result)

    def _cbrt_exponent(self) -> exp.Expr:
        return exp.paren(super()._cbrt_exponent(), copy=False)
