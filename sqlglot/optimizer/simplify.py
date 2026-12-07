from __future__ import annotations

from datetime import date, datetime, timedelta
import logging
import functools
import itertools
import math
import re
import typing as t
from collections import deque, defaultdict
from functools import reduce, wraps

import sqlglot
from sqlglot import Dialect, exp
from sqlglot.helper import merge_ranges, to_int, while_changing
from sqlglot.optimizer.annotate_types import TypeAnnotator
from sqlglot.optimizer.helpers import (
    is_lambda_param,
    is_positional_literal,
    is_positional_ordinal_slot,
)
from sqlglot.optimizer.scope import find_all_in_scope
from sqlglot.parser import Parser
from sqlglot.schema import ensure_schema


if t.TYPE_CHECKING:
    from dateutil.relativedelta import relativedelta
    from sqlglot.dialects.dialect import DialectType
    from typing_extensions import TypeIs

    DateRange = tuple[date, date]
    DateTruncBinaryTransform = t.Callable[
        [exp.Expr, date, str, Dialect, exp.DataType], t.Optional[exp.Expr]
    ]

logger = logging.getLogger("sqlglot")


# Final means that an expression should not be simplified
FINAL = "final"

SUBMICROSECOND_PRECISION = re.compile(r"[.,]\d{7}")
ISO_DATE_PREFIX = re.compile(r"^\d{4}-\d{2}-\d{2}(?:$|[ T]\d{2}:\d{2})")

COMPARABLE_TEMPORAL_TYPES = (
    exp.DType.DATE,
    exp.DType.DATETIME,
    exp.DType.TIMESTAMP,
    exp.DType.TIMESTAMPNTZ,
    exp.DType.TIMESTAMP_NS,
)

SIMPLIFIABLE = (
    exp.Binary,
    exp.Func,
    exp.Lambda,
    exp.Predicate,
    exp.Unary,
)


def simplify(
    expression: exp.Expr,
    constant_propagation: bool = False,
    coalesce_simplification: bool = False,
    dialect: DialectType = None,
):
    """
    Rewrite sqlglot AST to simplify expressions.

    Example:
        >>> import sqlglot
        >>> expression = sqlglot.parse_one("TRUE AND TRUE")
        >>> simplify(expression).sql()
        'TRUE'

    Args:
        expression: expression to simplify
        constant_propagation: whether the constant propagation rule should be used
        coalesce_simplification: whether the simplify coalesce rule should be used.
            This rule tries to remove coalesce functions, which can be useful in certain analyses but
            can leave the query more verbose.
    Returns:
        sqlglot.Expr: simplified expression
    """
    return Simplifier(dialect=dialect).simplify(
        expression,
        constant_propagation=constant_propagation,
        coalesce_simplification=coalesce_simplification,
    )


class UnsupportedUnit(Exception):
    pass


def catch(*exceptions):
    """Decorator that ignores a simplification function if any of `exceptions` are raised"""

    def decorator(func):
        def wrapped(self, expression, *args, **kwargs):
            try:
                return func(self, expression, *args, **kwargs)
            except exceptions:
                return expression

        return wrapped

    return decorator


def annotate_types_on_change(func):
    @wraps(func)
    def _func(self, expression: exp.Expr, *args, **kwargs) -> exp.Expr | None:
        new_expression: exp.Expr | None = func(self, expression, *args, **kwargs)

        if new_expression is None or new_expression is expression:
            return new_expression

        if self.annotate_new_expressions and expression != new_expression:
            self._annotator.clear()

            # We annotate this to ensure new children nodes are also annotated
            new_expression = self._annotator.annotate(
                expression=new_expression,
                annotate_scope=False,
            )

            # Whatever expression the original expression is transformed into needs to preserve
            # the original type, otherwise the simplification could result in a different schema
            new_expression.type = expression.type

        return new_expression

    return _func


def flatten(expression: exp.Expr) -> exp.Expr:
    """
    A AND (B AND C) -> A AND B AND C
    A OR (B OR C) -> A OR B OR C
    """
    if isinstance(expression, exp.Connector):
        for node in expression.args.values():
            child = node.unnest()
            if isinstance(child, expression.__class__):
                node.replace(child)
    return expression


FACTOR_TIER = tuple(Parser.FACTOR.values())


def _is_pure_mul_chain(node: exp.Expr) -> bool:
    while isinstance(node, FACTOR_TIER):
        if not isinstance(node, exp.Mul):
            return False
        node = node.this
    return True


def _is_float_regroup(parent: exp.Expr, this: exp.Binary, dialect: DialectType) -> bool:
    if parent.is_type(*exp.DataType.FLOAT_TYPES) or this.is_type(*exp.DataType.FLOAT_TYPES):
        return True
    resolved = Dialect.get_or_raise(dialect)
    if not resolved.SAFE_TO_SIMPLIFY_NUMERIC_EQUALITY:
        return True
    if type(resolved) is not Dialect:
        return not (
            parent.is_type(*exp.DataType.INTEGER_TYPES)
            and this.is_type(*exp.DataType.INTEGER_TYPES)
        )
    return False


def simplify_parens(expression: exp.Expr, dialect: DialectType) -> exp.Expr:
    if not isinstance(expression, exp.Paren):
        return expression

    this = expression.this
    parent = expression.parent
    parent_is_predicate = isinstance(parent, exp.Predicate)

    if isinstance(this, exp.Select):
        return expression

    if isinstance(parent, (exp.SubqueryPredicate, exp.Bracket)):
        return expression

    if (
        Dialect.get_or_raise(dialect).REQUIRES_PARENTHESIZED_STRUCT_ACCESS
        and isinstance(parent, exp.Dot)
        and (isinstance(parent.right, (exp.Identifier, exp.Star)))
    ):
        return expression

    if isinstance(this, (exp.Predicate, exp.Not)):
        if (
            parent_is_predicate
            # unary operators that bind tighter than the predicate, unlike NOT
            or isinstance(
                parent, (exp.Pos, exp.Neg, exp.BitwiseNot, exp.AtTimeZone, exp.FromTimeZone)
            )
            or (isinstance(parent, exp.Binary) and not isinstance(parent, exp.Connector))
        ):
            return expression
        return this

    if isinstance(this, exp.Unary) and isinstance(parent, (exp.Dot, exp.Pow)):
        return expression

    if (
        not isinstance(parent, (exp.Condition, exp.Binary, exp.AtTimeZone, exp.FromTimeZone))
        or isinstance(parent, exp.Paren)
        or not isinstance(this, exp.Binary)
        or (
            isinstance(this, exp.Add)
            and isinstance(parent, exp.Add)
            and (parent.this is expression or not _is_float_regroup(parent, this, dialect))
        )
        or (
            isinstance(this, exp.Mul)
            and isinstance(parent, exp.Mul)
            # a left operand never regroups when unwrapped; a right operand does unless pure Mul
            and (
                parent.this is expression
                or (_is_pure_mul_chain(this.this) and not _is_float_regroup(parent, this, dialect))
            )
        )
        or (isinstance(this, exp.Mul) and isinstance(parent, (exp.Add, exp.Sub)))
    ):
        return this

    return expression


def propagate_constants(expression, root=True, dialect: DialectType = None):
    """
    Propagate constants for conjunctions in DNF:

    SELECT * FROM t WHERE a = b AND b = 5 becomes
    SELECT * FROM t WHERE a = 5 AND b = 5

    Reference: https://www.sqlite.org/optoverview.html
    """

    if (
        isinstance(expression, exp.And)
        and (root or not expression.same_parent)
        and sqlglot.optimizer.normalize.normalized(expression, dnf=True)
    ):
        resolved = Dialect.get_or_raise(dialect)
        if not resolved.SAFE_TO_SIMPLIFY_NUMERIC_EQUALITY:
            return expression

        constant_mapping = {}
        for expr in expression.flatten():
            if isinstance(expr, exp.EQ):
                l, r = expr.left, expr.right

                # TODO: create a helper that can be used to detect nested literal expressions such
                # as CAST(123456 AS BIGINT), since we usually want to treat those as literals too
                # Substituting the constant is only an identity when the column can't be NULL and
                # shares the exact non-collated integer type with the literal:
                # - for a NULL x, `x = 1 AND x + 1 = 0` is NULL, not FALSE
                # - for floats/decimals/wider ints, precision, -0.0, division, or typeof() can differ
                # - for strings, column-level collations (e.g. NOCASE) make `s = 'a'` match `'A'`
                if (
                    isinstance(l, exp.Column)
                    and isinstance(r, exp.Literal)
                    and l.meta_get("nonnull") is True
                    and r.is_int
                    and l.is_type(*exp.DataType.INTEGER_TYPES)
                    and l.is_type(r.type if r.type is not None else resolved.int_literal_type(r))
                ):
                    constant_mapping[l] = (id(l), r)

        if constant_mapping:
            for column in find_all_in_scope(expression, exp.Column):
                parent = column.parent
                entry = constant_mapping.get(column)
                if (
                    entry is not None
                    and id(column) != entry[0]
                    and not (isinstance(parent, exp.Is) and isinstance(parent.expression, exp.Null))
                    and not (isinstance(parent, exp.Lambda) and column.arg_key == "expressions")
                    and not is_lambda_param(column, expression)
                    and not _is_in_agg_or_window(column, expression)
                ):
                    column.replace(entry[1].copy())

    return expression


def _is_in_agg_or_window(node: exp.Expr, root: exp.Expr) -> bool:
    cur = node.parent
    while cur is not None and cur is not root:
        if isinstance(cur, (exp.Window, exp.AggFunc, exp.Filter, exp.WithinGroup)):
            return True
        cur = cur.parent
    return False


def _is_number(expression: exp.Expr) -> bool:
    return expression.is_number


def _is_interval(expression: exp.Expr) -> bool:
    return isinstance(expression, exp.Interval) and extract_interval(expression) is not None


_SIGNED_INT_ORDER: dict[exp.DType, int] = {
    exp.DType.TINYINT: 0,
    exp.DType.SMALLINT: 1,
    exp.DType.INT: 2,
    exp.DType.BIGINT: 3,
    exp.DType.INT128: 4,
    exp.DType.INT256: 5,
}
_UNSIGNED_INT_ORDER: dict[exp.DType, int] = {
    exp.DType.UTINYINT: 0,
    exp.DType.USMALLINT: 1,
    exp.DType.UINT: 2,
    exp.DType.UBIGINT: 3,
    exp.DType.UINT128: 4,
    exp.DType.UINT256: 5,
}
_UNBOUNDED_TEXT_TYPES: set[exp.DType] = {
    exp.DType.VARCHAR,
    exp.DType.TEXT,
}
_OPAQUE_COALESCE_TYPES: set[exp.DType] = {
    exp.DType.USERDEFINED,
    exp.DType.VARIANT,
    exp.DType.SUPER,
    exp.DType.DYNAMIC,
    exp.DType.UNKNOWN,
    exp.DType.NULL,
}
_UNPARAM_UNSAFE_COALESCE_TYPES: set[exp.DType] = {
    exp.DType.DECIMAL,
    exp.DType.BIGDECIMAL,
    exp.DType.UDECIMAL,
    exp.DType.DECIMAL32,
    exp.DType.DECIMAL64,
    exp.DType.DECIMAL128,
    exp.DType.DECIMAL256,
    exp.DType.CHAR,
    exp.DType.NCHAR,
    exp.DType.BPCHAR,
    exp.DType.BINARY,
    exp.DType.VARBINARY,
    exp.DType.FIXEDSTRING,
}
_SCIENTIFIC_EXACT_DIALECTS: frozenset[str] = frozenset({"Postgres", "Oracle"})
_DISALLOW_VARCHAR_TEXT_EQUIV_DIALECTS: frozenset[str] = frozenset(
    {"TSQL", "Oracle", "MySQL", "Redshift"}
)
_FLOAT32_EXACT_INT_MAX = 1 << 24

_DT_TINYINT: exp.DataType = exp.DataType.build(exp.DType.TINYINT)
_DT_SMALLINT: exp.DataType = exp.DataType.build(exp.DType.SMALLINT)
_DT_INT: exp.DataType = exp.DataType.build(exp.DType.INT)
_DT_BIGINT: exp.DataType = exp.DataType.build(exp.DType.BIGINT)
_DT_UTINYINT: exp.DataType = exp.DataType.build(exp.DType.UTINYINT)
_DT_USMALLINT: exp.DataType = exp.DataType.build(exp.DType.USMALLINT)
_DT_UINT: exp.DataType = exp.DataType.build(exp.DType.UINT)
_DT_UBIGINT: exp.DataType = exp.DataType.build(exp.DType.UBIGINT)
_DT_DOUBLE: exp.DataType = exp.DataType.build(exp.DType.DOUBLE)
_DT_BOOLEAN: exp.DataType = exp.DataType.build(exp.DType.BOOLEAN)
_DT_VARCHAR: exp.DataType = exp.DataType.build(exp.DType.VARCHAR)
_DT_DATE: exp.DataType = exp.DataType.build(exp.DType.DATE)


def _int_literal_value(arg: exp.Expr) -> int | None:
    negated = False
    lit = arg.unnest()
    while isinstance(lit, (exp.Neg, exp.Pos)):
        if isinstance(lit, exp.Neg):
            negated = not negated
        if lit.this is None:
            return None
        lit = lit.this.unnest()
    if isinstance(lit, exp.Literal) and lit.is_int:
        val = lit.to_py()
        if isinstance(val, int):
            return -val if negated else val
    return None


def _int_literal_data_type(val: int, *, is_clickhouse: bool) -> exp.DataType | None:
    if is_clickhouse:
        if 0 <= val <= 255:
            return _DT_UTINYINT
        if 256 <= val <= 65535:
            return _DT_USMALLINT
        if 65536 <= val <= 4294967295:
            return _DT_UINT
        if 4294967296 <= val <= 18446744073709551615:
            return _DT_UBIGINT
        if -128 <= val < 0:
            return _DT_TINYINT
        if -32768 <= val < -128:
            return _DT_SMALLINT
        if -2147483648 <= val < -32768:
            return _DT_INT
        if -9223372036854775808 <= val < -2147483648:
            return _DT_BIGINT
        return None
    if -2147483647 <= val <= 2147483647:
        return _DT_INT
    if -9223372036854775807 <= val <= 9223372036854775807 and val != -2147483648:
        return _DT_BIGINT
    return None


def _decimal_literal_data_type(
    raw: str, *, is_scientific_exact: bool = False
) -> tuple[exp.DataType, bool] | None:
    text = raw.strip().lstrip("+-").replace("_", "")
    if not text or text.lower().startswith("0x"):
        return None
    if "e" in text or "E" in text:
        if is_scientific_exact:
            return None
        try:
            if not math.isfinite(float(text)):
                return None
        except ValueError:
            return None
        return (_DT_DOUBLE, False)
    if "." in text:
        int_part, frac_part = text.split(".", 1)
        if (
            int_part
            and frac_part
            and int_part.isdigit()
            and frac_part.isdigit()
            and not (len(int_part) > 1 and int_part[0] == "0")
        ):
            sig_int = int_part.lstrip("0")
            precision = len(sig_int) + len(frac_part)
            if precision == 0:
                return None
            return (
                exp.DataType(
                    this=exp.DType.DECIMAL,
                    expressions=[
                        exp.DataTypeParam(this=exp.Literal.number(precision)),
                        exp.DataTypeParam(this=exp.Literal.number(len(frac_part))),
                    ],
                ),
                True,
            )
    return None


def _coalesce_arg_type(
    arg: exp.Expr,
    *,
    is_clickhouse: bool = False,
    is_scientific_exact: bool = False,
) -> tuple[exp.DataType, bool] | None:
    unwrapped = arg.unnest()
    if isinstance(unwrapped, exp.Null):
        return None

    negated = False
    lit = unwrapped
    while isinstance(lit, (exp.Neg, exp.Pos)):
        if isinstance(lit, exp.Neg):
            negated = not negated
        if lit.this is None:
            return None
        lit = lit.this.unnest()

    # Infer numeric literal types before arg.type because Dialect.INT_LITERAL_TYPES defaults
    # all ints to INT (and Presto omits negative bounds), while decimal_literal_type returns DOUBLE.
    if isinstance(lit, exp.Literal) and lit.is_number:
        if lit.is_int:
            val = lit.to_py()
            if isinstance(val, int):
                if negated:
                    val = -val
                dt = _int_literal_data_type(val, is_clickhouse=is_clickhouse)
                return (dt, False) if dt is not None else None
            return None
        return _decimal_literal_data_type(lit.this, is_scientific_exact=is_scientific_exact)

    dtype = arg.type
    if (
        dtype is not None
        and not dtype.is_type(exp.DType.UNKNOWN, exp.DType.NULL)
        and not (
            isinstance(unwrapped, (exp.Neg, exp.Pos))
            and not dtype.is_type(*exp.DataType.NUMERIC_TYPES, exp.DType.INTERVAL)
        )
    ):
        return (dtype, False)

    if isinstance(unwrapped, exp.Boolean):
        return (_DT_BOOLEAN, False)
    if isinstance(unwrapped, exp.Literal) and unwrapped.is_string:
        return (_DT_VARCHAR, False)
    if isinstance(unwrapped, (exp.Cast, exp.TryCast)):
        to = unwrapped.args.get("to")
        if isinstance(to, exp.DataType) and not to.is_type(exp.DType.UNKNOWN, exp.DType.NULL):
            return (to, False)
        return None
    if _is_date_literal(unwrapped):
        return (_DT_DATE, False)
    return None


def _is_unsafe_coalesce_type(dtype: exp.DataType) -> bool:
    return (
        dtype.this in _OPAQUE_COALESCE_TYPES
        or bool(dtype.args.get("nested"))
        or dtype.is_type(*exp.DataType.NESTED_TYPES)
        or (not dtype.expressions and dtype.this in _UNPARAM_UNSAFE_COALESCE_TYPES)
    )


def _type_dominates(
    kept_info: tuple[exp.DataType, bool],
    dropped_info: tuple[exp.DataType, bool],
    *,
    allow_varchar_text_equiv: bool = True,
) -> bool:
    kept, kept_dec_lit = kept_info
    dropped, dropped_dec_lit = dropped_info
    if _is_unsafe_coalesce_type(kept) or _is_unsafe_coalesce_type(dropped):
        return False
    if kept_dec_lit != dropped_dec_lit:
        return False
    if kept == dropped:
        return True
    if (
        kept.expressions
        or dropped.expressions
        or kept.args.get("values")
        or dropped.args.get("values")
        or kept.args.get("kind") != dropped.args.get("kind")
        or kept.args.get("collate") != dropped.args.get("collate")
    ):
        return False
    if kept.this == dropped.this:
        return True
    if (
        allow_varchar_text_equiv
        and kept.this in _UNBOUNDED_TEXT_TYPES
        and dropped.this in _UNBOUNDED_TEXT_TYPES
    ):
        return True
    if (k_rank := _SIGNED_INT_ORDER.get(kept.this)) is not None and (
        d_rank := _SIGNED_INT_ORDER.get(dropped.this)
    ) is not None:
        return k_rank >= d_rank
    if (k_rank := _UNSIGNED_INT_ORDER.get(kept.this)) is not None and (
        d_rank := _UNSIGNED_INT_ORDER.get(dropped.this)
    ) is not None:
        return k_rank >= d_rank
    return False


def _coalesce_types_compatible(
    kept_args: t.Sequence[exp.Expr],
    dropped_args: t.Sequence[exp.Expr],
    *,
    is_base_dialect: bool = False,
    is_clickhouse: bool = False,
    is_scientific_exact: bool = False,
    allow_varchar_text_equiv: bool = True,
    has_collate: bool = True,
    other: exp.Expr | None = None,
    is_comparison: bool = False,
) -> bool:
    if has_collate:
        for arg in (*kept_args, *dropped_args):
            if arg.find(exp.Collate):
                return False
        if other is not None and other.find(exp.Collate):
            return False

    kept_types: list[tuple[exp.DataType, bool]] = []
    dropped_types: list[tuple[exp.DataType, bool]] = []
    has_unknown_kept = False
    has_unknown_dropped = False

    for arg in kept_args:
        unwrapped = arg.unnest()
        if isinstance(unwrapped, exp.Null):
            continue
        if (
            kt := _coalesce_arg_type(
                arg, is_clickhouse=is_clickhouse, is_scientific_exact=is_scientific_exact
            )
        ) is not None:
            if kt not in kept_types:
                kept_types.append(kt)
        elif isinstance(unwrapped, exp.Column) or (
            is_base_dialect and isinstance(unwrapped, exp.Window)
        ):
            has_unknown_kept = True
        else:
            return False

    for arg in dropped_args:
        unwrapped = arg.unnest()
        if isinstance(unwrapped, exp.Null):
            continue
        if (
            dt := _coalesce_arg_type(
                arg, is_clickhouse=is_clickhouse, is_scientific_exact=is_scientific_exact
            )
        ) is not None:
            if not dropped_types or dt not in dropped_types:
                dropped_types.append(dt)
        elif is_base_dialect and isinstance(unwrapped, exp.Column):
            has_unknown_dropped = True
        else:
            return False

    other_is_null = other is not None and isinstance(other.unnest(), exp.Null)
    other_type = (
        None
        if other is None or other_is_null
        else _coalesce_arg_type(
            other, is_clickhouse=is_clickhouse, is_scientific_exact=is_scientific_exact
        )
    )
    if is_comparison and other is not None and not other_is_null and other_type is None:
        return False

    if has_unknown_dropped:
        if any(
            kt[0].is_type(*exp.DataType.TEXT_TYPES) or _is_unsafe_coalesce_type(kt[0])
            for kt in kept_types
        ):
            return False
        if other_type is not None:
            check_types = kept_types or dropped_types[:1]
            if any(
                not (
                    _type_dominates(
                        t1, other_type, allow_varchar_text_equiv=allow_varchar_text_equiv
                    )
                    or _type_dominates(
                        other_type, t1, allow_varchar_text_equiv=allow_varchar_text_equiv
                    )
                )
                for t1 in check_types
            ):
                return False

    if not dropped_types:
        return True

    if has_unknown_kept:
        if not is_comparison:
            return False
        low = -_FLOAT32_EXACT_INT_MAX if is_base_dialect else 0
        for arg in dropped_args:
            if isinstance(arg.unnest(), exp.Null):
                continue
            val = _int_literal_value(arg)
            if val is None or not (low <= val <= _FLOAT32_EXACT_INT_MAX):
                return False
        if other is not None and not other_is_null:
            val = _int_literal_value(other)
            if val is None or not (low <= val <= _FLOAT32_EXACT_INT_MAX):
                return False

    all_types = list(dict.fromkeys((*kept_types, *dropped_types)))
    for i, t1 in enumerate(all_types):
        for t2 in all_types[i + 1 :]:
            if not (
                _type_dominates(t1, t2, allow_varchar_text_equiv=allow_varchar_text_equiv)
                or _type_dominates(t2, t1, allow_varchar_text_equiv=allow_varchar_text_equiv)
            ):
                return False

    if kept_types and not all(
        any(
            _type_dominates(kt, dt, allow_varchar_text_equiv=allow_varchar_text_equiv)
            for kt in kept_types
        )
        for dt in dropped_types
    ):
        return False

    if not all(
        _type_dominates(dropped_types[0], dt, allow_varchar_text_equiv=allow_varchar_text_equiv)
        for dt in dropped_types[1:]
    ):
        return False

    if is_comparison and other_type is not None:
        if not all(
            _type_dominates(t1, other_type, allow_varchar_text_equiv=allow_varchar_text_equiv)
            or _type_dominates(other_type, t1, allow_varchar_text_equiv=allow_varchar_text_equiv)
            for t1 in all_types
        ):
            return False

    return True


def _is_nonnull_constant(expression: exp.Expr, *, is_oracle: bool = False) -> bool:
    if isinstance(expression, exp.NONNULL_CONSTANTS):
        if (
            is_oracle
            and isinstance(expression, exp.Literal)
            and expression.is_string
            and not expression.this
        ):
            return False
        return True
    return (
        type(expression) is exp.Cast and extract_date(expression, allow_ts_or_ds=False) is not None
    )


def _starts_with_subquery_predicate(expression: exp.Expr | None) -> bool:
    while isinstance(expression, (exp.Binary, exp.Cast)):
        expression = expression.this
    return isinstance(expression, exp.SubqueryPredicate)


def _is_constant(expression: exp.Expr) -> bool:
    expr = expression.this if isinstance(expression, exp.Neg) else expression
    return isinstance(expr, exp.CONSTANTS) or _is_date_literal(expr)


def _datetrunc_range(date: date, unit: str, dialect: Dialect) -> DateRange | None:
    """
    Get the date range for a DATE_TRUNC equality comparison:

    Example:
        _datetrunc_range(date(2021-01-01), 'year') == (date(2021-01-01), date(2022-01-01))
    Returns:
        tuple of [min, max) or None if a value can never be equal to `date` for `unit`
    """
    floor = datetime_floor(date, unit, dialect)

    if date != floor:
        # This will always be False, except for NULL values.
        return None

    return floor, floor + interval(unit)


def _datetrunc_eq_expression(
    left: exp.Expr, drange: DateRange, target_type: exp.DataType | None
) -> exp.Expr:
    """Get the logical expression for a date range"""
    return exp.and_(
        left >= date_literal(drange[0], target_type),
        left < date_literal(drange[1], target_type),
        copy=False,
    )


def _datetrunc_eq(
    left: exp.Expr,
    date: date,
    unit: str,
    dialect: Dialect,
    target_type: exp.DataType | None,
) -> exp.Expr | None:
    drange = _datetrunc_range(date, unit, dialect)
    if not drange:
        return None

    return _datetrunc_eq_expression(left, drange, target_type)


def _datetrunc_neq(
    left: exp.Expr,
    date: date,
    unit: str,
    dialect: Dialect,
    target_type: exp.DataType | None,
) -> exp.Expr | None:
    drange = _datetrunc_range(date, unit, dialect)
    if not drange:
        return None

    return exp.or_(
        left < date_literal(drange[0], target_type),
        left >= date_literal(drange[1], target_type),
        copy=False,
    )


_CONNECTOR_NEEDS_PARENS_PARENTS = (
    exp.Unary,
    exp.Predicate,
    exp.Binary,
    exp.Bracket,
    exp.AtTimeZone,
    exp.FromTimeZone,
)

_DPIPE_NON_STRING_LITERALS = (
    exp.Array,
    exp.BitString,
    exp.ByteString,
    exp.HexString,
)

_DPIPE_STRING_CONCAT_TYPES: tuple[exp.DType, ...] = tuple(
    exp.DataType.TEXT_TYPES
    | (exp.DataType.NUMERIC_TYPES - {exp.DType.BIT})
    | exp.DataType.TEMPORAL_TYPES
    | {exp.DType.BOOLEAN, exp.DType.UNKNOWN, exp.DType.NULL}
)

_SET_RETURNING_FUNCS = (
    exp.UDTF,
    exp.ExplodingGenerateSeries,
)
_SET_RETURNING_FUNCS_WITH_ANON = (*_SET_RETURNING_FUNCS, exp.Anonymous)

_WINDOW_FUNC_WRAPPERS = (
    exp.Filter,
    exp.WithinGroup,
    exp.IgnoreNulls,
    exp.RespectNulls,
    exp.Paren,
)


def _is_window_func(node: exp.Expr) -> bool:
    cur: exp.Expr = node
    while cur.arg_key == "this" and isinstance(cur.parent, _WINDOW_FUNC_WRAPPERS):
        cur = cur.parent
    return isinstance(cur.parent, exp.Window) and cur.arg_key == "this"


def _has_set_returning_func(expression: exp.Expr, *, include_anonymous: bool = False) -> bool:
    types = _SET_RETURNING_FUNCS_WITH_ANON if include_anonymous else _SET_RETURNING_FUNCS
    return any(
        isinstance(node, types)
        for node in expression.walk(prune=lambda n: isinstance(n, (exp.Query, exp.Subquery)))
    )


def _has_row_cardinality_func(expression: exp.Expr, *, include_anonymous: bool = False) -> bool:
    types = _SET_RETURNING_FUNCS_WITH_ANON if include_anonymous else _SET_RETURNING_FUNCS
    for node in expression.walk(prune=lambda n: isinstance(n, (exp.Query, exp.Subquery))):
        if isinstance(node, types):
            return True
        if isinstance(node, exp.AggFunc) and not _is_window_func(node):
            return True
    return False


def _has_parameterized_cast(expression: exp.Expr) -> bool:
    while isinstance(expression, (exp.Cast, exp.TsOrDsToDate)):
        if isinstance(expression, exp.Cast) and expression.to.expressions:
            return True
        expression = expression.this
    return False


def _parenthesize_nested_connector(expression: exp.Expr, parent: exp.Expr | None) -> exp.Expr:
    """
    The generator flattens nested connectors and relies on Paren nodes for grouping.
    Operator precedence varies across dialects, so wrap unless the parent is the same
    connector type, in which case flattening is safe by associativity.
    """
    if (
        isinstance(expression, exp.Connector)
        and isinstance(parent, _CONNECTOR_NEEDS_PARENS_PARENTS)
        and type(parent) is not type(expression)
    ):
        return exp.paren(expression, copy=False)

    return expression


def always_true(expression: object) -> bool:
    if isinstance(expression, exp.Boolean):
        return bool(expression.this)
    if isinstance(expression, exp.Literal) and expression.is_number:
        val = expression.to_py()
        if val == 0:
            return False
        return expression.is_int or float(val) != 0.0
    return False


def always_false(expression: object) -> bool:
    return is_false(expression) or is_null(expression) or is_zero(expression)


def is_zero(expression: object) -> bool:
    return isinstance(expression, exp.Literal) and expression.to_py() == 0


def is_complement(a: object, b: object) -> bool:
    return isinstance(b, exp.Not) and b.this == a


def is_false(a: object) -> bool:
    return type(a) is exp.Boolean and not a.this


def is_null(a: object) -> bool:
    return type(a) is exp.Null


class SupportsComparison(t.Protocol):
    """Protocol for expressions or values that can be compared using <, <=, >, >=."""

    def __lt__(self, other: t.Any) -> bool: ...
    def __le__(self, other: t.Any) -> bool: ...
    def __gt__(self, other: t.Any) -> bool: ...
    def __ge__(self, other: t.Any) -> bool: ...


def eval_boolean(
    expression: object, a: SupportsComparison, b: SupportsComparison
) -> exp.Boolean | None:
    if isinstance(expression, (exp.EQ, exp.Is)):
        if isinstance(expression, exp.Is) and expression.args.get("negate"):
            return boolean_literal(a != b)
        return boolean_literal(a == b)
    if isinstance(expression, exp.NEQ):
        return boolean_literal(a != b)
    if isinstance(expression, exp.GT):
        return boolean_literal(a > b)
    if isinstance(expression, exp.GTE):
        return boolean_literal(a >= b)
    if isinstance(expression, exp.LT):
        return boolean_literal(a < b)
    if isinstance(expression, exp.LTE):
        return boolean_literal(a <= b)
    return None


def cast_as_date(value: datetime | date | str) -> date | None:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    parsed = cast_as_datetime(value)
    return parsed.date() if parsed else None


def cast_as_datetime(
    value: datetime | date | str | None,
) -> datetime | None:
    if value is None or isinstance(value, datetime):
        return value
    if isinstance(value, date):
        return datetime(year=value.year, month=value.month, day=value.day)
    # fromisoformat silently drops fractional digits beyond microseconds, and Python 3.11+
    # accepts compact/ISO-week forms (e.g. '20240101', '2024-W01-1') rejected by SQL engines.
    if SUBMICROSECOND_PRECISION.search(value) or not ISO_DATE_PREFIX.match(value):
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def cast_value(value: datetime | date | str, to: exp.DataType) -> date | None:
    if not value:
        return None
    if to.is_type(exp.DType.DATE):
        return cast_as_date(value)
    if to.is_type(*exp.DataType.TEMPORAL_TYPES):
        return cast_as_datetime(value)
    return None


def extract_date(
    cast: exp.Expr, *, for_comparison: bool = False, allow_ts_or_ds: bool = True
) -> date | None:
    if type(cast) is exp.Cast:
        if (
            cast.args.get("safe")
            or cast.args.get("format")
            or cast.args.get("action")
            or cast.args.get("default")
        ):
            return None
        to = cast.args.get("to")
        if to is None:
            return None
    elif (
        allow_ts_or_ds
        and isinstance(cast, exp.TsOrDsToDate)
        and not cast.args.get("format")
        and not cast.args.get("safe")
    ):
        to = exp.DType.DATE.into_expr()
    else:
        return None

    # Zoned timestamps can depend on the session time zone, and casts with an
    # explicit precision can round. Only fold known, unparameterized civil types.
    if for_comparison and (to.expressions or not cast.is_type(*COMPARABLE_TEMPORAL_TYPES)):
        return None

    if isinstance(cast.this, exp.Literal):
        if not cast.this.is_string:
            return None
        value: t.Any = cast.this.name
    elif type(cast.this) is exp.Cast or (
        allow_ts_or_ds and isinstance(cast.this, exp.TsOrDsToDate)
    ):
        value = extract_date(
            cast.this, for_comparison=for_comparison, allow_ts_or_ds=allow_ts_or_ds
        )
    else:
        return None
    return cast_value(value, to)


def _is_date_literal(expression: exp.Expr) -> bool:
    return extract_date(expression) is not None


def _is_zoned_type(dtype: exp.DataType | None, dialect: Dialect) -> bool:
    if not dtype:
        return False
    if dtype.is_type(exp.DType.TIMESTAMPLTZ, exp.DType.TIMETZ):
        return True
    if not dialect.TIMESTAMPTZ_IS_UTC and dtype.is_type(exp.DType.TIMESTAMPTZ):
        return True
    return dtype.is_type(*exp.DataType.TEMPORAL_TYPES) and any(
        p.is_string or (isinstance(p, exp.DataTypeParam) and p.this.is_string)
        for p in dtype.expressions
    )


_ZONED_WRAPPERS = (
    exp.IntervalOp,
    exp.Min,
    exp.Max,
    exp.FirstValue,
    exp.LastValue,
    exp.Window,
)
_ZONED_MULTI_ARG_FUNCS = (exp.Coalesce, exp.Greatest, exp.Least)


def _is_zoned_temporal(expression: exp.Expr | None, dialect: Dialect) -> bool:
    if expression is None:
        return False
    if _is_zoned_type(expression.type, dialect):
        return True
    if isinstance(expression, (exp.Paren, exp.Alias)):
        return _is_zoned_temporal(expression.this, dialect)
    if isinstance(expression, exp.Cast):
        return _is_zoned_type(expression.to, dialect) or _is_zoned_temporal(
            expression.this, dialect
        )
    if isinstance(expression, exp.TsOrDsToDate):
        return _is_zoned_temporal(expression.this, dialect)
    if isinstance(expression, exp.AtTimeZone):
        return not expression.type or expression.is_type(exp.DType.UNKNOWN)
    if isinstance(expression, exp.Literal) and expression.is_string:
        parsed = cast_as_datetime(expression.name)
        return parsed is not None and parsed.tzinfo is not None

    if expression.type and not expression.is_type(exp.DType.UNKNOWN):
        return False

    if isinstance(expression, exp.Subquery):
        return _is_zoned_temporal(expression.this, dialect)
    if isinstance(expression, exp.Select):
        return len(expression.selects) == 1 and _is_zoned_temporal(expression.selects[0], dialect)
    if isinstance(expression, exp.SetOperation):
        return _is_zoned_temporal(expression.this, dialect) or _is_zoned_temporal(
            expression.expression, dialect
        )
    if isinstance(expression, (exp.DateTrunc, exp.TimestampTrunc)):
        return bool(expression.args.get("zone")) or _is_zoned_temporal(expression.this, dialect)
    if isinstance(expression, _ZONED_WRAPPERS):
        return _is_zoned_temporal(expression.this, dialect)
    if isinstance(expression, (exp.Lead, exp.Lag)):
        return _is_zoned_temporal(expression.this, dialect) or _is_zoned_temporal(
            expression.args.get("default"), dialect
        )
    if isinstance(expression, (exp.Add, exp.Sub)):
        return any(
            _is_zoned_temporal(op, dialect)
            for op in (expression.this, expression.expression)
            if not isinstance(op, exp.Interval)
        )
    if isinstance(expression, _ZONED_MULTI_ARG_FUNCS):
        return _is_zoned_temporal(expression.this, dialect) or any(
            _is_zoned_temporal(arg, dialect) for arg in expression.expressions
        )
    if isinstance(expression, exp.Nullif):
        return _is_zoned_temporal(expression.this, dialect) or _is_zoned_temporal(
            expression.expression, dialect
        )
    if isinstance(expression, exp.If):
        return _is_zoned_temporal(expression.args.get("true"), dialect) or _is_zoned_temporal(
            expression.args.get("false"), dialect
        )
    if isinstance(expression, exp.Case):
        return _is_zoned_temporal(expression.args.get("default"), dialect) or any(
            _is_zoned_temporal(if_expr.args.get("true"), dialect)
            for if_expr in expression.args.get("ifs") or ()
        )
    return False


def _comparable_datetimes(
    a: exp.Expr, b: exp.Expr, dialect: Dialect
) -> tuple[datetime, datetime] | None:
    left = cast_as_datetime(extract_date(a, for_comparison=True))
    if left is None or left.tzinfo is not None:
        return None
    right = cast_as_datetime(extract_date(b, for_comparison=True))
    if right is None or right.tzinfo is not None:
        return None
    if _is_zoned_temporal(a, dialect) or _is_zoned_temporal(b, dialect):
        return None
    if not dialect.FOLD_MIXED_TEMPORAL_COMPARISONS and extract_type(a) != extract_type(b):
        return None
    return left, right


def extract_interval(expression: exp.Expr) -> relativedelta | None:
    try:
        n = to_int(expression.this.to_py())
        unit = expression.text("unit").lower()
        return interval(unit, n) if n is not None else None
    except (UnsupportedUnit, ModuleNotFoundError, ValueError):
        return None


def _is_exact_interval_move(op: exp.Expr, literal: exp.Expr, interval: exp.Interval) -> bool:
    delta = extract_interval(interval)
    value = extract_date(literal)

    if delta is None or value is None:
        return False

    if not (delta.months or delta.years):
        return True

    if isinstance(op, (exp.Sub, exp.DateSub, exp.DatetimeSub)):
        delta = -delta

    moved = value - delta

    # Exact iff `moved` is the only x with x + delta = value: it must map back onto `value`, and the
    # next day must not, since clamping folds the last days of a longer month onto the same date
    return moved + delta == value and moved + timedelta(days=1) + delta != value


def extract_type(*expressions: exp.Expr):
    target_type = None
    for expression in expressions:
        target_type = expression.to if isinstance(expression, exp.Cast) else expression.type
        if target_type:
            break

    return target_type


def date_literal(date: object, target_type=None) -> exp.Expr:
    if not target_type or not target_type.is_type(*exp.DataType.TEMPORAL_TYPES):
        target_type = exp.DType.DATETIME if isinstance(date, datetime) else exp.DType.DATE

    return exp.cast(exp.Literal.string(date), target_type)


def interval(unit: str, n: int = 1) -> relativedelta:
    from dateutil.relativedelta import relativedelta

    if unit == "year":
        return relativedelta(years=1 * n)
    if unit == "quarter":
        return relativedelta(months=3 * n)
    if unit == "month":
        return relativedelta(months=1 * n)
    if unit == "week":
        return relativedelta(weeks=1 * n)
    if unit == "day":
        return relativedelta(days=1 * n)
    if unit == "hour":
        return relativedelta(hours=1 * n)
    if unit == "minute":
        return relativedelta(minutes=1 * n)
    if unit == "second":
        return relativedelta(seconds=1 * n)
    if unit == "millisecond":
        return relativedelta(microseconds=1000 * n)
    if unit == "microsecond":
        return relativedelta(microseconds=1 * n)

    raise UnsupportedUnit(f"Unsupported unit: {unit}")


def datetime_floor(d: date, unit: str, dialect: Dialect) -> date:
    # Truncate sub-day units — only valid for datetime inputs
    if isinstance(d, datetime):
        if unit == "hour":
            return d.replace(minute=0, second=0, microsecond=0)
        elif unit == "minute":
            return d.replace(second=0, microsecond=0)
        elif unit == "second":
            return d.replace(microsecond=0)
        elif unit == "millisecond":
            return d.replace(microsecond=(d.microsecond // 1000) * 1000)
        elif unit == "microsecond":
            return d

    # Truncate date-level units, shared for both date and datetime
    if unit == "year":
        result: date = d.replace(month=1, day=1)
    elif unit == "quarter":
        if d.month <= 3:
            result = d.replace(month=1, day=1)
        elif d.month <= 6:
            result = d.replace(month=4, day=1)
        elif d.month <= 9:
            result = d.replace(month=7, day=1)
        else:
            result = d.replace(month=10, day=1)
    elif unit == "month":
        result = d.replace(month=d.month, day=1)
    elif unit == "week":
        # Week truncation respects dialect.WEEK_OFFSET (0=Monday, -1=Sunday)
        result = d - timedelta(days=(d.weekday() - dialect.WEEK_OFFSET) % 7)
    elif unit == "day":
        result = d
    else:
        raise UnsupportedUnit(f"Unsupported unit: {unit}")

    # For datetime inputs, zero out the time component after date-level truncation
    if isinstance(result, datetime):
        return result.replace(hour=0, minute=0, second=0, microsecond=0)
    return result


def _trunc_unit(unit: exp.Expr, dialect: Dialect) -> str:
    if isinstance(unit, exp.WeekStart):
        from sqlglot.dialects.dialect import WEEK_START_DAY_TO_DOW, week_offset_to_dow

        if WEEK_START_DAY_TO_DOW.get(unit.name.upper()) != week_offset_to_dow(dialect.WEEK_OFFSET):
            raise UnsupportedUnit(f"Unsupported unit: {unit}")
        return "week"

    return unit.name.lower()


def date_ceil(d: date, unit: str, dialect: Dialect) -> date:
    floor = datetime_floor(d, unit, dialect)

    if floor == d:
        return d

    return floor + interval(unit)


def boolean_literal(condition: bool | exp.Predicate) -> exp.Boolean:
    return exp.true() if condition else exp.false()


class Simplifier:
    def __init__(self, dialect: DialectType = None, annotate_new_expressions: bool = True):
        self.dialect = Dialect.get_or_raise(dialect)
        self.annotate_new_expressions = annotate_new_expressions

        self._annotator: TypeAnnotator = TypeAnnotator(
            schema=ensure_schema(None, dialect=self.dialect), overwrite_types=False
        )
        mro_names = {cls.__name__ for cls in type(self.dialect).__mro__}
        self._is_base_dialect: bool = type(self.dialect) is Dialect
        self._is_clickhouse: bool = "ClickHouse" in mro_names
        self._is_oracle: bool = "Oracle" in mro_names
        self._is_scientific_exact: bool = bool(mro_names & _SCIENTIFIC_EXACT_DIALECTS)
        self._allow_varchar_text_equiv: bool = not bool(
            mro_names & _DISALLOW_VARCHAR_TEXT_EQUIV_DIALECTS
        )
        self._has_nondet: bool = True
        self._has_collate: bool = True
        self._gen: Gen = Gen()

    # Value ranges for byte-sized and 64-bit signed/unsigned integers
    TINYINT_MIN: t.ClassVar = -128
    TINYINT_MAX: t.ClassVar = 127
    UTINYINT_MIN: t.ClassVar = 0
    UTINYINT_MAX: t.ClassVar = 255
    BIGINT_MIN: t.ClassVar = -(2**63)
    BIGINT_MAX: t.ClassVar = 2**63 - 1

    COMPLEMENT_COMPARISONS: t.ClassVar = {
        exp.LT: exp.GTE,
        exp.GT: exp.LTE,
        exp.LTE: exp.GT,
        exp.GTE: exp.LT,
        exp.EQ: exp.NEQ,
        exp.NEQ: exp.EQ,
    }

    COMPLEMENT_SUBQUERY_PREDICATES: t.ClassVar = {
        exp.All: exp.Any,
        exp.Any: exp.All,
    }

    LT_LTE: t.ClassVar = (exp.LT, exp.LTE)
    GT_GTE: t.ClassVar = (exp.GT, exp.GTE)

    COMPARISONS: t.ClassVar = (
        *LT_LTE,
        *GT_GTE,
        exp.EQ,
        exp.NEQ,
        exp.Is,
    )

    # Operand types that allow a connector pair to combine in _flat_simplify: constants
    # (matched by the is_false/is_null/is_zero/always_true checks) and comparisons.
    CONNECTOR_COMBINABLE: t.ClassVar = (exp.Boolean, exp.Literal, exp.Null, *COMPARISONS)

    INVERSE_COMPARISONS: t.ClassVar[dict[type[exp.Expr], type[exp.Expr]]] = {
        exp.LT: exp.GT,
        exp.GT: exp.LT,
        exp.LTE: exp.GTE,
        exp.GTE: exp.LTE,
    }

    NONDETERMINISTIC: t.ClassVar = exp.NONDETERMINISTIC_FUNCTIONS
    AND_OR: t.ClassVar = (exp.And, exp.Or)

    INVERSE_DATE_OPS: t.ClassVar[dict[type[exp.Expr], type[exp.Expr]]] = {
        exp.DateAdd: exp.Sub,
        exp.DateSub: exp.Add,
        exp.DatetimeAdd: exp.Sub,
        exp.DatetimeSub: exp.Add,
    }

    INVERSE_OPS: t.ClassVar[dict[type[exp.Expr], type[exp.Expr]]] = {
        **INVERSE_DATE_OPS,
        exp.Add: exp.Sub,
        exp.Sub: exp.Add,
    }

    NULL_OK: t.ClassVar = (exp.NullSafeEQ, exp.NullSafeNEQ, exp.PropertyEQ)

    CONCATS: t.ClassVar = (exp.Concat, exp.DPipe)

    DATETRUNC_BINARY_COMPARISONS: t.ClassVar[dict[type[exp.Expr], DateTruncBinaryTransform]] = {
        exp.LT: lambda l, dt, u, d, t: (
            l
            < date_literal(
                dt if dt == datetime_floor(dt, u, d) else datetime_floor(dt, u, d) + interval(u),
                t,
            )
        ),
        exp.GT: lambda l, dt, u, d, t: l >= date_literal(datetime_floor(dt, u, d) + interval(u), t),
        exp.LTE: lambda l, dt, u, d, t: l < date_literal(datetime_floor(dt, u, d) + interval(u), t),
        exp.GTE: lambda l, dt, u, d, t: l >= date_literal(date_ceil(dt, u, d), t),
        exp.EQ: _datetrunc_eq,
        exp.NEQ: _datetrunc_neq,
    }

    DATETRUNC_COMPARISONS: t.ClassVar = {exp.In, *DATETRUNC_BINARY_COMPARISONS}
    DATETRUNCS: t.ClassVar = (exp.DateTrunc, exp.TimestampTrunc)

    SAFE_CONNECTOR_ELIMINATION_RESULT: t.ClassVar = (exp.Connector, exp.Boolean)

    def simplify(
        self,
        expression: exp.Expr,
        constant_propagation: bool = False,
        coalesce_simplification: bool = False,
    ) -> exp.Expr:
        prev_has_nondet = self._has_nondet
        prev_has_collate = self._has_collate
        self._has_nondet = bool(self.NONDETERMINISTIC) and (
            expression.find(*self.NONDETERMINISTIC) is not None
        )
        self._has_collate = coalesce_simplification and (expression.find(exp.Collate) is not None)
        try:
            return self._simplify_expression(
                expression, constant_propagation, coalesce_simplification
            )
        finally:
            self._has_nondet = prev_has_nondet
            self._has_collate = prev_has_collate

    def _simplify_expression(
        self,
        expression: exp.Expr,
        constant_propagation: bool = False,
        coalesce_simplification: bool = False,
    ) -> exp.Expr:
        wheres: list[exp.Where] = []
        joins: list[exp.Join] = []

        for node in expression.walk(
            prune=lambda n: bool(isinstance(n, exp.Condition) or n.meta_get(FINAL))
        ):
            if node.meta_get(FINAL):
                continue

            # group by expressions cannot be simplified, for example
            # select x + 1 + 1 FROM y GROUP BY x + 1 + 1
            # the projection must exactly match the group by key
            group = node.args.get("group")

            if group and hasattr(node, "selects"):
                groups = set(group.expressions)
                group.meta[FINAL] = True

                for s in node.selects:
                    for n in s.walk():
                        if n in groups:
                            s.meta[FINAL] = True
                            break

                having = node.args.get("having")

                if having:
                    for n in having.walk():
                        if n in groups:
                            having.meta[FINAL] = True
                            break

            if isinstance(node, exp.Condition):
                original_node = (
                    node.copy()
                    if isinstance(node, SIMPLIFIABLE) and is_positional_ordinal_slot(node)
                    else None
                )
                simplified = while_changing(
                    t.cast(exp.Expr, node),
                    lambda e: self._simplify(e, constant_propagation, coalesce_simplification),
                )
                if original_node is not None and is_positional_literal(simplified):
                    simplified.replace(original_node)
                    simplified = original_node

                if node is expression:
                    expression = simplified
            elif isinstance(node, exp.Where):
                wheres.append(node)
            elif isinstance(node, exp.Join):
                # snowflake match_conditions have very strict ordering rules
                if match := node.args.get("match_condition"):
                    match.meta[FINAL] = True

                joins.append(node)

        for where in wheres:
            if always_true(where.this) and not isinstance(where.parent, exp.Filter):
                where.pop()
        for join in joins:
            # Only an inner join can become a CROSS JOIN: a cross join is empty as soon as either
            # side is empty, whereas an outer join keeps the rows of its outer side and pads them
            # with NULLs (`x LEFT JOIN y ON TRUE` returns x's rows when y is empty, `x RIGHT JOIN y
            # ON TRUE` returns y's rows when x is empty).
            if (
                always_true(join.args.get("on"))
                and not join.args.get("using")
                and not join.args.get("method")
                and not join.side
                and join.kind in ("", "INNER")
            ):
                join.args["on"].pop()
                join.set("side", None)
                join.set("kind", "CROSS")

        return expression

    def _simplify(
        self, expression: exp.Expr, constant_propagation: bool, coalesce_simplification: bool
    ):
        pre_transformation_stack = [expression]
        post_transformation_stack = []
        slow_dispatch = type(self) is not Simplifier

        while pre_transformation_stack:
            original = pre_transformation_stack.pop()
            node = original

            if not isinstance(node, SIMPLIFIABLE):
                if isinstance(node, exp.Query):
                    if not self._has_nondet and type(self).simplify is Simplifier.simplify:
                        self._simplify_expression(
                            node, constant_propagation, coalesce_simplification
                        )
                    else:
                        self.simplify(node, constant_propagation, coalesce_simplification)
                continue

            parent = node.parent
            root = node is expression

            if slow_dispatch or isinstance(node, exp.Between):
                node = self.rewrite_between(node)
            if slow_dispatch or (
                isinstance(node, exp.Connector) and (root or not node.same_parent)
            ):
                node = self.uniq_sort(node, root)
                if slow_dispatch or (
                    isinstance(node, self.AND_OR) and (root or not node.same_parent)
                ):
                    node = self.absorb_and_eliminate(node, root)
            if slow_dispatch or isinstance(node, self.CONCATS):
                node = self.simplify_concat(node)
            if slow_dispatch or (isinstance(node, (exp.Case, exp.If)) and node.type is not None):
                node = self.simplify_conditionals(node)
            if constant_propagation and (
                slow_dispatch or (isinstance(node, exp.And) and (root or not node.same_parent))
            ):
                node = propagate_constants(node, root, dialect=self.dialect)

            if node is not original:
                original.replace(node)

            if node._fast_iter:
                for vs in reversed(node.args.values()):
                    if isinstance(vs, exp.Expr):
                        if (
                            (vs._meta is None or not vs._meta.get(FINAL))
                            if vs._fast_iter
                            else not vs.meta_get(FINAL)
                        ):
                            pre_transformation_stack.append(vs)
                    elif type(vs) is list or isinstance(vs, list):
                        for v in reversed(vs):
                            if isinstance(v, exp.Expr):
                                if (
                                    (v._meta is None or not v._meta.get(FINAL))
                                    if v._fast_iter
                                    else not v.meta_get(FINAL)
                                ):
                                    pre_transformation_stack.append(v)
            else:
                pre_transformation_stack.extend(
                    n for n in node.iter_expressions(reverse=True) if not n.meta_get(FINAL)
                )
            post_transformation_stack.append((node, parent))

        while post_transformation_stack:
            original, parent = post_transformation_stack.pop()
            root = original is expression

            # Resets parent, arg_key, index pointers– this is needed because some of the
            # previous transformations mutate the AST, leading to an inconsistent state.
            # We only fix pointers instead of calling `set` because the values are unchanged:
            # actual mutations go through `set`/`replace`, which already invalidate cached
            # hashes, so clearing them again here would force `while_changing` to rehash
            # entire subtrees after every (mostly no-op) pass.
            orig_args = original.args
            if type(original)._set_parent is exp.Expression._set_parent:
                none_keys: list[str] | None = None
                for k, v in orig_args.items():
                    if v is None:
                        if none_keys is None:
                            none_keys = [k]
                        else:
                            none_keys.append(k)
                    elif isinstance(v, exp.Expr):
                        if v.parent is not original or v.arg_key != k or v.index is not None:
                            v.parent = original
                            v.arg_key = k
                            v.index = None
                    elif type(v) is list or isinstance(v, list):
                        for i, item in enumerate(v):
                            if isinstance(item, exp.Expr):
                                item.parent = original
                                item.arg_key = k
                                item.index = i
                if none_keys is not None:
                    for k in none_keys:
                        orig_args.pop(k)
            else:
                for k, v in tuple(orig_args.items()):
                    if v is None:
                        orig_args.pop(k)
                    else:
                        original._set_parent(k, v)

            # Post-order transformations
            node = (
                self.simplify_not(original)
                if (slow_dispatch or isinstance(original, exp.Not))
                else original
            )
            if slow_dispatch or isinstance(node, exp.Connector):
                node = flatten(node)
                node = self.simplify_connectors(node, root)
                if slow_dispatch or (
                    isinstance(node, self.AND_OR) and (root or not node.same_parent)
                ):
                    node = self.remove_complements(node, root)

            if coalesce_simplification and (
                slow_dispatch
                or isinstance(node, exp.Coalesce)
                or (
                    isinstance(node, self.COMPARISONS)
                    and (
                        isinstance(node.left, exp.Coalesce) or isinstance(node.right, exp.Coalesce)
                    )
                )
            ):
                node = self.simplify_coalesce(node)
            node.parent = parent

            if slow_dispatch or (
                (isinstance(node, exp.Binary) and not isinstance(node, exp.Connector))
                or (isinstance(node, exp.Neg) and isinstance(node.this, exp.Neg))
                or type(node) in self.INVERSE_DATE_OPS
            ):
                node = self.simplify_literals(node, root)
            if slow_dispatch or (
                isinstance(node, self.COMPARISONS)
                and not isinstance(node, exp.Is)
                and node.left.__class__ in self.INVERSE_OPS
            ):
                node = self.simplify_equality(node)
            if slow_dispatch or isinstance(node, exp.Paren):
                node = simplify_parens(node, dialect=self.dialect)
            # simplify_parens may have unwrapped a Paren, so make sure the following
            # rules see the real parent and not the Paren that is about to be replaced
            node.parent = parent
            if slow_dispatch or (
                isinstance(node, self.DATETRUNCS)
                or (
                    node.__class__ in self.DATETRUNC_COMPARISONS
                    and isinstance(node.this, self.DATETRUNCS)
                )
            ):
                node = self.simplify_datetrunc(node)
            if slow_dispatch or node.__class__ in self.COMPLEMENT_COMPARISONS:
                node = self.sort_comparison(node)
            if slow_dispatch or isinstance(node, exp.StartsWith):
                node = self.simplify_startswith(node)

            if node is not original:
                original.replace(node)

        return node

    @annotate_types_on_change
    def rewrite_between(self, expression: exp.Expr) -> exp.Expr:
        """Rewrite x between y and z to x >= y AND x <= z.

        This is done because comparison simplification is only done on lt/lte/gt/gte.
        """
        if isinstance(expression, exp.Between):
            parent = expression.parent
            symmetric = expression.args.get("symmetric")
            this = expression.this
            low = expression.args["low"]
            high = expression.args["high"]

            if self._has_nondet and (
                this.find(*self.NONDETERMINISTIC)
                or (
                    symmetric
                    and (low.find(*self.NONDETERMINISTIC) or high.find(*self.NONDETERMINISTIC))
                )
            ):
                return expression

            expression = exp.and_(
                exp.GTE(this=this.copy(), expression=low),
                exp.LTE(this=this.copy(), expression=high),
                copy=False,
            )

            if symmetric:
                expression = exp.or_(
                    expression,
                    exp.and_(
                        exp.GTE(this=this.copy(), expression=high.copy()),
                        exp.LTE(this=this.copy(), expression=low.copy()),
                        copy=False,
                    ),
                    copy=False,
                )

            if symmetric or (
                isinstance(parent, _CONNECTOR_NEEDS_PARENS_PARENTS)
                and not isinstance(parent, self.AND_OR)
            ):
                expression = exp.paren(expression, copy=False)

        return expression

    @annotate_types_on_change
    def simplify_not(self, expression: exp.Expr) -> exp.Expr:
        """
        Demorgan's Law
        NOT (x OR y) -> NOT x AND NOT y
        NOT (x AND y) -> NOT x OR NOT y
        """
        if isinstance(expression, exp.Not):
            this = expression.this
            if is_null(this):
                return _parenthesize_nested_connector(
                    exp.and_(exp.null(), exp.true(), copy=False), expression.parent
                )
            if this.__class__ in self.COMPLEMENT_COMPARISONS:
                right = this.expression
                complement_subquery_predicate = self.COMPLEMENT_SUBQUERY_PREDICATES.get(
                    right.__class__
                )
                if complement_subquery_predicate:
                    right = complement_subquery_predicate(this=right.this)

                return exp.paren(
                    self.COMPLEMENT_COMPARISONS[this.__class__](this=this.this, expression=right),
                    copy=False,
                )
            if isinstance(this, exp.Paren):
                condition = this.unnest()
                if isinstance(condition, exp.And):
                    return exp.paren(
                        exp.or_(
                            exp.not_(condition.left, copy=False),
                            exp.not_(condition.right, copy=False),
                            copy=False,
                        ),
                        copy=False,
                    )
                if isinstance(condition, exp.Or):
                    return exp.paren(
                        exp.and_(
                            exp.not_(condition.left, copy=False),
                            exp.not_(condition.right, copy=False),
                            copy=False,
                        ),
                        copy=False,
                    )
                if is_null(condition):
                    return _parenthesize_nested_connector(
                        exp.and_(exp.null(), exp.true(), copy=False), expression.parent
                    )
            if always_true(this):
                return exp.false()
            if is_false(this):
                return exp.true()
            if isinstance(this, exp.Not) and self.dialect.SAFE_TO_ELIMINATE_DOUBLE_NEGATION:
                inner = this.this
                if inner.is_type(exp.DType.BOOLEAN):
                    # double negation
                    # NOT NOT x -> x, if x is BOOLEAN type
                    return inner
        return expression

    @annotate_types_on_change
    def simplify_connectors(self, expression: exp.Expr, root: bool = True) -> exp.Expr:
        if not isinstance(expression, exp.Connector):
            return expression

        def _simplify_connectors(expression: exp.Expr, left: exp.Expr, right: exp.Expr):
            if isinstance(expression, exp.And):
                if isinstance(left, self.COMPARISONS) and isinstance(right, self.COMPARISONS):
                    return self._simplify_comparison(expression, left, right)
                if is_false(left) or is_zero(left):
                    return None if _has_row_cardinality_func(right) else exp.false()
                if is_false(right) or is_zero(right):
                    return None if _has_row_cardinality_func(left) else exp.false()
                left_null = is_null(left)
                right_null = is_null(right)
                left_true = always_true(left)
                right_true = always_true(right)
                if (
                    (left_null and right_null)
                    or (left_null and right_true)
                    or (left_true and right_null)
                ):
                    return exp.null()
                if left_true and right_true:
                    return exp.true()
                if left_true:
                    return right
                if right_true:
                    return left
                return None
            elif isinstance(expression, exp.Or):
                if isinstance(left, self.COMPARISONS) and isinstance(right, self.COMPARISONS):
                    return self._simplify_comparison(expression, left, right, or_=True)
                left_true = always_true(left)
                right_true = always_true(right)
                if left_true:
                    return None if _has_row_cardinality_func(right) else exp.true()
                if right_true:
                    return None if _has_row_cardinality_func(left) else exp.true()
                left_null = is_null(left)
                right_null = is_null(right)
                if (
                    (left_null and right_null)
                    or (left_null and always_false(right))
                    or (always_false(left) and right_null)
                ):
                    return exp.null()
                if is_false(left):
                    return right
                if is_false(right):
                    return left
                return None

        if isinstance(expression, exp.Connector):
            original_parent = expression.parent
            expression = self._flat_simplify(expression, _simplify_connectors, root)

            # If we reduced a connector to, e.g., a column (t1 AND ... AND tn -> Tk), then we need
            # to ensure that the resulting type is boolean. We know this is true only for connectors,
            # boolean values and columns that are essentially operands to a connector:
            #
            # A AND (((B)))
            #          ~ this is safe to keep because it will eventually be part of another connector
            if not isinstance(
                expression, self.SAFE_CONNECTOR_ELIMINATION_RESULT
            ) and not expression.is_type(exp.DType.BOOLEAN):
                while True:
                    if isinstance(original_parent, exp.Connector):
                        break
                    if not isinstance(original_parent, exp.Paren):
                        expression = expression.and_(exp.true(), copy=False)
                        break

                    original_parent = original_parent.parent

        return expression

    @annotate_types_on_change
    def _simplify_comparison(
        self, expression: exp.Expr, left: exp.Expr, right: exp.Expr, or_: bool = False
    ) -> exp.Expr | None:
        if isinstance(left, self.COMPARISONS) and isinstance(right, self.COMPARISONS):
            if any(isinstance(e, exp.Is) and e.args.get("negate") for e in (left, right)):
                return None

            # A pair can only combine below if both are ranges in the same direction or, under AND,
            # if they are comparisons of different kinds. Bail out early otherwise, so that long
            # chains like x = 1 OR x = 2 OR ... skip the costly operand matching for every pair.
            same_direction = (isinstance(left, self.LT_LTE) and isinstance(right, self.LT_LTE)) or (
                isinstance(left, self.GT_GTE) and isinstance(right, self.GT_GTE)
            )
            if not same_direction and (or_ or left.__class__ is right.__class__):
                return None

            ll, lr = left.this, left.expression
            rl, rr = right.this, right.expression

            if (
                not (ll and lr and rl and rr)
                or ll != rl
                or _is_constant(ll)
                or _starts_with_subquery_predicate(ll)
                or _starts_with_subquery_predicate(lr)
                or _starts_with_subquery_predicate(rr)
                or (self._has_nondet and ll.find(*self.NONDETERMINISTIC))
            ):
                return None

            l: t.Any
            r: t.Any
            if lr.is_number and rr.is_number:
                if (
                    ll.is_type(*exp.DataType.FLOAT_TYPES)
                    or not self.dialect.SAFE_TO_SIMPLIFY_NUMERIC_EQUALITY
                    or (
                        type(self.dialect) is not Dialect
                        and (
                            not lr.is_int
                            or not rr.is_int
                            or not ll.is_type(*exp.DataType.INTEGER_TYPES)
                        )
                    )
                ):
                    return None
                l = lr.to_py()
                r = rr.to_py()
            elif lr.is_string and rr.is_string:
                if not ll.is_type(*exp.DataType.TEXT_TYPES) or ll.find(exp.Collate):
                    return None
                l = lr.name
                r = rr.name
            elif (
                datetimes := _comparable_datetimes(lr, rr, self.dialect)
            ) and not _is_zoned_temporal(ll, self.dialect):
                l, r = datetimes
            else:
                return None

            if same_direction and left.__class__ is not right.__class__ and l == r:
                preferred = (exp.LTE, exp.GTE) if or_ else (exp.LT, exp.GT)
                return left if isinstance(left, preferred) else right

            false = (
                exp.false()
                if left.meta_get("nonnull") is True
                and right.meta_get("nonnull") is True
                and not _has_row_cardinality_func(ll)
                else None
            )

            for (a, av), (b, bv) in itertools.permutations(((left, l), (right, r))):
                if isinstance(a, self.LT_LTE) and isinstance(b, self.LT_LTE):
                    return left if (av > bv if or_ else av <= bv) else right
                if isinstance(a, self.GT_GTE) and isinstance(b, self.GT_GTE):
                    return left if (av < bv if or_ else av >= bv) else right

                if not or_:
                    if isinstance(a, exp.LT) and isinstance(b, self.GT_GTE):
                        if av <= bv:
                            return false
                    elif isinstance(a, exp.GT) and isinstance(b, self.LT_LTE):
                        if av >= bv:
                            return false
                    elif isinstance(a, exp.EQ):
                        if isinstance(b, exp.LT):
                            return false if av >= bv else a
                        if isinstance(b, exp.LTE):
                            return false if av > bv else a
                        if isinstance(b, exp.GT):
                            return false if av <= bv else a
                        if isinstance(b, exp.GTE):
                            return false if av < bv else a
                        if isinstance(b, exp.NEQ):
                            return false if av == bv else a
        return None

    @annotate_types_on_change
    def remove_complements(self, expression: object, root: bool = True) -> object:
        """
        Removing complements.

        A AND NOT A -> FALSE (only for non-NULL A)
        A OR NOT A -> TRUE (only for non-NULL A)
        """
        if isinstance(expression, self.AND_OR) and (root or not expression.same_parent):
            ops = set(expression.flatten())
            for op in ops:
                if (
                    isinstance(op, exp.Not)
                    and op.this in ops
                    and not (self._has_nondet and op.this.find(*self.NONDETERMINISTIC))
                ):
                    if expression.meta_get("nonnull") is True and not any(
                        _has_row_cardinality_func(o) for o in ops
                    ):
                        return exp.false() if isinstance(expression, exp.And) else exp.true()

        return expression

    @annotate_types_on_change
    def uniq_sort(self, expression: object, root: bool = True) -> object:
        """
        Uniq and sort a connector.

        C AND A AND B AND B -> A AND B AND C
        """
        if isinstance(expression, exp.Connector) and (root or not expression.same_parent):
            flattened = tuple(expression.flatten())

            if isinstance(expression, exp.Xor):
                result_func = exp.xor
                # Do not deduplicate XOR as A XOR A != A if A == True
                deduped = False
                arr = tuple((self._gen.gen(e), e) for e in flattened)
            else:
                result_func = exp.and_ if isinstance(expression, exp.And) else exp.or_
                deduped_entries: list[tuple[str, exp.Expr]] = []
                seen: dict[str, int] = {}
                for e in flattened:
                    sql = self._gen.gen(e)
                    idx = seen.get(sql)
                    if idx is None:
                        seen[sql] = len(deduped_entries)
                        deduped_entries.append((sql, e))
                    elif self._has_nondet and e.find(*self.NONDETERMINISTIC):
                        deduped_entries.append((sql, e))
                    elif self._has_nondet and deduped_entries[idx][1].find(*self.NONDETERMINISTIC):
                        seen[sql] = len(deduped_entries)
                        deduped_entries.append((sql, e))
                    else:
                        deduped_entries[idx] = (sql, e)
                arr = tuple(deduped_entries)
                deduped = len(arr) < len(flattened)

            # check if the operands are already sorted, if not sort them
            # A AND C AND B -> A AND B AND C
            for i, (sql, e) in enumerate(arr[1:]):
                if sql < arr[i][0]:
                    expression = result_func(
                        *(e for _, e in sorted(arr, key=lambda pair: pair[0])), copy=False
                    )
                    break
            else:
                # we didn't have to sort but maybe we need to dedup
                if deduped:
                    if len(arr) == 1:
                        expression = flattened[0].and_(exp.true(), copy=False)
                    else:
                        expression = result_func(*(e for _, e in arr), copy=False)

        return expression

    @annotate_types_on_change
    def absorb_and_eliminate(self, expression: object, root: bool = True) -> object:
        """
        absorption:
            A AND (A OR B) -> A
            A OR (A AND B) -> A
            A AND (NOT A OR B) -> A AND B (only for non-NULL A)
            A OR (NOT A AND B) -> A OR B (only for non-NULL A)
        elimination:
            (A AND B) OR (A AND NOT B) -> A (only for non-NULL B)
            (A OR B) AND (A OR NOT B) -> A (only for non-NULL B)
        """
        if isinstance(expression, self.AND_OR) and (root or not expression.same_parent):
            kind = exp.Or if isinstance(expression, exp.And) else exp.And

            ops = tuple(expression.flatten())

            # Initialize lookup tables:
            # Set of all operands, used to find complements for absorption.
            op_set = set()
            # Sub-operands, used to find subsets for absorption.
            subops = defaultdict(list)
            # Pairs of complements, used for elimination.
            pairs = defaultdict(list)

            # Populate the lookup tables
            for op in ops:
                op_is_nondet = self._has_nondet and bool(op.find(*self.NONDETERMINISTIC))
                if not op_is_nondet:
                    op_set.add(op)

                if not isinstance(op, kind):
                    # In cases like: A OR (A AND B)
                    # Subop will be: ^
                    if not op_is_nondet:
                        subops[op].append({op})
                    continue

                # In cases like: (A AND B) OR (A AND B AND C)
                # Subops will be: ^     ^
                subset = set(op.flatten())
                if not op_is_nondet:
                    for i in subset:
                        subops[i].append(subset)

                a, b = op.unnest_operands()

                if (
                    isinstance(a, exp.Not)
                    and a.this.meta_get("nonnull") is True
                    and not op_is_nondet
                ):
                    pairs[frozenset((a.this, b))].append((op, b))
                if (
                    isinstance(b, exp.Not)
                    and b.this.meta_get("nonnull") is True
                    and not op_is_nondet
                ):
                    pairs[frozenset((a, b.this))].append((op, a))

            for op in ops:
                if not isinstance(op, kind):
                    continue

                a, b = op.unnest_operands()

                # Absorb
                if (
                    isinstance(a, exp.Not)
                    and a.this in op_set
                    and a.this.meta_get("nonnull") is True
                    and not _has_row_cardinality_func(a)
                ):
                    a.replace(exp.true() if kind == exp.And else exp.false())
                    continue
                if (
                    isinstance(b, exp.Not)
                    and b.this in op_set
                    and b.this.meta_get("nonnull") is True
                    and not _has_row_cardinality_func(b)
                ):
                    b.replace(exp.true() if kind == exp.And else exp.false())
                    continue
                superset = set(op.flatten())
                if any(
                    any(subset < superset for subset in subops[i]) for i in superset
                ) and not _has_row_cardinality_func(op):
                    op.replace(exp.false() if kind == exp.And else exp.true())
                    continue

                # Eliminate
                for other, complement in pairs[frozenset((a, b))]:
                    if _has_row_cardinality_func(op) or _has_row_cardinality_func(other):
                        continue
                    op.replace(complement.copy())
                    other.replace(complement.copy())

        return expression

    @annotate_types_on_change
    @catch(ModuleNotFoundError, UnsupportedUnit, OverflowError, ValueError)
    def simplify_equality(self, expression: exp.Expr) -> exp.Expr:
        """
        Use the subtraction and addition properties of equality to simplify expressions:

            x + 1 = 3 becomes x = 2

        There are two binary operations in the above expression: + and =
        Here's how we reference all the operands in the code below:

            l     r
            x + 1 = 3
            a   b

        Subtraction is not commutative, so when the variable is the subtrahend the operands
        can't simply be swapped; the comparison is inverted instead:

            5 - x = 2 becomes x = 3
            5 - x < 2 becomes x > 3
        """
        if isinstance(expression, self.COMPARISONS) and not isinstance(expression, exp.Is):
            l, r = expression.left, expression.right

            if l.__class__ not in self.INVERSE_OPS:
                return expression

            is_date_op = l.__class__ in self.INVERSE_DATE_OPS
            if r.is_number:
                if is_date_op or not self.dialect.SAFE_TO_SIMPLIFY_NUMERIC_EQUALITY:
                    return expression
                a_predicate = _is_number
                b_predicate = _is_number
            elif _is_date_literal(r):
                a_predicate = _is_date_literal
                b_predicate = _is_interval
            else:
                return expression

            if is_date_op:
                l = t.cast(exp.IntervalOp, l)
                a: exp.Expr = l.this
                b: exp.Expr = l.interval()
            else:
                l = t.cast(exp.Binary, l)
                a, b = l.left, l.right

            if not a_predicate(a) and b_predicate(b):
                var, const, invert_sub = a, b, False
            elif not is_date_op and not a_predicate(b) and b_predicate(a):
                var, const, invert_sub = b, a, isinstance(l, exp.Sub)
            else:
                return expression

            if r.is_number and (
                var.is_string
                or not const.is_int
                or not r.is_int
                or var.is_type(*exp.DataType.FLOAT_TYPES)
                or l.is_type(*exp.DataType.FLOAT_TYPES)
                or (
                    type(self.dialect) is not Dialect
                    and not var.is_type(*exp.DataType.INTEGER_TYPES)
                )
                or (var.type and not var.is_type(*exp.DataType.NUMERIC_TYPES, exp.DType.UNKNOWN))
            ):
                return expression

            if isinstance(const, exp.Interval) and (
                invert_sub
                or _is_zoned_temporal(var, self.dialect)
                or _is_zoned_temporal(l, self.dialect)
                or _is_zoned_temporal(r, self.dialect)
                or not _is_exact_interval_move(l, r, const)
            ):
                return expression

            if invert_sub:
                return self.INVERSE_COMPARISONS.get(expression.__class__, expression.__class__)(
                    this=var, expression=exp.Sub(this=const, expression=r)
                )

            return expression.__class__(
                this=var, expression=self.INVERSE_OPS[l.__class__](this=r, expression=const)
            )
        return expression

    def _is_inverse_date_op(self, expression: exp.Expr) -> TypeIs[exp.IntervalOp]:
        return type(expression) in self.INVERSE_DATE_OPS

    def _is_non_associative_arithmetic(self, expression: exp.Binary) -> bool:
        if (
            expression.is_type(*exp.DataType.FLOAT_TYPES)
            or not self.dialect.SAFE_TO_SIMPLIFY_NUMERIC_EQUALITY
        ):
            return True
        if type(self.dialect) is not Dialect:
            return not expression.is_type(*exp.DataType.INTEGER_TYPES, *exp.DataType.TEMPORAL_TYPES)
        return False

    @annotate_types_on_change
    @catch(OverflowError, ValueError)
    def simplify_literals(self, expression: exp.Expr, root: bool = True) -> exp.Expr:
        if isinstance(expression, exp.Binary) and not isinstance(expression, exp.Connector):
            if isinstance(expression, (exp.Add, exp.Mul)) and self._is_non_associative_arithmetic(
                expression
            ):
                return (
                    self._simplify_binary(expression, expression.left, expression.right)
                    or expression
                )
            return self._flat_simplify(expression, self._simplify_binary, root)

        if isinstance(expression, exp.Neg) and isinstance(expression.this, exp.Neg):
            return expression.this.this

        if self._is_inverse_date_op(expression):
            return (
                self._simplify_binary(expression, expression.this, expression.interval())
                or expression
            )

        return expression

    def _simplify_integer_cast(self, expr: t.Any) -> t.Any:
        if isinstance(expr, exp.Cast) and isinstance(expr.this, exp.Cast):
            this = self._simplify_integer_cast(expr.this)
        else:
            this = expr.this

        if isinstance(expr, exp.Cast) and this.is_int:
            num = this.to_py()

            # Remove the (up)cast from small (byte-sized) integers in predicates which is side-effect free. Downcasts on any
            # integer type might cause overflow, thus the cast cannot be eliminated and the behavior is
            # engine-dependent
            if (
                self.TINYINT_MIN <= num <= self.TINYINT_MAX
                and expr.to.this in exp.DataType.SIGNED_INTEGER_TYPES
            ) or (
                self.UTINYINT_MIN <= num <= self.UTINYINT_MAX
                and expr.to.this in exp.DataType.UNSIGNED_INTEGER_TYPES
            ):
                return this

        return expr

    def _simplify_binary(self, expression, a, b):
        if isinstance(expression, self.COMPARISONS):
            a = self._simplify_integer_cast(a)
            b = self._simplify_integer_cast(b)

        if isinstance(expression, exp.Is):
            if isinstance(b, exp.Not):
                c = b.this
                not_ = True
            else:
                c = b
                not_ = False

            if expression.args.get("negate"):
                not_ = not not_

            if is_null(c):
                if isinstance(a, exp.Literal):
                    return exp.true() if not_ else exp.false()
                if is_null(a):
                    return exp.false() if not_ else exp.true()
        elif isinstance(expression, self.NULL_OK):
            return None
        elif (
            isinstance(expression, self.COMPARISONS)
            and (is_null(a) or is_null(b))
            and not _starts_with_subquery_predicate(a)
            and not _starts_with_subquery_predicate(b)
            and not _has_row_cardinality_func(a)
            and not _has_row_cardinality_func(b)
            and isinstance(expression.parent, exp.If)
            and expression.arg_key == "this"
        ):
            return exp.null()

        if a.is_number and b.is_number:
            if type(self.dialect) is not Dialect and (not a.is_int or not b.is_int):
                return None

            num_a = a.to_py()
            num_b = b.to_py()

            check_int64 = not self.dialect.SAFE_TO_SIMPLIFY_NUMERIC_EQUALITY
            if check_int64 and not (
                self.BIGINT_MIN <= num_a <= self.BIGINT_MAX
                and self.BIGINT_MIN <= num_b <= self.BIGINT_MAX
            ):
                return None

            if isinstance(expression, exp.Add):
                result = num_a + num_b
                if check_int64 and not (self.BIGINT_MIN <= result <= self.BIGINT_MAX):
                    return None
                return exp.Literal.number(result)
            if isinstance(expression, exp.Mul):
                result = num_a * num_b
                if check_int64 and not (self.BIGINT_MIN <= result <= self.BIGINT_MAX):
                    return None
                return exp.Literal.number(result)

            # We only simplify Sub, Div if a and b have the same parent because they're not associative
            if isinstance(expression, exp.Sub):
                if a.parent is not b.parent:
                    return None
                result = num_a - num_b
                if check_int64 and not (self.BIGINT_MIN <= result <= self.BIGINT_MAX):
                    return None
                return exp.Literal.number(result)
            if isinstance(expression, exp.Div):
                # engines have differing int div behavior so intdiv is not safe
                if (
                    (isinstance(num_a, int) and isinstance(num_b, int))
                    or a.parent is not b.parent
                    or num_b == 0
                ):
                    return None
                return exp.Literal.number(num_a / num_b)

            boolean = eval_boolean(expression, num_a, num_b)

            if boolean:
                return boolean
        elif a.is_string and b.is_string:
            boolean = eval_boolean(expression, a.this, b.this)

            if boolean:
                return boolean
        elif (
            isinstance(b, exp.Interval)
            and _is_date_literal(a)
            and not _is_zoned_temporal(a, self.dialect)
            and not _is_zoned_temporal(expression, self.dialect)
        ):
            date, b = extract_date(a), extract_interval(b)
            if date and b:
                target_type = (
                    expression.type
                    if expression.is_type(*exp.DataType.TEMPORAL_TYPES)
                    else extract_type(a)
                )
                if isinstance(expression, (exp.Add, exp.DateAdd, exp.DatetimeAdd)):
                    return date_literal(date + b, target_type)
                if isinstance(expression, (exp.Sub, exp.DateSub, exp.DatetimeSub)):
                    return date_literal(date - b, target_type)
        elif (
            isinstance(a, exp.Interval)
            and _is_date_literal(b)
            and not _is_zoned_temporal(b, self.dialect)
            and not _is_zoned_temporal(expression, self.dialect)
        ):
            a, date = extract_interval(a), extract_date(b)
            # you cannot subtract a date from an interval
            if a and date and isinstance(expression, exp.Add):
                target_type = (
                    expression.type
                    if expression.is_type(*exp.DataType.TEMPORAL_TYPES)
                    else extract_type(b)
                )
                return date_literal(a + date, target_type)
        elif isinstance(expression, self.COMPARISONS) and (
            datetimes := _comparable_datetimes(a, b, self.dialect)
        ):
            return eval_boolean(expression, *datetimes)

        return None

    @annotate_types_on_change
    def simplify_coalesce(self, expression: exp.Expr) -> exp.Expr:
        # COALESCE(x) -> x
        if isinstance(expression, exp.Coalesce) and not isinstance(expression.parent, exp.Hint):
            if not expression.expressions:
                return expression.this
            if _is_nonnull_constant(expression.this, is_oracle=self._is_oracle):
                if (
                    expression.type is not None
                    and not expression.is_type(exp.DType.UNKNOWN)
                    and (
                        expression.this.type is None
                        or (
                            expression.type != expression.this.type
                            if expression.type.expressions
                            else not expression.type.is_type(expression.this.type)
                        )
                    )
                ):
                    return expression
                parent_other = (
                    expression.parent.right
                    if isinstance(expression.parent, self.COMPARISONS)
                    and expression is expression.parent.left
                    else expression.parent.left
                    if isinstance(expression.parent, self.COMPARISONS)
                    and expression is expression.parent.right
                    else None
                )
                if not _coalesce_types_compatible(
                    (expression.this,),
                    expression.expressions,
                    is_base_dialect=self._is_base_dialect,
                    is_clickhouse=self._is_clickhouse,
                    is_scientific_exact=self._is_scientific_exact,
                    allow_varchar_text_equiv=self._allow_varchar_text_equiv,
                    has_collate=self._has_collate,
                    other=parent_other,
                ):
                    return expression
                if any(
                    _has_row_cardinality_func(arg, include_anonymous=not self._is_base_dialect)
                    for arg in expression.expressions
                ):
                    return expression
                return expression.this

        if self.dialect.COALESCE_COMPARISON_NON_STANDARD:
            return expression

        if not isinstance(expression, self.COMPARISONS):
            return expression

        if isinstance(expression.left, exp.Coalesce):
            coalesce = expression.left
            other = expression.right
        elif isinstance(expression.right, exp.Coalesce):
            coalesce = expression.right
            other = expression.left
        else:
            return expression

        # This transformation is valid for non-constants,
        # but it really only does anything if they are both constants.
        if not _is_constant(other):
            return expression

        if (
            self._is_oracle
            and isinstance(other, exp.Literal)
            and other.is_string
            and not other.this
        ):
            return expression

        # Find the first non-NULL constant arg
        for arg_index, arg in enumerate(coalesce.expressions):
            if _is_nonnull_constant(arg, is_oracle=self._is_oracle):
                break
        else:
            return expression

        leading_args = coalesce.expressions[:arg_index]
        trailing_args = coalesce.expressions[arg_index + 1 :]
        remaining_args = (coalesce.this, *leading_args)

        if self._has_nondet and any(e.find(*self.NONDETERMINISTIC) for e in remaining_args):
            return expression

        if any(
            _has_set_returning_func(e, include_anonymous=not self._is_base_dialect)
            for e in remaining_args
        ):
            return expression

        if any(
            _has_row_cardinality_func(e, include_anonymous=not self._is_base_dialect)
            for e in trailing_args
        ):
            return expression

        if coalesce.type is not None and not coalesce.is_type(exp.DType.UNKNOWN):
            if coalesce.type.expressions:
                if not any(e.type == coalesce.type for e in remaining_args):
                    return expression
            elif not any(
                e.type is not None
                and not e.is_type(exp.DType.UNKNOWN)
                and coalesce.type.is_type(e.type)
                for e in remaining_args
            ):
                return expression

        if not _coalesce_types_compatible(
            remaining_args,
            (arg, *trailing_args),
            is_base_dialect=self._is_base_dialect,
            is_clickhouse=self._is_clickhouse,
            is_scientific_exact=self._is_scientific_exact,
            allow_varchar_text_equiv=self._allow_varchar_text_equiv,
            has_collate=self._has_collate,
            other=other,
            is_comparison=True,
        ):
            return expression

        if (
            not leading_args
            and not self.dialect.SAFE_TO_SIMPLIFY_NUMERIC_EQUALITY
            and isinstance(coalesce.this, exp.Column)
            and (
                (other.is_string and not coalesce.this.is_type(*exp.DataType.TEXT_TYPES))
                or (other.is_number and not coalesce.this.is_type(*exp.DataType.NUMERIC_TYPES))
            )
        ):
            return expression

        coalesce.set("expressions", leading_args)

        # Remove the COALESCE function. This is an optimization, skipping a simplify iteration,
        # since we already remove COALESCE at the top of this function.
        this: exp.Expr = coalesce if coalesce.expressions else coalesce.this

        # The constant takes the COALESCE's side of the comparison
        substituted = expression.copy()
        substituted.set("this" if coalesce is expression.left else "expression", arg.copy())

        # This expression is more complex than when we started, but it will get simplified further
        return exp.paren(
            exp.or_(
                exp.and_(
                    this.is_(exp.null()).not_(copy=False),
                    expression.copy(),
                    copy=False,
                ),
                exp.and_(this.is_(exp.null()), substituted, copy=False),
                copy=False,
            ),
            copy=False,
        )

    @annotate_types_on_change
    def simplify_concat(self, expression):
        """Reduces all groups that contain string literals by concatenating them."""
        if not isinstance(expression, self.CONCATS):
            return expression

        if isinstance(expression, exp.ConcatWs):
            # We can't reduce a CONCAT_WS call without a known string separator and at least one value
            if len(expression.expressions) < 2 or not expression.expressions[0].is_string:
                return expression
            sep_expr, *expressions = expression.expressions
            sep = sep_expr.name
            concat_type = exp.ConcatWs
        elif isinstance(expression, exp.DPipe):
            expressions = list(expression.flatten(unnest=False))
            if any(
                isinstance(unwrapped := e.unnest(), _DPIPE_NON_STRING_LITERALS)
                or (
                    (dtype := unwrapped.type) is not None
                    and not dtype.is_type(*_DPIPE_STRING_CONCAT_TYPES)
                )
                for e in expressions
            ):
                return expression
            sep = ""
            concat_type = exp.Concat
        else:
            expressions = expression.expressions
            if not expressions:
                return expression
            sep = ""
            concat_type = exp.Concat

        new_args = []
        for is_string_group, group in itertools.groupby(expressions, lambda e: e.is_string):
            if is_string_group:
                new_args.append(exp.Literal.string(sep.join(string.name for string in group)))
            else:
                new_args.extend(group)

        if len(new_args) == 1 and new_args[0].is_string:
            return new_args[0]

        if len(new_args) == len(expressions):
            return expression

        if isinstance(expression, exp.DPipe):
            safe = expression.args.get("safe")
            return reduce(lambda x, y: exp.DPipe(this=x, expression=y, safe=safe), new_args)

        args = {
            "safe": expression.args.get("safe"),
            "coalesce": expression.args.get("coalesce"),
        }
        if concat_type is exp.ConcatWs:
            args["flatten"] = expression.args.get("flatten")
            new_args = [sep_expr] + new_args

        return concat_type(expressions=new_args, **args)

    @annotate_types_on_change
    def simplify_conditionals(self, expression):
        """Simplifies expressions like IF, CASE if their condition is statically known."""
        dtype = expression.type
        if dtype is None:
            # We return early here because reducing a conditional may change its type if we
            # pick a branch whose type would be promoted in the original expression.
            return expression

        if isinstance(expression, exp.Case):
            ifs = expression.args["ifs"]
            if this := expression.this:
                if self._has_nondet and this.find(*self.NONDETERMINISTIC):
                    return expression
                # Convert CASE x WHEN matching_value ... to CASE WHEN x = matching_value ...
                this.pop()
                for case in ifs:
                    case.set("this", this.eq(case.this))
                return expression

            default = expression.args.get("default")
        elif isinstance(expression, exp.If) and not isinstance(expression.parent, exp.Case):
            ifs = [expression]
            default = expression.args.get("false")
        else:
            return expression

        remaining = []
        dropped = []
        kept = default
        for idx, case in enumerate(ifs):
            if always_true(case.this):
                kept = case.args["true"]
                dropped.extend(ifs[idx + 1 :])
                if default is not None:
                    dropped.append(default)
                break
            if always_false(case.this):
                dropped.append(case)
            else:
                remaining.append(case)

        if len(remaining) == len(ifs) or kept is None:
            return expression

        if dtype.expressions or dtype.is_type(exp.DType.UNKNOWN, exp.DType.NULL):
            return expression

        # For a partial reduction, check the existing annotations on every surviving result.
        for result in (kept, *(case.args["true"] for case in remaining)):
            result_type = result.type
            if result_type is None or not dtype.is_type(result_type, check_nullable=True):
                return expression

        if any(_has_row_cardinality_func(node) for node in dropped):
            return expression

        if not remaining:
            return exp.paren(kept, copy=False)

        expression.set("ifs", remaining)
        expression.set("default", kept)
        return expression

    @annotate_types_on_change
    def simplify_startswith(self, expression: exp.Expr) -> exp.Expr:
        """
        Reduces a prefix check to either TRUE or FALSE if both the string and the
        prefix are statically known.

        Example:
            >>> from sqlglot import parse_one
            >>> Simplifier().simplify_startswith(parse_one("STARTSWITH('foo', 'f')")).sql()
            'TRUE'
        """
        if (
            isinstance(expression, exp.StartsWith)
            and expression.this.is_string
            and expression.expression.is_string
        ):
            return exp.convert(expression.name.startswith(expression.expression.name))

        return expression

    def _is_datetrunc_predicate(self, left: exp.Expr, right: exp.Expr) -> bool:
        return (
            isinstance(left, self.DATETRUNCS)
            and not left.args.get("zone")
            and not _has_parameterized_cast(right)
            and _is_date_literal(right)
            and not _is_zoned_temporal(left, self.dialect)
            and not _is_zoned_temporal(left.this, self.dialect)
            and not _is_zoned_temporal(right, self.dialect)
        )

    @annotate_types_on_change
    @catch(ModuleNotFoundError, UnsupportedUnit, OverflowError, ValueError)
    def simplify_datetrunc(self, expression: exp.Expr) -> exp.Expr:
        """Simplify expressions like `DATE_TRUNC('year', x) >= CAST('2021-01-01' AS DATE)`"""
        comparison = expression.__class__

        if isinstance(expression, self.DATETRUNCS):
            this = expression.this
            trunc_type = (
                expression.type
                if expression.is_type(*exp.DataType.TEMPORAL_TYPES)
                else extract_type(this)
            )
            date = extract_date(this)
            if (
                date
                and expression.unit
                and not expression.args.get("zone")
                and not _has_parameterized_cast(this)
                and not _is_zoned_temporal(this, self.dialect)
                and not _is_zoned_temporal(expression, self.dialect)
            ):
                return date_literal(
                    datetime_floor(date, _trunc_unit(expression.unit, self.dialect), self.dialect),
                    trunc_type,
                )
        elif comparison not in self.DATETRUNC_COMPARISONS:
            return expression

        if isinstance(expression, exp.Binary):
            l, r = expression.left, expression.right

            if not self._is_datetrunc_predicate(l, r) or not isinstance(
                l, (exp.DateTrunc, exp.TimestampTrunc)
            ):
                return expression

            trunc_arg = l.this
            if (
                comparison in (exp.EQ, exp.NEQ)
                and self._has_nondet
                and trunc_arg.find(*self.NONDETERMINISTIC)
            ):
                return expression

            unit = _trunc_unit(l.args["unit"], self.dialect)
            date = extract_date(r)

            if not date:
                return expression

            simplified = self.DATETRUNC_BINARY_COMPARISONS[comparison](
                trunc_arg, date, unit, self.dialect, extract_type(r)
            )
            if simplified is None:
                return expression

            return _parenthesize_nested_connector(simplified, expression.parent)

        if isinstance(expression, exp.In):
            l = expression.this
            rs = expression.expressions

            if (
                rs
                and all(self._is_datetrunc_predicate(l, r) for r in rs)
                and isinstance(l, (exp.DateTrunc, exp.TimestampTrunc))
                and not (self._has_nondet and l.this.find(*self.NONDETERMINISTIC))
            ):
                unit = _trunc_unit(l.args["unit"], self.dialect)

                ranges = []
                for r in rs:
                    date = extract_date(r)
                    if not date:
                        return expression
                    drange = _datetrunc_range(date, unit, self.dialect)
                    if drange:
                        ranges.append(drange)

                if not ranges or len({type(start) for start, _ in ranges}) > 1:
                    return expression

                ranges = merge_ranges(ranges)
                target_type = extract_type(*rs)

                simplified = exp.or_(
                    *[_datetrunc_eq_expression(l, drange, target_type) for drange in ranges],
                    copy=False,
                )
                return _parenthesize_nested_connector(simplified, expression.parent)

        return expression

    @annotate_types_on_change
    def sort_comparison(self, expression: exp.Expr) -> exp.Expr:
        if expression.__class__ in self.COMPLEMENT_COMPARISONS:
            l, r = expression.this, expression.expression
            l_column = isinstance(l, exp.Column)
            r_column = isinstance(r, exp.Column)
            l_const = _is_constant(l)
            r_const = _is_constant(r)

            if (
                (l_column and not r_column)
                or (r_const and not l_const)
                or _starts_with_subquery_predicate(r)
            ):
                return expression
            if (
                (r_column and not l_column)
                or (l_const and not r_const)
                or (self._gen.gen(l) > self._gen.gen(r))
            ):
                return self.INVERSE_COMPARISONS.get(expression.__class__, expression.__class__)(
                    this=r, expression=l
                )
        return expression

    def _flat_simplify(
        self,
        expression: exp.Expr,
        simplifier: t.Callable[[exp.Expr, exp.Expr, exp.Expr], exp.Expr | None],
        root: bool = True,
    ) -> exp.Expr:
        if root or not expression.same_parent:
            operands = []
            queue = deque(expression.flatten(unnest=False))
            size = len(queue)

            # The pairwise scan below is O(n^2). For connectors, a pair only combines if one side
            # is a constant or both are comparisons (see _simplify_connectors / _simplify_comparison);
            # if no operand is combinable the scan is a guaranteed no-op, so return early. This
            # avoids the quadratic blowup on large connectors of inert operands (e.g. a 1000-way OR
            # of ANDs). Non-connector callers (simplify_equality) are unaffected by the type guard.
            if isinstance(expression, exp.Connector) and not any(
                isinstance(op, self.CONNECTOR_COMBINABLE) for op in queue
            ):
                return expression

            while queue:
                a = queue.popleft()

                for b in queue:
                    result = simplifier(expression, a, b)

                    if result and result is not expression:
                        queue.remove(b)
                        queue.appendleft(result)
                        break
                else:
                    operands.append(a)

            if len(operands) < size:
                return functools.reduce(
                    lambda a, b: expression.__class__(this=a, expression=b), operands
                )
        return expression


def gen(expression: exp.Expr, comments: bool = False) -> str:
    """Simple pseudo sql generator for quickly generating sortable and uniq strings.

    Sorting and deduping sql is a necessary step for optimization. Calling the actual
    generator is expensive so we have a bare minimum sql generator here.

    Args:
        expression: the expression to convert into a SQL string.
        comments: whether to include the expression's comments.
    """
    return Gen().gen(expression, comments=comments)


class Gen:
    __slots__ = ("stack", "sqls")

    def __init__(self) -> None:
        self.stack: list[t.Any] = []
        self.sqls: list[str] = []

    def gen(self, expression: exp.Expr, comments: bool = False) -> str:
        stack = self.stack
        stack.clear()
        stack.append(expression)
        sqls = self.sqls
        sqls.clear()
        dispatch = _GEN_FAST_DISPATCH

        while stack:
            node = stack.pop()

            if type(node) is str:
                sqls.append(node)
            elif isinstance(node, exp.Expr):
                if comments and node.comments:
                    stack.append(f" /*{','.join(node.comments)}*/")

                handler = dispatch.get(node.key)

                if isinstance(handler, str):
                    args = node.args
                    stack.append(args.get("expression"))
                    stack.append(handler)
                    stack.append(args.get("this"))
                elif handler is not None:
                    handler(self, node)
                elif isinstance(node, exp.Func):
                    self._function(node)
                else:
                    key = node.key.upper()
                    stack.append(f"{key} " if self._args(node) else key)
            elif type(node) is list:
                if node:
                    first = True
                    for n in reversed(node):
                        if n is not None:
                            if first:
                                first = False
                            else:
                                stack.append(",")
                            stack.append(n)
            elif node is not None:
                sqls.append(str(node))

        return "".join(sqls)

    def add_sql(self, e: exp.Add) -> None:
        self._binary(e, " + ")

    def alias_sql(self, e: exp.Alias) -> None:
        self.stack.extend(
            (
                e.args.get("alias"),
                " AS ",
                e.args.get("this"),
            )
        )

    def and_sql(self, e: exp.And) -> None:
        self._binary(e, " AND ")

    def anonymous_sql(self, e: exp.Anonymous) -> None:
        this = e.this
        if isinstance(this, str):
            name = this.upper()
        elif isinstance(this, exp.Identifier):
            name = this.this
            if this.quoted:
                escaped = name.replace('"', '""')
                name = f'"{escaped}"'
            else:
                name = name.upper()
        else:
            raise ValueError(
                f"Anonymous.this expects a str or an Identifier, got '{this.__class__.__name__}'."
            )

        self.stack.extend(
            (
                ")",
                e.expressions,
                "(",
                name,
            )
        )

    def between_sql(self, e: exp.Between) -> None:
        self.stack.extend(
            (
                e.args.get("high"),
                " AND ",
                e.args.get("low"),
                " BETWEEN SYMMETRIC " if e.args.get("symmetric") else " BETWEEN ",
                e.this,
            )
        )

    def boolean_sql(self, e: exp.Boolean) -> None:
        self.sqls.append("TRUE" if e.args.get("this") else "FALSE")

    def bracket_sql(self, e: exp.Bracket) -> None:
        self._args(e, 2)
        self.stack.extend(
            (
                "]",
                e.expressions,
                "[",
                e.this,
            )
        )

    def column_sql(self, e: exp.Column) -> None:
        args = e.args
        catalog = args.get("catalog")
        db = args.get("db")
        table = args.get("table")
        this = args.get("this")

        if not catalog and not db:
            if not table:
                if this:
                    if type(this) is exp.Identifier and not this.comments:
                        self.identifier_sql(this)
                    else:
                        self.stack.append(this)
                return
            if (
                this
                and type(table) is exp.Identifier
                and not table.comments
                and type(this) is exp.Identifier
                and not this.comments
            ):
                t_this = table.args.get("this")
                c_this = this.args.get("this")
                if type(t_this) is str and type(c_this) is str:
                    if table.args.get("quoted"):
                        if '"' in t_this:
                            t_this = t_this.replace('"', '""')
                        t_this = f'"{t_this}"'
                    if this.args.get("quoted"):
                        if '"' in c_this:
                            c_this = c_this.replace('"', '""')
                        c_this = f'"{c_this}"'
                    self.sqls.append(f"{t_this}.{c_this}")
                    return
            stack = self.stack
            if this:
                stack.append(this)
                stack.append(".")
            stack.append(table)
            return

        parts = e.parts
        if parts:
            stack = self.stack
            first = True
            for p in reversed(parts):
                if first:
                    first = False
                else:
                    stack.append(".")
                stack.append(p)

    def datatype_sql(self, e: exp.DataType) -> None:
        self._args(e, 1)
        self.stack.append(f"{e.this.name} ")

    def div_sql(self, e: exp.Div) -> None:
        self._binary(e, " / ")

    def dot_sql(self, e: exp.Dot) -> None:
        self._binary(e, ".")

    def eq_sql(self, e: exp.EQ) -> None:
        self._binary(e, " = ")

    def from_sql(self, e: exp.From) -> None:
        self._args(e, 1)
        self.stack.extend((e.this, "FROM "))

    def gt_sql(self, e: exp.GT) -> None:
        self._binary(e, " > ")

    def gte_sql(self, e: exp.GTE) -> None:
        self._binary(e, " >= ")

    def identifier_sql(self, e: exp.Identifier) -> None:
        args = e.args
        this = args.get("this")
        if args.get("quoted"):
            text = this if type(this) is str else ("" if this is None else str(this))
            if '"' in text:
                text = text.replace('"', '""')
            self.sqls.append(f'"{text}"')
        elif type(this) is str:
            self.sqls.append(this)
        elif this is not None:
            self.stack.append(this)

    def ilike_sql(self, e: exp.ILike) -> None:
        self._binary(e, " NOT ILIKE " if e.args.get("negate") else " ILIKE ")

    def in_sql(self, e: exp.In) -> None:
        self.stack.append(")")
        self._args(e, 1)
        self.stack.extend(
            (
                "(",
                " IN ",
                e.this,
            )
        )

    def intdiv_sql(self, e: exp.IntDiv) -> None:
        self._binary(e, " DIV ")

    def is_sql(self, e: exp.Is) -> None:
        self._binary(e, " IS NOT " if e.args.get("negate") else " IS ")

    def like_sql(self, e: exp.Like) -> None:
        self._binary(e, " NOT Like " if e.args.get("negate") else " Like ")

    def literal_sql(self, e: exp.Literal) -> None:
        args = e.args
        this = args.get("this")
        if args.get("is_string"):
            text = this if type(this) is str else ("" if this is None else str(this))
            if "'" in text:
                text = text.replace("'", "''")
            self.sqls.append(f"'{text}'")
        elif type(this) is str:
            self.sqls.append(this)
        elif this is not None:
            self.stack.append(this)

    def lt_sql(self, e: exp.LT) -> None:
        self._binary(e, " < ")

    def lte_sql(self, e: exp.LTE) -> None:
        self._binary(e, " <= ")

    def mod_sql(self, e: exp.Mod) -> None:
        self._binary(e, " %T " if e.args.get("truncating") else " % ")

    def mul_sql(self, e: exp.Mul) -> None:
        self._binary(e, " * ")

    def pos_sql(self, e: exp.Pos) -> None:
        self._unary(e, "+")

    def neg_sql(self, e: exp.Neg) -> None:
        self._unary(e, "-")

    def neq_sql(self, e: exp.NEQ) -> None:
        self._binary(e, " <> ")

    def not_sql(self, e: exp.Not) -> None:
        self._unary(e, "NOT ")

    def null_sql(self, e: exp.Null) -> None:
        self.sqls.append("NULL")

    def or_sql(self, e: exp.Or) -> None:
        self._binary(e, " OR ")

    def paren_sql(self, e: exp.Paren) -> None:
        self.sqls.append("(")
        stack = self.stack
        stack.append(")")
        stack.append(e.args.get("this"))

    def sub_sql(self, e: exp.Sub) -> None:
        self._binary(e, " - ")

    def subquery_sql(self, e: exp.Subquery) -> None:
        self._args(e, 2)
        alias = e.args.get("alias")
        if alias:
            self.stack.append(alias)
        self.stack.extend((")", e.this, "("))

    def table_sql(self, e: exp.Table) -> None:
        self._args(e, 4)
        alias = e.args.get("alias")
        if alias:
            self.stack.append(alias)
        for p in reversed(e.parts):
            self.stack.extend((p, "."))
        self.stack.pop()

    def tablealias_sql(self, e: exp.TableAlias) -> None:
        columns = e.columns

        if columns:
            self.stack.extend((")", columns, "("))

        self.stack.extend((e.this, " AS "))

    def var_sql(self, e: exp.Var) -> None:
        this = e.args.get("this")
        if type(this) is str:
            self.sqls.append(this)
        elif this is not None:
            self.stack.append(this)

    def _binary(self, e: exp.Binary, op: str) -> None:
        args = e.args
        stack = self.stack
        stack.append(args.get("expression"))
        stack.append(op)
        stack.append(args.get("this"))

    def _unary(self, e: exp.Unary, op: str) -> None:
        self.sqls.append(op)
        self.stack.append(e.args.get("this"))

    def _function(self, e: exp.Func) -> None:
        self.stack.extend(
            (
                ")",
                list(e.args.values()),
                "(",
                e.sql_name(),
            )
        )

    def _args(self, node: exp.Expr, arg_index: int = 0) -> bool:
        kvs = []
        arg_types = list(node.arg_types)[arg_index:] if arg_index else node.arg_types

        for k in arg_types:
            v = node.args.get(k)

            if v is not None:
                # repr() plain strings so their content can't mimic gen's structural text
                kvs.append([f":{k}", repr(v) if isinstance(v, str) else v])
        if kvs:
            self.stack.append(kvs)
            return True
        return False


def _build_gen_dispatch() -> dict[str, t.Callable[..., None]]:
    # Precompute {expr key -> unbound handler}, mirroring the generator's _build_dispatch, so gen()
    # avoids the per-node f-string + hasattr/getattr lookup (which mypyc can't devirtualize).
    dispatch: dict[str, t.Callable[..., None]] = {}
    for name in dir(Gen):
        if name.endswith("_sql") and not name.startswith("_"):
            dispatch[name[:-4]] = getattr(Gen, name)
    return dispatch


GEN_DISPATCH = _build_gen_dispatch()

_GEN_BINARY_OPS: dict[str, str] = {
    "add": " + ",
    "and": " AND ",
    "div": " / ",
    "dot": ".",
    "eq": " = ",
    "gt": " > ",
    "gte": " >= ",
    "intdiv": " DIV ",
    "lt": " < ",
    "lte": " <= ",
    "mul": " * ",
    "neq": " <> ",
    "or": " OR ",
    "sub": " - ",
}

_GEN_FAST_DISPATCH: dict[str, str | t.Callable[..., None]] = {**GEN_DISPATCH, **_GEN_BINARY_OPS}
