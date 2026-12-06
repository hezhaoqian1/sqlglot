from __future__ import annotations

import itertools
import typing as t

from sqlglot import exp
from sqlglot.dialects.dialect import Dialect, DialectType
from sqlglot.helper import is_date_unit, is_iso_date, is_iso_datetime
from sqlglot.optimizer.annotate_types import TypeAnnotator
from sqlglot.optimizer.helpers import is_positional_literal, is_positional_ordinal_slot


def canonicalize(expression: exp.Expr, dialect: DialectType = None) -> exp.Expr:
    """Converts a sql expression into a standard form.

    This method relies on annotate_types because many of the
    conversions rely on type inference.

    Args:
        expression: The expression to canonicalize.
    """

    _dialect = Dialect.get_or_raise(dialect)
    plus_is_string_concat = _dialect.PLUS_IS_STRING_CONCAT or type(_dialect) is Dialect
    exact_decimal_mode = _exact_decimal_literal_mode(_dialect)
    derived_sources: tuple[bool, set[str]] | None = None

    def _get_derived_sources() -> tuple[bool, set[str]]:
        nonlocal derived_sources
        if derived_sources is None:
            derived_sources = _collect_derived_sources(expression, exact_decimal_mode[1])
        return derived_sources

    def _canonicalize(expression: exp.Expr) -> exp.Expr:
        if not isinstance(expression, _CANONICALIZE_TYPES):
            return expression
        if plus_is_string_concat:
            expression = add_text_to_concat(expression)
        expression = replace_date_funcs(expression, dialect=_dialect)
        expression = coerce_type(expression, _dialect.PROMOTE_TO_INFERRED_DATETIME_TYPE)
        expression = remove_redundant_casts(
            expression,
            dialect=_dialect,
            _exact_decimal_mode=exact_decimal_mode,
            _get_derived_sources=_get_derived_sources,
        )
        expression = ensure_bools(expression, _replace_int_predicate)
        expression = remove_ascending_order(expression)
        return expression

    return exp.replace_tree(expression, _canonicalize)


COERCIBLE_DATE_OPS = (
    exp.Add,
    exp.Sub,
    exp.EQ,
    exp.NEQ,
    exp.GT,
    exp.GTE,
    exp.LT,
    exp.LTE,
    exp.NullSafeEQ,
    exp.NullSafeNEQ,
)


# All expression types that any of the canonicalize functions can act on
_CANONICALIZE_TYPES = tuple(
    {
        # add_text_to_concat
        exp.Add,
        # replace_date_funcs
        exp.Date,
        exp.TsOrDsToDate,
        exp.Timestamp,
        # coerce_type (COERCIBLE_DATE_OPS + Between, Extract, DateAdd, DateSub, DateTrunc, DateDiff)
        *COERCIBLE_DATE_OPS,
        exp.Between,
        exp.Extract,
        exp.DateAdd,
        exp.DateSub,
        exp.DateTrunc,
        exp.DateDiff,
        # remove_redundant_casts
        exp.Cast,
        # ensure_bools (Connector, Not, If, Where, Having, Qualify, Join)
        exp.Connector,
        exp.Not,
        exp.If,
        exp.Where,
        exp.Having,
        exp.Qualify,
        exp.Join,
        # remove_ascending_order
        exp.Ordered,
    }
)


def add_text_to_concat(node: exp.Expr) -> exp.Expr:
    if isinstance(node, exp.Add) and node.type and node.type.this in exp.DataType.TEXT_TYPES:
        node = exp.Concat(
            expressions=[node.left, node.right],
            # All known dialects, i.e. Redshift and T-SQL, that support
            # concatenating strings with the + operator do not coalesce NULLs.
            coalesce=False,
        )
    return node


def replace_date_funcs(node: exp.Expr, dialect: DialectType) -> exp.Expr:
    if (
        isinstance(node, (exp.Date, exp.TsOrDsToDate))
        and node.this is not None
        and not node.expressions
        and not node.args.get("zone")
        and not node.args.get("format")
        and not node.args.get("safe")
        and not node.args.get("default_date")
        and node.this.is_string
        and is_iso_date(node.this.name)
    ):
        return exp.cast(node.this, to=exp.DType.DATE)
    if isinstance(node, exp.Timestamp) and node.this is not None and not node.args.get("zone"):
        if not node.type:
            from sqlglot.optimizer.annotate_types import annotate_types

            node = annotate_types(node, dialect=dialect)
        return exp.cast(node.this, to=node.type or exp.DType.TIMESTAMP)

    return node


def coerce_type(node: exp.Expr, promote_to_inferred_datetime_type: bool) -> exp.Expr:
    if isinstance(node, COERCIBLE_DATE_OPS):
        _coerce_date(node.left, node.right, promote_to_inferred_datetime_type)
    elif isinstance(node, exp.Between):
        _coerce_between(node, promote_to_inferred_datetime_type)
    elif isinstance(node, exp.Extract) and (
        node.expression.is_string or node.expression.is_type(*exp.DataType.TEXT_TYPES)
    ):
        _replace_cast(node.expression, exp.DType.DATETIME)
    elif isinstance(node, (exp.DateAdd, exp.DateSub, exp.DateTrunc)):
        _coerce_timeunit_arg(node.this, node.unit)
    elif isinstance(node, exp.DateDiff):
        _coerce_datediff_args(node)

    return node


_FLOAT_LITERAL_DIALECTS = frozenset({"BigQuery", "ClickHouse", "SQLite"})
_SCIENTIFIC_EXACT_DIALECTS = frozenset({"Postgres", "Oracle"})
# Dialects where unparameterized VARCHAR/NVARCHAR/VARBINARY default to a fixed truncation length
# (T-SQL / Fabric default to length 30 in CAST/CONVERT).
_DEFAULT_VAR_LENGTH_DIALECTS = frozenset({"TSQL"})
_DEFAULT_VAR_LENGTH_TYPES = frozenset(
    {
        exp.DType.VARCHAR,
        exp.DType.NVARCHAR,
        exp.DType.VARBINARY,
    }
)
# Scalar types whose unparameterized form implies dialect-specific default precision/scale/length
# (e.g. DuckDB DECIMAL -> DECIMAL(18, 3), Postgres/MySQL/Snowflake/T-SQL CHAR -> CHAR(1)).
_DEFAULT_PARAMETERIZED_TYPES = frozenset(
    {
        exp.DType.DECIMAL,
        exp.DType.BIGDECIMAL,
        exp.DType.UDECIMAL,
        exp.DType.CHAR,
        exp.DType.NCHAR,
        exp.DType.BPCHAR,
        exp.DType.BINARY,
    }
)


def _has_default_var_length(dialect: Dialect) -> bool:
    if type(dialect) is Dialect:
        return False
    return bool({cls.__name__ for cls in type(dialect).__mro__} & _DEFAULT_VAR_LENGTH_DIALECTS)


def _exact_decimal_literal_mode(dialect: Dialect) -> tuple[bool, bool]:
    """Return (uses_exact_decimal_literals, scientific_literals_are_exact)."""
    if type(dialect) is Dialect:
        return False, False

    mro_names = {cls.__name__ for cls in type(dialect).__mro__}
    if mro_names & _FLOAT_LITERAL_DIALECTS:
        return False, False
    return True, bool(mro_names & _SCIENTIFIC_EXACT_DIALECTS)


def _is_exact_decimal_literal(node: exp.Expr, scientific_is_exact: bool = False) -> bool:
    return (
        isinstance(node, exp.Literal)
        and node.is_number
        and not node.is_int
        and (scientific_is_exact or "e" not in node.this.lower())
    )


def _has_exact_decimal_literal(expression: exp.Expr, scientific_is_exact: bool = False) -> bool:
    for node in expression.walk(prune=lambda n: isinstance(n, exp.Cast)):
        if _is_exact_decimal_literal(node, scientific_is_exact):
            return True
    return False


def _collect_derived_sources(
    root: exp.Expr, scientific_is_exact: bool = False
) -> tuple[bool, set[str]]:
    if not _has_exact_decimal_literal(root, scientific_is_exact):
        return False, set()

    cte_names: set[str] = set()
    derived: set[str] = set()
    tables: list[exp.Table] = []
    for node in root.find_all(
        exp.CTE, exp.Subquery, exp.Values, exp.Unnest, exp.Lateral, exp.Pivot, exp.Table
    ):
        if isinstance(node, exp.Table):
            tables.append(node)
        elif alias := node.alias:
            lowered = alias.lower()
            derived.add(lowered)
            if isinstance(node, exp.CTE):
                cte_names.add(lowered)

    if cte_names:
        for table in tables:
            if not table.db and table.name.lower() in cte_names and table.alias_or_name:
                derived.add(table.alias_or_name.lower())

    return True, derived


def _may_be_exact_decimal(
    expression: exp.Expr,
    scientific_is_exact: bool = False,
    get_derived_sources: t.Callable[[], tuple[bool, set[str]]] | None = None,
) -> bool:
    columns: list[exp.Column] = []
    for node in expression.walk(prune=lambda n: isinstance(n, exp.Cast)):
        if _is_exact_decimal_literal(node, scientific_is_exact):
            return True
        if get_derived_sources is not None and isinstance(node, exp.Column):
            columns.append(node)

    if columns and get_derived_sources is not None:
        has_exact_literal, derived_aliases = get_derived_sources()
        if has_exact_literal and any(
            not col.table or col.table.lower() in derived_aliases for col in columns
        ):
            return True

    return False


def remove_redundant_casts(
    expression: exp.Expr,
    dialect: DialectType = None,
    _exact_decimal_mode: tuple[bool, bool] | None = None,
    _get_derived_sources: t.Callable[[], tuple[bool, set[str]]] | None = None,
) -> exp.Expr:
    if (
        isinstance(expression, exp.Cast)
        and expression.this is not None
        and not expression.args.get("format")
        and not expression.args.get("action")
        and not expression.args.get("default")
        and expression.this.type
        and expression.to == expression.this.type
        and not (is_positional_ordinal_slot(expression) and is_positional_literal(expression.this))
    ):
        # An unparameterized CAST to a default-parameterized type (e.g. CAST(x AS DECIMAL),
        # CAST(x AS CHAR), or T-SQL/Fabric CAST(x AS VARCHAR/NVARCHAR/VARBINARY)) imposes a
        # dialect default precision/scale/length; only strip it when the inner expression is
        # already an identical unparameterized CAST.
        if not expression.to.expressions and (
            expression.to.this in _DEFAULT_PARAMETERIZED_TYPES
            or (
                expression.to.this in _DEFAULT_VAR_LENGTH_TYPES
                and dialect is not None
                and _has_default_var_length(Dialect.get_or_raise(dialect))
            )
        ):
            inner = expression.this.unnest()
            if not (isinstance(inner, exp.Cast) and inner.to == expression.to):
                return expression

        # Fixed-point decimal literals (e.g. 0.1) are annotated as DOUBLE by default, but concrete
        # exact-decimal dialects parse them as DECIMAL; stripping CAST(0.1 AS DOUBLE) changes
        # IEEE-754 float semantics to exact decimal arithmetic.
        if expression.to.is_type(*exp.DataType.FLOAT_TYPES):
            uses_exact, scientific_is_exact = (
                _exact_decimal_mode
                if _exact_decimal_mode is not None
                else _exact_decimal_literal_mode(Dialect.get_or_raise(dialect))
            )
            if uses_exact and _may_be_exact_decimal(
                expression.this, scientific_is_exact, _get_derived_sources
            ):
                return expression
        return exp.paren(expression.this, copy=False)

    if (
        isinstance(expression, (exp.Date, exp.TsOrDsToDate))
        and expression.this is not None
        and not expression.expressions
        and not expression.args.get("zone")
        and not expression.args.get("format")
        and not expression.args.get("safe")
        and not expression.args.get("default_date")
        and expression.this.type
        and expression.this.type.this == exp.DType.DATE
        and not expression.this.type.expressions
        and not (is_positional_ordinal_slot(expression) and is_positional_literal(expression.this))
    ):
        return exp.paren(expression.this, copy=False)

    return expression


def _unwrap_parens(node: exp.Expr | None) -> exp.Expr | None:
    while isinstance(node, exp.Paren):
        node = node.this
    return node


def ensure_bools(expression: exp.Expr, replace_func: t.Callable[[exp.Expr], None]) -> exp.Expr:
    def _replace(node: exp.Expr | None) -> None:
        unwrapped = _unwrap_parens(node)
        if unwrapped is not None:
            replace_func(unwrapped)

    if isinstance(expression, exp.Connector):
        _replace(expression.left)
        _replace(expression.right)
    elif isinstance(expression, exp.Not):
        _replace(expression.this)
        # We can't replace num in CASE x WHEN num ..., because it's not the full predicate
    elif isinstance(expression, exp.If) and not (
        isinstance(expression.parent, exp.Case) and expression.parent.this
    ):
        _replace(expression.this)
    elif isinstance(expression, (exp.Where, exp.Having, exp.Qualify)):
        _replace(expression.this)
    elif isinstance(expression, exp.Join) and expression.args.get("on"):
        _replace(expression.args["on"])

    return expression


def remove_ascending_order(expression: exp.Expr) -> exp.Expr:
    if isinstance(expression, exp.Ordered) and expression.args.get("desc") is False:
        # Convert ORDER BY a ASC to ORDER BY a
        expression.set("desc", None)

    return expression


def _coerce_between(node: exp.Between, promote_to_inferred_datetime_type: bool) -> None:
    operands = [
        o for o in (node.this, node.args.get("low"), node.args.get("high")) if o is not None
    ]
    temporal_operands = [
        o for o in operands if o.type and o.type.this in exp.DataType.TEMPORAL_TYPES
    ]
    text_operands = [o for o in operands if o.type and o.type.this in exp.DataType.TEXT_TYPES]
    if not temporal_operands or not text_operands:
        return

    target_type = temporal_operands[0].type
    assert target_type is not None
    for operand in temporal_operands[1:]:
        op_type = operand.type
        if (
            op_type
            and op_type.this != target_type.this
            and op_type.this in TypeAnnotator.COERCES_TO.get(target_type.this, ())
        ):
            target_type = op_type

    if promote_to_inferred_datetime_type:
        for operand in text_operands:
            if operand.is_string:
                date_text = operand.name
                if is_iso_date(date_text):
                    inferred = exp.DType.DATE
                elif is_iso_datetime(date_text):
                    inferred = exp.DType.DATETIME
                else:
                    inferred = target_type.this
            else:
                inferred = exp.DType.DATETIME

            if inferred != target_type.this and inferred in TypeAnnotator.COERCES_TO.get(
                target_type.this, ()
            ):
                target_type = exp.DataType.build(inferred)

    for operand in temporal_operands:
        op_type = operand.type
        if (
            op_type
            and op_type.this != target_type.this
            and target_type.this in TypeAnnotator.COERCES_TO.get(op_type.this, ())
        ):
            _replace_cast(operand, target_type.copy())

    for operand in text_operands:
        _replace_cast(operand, target_type.copy())


def _coerce_date(
    a: exp.Expr,
    b: exp.Expr,
    promote_to_inferred_datetime_type: bool,
) -> None:
    for a, b in itertools.permutations([a, b]):
        if isinstance(b, exp.Interval):
            a = _coerce_timeunit_arg(a, b.unit)

        a_type = a.type
        if (
            not a_type
            or a_type.this not in exp.DataType.TEMPORAL_TYPES
            or not b.type
            or b.type.this not in exp.DataType.TEXT_TYPES
        ):
            continue

        if promote_to_inferred_datetime_type:
            if b.is_string:
                date_text = b.name
                if is_iso_date(date_text):
                    b_type = exp.DType.DATE
                elif is_iso_datetime(date_text):
                    b_type = exp.DType.DATETIME
                else:
                    b_type = a_type.this
            else:
                # If b is not a datetime string, we conservatively promote it to a DATETIME,
                # in order to ensure there are no surprising truncations due to downcasting
                b_type = exp.DType.DATETIME

            target_type = (
                b_type if b_type in TypeAnnotator.COERCES_TO.get(a_type.this, {}) else a_type
            )
        else:
            target_type = a_type

        if target_type != a_type:
            _replace_cast(a, target_type)

        _replace_cast(b, target_type)


def _coerce_timeunit_arg(arg: exp.Expr, unit: exp.Expr | None) -> exp.Expr:
    if not arg.type:
        return arg

    if arg.type.this in exp.DataType.TEXT_TYPES:
        date_text = arg.name
        is_iso_date_ = is_iso_date(date_text)

        if is_iso_date_ and is_date_unit(unit):
            return arg.replace(exp.cast(arg.copy(), to=exp.DType.DATE))

        # An ISO date is also an ISO datetime, but not vice versa
        if is_iso_date_ or is_iso_datetime(date_text):
            return arg.replace(exp.cast(arg.copy(), to=exp.DType.DATETIME))

    elif arg.type.this == exp.DType.DATE and not is_date_unit(unit):
        return arg.replace(exp.cast(arg.copy(), to=exp.DType.DATETIME))

    return arg


def _coerce_datediff_args(node: exp.DateDiff) -> None:
    for e in (node.this, node.expression):
        if e.type is None or e.type.this not in exp.DataType.TEMPORAL_TYPES:
            e.replace(exp.cast(e.copy(), to=exp.DType.DATETIME))


def _replace_cast(node: exp.Expr, to: exp.DATA_TYPE) -> None:
    cast = exp.cast(node.copy(), to=to)
    cast.type = cast.to
    node.replace(cast)


# this was originally designed for presto, there is a similar transform for tsql
# this is different in that it only operates on int types, this is because
# presto has a boolean type whereas tsql doesn't (people use bits)
# with y as (select true as x) select x = 0 FROM y -- illegal presto query
def _replace_int_predicate(expression: exp.Expr) -> None:
    if isinstance(expression, exp.Coalesce):
        for child in expression.iter_expressions():
            _replace_int_predicate(child)
    elif expression.type and expression.type.this in exp.DataType.INTEGER_TYPES:
        expression.replace(expression.neq(0))
