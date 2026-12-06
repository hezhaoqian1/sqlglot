from __future__ import annotations

import typing as t

from sqlglot import exp
from sqlglot.dialects.dialect import (
    DialectType,
    binary_from_function,
    build_formatted_time,
    pivot_column_names,
)
from sqlglot.helper import ensure_list, seq_get
from sqlglot.parsers.hive import HiveParser
from sqlglot.parser import IsPredicatePrecedence, build_array_sort_nulls_last, build_trim
from sqlglot.tokens import TokenType


def build_as_cast(to_type: str) -> t.Callable[[list], exp.Expr]:
    return lambda args: exp.Cast(this=seq_get(args, 0), to=exp.DataType.from_str(to_type))


def _build_ts_or_ds_to_date(klass: type[exp.Expr], **kwargs: t.Any) -> t.Callable[[list], exp.Expr]:
    def _builder(args: list) -> exp.Expr:
        arg = seq_get(args, 0)
        return klass(this=exp.TsOrDsToDate(this=arg) if arg else None, **kwargs)

    return _builder


def _build_utc_timestamp(
    klass: type[exp.AtTimeZone | exp.FromTimeZone],
    name: str,
    session_zone: bool = False,
) -> t.Callable[[list, DialectType], exp.Expr]:
    def _builder(args: list, dialect: DialectType) -> exp.Expr:
        if len(args) > 2:
            return exp.Anonymous(this=name, expressions=args)
        expr = klass(
            this=exp.cast(
                seq_get(args, 0) or exp.Var(this=""),
                exp.DType.TIMESTAMP,
                dialect=dialect,
            ),
            zone=seq_get(args, 1),
        )
        if session_zone:
            expr.set("session_zone", True)
        return expr

    return _builder


def build_int_div(args: list) -> exp.IntDiv | exp.Paren:
    this = seq_get(args, 0)
    expression = seq_get(args, 1)

    if this is None or expression is None:
        return exp.IntDiv(this=this, expression=expression)

    this = exp.Paren(this=this) if isinstance(this, exp.Binary) else this
    expression = exp.Paren(this=expression) if isinstance(expression, exp.Binary) else expression

    return exp.Paren(this=exp.IntDiv(this=this, expression=expression))


class Spark2Parser(HiveParser):
    IS_PREDICATE_PRECEDENCE = IsPredicatePrecedence.LOW

    NORMALIZE_DECIMAL_LITERALS = False
    DECIMAL_LITERALS_ALLOW_NEGATIVE_SCALE = True
    TRIM_PATTERN_FIRST = True
    CHANGE_COLUMN_ALTER_SYNTAX = True
    PIVOT_COLUMN_NAMING = "agg_name_if_multiple"

    FUNC_TOKENS = HiveParser.FUNC_TOKENS | {TokenType.AND, TokenType.OR, TokenType.DIV}

    FUNCTIONS = {
        **HiveParser.FUNCTIONS,
        "AGGREGATE": exp.Reduce.from_arg_list,
        "ARRAY_DISTINCT": lambda args: exp.ArrayDistinct(this=seq_get(args, 0), check_null=True),
        "ARRAYS_OVERLAP": exp.ArrayOverlaps.from_arg_list,
        "ARRAY_SORT": build_array_sort_nulls_last,
        "BOOLEAN": build_as_cast("boolean"),
        "DATE": build_as_cast("date"),
        "DATE_TRUNC": lambda args: exp.TimestampTrunc(
            this=seq_get(args, 1),
            unit=exp.var(unit) if (unit := seq_get(args, 0)) else None,
        ),
        "DAYOFMONTH": _build_ts_or_ds_to_date(exp.DayOfMonth),
        "DAYOFWEEK": _build_ts_or_ds_to_date(exp.DayOfWeek),
        "DAYOFYEAR": _build_ts_or_ds_to_date(exp.DayOfYear),
        "DIV": build_int_div,
        "DOUBLE": build_as_cast("double"),
        "ELEMENT_AT": lambda args: exp.Bracket(
            this=seq_get(args, 0),
            expressions=ensure_list(seq_get(args, 1)),
            offset=1,
            safe=False,
        ),
        "FLOAT": build_as_cast("float"),
        "FORMAT_STRING": exp.Format.from_arg_list,
        "FROM_UTC_TIMESTAMP": _build_utc_timestamp(
            exp.AtTimeZone, "FROM_UTC_TIMESTAMP", session_zone=True
        ),
        "LEFT": lambda args: exp.Left(
            this=seq_get(args, 0), expression=seq_get(args, 1), negative_length_returns_empty=True
        ),
        "LTRIM": lambda args: build_trim(args, reverse_args=True),
        "INT": build_as_cast("int"),
        "MAP_FROM_ARRAYS": exp.Map.from_arg_list,
        "RIGHT": lambda args: exp.Right(
            this=seq_get(args, 0), expression=seq_get(args, 1), negative_length_returns_empty=True
        ),
        "RLIKE": exp.RegexpLike.from_arg_list,
        "RTRIM": lambda args: build_trim(args, is_left=False, reverse_args=True),
        "SHIFTLEFT": binary_from_function(exp.BitwiseLeftShift),
        "SHIFTRIGHT": binary_from_function(exp.BitwiseRightShift),
        "STRING": build_as_cast("string"),
        "SLICE": lambda args: exp.ArraySlice(
            this=seq_get(args, 0),
            start=seq_get(args, 1),
            end=seq_get(args, 2),
            is_length=True,
        ),
        "STD": exp.Stddev.from_arg_list,
        "STDDEV": exp.Stddev.from_arg_list,
        "TIMESTAMP": build_as_cast("timestamp"),
        "TO_TIMESTAMP": lambda args, dialect: (
            build_as_cast("timestamp")(args)
            if len(args) == 1
            else build_formatted_time(exp.StrToTime)(args, dialect)
        ),
        "TO_UNIX_TIMESTAMP": exp.StrToUnix.from_arg_list,
        "TO_UTC_TIMESTAMP": _build_utc_timestamp(exp.FromTimeZone, "TO_UTC_TIMESTAMP"),
        "TRUNC": lambda args: exp.DateTrunc(unit=seq_get(args, 1), this=seq_get(args, 0)),
        "VARIANCE": exp.Variance.from_arg_list,
        "WEEKDAY": _build_ts_or_ds_to_date(exp.DayOfWeekIso, zero_based=True),
        "WEEKOFYEAR": _build_ts_or_ds_to_date(exp.WeekOfYear),
    }

    FUNCTION_PARSERS = {
        **HiveParser.FUNCTION_PARSERS,
        "AND": lambda self: self._parse_connector_function(exp.and_),
        "APPROX_PERCENTILE": lambda self: self._parse_distinct_arg_function(exp.ApproxQuantile),
        "BROADCAST": lambda self: self._parse_join_hint("BROADCAST"),
        "BROADCASTJOIN": lambda self: self._parse_join_hint("BROADCASTJOIN"),
        "MAPJOIN": lambda self: self._parse_join_hint("MAPJOIN"),
        "MERGE": lambda self: self._parse_join_hint("MERGE"),
        "OR": lambda self: self._parse_connector_function(exp.or_),
        "SHUFFLEMERGE": lambda self: self._parse_join_hint("SHUFFLEMERGE"),
        "MERGEJOIN": lambda self: self._parse_join_hint("MERGEJOIN"),
        "SHUFFLE_HASH": lambda self: self._parse_join_hint("SHUFFLE_HASH"),
        "SHUFFLE_REPLICATE_NL": lambda self: self._parse_join_hint("SHUFFLE_REPLICATE_NL"),
    }

    def _parse_property(self) -> exp.Expr | list[exp.Expr] | None:
        if self._match_text_seq("OPTIONS", "(", advance=False):
            self._advance()
            return self.expression(
                exp.OptionsProperty(
                    expressions=self._parse_wrapped_csv(
                        lambda: self._parse_key_value_property(optional=True)
                    )
                )
            )

        return super()._parse_property()

    def _parse_drop_column(self) -> exp.Drop | exp.Command | None:
        if not self._match_text_seq("DROP", "COLUMNS"):
            return super()._parse_drop_column()

        exists = self._parse_exists()
        columns = self._parse_wrapped_csv(self._parse_field_def, optional=True)
        return self.expression(
            exp.Drop(kind="COLUMNS", tables=[exp.Schema(expressions=columns)], exists=exists)
        )

    def _pivot_column_names(self, aggregations: list[exp.Expr]) -> list[str]:
        if len(aggregations) == 1:
            return []
        return pivot_column_names(aggregations, dialect="spark")
