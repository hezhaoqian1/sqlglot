from __future__ import annotations

import re

from sqlglot import exp, generator, transforms
from sqlglot.dialects.dialect import (
    approx_count_distinct_sql,
    count_if_to_count,
    date_trunc_to_trunc_sql,
    groupconcat_sql,
    logical_agg_to_max_min,
    mod_func_sql,
    no_ilike_sql,
    nth_value_from_sql,
    regexp_capture_group_count,
    rename_func,
    strposition_sql,
    trim_sql,
)


_ISO_TIMESTAMP_RE = re.compile(
    r"^\s*\d{4}-\d{2}-\d{2}([Tt ])\d{2}:\d{2}(:\d{2})?(\.\d+)?(\s*)"
    r"(Z|z|[+-]\d{2}:?\d{2}|[+-]\d{2}|[A-Za-z][A-Za-z0-9_/+.-]*)?\s*$"
)


def _trim_sql(self: OracleGenerator, expression: exp.Trim) -> str:
    position = expression.args.get("position")

    if position and position.upper() in ("LEADING", "TRAILING"):
        return self.trim_sql(expression)

    return trim_sql(self, expression)


class OracleGenerator(generator.Generator):
    SELECT_KINDS = ()
    TRY_SUPPORTED = False
    SUPPORTS_UESCAPE = False
    SUPPORTS_MULTI_ARG_CHR = False
    LOCKING_READS_SUPPORTED = True
    SUPPORTS_MERGE_WHERE = True
    CAST_TO_INT_ROUNDS = True
    JOIN_HINTS = False
    TABLE_HINTS = False
    DATA_TYPE_SPECIFIERS_ALLOWED = True
    ALTER_TABLE_INCLUDE_COLUMN_KEYWORD = False
    LIMIT_FETCH = "FETCH"
    TABLESAMPLE_KEYWORDS = "SAMPLE"
    LAST_DAY_SUPPORTS_DATE_PART = False
    SUPPORTS_SELECT_INTO = True
    TZ_TO_WITH_TIME_ZONE = True
    SUPPORTS_WINDOW_EXCLUDE = True
    QUERY_HINT_SEP = " "
    SUPPORTS_DECODE_CASE = True
    UNPIVOT_ALIASES_ARE_IDENTIFIERS = False
    PIVOT_ALIAS_WITH_AS = False
    VARIANCE_RETURNS_ZERO_ON_SINGLE_VALUE = True
    STDDEV_RETURNS_ZERO_ON_SINGLE_VALUE = True
    ANY_VALUE_IGNORES_NULLS = True
    SUPPORTS_CBRT = False
    SUPPORTS_COT = False
    SUPPORTS_PI = False
    SUPPORTS_DEGREES_RADIANS = False
    SUPPORTS_INVERSE_HYPERBOLIC_TRIG = False

    AFTER_HAVING_MODIFIER_TRANSFORMS = generator.AFTER_HAVING_MODIFIER_TRANSFORMS

    TYPE_MAPPING = {
        **generator.Generator.TYPE_MAPPING,
        exp.DType.BLOB: "BLOB",
        exp.DType.TINYINT: "SMALLINT",
        exp.DType.SMALLINT: "SMALLINT",
        exp.DType.INT: "INT",
        exp.DType.BIGINT: "INT",
        exp.DType.DECIMAL: "NUMBER",
        exp.DType.DOUBLE: "DOUBLE PRECISION",
        exp.DType.VARCHAR: "VARCHAR2",
        exp.DType.NVARCHAR: "NVARCHAR2",
        exp.DType.NCHAR: "NCHAR",
        exp.DType.TEXT: "CLOB",
        exp.DType.TIMETZ: "TIME",
        exp.DType.TIMESTAMPNTZ: "TIMESTAMP",
        exp.DType.TIMESTAMPTZ: "TIMESTAMP",
        exp.DType.BINARY: "BLOB",
        exp.DType.VARBINARY: "BLOB",
        exp.DType.ROWVERSION: "BLOB",
    }

    TRANSFORMS = {
        **generator.Generator.TRANSFORMS,
        exp.ApproxDistinct: approx_count_distinct_sql,
        exp.CountIf: count_if_to_count,
        exp.Pivot: transforms.preprocess([transforms.unqualify_pivot_fields]),
        exp.GroupConcat: lambda self, e: groupconcat_sql(self, e, on_overflow=True),
        exp.DateStrToDate: lambda self, e: self.func(
            "TO_DATE", e.this, exp.Literal.string("YYYY-MM-DD")
        ),
        exp.DateTrunc: date_trunc_to_trunc_sql,
        exp.EuclideanDistance: rename_func("L2_DISTANCE"),
        exp.ILike: no_ilike_sql,
        exp.LogicalOr: lambda self, e: logical_agg_to_max_min(
            self, e, case_when=True, predicate_eq_one=True
        ),
        exp.LogicalAnd: lambda self, e: logical_agg_to_max_min(
            self, e, case_when=True, predicate_eq_one=True
        ),
        exp.Mod: mod_func_sql,
        exp.NthValue: nth_value_from_sql,
        exp.Rand: rename_func("DBMS_RANDOM.VALUE"),
        exp.Select: transforms.preprocess(
            [
                transforms.eliminate_distinct_on,
                transforms.eliminate_qualify,
                transforms.eliminate_semi_and_anti_joins,
            ]
        ),
        exp.StrPosition: lambda self, e: strposition_sql(
            self, e, func_name="INSTR", supports_position=True, supports_occurrence=True
        ),
        exp.StrToTime: lambda self, e: self.func(
            "TO_TIMESTAMP", e.this, self.format_time(e), e.args.get("nlsparam")
        ),
        exp.StrToDate: lambda self, e: self.func(
            "TO_DATE", e.this, self.format_time(e), e.args.get("nlsparam")
        ),
        exp.Subquery: lambda self, e: self.subquery_sql(e, sep=" "),
        exp.Substring: rename_func("SUBSTR"),
        exp.Table: lambda self, e: self.table_sql(e, sep=" "),
        exp.TableSample: lambda self, e: self.tablesample_sql(e),
        exp.TemporaryProperty: lambda _, e: f"{e.name or 'GLOBAL'} TEMPORARY",
        exp.TimeToStr: lambda self, e: self.func("TO_CHAR", e.this, self.format_time(e)),
        exp.ToChar: lambda self, e: self.function_fallback_sql(e),
        exp.Trim: _trim_sql,
        exp.Unicode: lambda self, e: f"ASCII(UNISTR({self.sql(e.this)}))",
        exp.UnixToTime: lambda self, e: (
            f"TO_DATE('1970-01-01', 'YYYY-MM-DD') + ({self.sql(e, 'this')} / 86400)"
        ),
        exp.UtcTimestamp: rename_func("UTC_TIMESTAMP"),
        exp.UtcTime: rename_func("UTC_TIME"),
        exp.VariancePop: rename_func("VAR_POP"),
        exp.Systimestamp: lambda self, e: "SYSTIMESTAMP",
        exp.TableSpaceProperty: lambda self, e: f"TABLESPACE {self.sql(e, 'this')}",
    }

    PROPERTIES_LOCATION = {
        **generator.Generator.PROPERTIES_LOCATION,
        exp.VolatileProperty: exp.Properties.Location.UNSUPPORTED,
        exp.TableSpaceProperty: exp.Properties.Location.POST_SCHEMA,
        exp.PhysicalProperty: exp.Properties.Location.POST_SCHEMA,
        exp.StorageProperty: exp.Properties.Location.POST_SCHEMA,
    }

    def variance_sql(self, expression: exp.Variance, window: exp.Window | None = None) -> str:
        if expression.args.get("single_value_returns_zero"):
            return self.func("VARIANCE", expression.this)
        if isinstance(expression.this, exp.Distinct):
            self.unsupported("Oracle's VAR_SAMP does not support DISTINCT")
        return self.func("VAR_SAMP", expression.this)

    def stddev_sql(self, expression: exp.Stddev, window: exp.Window | None = None) -> str:
        if expression.args.get("single_value_returns_zero"):
            return self.func("STDDEV", expression.this)
        if isinstance(expression.this, exp.Distinct):
            self.unsupported("Oracle's STDDEV_SAMP does not support DISTINCT")
        return self.func("STDDEV_SAMP", expression.this)

    def stddevsamp_sql(self, expression: exp.StddevSamp) -> str:
        if isinstance(expression.this, exp.Distinct):
            self.unsupported("Oracle's STDDEV_SAMP does not support DISTINCT")
        return self.func("STDDEV_SAMP", expression.this)

    def physicalproperty_sql(self, expression: exp.PhysicalProperty) -> str:
        value = self.sql(expression, "value")
        return f"{expression.name}{f' {value}' if value else ''}"

    def storageproperty_sql(self, expression: exp.StorageProperty) -> str:
        return f"STORAGE ({self.expressions(expression, sep=' ', flat=True)})"

    def currenttimestamp_sql(self, expression: exp.CurrentTimestamp) -> str:
        if expression.args.get("sysdate"):
            return "SYSDATE"

        this = expression.this
        return self.func("CURRENT_TIMESTAMP", this) if this else "CURRENT_TIMESTAMP"

    def version_sql(self, expression: exp.Version) -> str:
        if expression.text("kind") == "AS OF":
            value = expression.expression
            value_sql = (
                self.func("TO_TIMESTAMP", value, exp.Literal.string("YYYY-MM-DD HH24:MI:SS.FF6"))
                if expression.name == "TIMESTAMP" and value.is_string
                else self.sql(value)
            )
            return f"AS OF {expression.name} {value_sql}"
        return super().version_sql(expression)

    def offset_sql(self, expression: exp.Offset) -> str:
        return f"{super().offset_sql(expression)} ROWS"

    def queryoption_sql(self, expression: exp.QueryOption) -> str:
        option = self.sql(expression, "this")
        value = self.sql(expression, "expression")
        value = f" CONSTRAINT {value}" if value else ""

        return f"{option}{value}"

    def coalesce_sql(self, expression: exp.Coalesce) -> str:
        func_name = "NVL" if expression.args.get("is_nvl") else "COALESCE"
        return rename_func(func_name)(self, expression)

    def into_sql(self, expression: exp.Into) -> str:
        into = "INTO" if not expression.args.get("bulk_collect") else "BULK COLLECT INTO"
        if expression.this:
            return f"{self.seg(into)} {self.sql(expression, 'this')}"

        return f"{self.seg(into)} {self.expressions(expression)}"

    def hint_sql(self, expression: exp.Hint) -> str:
        expressions = []

        for hint in expression.expressions:
            if isinstance(hint, exp.Anonymous):
                formatted_args = self.format_args(*hint.expressions, sep=" ")
                expressions.append(f"{self.sql(hint, 'this')}({formatted_args})")
            else:
                expressions.append(self.sql(hint))

        return f" /*+ {self.expressions(sqls=expressions, sep=self.QUERY_HINT_SEP).strip()} */"

    def isascii_sql(self, expression: exp.IsAscii) -> str:
        return f"NVL(REGEXP_LIKE({self.sql(expression.this)}, '^[' || CHR(1) || '-' || CHR(127) || ']*$'), TRUE)"

    def interval_sql(self, expression: exp.Interval) -> str:
        return f"{'INTERVAL ' if isinstance(expression.this, exp.Literal) else ''}{self.sql(expression, 'this')} {self.sql(expression, 'unit')}"

    def tonumber_sql(self, expression: exp.ToNumber) -> str:
        this = self.sql(expression, "this")
        default = self.sql(expression, "default")
        if default:
            this = f"{this} DEFAULT {default} ON CONVERSION ERROR"

        return self.func(
            "TO_NUMBER", this, expression.args.get("format"), expression.args.get("nlsparam")
        )

    def columndef_sql(self, expression: exp.ColumnDef, sep: str = " ") -> str:
        param_constraint = expression.find(exp.InOutColumnConstraint)
        if param_constraint:
            sep = f" {self.sql(param_constraint)} "
            copied = expression.copy()
            copied_param = copied.find(exp.InOutColumnConstraint)
            if copied_param:
                copied_param.pop()
            copied.parent = expression.parent
            copied.arg_key = expression.arg_key
            copied.index = expression.index
            return super().columndef_sql(copied, sep)
        return super().columndef_sql(expression, sep)

    def regexpextract_sql(self, expression: exp.RegexpExtract) -> str:
        this = expression.this
        pattern = expression.expression
        if not this or not pattern:
            return self.func("REGEXP_SUBSTR", this, pattern)

        position = expression.args.get("position")
        occurrence = expression.args.get("occurrence")
        params = expression.args.get("parameters")
        group = expression.args.get("group")

        unwrapped_params = params
        while isinstance(unwrapped_params, exp.Paren):
            unwrapped_params = unwrapped_params.this

        if isinstance(unwrapped_params, exp.Null):
            params = None
        elif unwrapped_params and unwrapped_params.is_string:
            if "e" in unwrapped_params.name and group is None:
                unwrapped_pattern = pattern
                while isinstance(unwrapped_pattern, exp.Paren):
                    unwrapped_pattern = unwrapped_pattern.this
                count_target = (
                    exp.Literal.string(unwrapped_pattern.name)
                    if isinstance(unwrapped_pattern, exp.ByteString)
                    else unwrapped_pattern
                )
                group = exp.Literal.number(
                    0 if regexp_capture_group_count(count_target) == 0 else 1
                )

            translated: list[str] = []
            unsupported_flags: list[str] = []
            for ch in unwrapped_params.name:
                if ch in ("e", "g"):
                    continue
                if ch == "s":
                    mapped = "n"
                elif ch == "n":
                    mapped = "m"
                elif ch in "cimx":
                    mapped = ch
                else:
                    unsupported_flags.append(ch)
                    continue
                if mapped in ("m", "n") and mapped in translated:
                    continue
                translated.append(mapped)

            if unsupported_flags:
                self.unsupported(
                    f"Regexp flags {sorted(set(unsupported_flags))} are not supported in Oracle."
                )
            params = exp.Literal.string("".join(translated)) if translated else None

        unwrapped_group = group
        while isinstance(unwrapped_group, exp.Paren):
            unwrapped_group = unwrapped_group.this

        is_default_group = unwrapped_group is None or (
            unwrapped_group.is_int
            and unwrapped_group.to_py() == 0
            and expression.args.get("inferred_group") is not False
        )

        args: list[exp.Expr | None] = [this, pattern]
        if not is_default_group:
            args.extend(
                [
                    position if position is not None else exp.Literal.number(1),
                    occurrence if occurrence is not None else exp.Literal.number(1),
                    params if params is not None else exp.null(),
                    group,
                ]
            )
        elif params is not None:
            args.extend(
                [
                    position if position is not None else exp.Literal.number(1),
                    occurrence if occurrence is not None else exp.Literal.number(1),
                    params,
                ]
            )
        elif occurrence is not None:
            args.extend([position if position is not None else exp.Literal.number(1), occurrence])
        elif position is not None:
            args.append(position)

        return self.func("REGEXP_SUBSTR", *args)

    def regexpreplace_sql(self, expression: exp.RegexpReplace) -> str:
        this = expression.this
        pattern = expression.expression
        if this is None or pattern is None:
            return self.function_fallback_sql(expression)

        replacement = expression.args.get("replacement")
        position = expression.args.get("position")
        occurrence = expression.args.get("occurrence")
        modifiers = expression.args.get("modifiers")

        unwrapped_mod: exp.Expr | None = modifiers
        while isinstance(unwrapped_mod, exp.Paren):
            unwrapped_mod = unwrapped_mod.this

        has_g = False
        params_out: exp.Expr | None
        if unwrapped_mod is not None and unwrapped_mod.is_string:
            translated: list[str] = []
            unsupported_flags: list[str] = []
            for ch in unwrapped_mod.name:
                if ch == "g":
                    has_g = True
                    continue
                if ch == "s":
                    mapped = "n"
                elif ch in ("c", "i", "m", "n", "x"):
                    mapped = ch
                else:
                    unsupported_flags.append(ch)
                    continue
                if mapped not in translated:
                    translated.append(mapped)
            if unsupported_flags:
                self.unsupported(
                    f"Regexp flags {sorted(set(unsupported_flags))} are not supported in Oracle REGEXP_REPLACE."
                )
            params_out = exp.Literal.string("".join(translated)) if translated else None
        else:
            params_out = modifiers

        occ_out = occurrence
        if occ_out is None and expression.args.get("single_replace") and not has_g:
            occ_out = exp.Literal.number(1)

        args: list[exp.Expr | None] = [this, pattern]
        if params_out is not None:
            args.extend(
                [
                    replacement if replacement is not None else exp.Literal.string(""),
                    position if position is not None else exp.Literal.number(1),
                    occ_out if occ_out is not None else exp.Literal.number(0),
                    params_out,
                ]
            )
        elif occ_out is not None:
            args.extend(
                [
                    replacement if replacement is not None else exp.Literal.string(""),
                    position if position is not None else exp.Literal.number(1),
                    occ_out,
                ]
            )
        elif position is not None:
            args.extend(
                [
                    replacement if replacement is not None else exp.Literal.string(""),
                    position,
                ]
            )
        elif replacement is not None:
            args.append(replacement)

        return self.func("REGEXP_REPLACE", *args)

    def isnan_sql(self, expression: exp.IsNan) -> str:
        this = expression.this
        if this is None:
            return self.function_fallback_sql(expression)

        arg: exp.Expr = this.copy()
        if isinstance(arg, (exp.Connector, exp.Predicate, exp.Not)):
            arg = exp.paren(arg, copy=False)
        result: exp.Expr = exp.Is(this=arg, expression=exp.var("NAN"))
        return self.sql(self._wrap_predicate(expression, result))

    def isinf_sql(self, expression: exp.IsInf) -> str:
        this = expression.this
        if this is None:
            return self.function_fallback_sql(expression)

        arg: exp.Expr = this.copy()
        if isinstance(arg, (exp.Connector, exp.Predicate, exp.Not)):
            arg = exp.paren(arg, copy=False)
        result: exp.Expr = exp.Is(this=arg, expression=exp.var("INFINITE"))
        return self.sql(self._wrap_predicate(expression, result))

    def ignorenulls_sql(self, expression: exp.IgnoreNulls) -> str:
        inner: exp.Expr | None = expression.this
        while isinstance(inner, (exp.Filter, exp.IgnoreNulls)):
            inner = inner.this
        if isinstance(inner, (exp.LogicalOr, exp.LogicalAnd)):
            return self.sql(expression.this)
        return super().ignorenulls_sql(expression)

    def weekofyear_sql(self, expression: exp.WeekOfYear) -> str:
        if expression.this is None:
            return self.function_fallback_sql(expression)
        this = expression.this
        cur = this.unnest()
        if isinstance(cur, exp.Literal) and cur.is_string:
            if match := _ISO_TIMESTAMP_RE.match(cur.name):
                sep_char, secs, frac, tz_sp, tz = match.groups()
                sep = " " if sep_char == " " else f'"{sep_char}"'
                fmt = f"YYYY-MM-DD{sep}HH24:MI{':SS' if secs else ''}{'.FF' if frac else ''}"
                sp = " " if tz_sp else ""
                if not tz:
                    arg: exp.Expr | str = self.func("TO_TIMESTAMP", cur, exp.Literal.string(fmt))
                elif tz in ("Z", "z"):
                    arg = self.func("TO_TIMESTAMP", cur, exp.Literal.string(f'{fmt}{sp}"{tz}"'))
                elif tz[0] in ("+", "-"):
                    if ":" in tz:
                        tz_fmt = "TZH:TZM"
                    elif len(tz) > 3:
                        tz_fmt = "TZHTZM"
                    else:
                        tz_fmt = "TZH"
                    arg = self.func(
                        "TO_TIMESTAMP_TZ", cur, exp.Literal.string(f"{fmt}{sp}{tz_fmt}")
                    )
                else:
                    arg = self.func("TO_TIMESTAMP_TZ", cur, exp.Literal.string(f"{fmt}{sp}TZR"))
            elif ":" in cur.name:
                arg = self.func(
                    "TO_TIMESTAMP", cur, exp.Literal.string("YYYY-MM-DD HH24:MI:SS.FF6")
                )
            else:
                arg = exp.DateStrToDate(this=cur.copy())
        else:
            arg = this
        return self.func("TO_NUMBER", self.func("TO_CHAR", arg, exp.Literal.string("IW")))
