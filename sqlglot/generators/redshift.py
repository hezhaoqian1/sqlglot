from __future__ import annotations


from sqlglot import exp, transforms
from sqlglot.dialects.dialect import (
    DATE_ADD_OR_DIFF,
    array_concat_sql,
    concat_to_dpipe_sql,
    concat_ws_to_dpipe_sql,
    generatedasidentitycolumnconstraint_sql,
    groupconcat_sql,
    json_extract_segments,
    no_tablesample_sql,
    rename_func,
    unit_to_var,
)
from sqlglot.generator import Generator
from sqlglot.generators.postgres import PostgresGenerator
from sqlglot.helper import seq_get


class RedshiftGenerator(PostgresGenerator):
    DATE_PART_WITH_EXPRESSION = "PGDATE_PART"
    LOCKING_READS_SUPPORTED = False
    QUERY_HINTS = False
    CAST_TO_INT_ROUNDS = True
    VALUES_AS_TABLE = False
    TZ_TO_WITH_TIME_ZONE = True
    NVL2_SUPPORTED = True
    LAST_DAY_SUPPORTS_DATE_PART = False
    DATE_TRUNC_SUPPORTS_ZONE = False
    CAN_IMPLEMENT_ARRAY_ANY = False
    MULTI_ARG_DISTINCT = True
    COPY_PARAMS_ARE_WRAPPED = False
    HEX_FUNC = "TO_HEX"
    PARSE_JSON_NAME: str | None = "JSON_PARSE"
    ARRAY_CONCAT_IS_VAR_LEN = False
    SUPPORTS_CONVERT_TIMEZONE = True
    EXCEPT_INTERSECT_SUPPORT_ALL_CLAUSE = False
    SUPPORTS_MEDIAN = True
    ALTER_SET_TYPE = "TYPE"
    SUPPORTS_DECODE_CASE = True
    SUPPORTS_BETWEEN_FLAGS = False
    SUPPORTS_JSONB = False
    LIMIT_FETCH = "LIMIT"
    STAR_EXCEPT = "EXCLUDE"
    STAR_EXCLUDE_REQUIRES_DERIVED_TABLE = False

    # Redshift doesn't have `WITH` as part of their with_properties so we remove it
    WITH_PROPERTIES_PREFIX = " "
    LEFT_RIGHT_NEGATIVE_MODE = "error"

    PROPERTIES_LOCATION = {
        **PostgresGenerator.PROPERTIES_LOCATION,
        exp.DistKeyProperty: exp.Properties.Location.POST_SCHEMA,
        exp.DistStyleProperty: exp.Properties.Location.POST_SCHEMA,
        exp.SortKeyProperty: exp.Properties.Location.POST_SCHEMA,
    }

    TYPE_MAPPING = {
        **PostgresGenerator.TYPE_MAPPING,
        exp.DType.BINARY: "VARBYTE",
        exp.DType.BLOB: "VARBYTE",
        exp.DType.INT: "INTEGER",
        exp.DType.TIMETZ: "TIME",
        exp.DType.TIMESTAMPTZ: "TIMESTAMP",
        exp.DType.VARBINARY: "VARBYTE",
        exp.DType.ROWVERSION: "VARBYTE",
    }

    TRANSFORMS = {
        **{
            k: v
            for k, v in PostgresGenerator.TRANSFORMS.items()
            if k
            not in {
                exp.Pivot,
                exp.ParseJSON,
                exp.AnyValue,
                exp.LastDay,
                exp.SHA2,
                exp.Getbit,
                exp.IntDiv,
                exp.Left,
                exp.Mod,
                exp.Right,
                exp.Round,
                exp.TryCast,
            }
        },
        exp.ArrayConcat: array_concat_sql("ARRAY_CONCAT"),
        exp.Concat: concat_to_dpipe_sql,
        exp.ConcatWs: concat_ws_to_dpipe_sql,
        exp.ApproxDistinct: lambda self, e: f"APPROXIMATE COUNT(DISTINCT {self.sql(e, 'this')})",
        exp.CurrentTimestamp: lambda self, e: "SYSDATE" if e.args.get("sysdate") else "GETDATE()",
        exp.CurrentUserId: lambda *_: "CURRENT_USER_ID",
        exp.DateAdd: lambda self, e: self._date_delta_sql(e, "DATEADD"),
        exp.DateDiff: lambda self, e: self._date_delta_sql(e, "DATEDIFF"),
        exp.DistKeyProperty: lambda self, e: self.func("DISTKEY", e.this),
        exp.DistStyleProperty: lambda self, e: self.naked_property(e),
        exp.Explode: lambda self, e: self.explode_sql(e),
        exp.FarmFingerprint: rename_func("FARMFINGERPRINT64"),
        exp.FromBase: rename_func("STRTOL"),
        exp.GeneratedAsIdentityColumnConstraint: generatedasidentitycolumnconstraint_sql,
        exp.JSONExtract: json_extract_segments("JSON_EXTRACT_PATH_TEXT"),
        exp.JSONExtractScalar: json_extract_segments("JSON_EXTRACT_PATH_TEXT"),
        exp.GroupConcat: groupconcat_sql,
        exp.Hex: lambda self, e: self.func("UPPER", self.func("TO_HEX", self.sql(e, "this"))),
        exp.Select: transforms.preprocess(
            [
                transforms.eliminate_window_clause,
                transforms.eliminate_distinct_on,
                transforms.eliminate_semi_and_anti_joins,
                transforms.unqualify_unnest,
                transforms.unnest_generate_date_array_using_recursive_cte,
            ]
        ),
        exp.SortKeyProperty: lambda self, e: (
            f"{'COMPOUND ' if e.args['compound'] else ''}SORTKEY({self.format_args(*e.this)})"
        ),
        exp.StringToArray: rename_func("SPLIT_TO_ARRAY"),
        exp.TableSample: no_tablesample_sql,
        exp.TsOrDsAdd: lambda self, e: self._date_delta_sql(e, "DATEADD"),
        exp.TsOrDsDiff: lambda self, e: self._date_delta_sql(e, "DATEDIFF"),
        exp.UnixToTime: lambda self, e: self._unix_to_time_sql(e),
        exp.SHA2Digest: lambda self, e: self.func(
            "SHA2", e.this, e.args.get("length") or exp.Literal.number(256)
        ),
    }

    RESERVED_KEYWORDS = {
        "aes128",
        "aes256",
        "all",
        "allowoverwrite",
        "analyse",
        "analyze",
        "and",
        "any",
        "array",
        "as",
        "asc",
        "authorization",
        "az64",
        "backup",
        "between",
        "binary",
        "blanksasnull",
        "both",
        "bytedict",
        "bzip2",
        "case",
        "cast",
        "check",
        "collate",
        "column",
        "constraint",
        "create",
        "credentials",
        "cross",
        "current_date",
        "current_time",
        "current_timestamp",
        "current_user",
        "current_user_id",
        "default",
        "deferrable",
        "deflate",
        "defrag",
        "delta",
        "delta32k",
        "desc",
        "disable",
        "distinct",
        "do",
        "else",
        "emptyasnull",
        "enable",
        "encode",
        "encrypt     ",
        "encryption",
        "end",
        "except",
        "explicit",
        "false",
        "for",
        "foreign",
        "freeze",
        "from",
        "full",
        "globaldict256",
        "globaldict64k",
        "grant",
        "group",
        "gzip",
        "having",
        "identity",
        "ignore",
        "ilike",
        "in",
        "initially",
        "inner",
        "intersect",
        "interval",
        "into",
        "is",
        "isnull",
        "join",
        "leading",
        "left",
        "like",
        "limit",
        "localtime",
        "localtimestamp",
        "lun",
        "luns",
        "lzo",
        "lzop",
        "minus",
        "mostly16",
        "mostly32",
        "mostly8",
        "natural",
        "new",
        "not",
        "notnull",
        "null",
        "nulls",
        "off",
        "offline",
        "offset",
        "oid",
        "old",
        "on",
        "only",
        "open",
        "or",
        "order",
        "outer",
        "overlaps",
        "parallel",
        "partition",
        "percent",
        "permissions",
        "pivot",
        "placing",
        "primary",
        "raw",
        "readratio",
        "recover",
        "references",
        "rejectlog",
        "resort",
        "respect",
        "restore",
        "right",
        "select",
        "session_user",
        "similar",
        "snapshot",
        "some",
        "sysdate",
        "system",
        "table",
        "tag",
        "tdes",
        "text255",
        "text32k",
        "then",
        "timestamp",
        "to",
        "top",
        "trailing",
        "true",
        "truncatecolumns",
        "type",
        "union",
        "unique",
        "unnest",
        "unpivot",
        "user",
        "using",
        "verbose",
        "wallet",
        "when",
        "where",
        "with",
        "without",
    }

    def _date_delta_sql(self, expression: DATE_ADD_OR_DIFF, name: str) -> str:
        if not expression.this or expression.expression is None:
            return self.function_fallback_sql(expression)
        amount = expression.expression
        unit = unit_to_var(expression)
        if isinstance(amount, exp.Interval) and amount.this is not None:
            if not expression.args.get("unit") and amount.unit:
                unit = unit_to_var(amount)
            amount = amount.this
        if unit and not isinstance(unit, (exp.Var, exp.WeekStart)):
            # The underscored functions accept date-part expressions instead of keywords.
            name = name.replace("DATE", "DATE_")
        return self.func(name, unit, amount, expression.this)

    def bytestring_sql(self, expression: exp.ByteString) -> str:
        if not expression.args.get("is_bytes"):
            return self.sql(exp.Literal.string(expression.this))

        return self.func("FROM_HEX", exp.Literal.string(expression.this.encode("latin-1").hex()))

    def stpoint_sql(self, expression: exp.StPoint) -> str:
        # ST_POINT only accepts 2 args in Redshift; use ST_MAKEPOINT for 3 or 4 args
        if expression.args.get("z") or expression.args.get("m"):
            return self.func(
                "ST_MAKEPOINT",
                expression.this,
                expression.expression,
                expression.args.get("z"),
                expression.args.get("m"),
            )
        return self.func("ST_POINT", expression.this, expression.expression)

    def arraycontains_sql(self, expression: exp.ArrayContains) -> str:
        return self.func(
            "ARRAY_CONTAINS",
            expression.this,
            expression.expression,
            expression.args.get("check_null"),
        )

    def objecttransform_sql(self, expression: exp.ObjectTransform) -> str:
        this = self.sql(expression, "this")
        keep = self.expressions(expression, key="keep", flat=True)
        set_ = self.expressions(expression, key="set_", flat=True)
        keep_sql = " KEEP " + keep if keep else ""
        set_sql = " SET " + set_ if set_ else ""
        return f"OBJECT_TRANSFORM({this}{keep_sql}{set_sql})"

    def approxquantile_sql(self, expression: exp.ApproxQuantile) -> str:
        return "APPROXIMATE " + self.sql(
            exp.WithinGroup(
                this=exp.PercentileDisc(this=expression.args["quantile"]),
                expression=exp.Order(expressions=[exp.Ordered(this=expression.this)]),
            )
        )

    def unnest_sql(self, expression: exp.Unnest) -> str:
        args = expression.expressions
        num_args = len(args)

        if num_args != 1:
            self.unsupported(f"Unsupported number of arguments in UNNEST: {num_args}")
            return ""

        if isinstance(expression.find_ancestor(exp.From, exp.Join, exp.Select), exp.Select):
            self.unsupported("Unsupported UNNEST when not used in FROM/JOIN clauses")
            return ""

        arg = self.sql(seq_get(args, 0))

        alias = self.expressions(expression.args.get("alias"), key="columns", flat=True)
        return f"{arg} AS {alias}" if alias else arg

    def cast_sql(self, expression: exp.Cast, safe_prefix: str | None = None) -> str:
        if expression.is_type(exp.DType.JSON):
            # Redshift doesn't support a JSON type, so casting to it is treated as a noop
            return self.sql(expression, "this")

        return super().cast_sql(expression, safe_prefix=safe_prefix)

    def datatype_sql(self, expression: exp.DataType) -> str:
        """
        Redshift converts the `TEXT` data type to `VARCHAR(255)` by default when people more generally mean
        VARCHAR of max length which is `VARCHAR(max)` in Redshift. Therefore if we get a `TEXT` data type
        without precision we convert it to `VARCHAR(max)` and if it does have precision then we just convert
        `TEXT` to `VARCHAR`.
        """
        if expression.is_type("text"):
            copied = expression.copy()
            copied.parent = expression.parent
            copied.set("this", exp.DType.VARCHAR)
            precision = copied.args.get("expressions")

            if not precision:
                copied.append("expressions", exp.var("MAX"))

            expression = copied

        return super().datatype_sql(expression)

    def alterset_sql(self, expression: exp.AlterSet) -> str:
        exprs = self.expressions(expression, flat=True)
        exprs = f" TABLE PROPERTIES ({exprs})" if exprs else ""
        location = self.sql(expression, "location")
        location = f" LOCATION {location}" if location else ""
        file_format = self.expressions(expression, key="file_format", flat=True, sep=" ")
        file_format = f" FILE FORMAT {file_format}" if file_format else ""

        return f"SET{exprs}{location}{file_format}"

    def arraysize_sql(self, expression: exp.ArraySize) -> str:
        if not expression.expression:
            return self.func("GET_ARRAY_LENGTH", expression.this)

        return Generator.arraysize_sql(self, expression)

    def array_sql(self, expression: exp.Array) -> str:
        if expression.args.get("bracket_notation"):
            return super().array_sql(expression)

        return rename_func("ARRAY")(self, expression)

    def ignorenulls_sql(self, expression: exp.IgnoreNulls) -> str:
        return Generator.ignorenulls_sql(self, expression)

    def respectnulls_sql(self, expression: exp.RespectNulls) -> str:
        return Generator.respectnulls_sql(self, expression)

    def explode_sql(self, expression: exp.Explode) -> str:
        self.unsupported("Unsupported EXPLODE() function")
        return ""

    def _json_scalar_text(self, expression: exp.Expr | None) -> exp.Expr | None:
        return None

    def _unix_to_time_sql(self, expression: exp.UnixToTime) -> str:
        scale = expression.args.get("scale")
        this = self.sql(expression.this)

        if scale is not None and scale != exp.UnixToTime.SECONDS and scale.is_int:
            this = f"({this} / POWER(10, {scale.to_py()}))"

        return f"(TIMESTAMP 'epoch' + {this} * INTERVAL '1 SECOND')"

    def extract_sql(self, expression: exp.Extract) -> str:
        if expression.expression and expression.name.upper() in (
            "ISODOW",
            "DAYOFWEEKISO",
            "DOW_ISO",
        ):
            return self.dayofweekiso_sql(exp.DayOfWeekIso(this=expression.expression.copy()))
        return super().extract_sql(expression)

    def dayofweekiso_sql(self, expression: exp.DayOfWeekIso) -> str:
        # Redshift does not support EXTRACT(ISODOW); derive ISO day of week from 0-based DOW (Sun=0..Sat=6)
        if not expression.this:
            return self.func("DAYOFWEEK_ISO")
        dow = exp.cast(
            exp.Extract(this=exp.var("DOW"), expression=expression.this.copy()),
            exp.DType.INT,
            copy=False,
        )
        zero_based_expr = exp.paren(exp.paren(dow + 6, copy=False) % 7, copy=False)
        if expression.args.get("zero_based"):
            return self.sql(zero_based_expr)
        return self.sql(exp.paren(zero_based_expr + 1, copy=False))

    def regexpextract_sql(self, expression: exp.RegexpExtract) -> str:
        this = expression.this
        pattern = expression.expression
        if not this or not pattern:
            return self.func("REGEXP_SUBSTR", this, pattern)

        position = expression.args.get("position")
        occurrence = expression.args.get("occurrence")
        params = expression.args.get("parameters")
        group = expression.args.get("group")

        unwrapped_group = group
        while isinstance(unwrapped_group, exp.Paren):
            unwrapped_group = unwrapped_group.this

        group_val = (
            unwrapped_group.to_py()
            if unwrapped_group is not None and unwrapped_group.is_int
            else None
        )
        if unwrapped_group is not None and group_val not in (0, 1):
            self.unsupported(
                "Redshift REGEXP_SUBSTR only supports extracting capture group 0 or 1."
            )

        unwrapped_params = params
        while isinstance(unwrapped_params, exp.Paren):
            unwrapped_params = unwrapped_params.this

        if unwrapped_params and unwrapped_params.is_string:
            translated: list[str] = []
            unsupported_flags: list[str] = []
            for ch in unwrapped_params.name:
                if ch == "g":
                    continue
                if ch == "e":
                    if group_val == 0:
                        continue
                    if "e" not in translated:
                        translated.append("e")
                elif ch in "cip":
                    translated.append(ch)
                else:
                    unsupported_flags.append(ch)

            if unsupported_flags:
                self.unsupported(
                    f"Regexp flags {sorted(set(unsupported_flags))} are not supported in Redshift."
                )
            if group_val == 1 and "e" not in translated:
                translated.append("e")
            params = exp.Literal.string("".join(translated)) if translated else None
        elif params is None:
            if group_val == 1:
                params = exp.Literal.string("e")
        elif group_val == 1:
            self.unsupported(
                "Redshift REGEXP_SUBSTR cannot combine capture group 1 with non-literal parameters."
            )

        args: list[exp.Expr | None] = [this, pattern]
        if params is not None:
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

    def substringindex_sql(self, expression: exp.SubstringIndex) -> str:
        self.unsupported("Redshift does not support SUBSTRING_INDEX.")
        return self.function_fallback_sql(expression)

    def splitpart_sql(self, expression: exp.SplitPart) -> str:
        part_index = expression.args.get("part_index")
        if part_index is not None:
            sign = 1
            cur: exp.Expr | None = part_index
            while True:
                if isinstance(cur, exp.Paren):
                    cur = cur.this
                elif isinstance(cur, exp.Neg):
                    sign = -sign
                    cur = cur.this
                else:
                    break
            if cur is not None and cur.is_int and sign * int(cur.to_py()) < 0:
                self.unsupported("Redshift SPLIT_PART does not support negative part_index.")
        return super().splitpart_sql(expression)

    def regexpreplace_sql(self, expression: exp.RegexpReplace) -> str:
        this = expression.this
        pattern = expression.expression
        if this is None or pattern is None:
            return self.function_fallback_sql(expression)

        replacement = expression.args.get("replacement") or exp.Literal.string("")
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
                elif ch in ("c", "i", "p"):
                    if ch not in translated:
                        translated.append(ch)
                else:
                    unsupported_flags.append(ch)
            if unsupported_flags:
                self.unsupported(
                    f"Regexp flags {sorted(set(unsupported_flags))} are not supported in Redshift REGEXP_REPLACE."
                )
            params_out = exp.Literal.string("".join(translated)) if translated else None
        else:
            params_out = modifiers

        if occurrence is not None:
            sign = 1
            cur: exp.Expr | None = occurrence
            while True:
                if isinstance(cur, exp.Paren):
                    cur = cur.this
                elif isinstance(cur, exp.Neg):
                    sign = -sign
                    cur = cur.this
                else:
                    break
            occ_val = sign * int(cur.to_py()) if cur is not None and cur.is_int else None
            if occ_val != 0:
                self.unsupported(
                    "Redshift REGEXP_REPLACE does not support the occurrence parameter."
                )
        elif expression.args.get("single_replace") and not has_g:
            self.unsupported("Redshift REGEXP_REPLACE always replaces all occurrences.")

        args: list[exp.Expr | None] = [this, pattern, replacement]
        if params_out is not None:
            args.extend([position if position is not None else exp.Literal.number(1), params_out])
        elif position is not None:
            args.append(position)

        return self.func("REGEXP_REPLACE", *args)

    def startswith_sql(self, expression: exp.StartsWith) -> str:
        this = expression.this
        prefix = expression.expression
        if this is None or prefix is None:
            return self.function_fallback_sql(expression)

        unwrapped_prefix: exp.Expr | None = prefix
        while isinstance(unwrapped_prefix, exp.Paren):
            unwrapped_prefix = unwrapped_prefix.this

        if (
            unwrapped_prefix is not None
            and unwrapped_prefix.is_string
            and not any(c in unwrapped_prefix.name for c in "%_\\")
        ):
            lhs: exp.Expr = (
                exp.paren(this.copy(), copy=False)
                if isinstance(this, (exp.Connector, exp.Not, exp.Predicate))
                else this.copy()
            )
            result: exp.Expr = exp.Like(
                this=lhs,
                expression=exp.DPipe(this=prefix.copy(), expression=exp.Literal.string("%")),
            )
            return self.sql(self._wrap_predicate(expression, result))

        len_prefix = exp.Length(this=prefix.copy())
        rhs: exp.Expr = (
            exp.paren(prefix.copy(), copy=False)
            if isinstance(prefix, (exp.Connector, exp.Not, exp.Predicate))
            else prefix.copy()
        )
        result = exp.and_(
            exp.Length(this=this.copy()) >= len_prefix,
            exp.Substring(
                this=this.copy(),
                start=exp.Literal.number(1),
                length=len_prefix.copy(),
            ).eq(rhs),
        )
        return self.sql(self._wrap_predicate(expression, result))
