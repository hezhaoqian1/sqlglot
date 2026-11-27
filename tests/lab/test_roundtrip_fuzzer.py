from __future__ import annotations

import argparse
import dataclasses
import random
import sys
import time
import unittest
from collections.abc import Sequence

import sqlglot
from sqlglot import Dialect, ErrorLevel, exp

DIALECTS: tuple[str, ...] = (
    "",
    "postgres",
    "duckdb",
    "clickhouse",
    "mysql",
    "sqlite",
    "snowflake",
    "bigquery",
    "tsql",
    "oracle",
    "spark",
    "spark2",
    "trino",
    "presto",
    "redshift",
    "hive",
    "databricks",
    "teradata",
    "athena",
    "starrocks",
    "doris",
    "risingwave",
    "materialize",
    "singlestore",
    "dremio",
    "exasol",
    "fabric",
)

LATERAL_JOIN_DIALECTS: frozenset[str] = frozenset(
    {
        "",
        "postgres",
        "duckdb",
        "mysql",
        "snowflake",
        "trino",
        "presto",
        "risingwave",
        "materialize",
        "singlestore",
        "spark",
        "databricks",
        "oracle",
    }
)

APPLY_DIALECTS: frozenset[str] = frozenset({"tsql", "fabric"})

JSON_ARROW_DIALECTS: frozenset[str] = frozenset(
    {
        "",
        "postgres",
        "sqlite",
        "mysql",
        "risingwave",
        "materialize",
        "starrocks",
        "doris",
    }
)

JSON_EXTRACT_FUNC_DIALECTS: frozenset[str] = frozenset(
    {
        "",
        "mysql",
        "sqlite",
        "bigquery",
        "trino",
        "presto",
        "athena",
        "starrocks",
        "doris",
    }
)

JSON_VALUE_DIALECTS: frozenset[str] = frozenset(
    {"tsql", "fabric", "oracle", "bigquery", "postgres", "snowflake", "duckdb", "trino"}
)

QUALIFY_DIALECTS: frozenset[str] = frozenset(
    {"duckdb", "snowflake", "bigquery", "databricks", "teradata", "clickhouse", "redshift"}
)

FILTER_WHERE_DIALECTS: frozenset[str] = frozenset(
    {"", "postgres", "duckdb", "sqlite", "trino", "presto", "risingwave", "materialize"}
)

TRY_CAST_DIALECTS: frozenset[str] = frozenset(
    {
        "",
        "duckdb",
        "snowflake",
        "tsql",
        "fabric",
        "trino",
        "presto",
        "athena",
        "spark",
        "databricks",
    }
)

COLON_CAST_DIALECTS: frozenset[str] = frozenset(
    {"postgres", "duckdb", "snowflake", "redshift", "clickhouse", "risingwave", "materialize"}
)

DISTINCT_ON_DIALECTS: frozenset[str] = frozenset({"postgres", "duckdb", "risingwave"})

IS_DISTINCT_FROM_DIALECTS: frozenset[str] = frozenset(
    {"", "postgres", "duckdb", "snowflake", "trino", "presto", "databricks", "spark", "risingwave"}
)

GROUPING_SETS_DIALECTS: frozenset[str] = frozenset(
    {
        "",
        "postgres",
        "duckdb",
        "snowflake",
        "trino",
        "presto",
        "spark",
        "databricks",
        "oracle",
        "tsql",
    }
)

REQUIRES_SETOP_QUANTIFIER: frozenset[str] = frozenset({"bigquery", "clickhouse"})


@dataclasses.dataclass(frozen=True)
class DialectProfile:
    name: str
    ident_start: str
    ident_end: str
    ident_escapes: tuple[str, ...]
    nulls_ordering_supported: bool
    limit_style: str  # "LIMIT", "FETCH", "TOP"
    supports_except_all: bool
    requires_setop_quantifier: bool
    supports_paren_setop: bool
    supports_lateral: bool
    supports_apply: bool
    supports_json_arrow: bool
    supports_json_extract: bool
    supports_json_value: bool
    supports_qualify: bool
    supports_filter_where: bool
    supports_try_cast: bool
    supports_colon_cast: bool
    supports_distinct_on: bool
    supports_is_distinct_from: bool
    supports_grouping_sets: bool
    cast_types: tuple[str, ...]
    complex_cast_types: tuple[str, ...]


def _cast_types_for(dialect: str) -> tuple[str, ...]:
    if dialect == "bigquery":
        return ("INT64", "FLOAT64", "NUMERIC", "STRING", "DATE", "TIMESTAMP", "BOOL")
    if dialect == "clickhouse":
        return ("Int32", "Int64", "Float64", "Decimal(10, 2)", "String", "Date", "DateTime")
    if dialect == "tsql":
        return ("INT", "BIGINT", "FLOAT", "DECIMAL(10, 2)", "VARCHAR(50)", "DATE", "DATETIME2")
    if dialect == "fabric":
        return ("INT", "BIGINT", "FLOAT", "DECIMAL(10, 2)", "VARCHAR(50)", "DATE", "DATETIME2(6)")
    if dialect == "oracle":
        return ("INTEGER", "NUMBER(10, 2)", "VARCHAR2(50)", "DATE", "TIMESTAMP")
    if dialect == "mysql":
        return ("SIGNED", "UNSIGNED", "DECIMAL(10, 2)", "CHAR(50)", "DATE", "DATETIME")
    if dialect in {"starrocks", "doris", "singlestore"}:
        return ("INT", "BIGINT", "DOUBLE", "DECIMAL(10, 2)", "CHAR(50)", "DATE", "DATETIME")
    if dialect in {"spark", "spark2", "hive", "databricks"}:
        return (
            "INT",
            "BIGINT",
            "DOUBLE",
            "DECIMAL(10, 2)",
            "STRING",
            "DATE",
            "TIMESTAMP",
            "BOOLEAN",
        )
    if dialect == "sqlite":
        return ("INTEGER", "REAL", "TEXT")
    return (
        "INT",
        "BIGINT",
        "DOUBLE PRECISION",
        "DECIMAL(10, 2)",
        "VARCHAR(50)",
        "DATE",
        "TIMESTAMP",
        "BOOLEAN",
    )


def _complex_cast_types_for(dialect: str) -> tuple[str, ...]:
    if dialect in {"postgres", "duckdb", "risingwave"}:
        return ("INT[]", "VARCHAR(20)[]")
    if dialect == "bigquery":
        return ("ARRAY<INT64>", "STRUCT<a INT64, b STRING>")
    if dialect in {"spark", "spark2", "databricks", "hive"}:
        return ("ARRAY<INT>", "MAP<STRING, INT>", "STRUCT<a: INT, b: STRING>")
    if dialect in {"trino", "presto", "athena"}:
        return ("ARRAY(INTEGER)", "MAP(VARCHAR, INTEGER)")
    if dialect == "clickhouse":
        return ("Array(Int64)", "Nullable(Int64)", "Map(String, Int64)")
    return ()


def build_profile(dialect: str) -> DialectProfile:
    inst = Dialect.get_or_raise(dialect)
    gen = inst.generator_class
    tok = inst.tokenizer_class
    if dialect in {"tsql", "fabric", "oracle"}:
        limit_style = "FETCH"
    elif dialect == "teradata":
        limit_style = "TOP"
    else:
        limit_style = "LIMIT"
    return DialectProfile(
        name=dialect,
        ident_start=inst.IDENTIFIER_START,
        ident_end=inst.IDENTIFIER_END,
        ident_escapes=tuple(tok.IDENTIFIER_ESCAPES),
        nulls_ordering_supported=gen.NULL_ORDERING_SUPPORTED is True,
        limit_style=limit_style,
        supports_except_all=bool(gen.EXCEPT_INTERSECT_SUPPORT_ALL_CLAUSE),
        requires_setop_quantifier=dialect in REQUIRES_SETOP_QUANTIFIER,
        supports_paren_setop=dialect != "sqlite",
        supports_lateral=dialect in LATERAL_JOIN_DIALECTS,
        supports_apply=dialect in APPLY_DIALECTS,
        supports_json_arrow=dialect in JSON_ARROW_DIALECTS,
        supports_json_extract=dialect in JSON_EXTRACT_FUNC_DIALECTS,
        supports_json_value=dialect in JSON_VALUE_DIALECTS,
        supports_qualify=dialect in QUALIFY_DIALECTS,
        supports_filter_where=dialect in FILTER_WHERE_DIALECTS,
        supports_try_cast=dialect in TRY_CAST_DIALECTS,
        supports_colon_cast=dialect in COLON_CAST_DIALECTS,
        supports_distinct_on=dialect in DISTINCT_ON_DIALECTS,
        supports_is_distinct_from=dialect in IS_DISTINCT_FROM_DIALECTS,
        supports_grouping_sets=dialect in GROUPING_SETS_DIALECTS,
        cast_types=_cast_types_for(dialect),
        complex_cast_types=_complex_cast_types_for(dialect),
    )


PROFILES: dict[str, DialectProfile] = {d: build_profile(d) for d in DIALECTS}


def quote_ident(name: str, profile: DialectProfile) -> str:
    start = profile.ident_start
    end = profile.ident_end
    if "\\" in profile.ident_escapes:
        escaped = name.replace("\\", "\\\\").replace(end, "\\" + end)
    else:
        escaped = name.replace(end, end + end)
    return f"{start}{escaped}{end}"


@dataclasses.dataclass
class RoundTripFailure:
    dialect: str
    original_sql: str
    sql1: str
    sql2: str
    reason: str
    ast1_repr: str
    ast2_repr: str


def check_roundtrip(
    sql: str, dialect: str, idempotence_only: bool = False
) -> RoundTripFailure | None:
    try:
        ast1 = sqlglot.parse_one(sql, read=dialect, error_level=ErrorLevel.RAISE)
    except Exception as exc:
        return RoundTripFailure(
            dialect=dialect,
            original_sql=sql,
            sql1="",
            sql2="",
            reason=f"parse1_error: {type(exc).__name__}: {exc}",
            ast1_repr="",
            ast2_repr="",
        )

    cmd1 = ast1.find(exp.Command)
    if cmd1 is not None:
        return RoundTripFailure(
            dialect=dialect,
            original_sql=sql,
            sql1="",
            sql2="",
            reason=f"ast1_command_fallback: {cmd1.sql(dialect=dialect)}",
            ast1_repr=repr(ast1),
            ast2_repr="",
        )

    try:
        sql1 = ast1.sql(dialect=dialect)
    except Exception as exc:
        return RoundTripFailure(
            dialect=dialect,
            original_sql=sql,
            sql1="",
            sql2="",
            reason=f"generate1_error: {type(exc).__name__}: {exc}",
            ast1_repr=repr(ast1),
            ast2_repr="",
        )

    try:
        ast2 = sqlglot.parse_one(sql1, read=dialect, error_level=ErrorLevel.RAISE)
    except Exception as exc:
        return RoundTripFailure(
            dialect=dialect,
            original_sql=sql,
            sql1=sql1,
            sql2="",
            reason=f"parse2_error: {type(exc).__name__}: {exc}",
            ast1_repr=repr(ast1),
            ast2_repr="",
        )

    cmd2 = ast2.find(exp.Command)
    if cmd2 is not None:
        return RoundTripFailure(
            dialect=dialect,
            original_sql=sql,
            sql1=sql1,
            sql2="",
            reason=f"ast2_command_fallback: {cmd2.sql(dialect=dialect)}",
            ast1_repr=repr(ast1),
            ast2_repr=repr(ast2),
        )

    try:
        sql2 = ast2.sql(dialect=dialect)
    except Exception as exc:
        return RoundTripFailure(
            dialect=dialect,
            original_sql=sql,
            sql1=sql1,
            sql2="",
            reason=f"generate2_error: {type(exc).__name__}: {exc}",
            ast1_repr=repr(ast1),
            ast2_repr=repr(ast2),
        )

    if sql1 != sql2:
        return RoundTripFailure(
            dialect=dialect,
            original_sql=sql,
            sql1=sql1,
            sql2=sql2,
            reason="sql_mismatch" if ast1 == ast2 else "ast_and_sql_mismatch",
            ast1_repr=repr(ast1),
            ast2_repr=repr(ast2),
        )

    if not idempotence_only and ast1 != ast2:
        return RoundTripFailure(
            dialect=dialect,
            original_sql=sql,
            sql1=sql1,
            sql2=sql2,
            reason="ast_mismatch",
            ast1_repr=repr(ast1),
            ast2_repr=repr(ast2),
        )

    if idempotence_only:
        try:
            ast3 = sqlglot.parse_one(sql2, read=dialect, error_level=ErrorLevel.RAISE)
        except Exception as exc:
            return RoundTripFailure(
                dialect=dialect,
                original_sql=sql,
                sql1=sql1,
                sql2=sql2,
                reason=f"parse3_error: {type(exc).__name__}: {exc}",
                ast1_repr=repr(ast1),
                ast2_repr=repr(ast2),
            )
        if ast2 != ast3:
            return RoundTripFailure(
                dialect=dialect,
                original_sql=sql,
                sql1=sql1,
                sql2=sql2,
                reason="ast2_ast3_mismatch",
                ast1_repr=repr(ast2),
                ast2_repr=repr(ast3),
            )

    return None


def _failure_category(failure: RoundTripFailure) -> str:
    return failure.reason.split(":", 1)[0]


def _ast_shrink_candidates(root: exp.Expr, dialect: str) -> list[str]:
    candidates: list[str] = []

    if isinstance(root, exp.Union):
        if root.this is not None:
            candidates.append(root.this.sql(dialect=dialect))
        if root.expression is not None:
            candidates.append(root.expression.sql(dialect=dialect))

    with_clause = root.args.get("with_")
    if isinstance(with_clause, exp.With):
        ctes = list(with_clause.expressions)
        for cte in ctes:
            if cte.this is not None:
                candidates.append(cte.this.sql(dialect=dialect))
        if len(ctes) == 1:
            copy = root.copy()
            copy.set("with_", None)
            candidates.append(copy.sql(dialect=dialect))
        else:
            for idx in range(len(ctes)):
                copy = root.copy()
                w = copy.args.get("with_")
                if isinstance(w, exp.With):
                    remaining = [c for j, c in enumerate(w.expressions) if j != idx]
                    w.set("expressions", remaining)
                    candidates.append(copy.sql(dialect=dialect))

    if isinstance(root, exp.Select):
        for clause in (
            "qualify",
            "having",
            "group",
            "order",
            "limit",
            "offset",
            "where",
            "distinct",
            "windows",
        ):
            if root.args.get(clause) is not None:
                copy = root.copy()
                copy.set(clause, None)
                candidates.append(copy.sql(dialect=dialect))

        joins = list(root.args.get("joins") or [])
        for idx in range(len(joins)):
            copy = root.copy()
            new_joins = [j for i, j in enumerate(copy.args.get("joins") or []) if i != idx]
            copy.set("joins", new_joins)
            candidates.append(copy.sql(dialect=dialect))

        exprs = list(root.expressions)
        if len(exprs) > 1:
            for idx in range(len(exprs)):
                copy = root.copy()
                copy.set("expressions", [e for i, e in enumerate(copy.expressions) if i != idx])
                candidates.append(copy.sql(dialect=dialect))
            for idx in range(len(exprs)):
                copy = root.copy()
                copy.set("expressions", [copy.expressions[idx]])
                candidates.append(copy.sql(dialect=dialect))

    for sub in root.find_all(exp.Subquery):
        if sub.this is not None:
            candidates.append(sub.this.sql(dialect=dialect))

    for bin_op in root.find_all(exp.And, exp.Or):
        for side in (bin_op.this, bin_op.expression):
            if side is not None:
                copy = root.copy()
                for target in copy.find_all(type(bin_op)):
                    if target == bin_op:
                        target.replace(side.copy())
                        candidates.append(copy.sql(dialect=dialect))
                        break

    return candidates


def minimize_roundtrip_failure(
    sql: str, dialect: str, max_steps: int = 60, idempotence_only: bool = False
) -> str:
    initial = check_roundtrip(sql, dialect, idempotence_only=idempotence_only)
    if initial is None:
        return sql
    target_cat = _failure_category(initial)
    current = sql

    for _ in range(max_steps):
        improved = False
        candidates: list[str] = []

        try:
            parsed = sqlglot.parse_one(current, read=dialect, error_level=ErrorLevel.RAISE)
            candidates.extend(_ast_shrink_candidates(parsed, dialect))
        except Exception:
            lines = current.splitlines()
            if len(lines) > 1:
                for i in range(len(lines)):
                    candidates.append("\n".join(lines[:i] + lines[i + 1 :]))

        seen: set[str] = {current}
        unique_shorter: list[str] = []
        for c in candidates:
            if c not in seen and len(c) < len(current):
                seen.add(c)
                unique_shorter.append(c)
        unique_shorter.sort(key=len)

        for cand in unique_shorter:
            res = check_roundtrip(cand, dialect, idempotence_only=idempotence_only)
            if res is not None and _failure_category(res) == target_cat:
                current = cand
                improved = True
                break

        if not improved:
            break

    return current


class SQLGenerator:
    """Deterministic multi-dialect SQL generator for round-trip fuzzing."""

    SIMPLE_COLS: tuple[str, ...] = ("id", "grp", "amt", "qty", "score", "lbl", "payload")
    SPECIAL_IDENTS: tuple[str, ...] = (
        "order total",
        "user-id",
        "select",
        "group",
        "MixedCase",
        "col.dot",
    )

    def __init__(self, dialect: str, rng: random.Random, deep: bool = False) -> None:
        self.dialect = dialect
        self.profile = PROFILES[dialect]
        self.rng = rng
        self.deep = deep

    def _q(self, name: str) -> str:
        return quote_ident(name, self.profile)

    def _col(self, alias: str = "t1", allow_quoted: bool = True) -> str:
        if allow_quoted and self.rng.random() < 0.2:
            ident = self.rng.choice(self.SPECIAL_IDENTS)
            if self.deep and self.rng.random() < 0.25:
                ident = f"x{self.profile.ident_end}y"
            col_name = self._q(ident)
        else:
            col_name = self.rng.choice(self.SIMPLE_COLS)
        return f"{alias}.{col_name}" if alias else col_name

    def _literal(self) -> str:
        choice = self.rng.randint(0, 5)
        if choice == 0:
            return str(self.rng.randint(-50, 100))
        if choice == 1:
            return f"{self.rng.randint(0, 99)}.{self.rng.randint(1, 99)}"
        if choice == 2:
            return self.rng.choice(("'active'", "'pending'", "''", "'it''s ok'"))
        if choice == 3:
            return "NULL"
        if choice == 4:
            return str(self.rng.choice((0, 1, 10)))
        return "'alpha'"

    def _scalar_expr(self, alias: str = "t1", depth: int = 0) -> str:
        if depth >= 2:
            return self._col(alias, allow_quoted=False)

        kind = self.rng.randint(0, 7)
        if kind == 0:
            return self._col(alias)
        if kind == 1:
            c1 = self._col(alias, allow_quoted=False)
            c2 = self._col(alias, allow_quoted=False)
            op = self.rng.choice(("+", "-", "*"))
            return f"({c1} {op} {c2})"
        if kind == 2:
            c1 = self._col(alias, allow_quoted=False)
            return f"COALESCE({c1}, {self.rng.randint(0, 10)})"
        if kind == 3:
            c1 = self._col(alias, allow_quoted=False)
            return f"NULLIF({c1}, 0)"
        if kind == 4:
            return self._case_expr(alias, depth + 1)
        if kind == 5:
            return self._cast_expr(alias)
        if kind == 6:
            c1 = self._col(alias, allow_quoted=False)
            return f"-{c1}"
        return self._literal()

    def _case_expr(self, alias: str = "t1", depth: int = 0) -> str:
        c = self._col(alias, allow_quoted=False)
        if self.rng.random() < 0.5:
            cond1 = self._predicate(alias, depth + 1)
            cond2 = self._predicate(alias, depth + 1)
            v1 = self._scalar_expr(alias, depth + 1)
            v2 = self._scalar_expr(alias, depth + 1)
            v3 = self._scalar_expr(alias, depth + 1)
            return f"CASE WHEN {cond1} THEN {v1} WHEN {cond2} THEN {v2} ELSE {v3} END"
        return f"CASE {c} WHEN 1 THEN 10 WHEN 2 THEN 20 ELSE 0 END"

    def _cast_expr(self, alias: str = "t1") -> str:
        c = self._col(alias, allow_quoted=False)
        target_type = self.rng.choice(self.profile.cast_types)
        if self.profile.complex_cast_types and self.rng.random() < 0.25:
            target_type = self.rng.choice(self.profile.complex_cast_types)
            return f"CAST(NULL AS {target_type})"
        if self.dialect == "singlestore":
            return f"{c} :> {target_type}"
        if self.profile.supports_try_cast and self.rng.random() < 0.3:
            return f"TRY_CAST({c} AS {target_type})"
        if self.deep and self.profile.supports_colon_cast and self.rng.random() < 0.35:
            return f"{c}::{target_type}"
        return f"CAST({c} AS {target_type})"

    def _predicate(self, alias: str = "t1", depth: int = 0) -> str:
        c = self._col(alias, allow_quoted=False)
        if depth >= 2:
            return f"{c} > {self.rng.randint(-5, 20)}"

        kind = self.rng.randint(0, 8)
        if kind == 0:
            op = self.rng.choice(("=", "<>", ">", ">=", "<", "<="))
            return f"{c} {op} {self.rng.randint(-10, 50)}"
        if kind == 1:
            if self.rng.random() < 0.5:
                return f"{c} IS NULL"
            if self.dialect == "clickhouse":
                return f"NOT ({c} IS NULL)"
            return f"{c} IS NOT NULL"
        if kind == 2:
            lo = self.rng.randint(1, 10)
            hi = lo + self.rng.randint(1, 20)
            neg = "NOT " if self.rng.random() < 0.3 else ""
            return f"{c} {neg}BETWEEN {lo} AND {hi}"
        if kind == 3:
            vals = ", ".join(str(self.rng.randint(1, 20)) for _ in range(3))
            if self.rng.random() < 0.3:
                if self.dialect == "clickhouse":
                    return f"NOT ({c} IN ({vals}))"
                return f"{c} NOT IN ({vals})"
            return f"{c} IN ({vals})"
        if kind == 4:
            neg = "NOT " if self.rng.random() < 0.3 else ""
            return f"{alias}.lbl {neg}LIKE '%act%'"
        if kind == 5:
            left = self._predicate(alias, depth + 1)
            right = self._predicate(alias, depth + 1)
            op = self.rng.choice(("AND", "OR"))
            return f"({left} {op} {right})"
        if kind == 6:
            inner = self._predicate(alias, depth + 1)
            return f"NOT ({inner})"
        if kind == 7 and self.profile.supports_is_distinct_from:
            c2 = self._col(alias, allow_quoted=False)
            neg = "NOT " if self.rng.random() < 0.5 else ""
            return f"{c} IS {neg}DISTINCT FROM {c2}"
        return f"{c} >= 0"

    def _order_by_clause(self, cols: Sequence[str]) -> str:
        items: list[str] = []
        for col in cols:
            direction = self.rng.choice(("", " ASC", " DESC"))
            nulls = ""
            if self.profile.nulls_ordering_supported and self.rng.random() < 0.6:
                nulls = self.rng.choice((" NULLS FIRST", " NULLS LAST"))
            items.append(f"{col}{direction}{nulls}")
        return "ORDER BY " + ", ".join(items)

    def _limit_offset_parts(self, limit: int, offset: int) -> tuple[str, str]:
        if self.profile.limit_style == "TOP":
            return f"TOP {limit} ", ""
        if self.profile.limit_style == "FETCH":
            return "", f"OFFSET {offset} ROWS FETCH NEXT {limit} ROWS ONLY"
        if offset > 0:
            return "", f"LIMIT {limit} OFFSET {offset}"
        return "", f"LIMIT {limit}"

    def _window_expr(self, alias: str = "t1") -> str:
        part = f"PARTITION BY {alias}.grp"
        order_col = f"{alias}.id"
        order_dir = self.rng.choice(("ASC", "DESC"))
        nulls = (
            self.rng.choice((" NULLS FIRST", " NULLS LAST"))
            if self.profile.nulls_ordering_supported and self.rng.random() < 0.4
            else ""
        )
        order = f"ORDER BY {order_col} {order_dir}{nulls}"
        choice = self.rng.randint(0, 5)
        if choice == 0:
            return f"ROW_NUMBER() OVER ({part} {order})"
        if choice == 1:
            return f"DENSE_RANK() OVER ({part} {order})"
        if choice == 2:
            return (
                f"SUM({alias}.amt) OVER ({part} {order} "
                "ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)"
            )
        if choice == 3:
            return (
                f"AVG({alias}.score) OVER ({part} {order} ROWS BETWEEN 1 PRECEDING AND 1 FOLLOWING)"
            )
        if choice == 4:
            return (
                f"COUNT({alias}.id) OVER ({part} {order} "
                "RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)"
            )
        if self.dialect == "doris":
            return f"LAG({alias}.amt, 1, NULL) OVER ({part} {order})"
        return f"LAG({alias}.amt, 1) OVER ({part} {order})"

    def _json_expr(self, alias: str = "t1") -> str:
        options: list[str] = []
        if self.profile.supports_json_arrow:
            options.append(f"{alias}.payload -> 'meta' ->> 'code'")
            options.append(f"{alias}.payload -> 'items' -> 0")
        if self.profile.supports_json_extract:
            options.append(f"JSON_EXTRACT({alias}.payload, '$.meta.code')")
            options.append(f"JSON_EXTRACT({alias}.payload, '$.items[0]')")
        if self.profile.supports_json_value:
            options.append(f"JSON_VALUE({alias}.payload, '$.meta.code')")
        if self.dialect == "duckdb":
            options.append(f"{alias}.payload -> '$.meta.code'")
            options.append(f"{alias}.payload ->> '$.meta.code'")
        if self.dialect in {"spark", "spark2", "hive"}:
            options.append(f"GET_JSON_OBJECT({alias}.payload, '$.meta.code')")
            options.append(f"GET_JSON_OBJECT({alias}.payload, '$.items[0]')")
        if self.dialect == "databricks":
            options.append(f"{alias}.payload:meta.code")
            options.append(f"{alias}.payload:items[0]")
        if self.dialect == "clickhouse":
            options.append(f"JSONExtractString({alias}.payload, 'meta', 'code')")
            options.append(f"JSONExtractInt({alias}.payload, 'count')")
        if self.dialect == "snowflake":
            options.append(f"GET_PATH({alias}.payload, 'meta.code')")
            if self.deep:
                options.append(f"{alias}.payload:meta.items[0]")
        if self.dialect == "singlestore":
            options.append(f"JSON_EXTRACT_STRING({alias}.payload, 'meta', 'code')")
        if not options:
            options.append(f"JSON_EXTRACT_PATH_TEXT({alias}.payload, 'meta', 'code')")
        return self.rng.choice(options)

    def gen_nested_cte_query(self) -> str:
        levels = self.rng.choice((2, 3))
        ctes: list[str] = []
        ctes.append(
            f"cte_0 AS (SELECT t1.id AS id, t1.grp AS grp, {self._scalar_expr('t1')} AS calc_0 "
            f"FROM orders AS t1 WHERE {self._predicate('t1')})"
        )
        for lvl in range(1, levels):
            prev = f"cte_{lvl - 1}"
            ctes.append(
                f"cte_{lvl} AS ("
                f"SELECT a.id AS id, a.grp AS grp, a.calc_{lvl - 1} + {lvl} AS calc_{lvl} "
                f"FROM {prev} AS a "
                f"LEFT JOIN customers AS b ON a.id = b.id AND {self._predicate('b', 1)}"
                f")"
            )
        final_cte = f"cte_{levels - 1}"
        order = self._order_by_clause(["f.grp", "f.id"])
        prefix, tail = self._limit_offset_parts(limit=10, offset=self.rng.choice((0, 5)))
        not_null = (
            f"NOT (f.calc_{levels - 1} IS NULL)"
            if self.dialect == "clickhouse"
            else f"f.calc_{levels - 1} IS NOT NULL"
        )
        return (
            f"WITH {', '.join(ctes)} "
            f"SELECT {prefix}f.id, f.grp, f.calc_{levels - 1} AS final_val "
            f"FROM {final_cte} AS f "
            f"WHERE {not_null} "
            f"{order}" + (f" {tail}" if tail else "")
        )

    def gen_window_query(self) -> str:
        w1 = self._window_expr("t1")
        w2 = self._window_expr("t1")
        qualify = ""
        if self.profile.supports_qualify and self.rng.random() < 0.5:
            qualify = " QUALIFY ROW_NUMBER() OVER (PARTITION BY t1.grp ORDER BY t1.id) = 1"
        order = self._order_by_clause(["t1.grp", "t1.id"])
        return (
            f"SELECT t1.id, t1.grp, {w1} AS w1, {w2} AS w2 "
            f"FROM orders AS t1 "
            f"WHERE {self._predicate('t1')}"
            f"{qualify} "
            f"{order}"
        )

    def gen_lateral_query(self) -> str:
        if self.profile.supports_apply:
            join_kw = self.rng.choice(("CROSS APPLY", "OUTER APPLY"))
            return (
                f"SELECT t1.id, lat.mx, lat.cnt "
                f"FROM orders AS t1 "
                f"{join_kw} ("
                f"SELECT MAX(t2.score) AS mx, COUNT(*) AS cnt "
                f"FROM ev_log AS t2 WHERE t2.grp = t1.grp"
                f") AS lat "
                f"WHERE {self._predicate('t1')}"
            )
        if self.profile.supports_lateral:
            if self.rng.random() < 0.5:
                join_clause = (
                    "CROSS JOIN LATERAL ("
                    "SELECT MAX(t2.score) AS mx, COUNT(*) AS cnt "
                    "FROM ev_log AS t2 WHERE t2.grp = t1.grp"
                    ") AS lat"
                )
            else:
                join_clause = (
                    "LEFT JOIN LATERAL ("
                    "SELECT MAX(t2.score) AS mx, COUNT(*) AS cnt "
                    "FROM ev_log AS t2 WHERE t2.grp = t1.grp"
                    ") AS lat ON TRUE"
                )
            return (
                f"SELECT t1.id, lat.mx, lat.cnt "
                f"FROM orders AS t1 {join_clause} "
                f"WHERE {self._predicate('t1')}"
            )
        return (
            f"SELECT t1.id, d.mx, d.cnt "
            f"FROM orders AS t1 "
            f"LEFT JOIN ("
            f"SELECT t2.grp, MAX(t2.score) AS mx, COUNT(*) AS cnt "
            f"FROM ev_log AS t2 GROUP BY t2.grp"
            f") AS d ON d.grp = t1.grp "
            f"WHERE {self._predicate('t1')}"
        )

    def gen_json_query(self) -> str:
        j1 = self._json_expr("t1")
        j2 = self._json_expr("t1")
        return (
            f"SELECT t1.id, {j1} AS j1, COALESCE({j2}, 'none') AS j2 "
            f"FROM ev_log AS t1 "
            f"WHERE {self._predicate('t1')}"
        )

    def gen_cast_and_expr_query(self) -> str:
        e1 = self._cast_expr("t1")
        e2 = self._case_expr("t1")
        e3 = self._scalar_expr("t1")
        q_alias = self._q(self.rng.choice(self.SPECIAL_IDENTS))
        return (
            f"SELECT t1.id, {e1} AS casted_val, {e2} AS case_val, {e3} AS {q_alias} "
            f"FROM orders AS t1 "
            f"WHERE {self._predicate('t1')}"
        )

    def gen_subquery_query(self) -> str:
        exists_kw = self.rng.choice(("EXISTS", "NOT EXISTS"))
        if self.dialect == "clickhouse":
            in_pred = (
                "NOT (t1.id IN (SELECT t2.id FROM customers AS t2 WHERE t2.amt > 0))"
                if self.rng.random() < 0.5
                else "t1.id IN (SELECT t2.id FROM customers AS t2 WHERE t2.amt > 0)"
            )
        else:
            in_kw = self.rng.choice(("IN", "NOT IN"))
            in_pred = f"t1.id {in_kw} (SELECT t2.id FROM customers AS t2 WHERE t2.amt > 0)"
        return (
            f"SELECT t1.id, "
            f"(SELECT MAX(t3.score) FROM ev_log AS t3 WHERE t3.grp = t1.grp) AS max_score "
            f"FROM orders AS t1 "
            f"WHERE {in_pred} "
            f"AND {exists_kw} (SELECT 1 FROM products AS p WHERE p.grp = t1.grp)"
        )

    def gen_setop_query(self) -> str:
        if self.profile.requires_setop_quantifier:
            ops: list[str] = [
                "UNION DISTINCT",
                "UNION ALL",
                "INTERSECT DISTINCT",
                "EXCEPT DISTINCT",
            ]
            if self.profile.supports_except_all:
                ops.extend(("INTERSECT ALL", "EXCEPT ALL"))
            op2_choices: tuple[str, ...] = ("UNION DISTINCT", "UNION ALL")
        else:
            ops = ["UNION", "UNION ALL", "INTERSECT", "EXCEPT"]
            if self.profile.supports_except_all:
                ops.extend(("INTERSECT ALL", "EXCEPT ALL"))
            op2_choices = ("UNION", "UNION ALL")

        op1 = self.rng.choice(ops)
        q1 = f"SELECT t1.id, t1.grp FROM orders AS t1 WHERE {self._predicate('t1', 1)}"
        q2 = f"SELECT t2.id, t2.grp FROM customers AS t2 WHERE {self._predicate('t2', 1)}"
        if self.profile.supports_paren_setop and self.rng.random() < 0.45:
            op2 = self.rng.choice(op2_choices)
            q3 = f"SELECT t3.id, t3.grp FROM ev_log AS t3 WHERE {self._predicate('t3', 1)}"
            return f"({q1} {op1} {q2}) {op2} {q3}"
        return f"{q1} {op1} {q2}"

    def gen_agg_ordering_query(self) -> str:
        q_col = self._q(self.rng.choice(self.SPECIAL_IDENTS))
        filter_clause = (
            " FILTER (WHERE t1.amt > 0)"
            if self.profile.supports_filter_where and self.rng.random() < 0.5
            else ""
        )
        prefix, tail = self._limit_offset_parts(limit=15, offset=self.rng.choice((0, 3)))
        order = self._order_by_clause(["total_amt", "t1.grp"])
        return (
            f"SELECT {prefix}t1.grp, COUNT(*) AS cnt, COUNT(DISTINCT t1.id) AS uniq_ids, "
            f"SUM(t1.amt){filter_clause} AS total_amt, MAX(t1.score) AS {q_col} "
            f"FROM orders AS t1 "
            f"INNER JOIN customers AS t2 ON t1.id = t2.id "
            f"WHERE {self._predicate('t1')} "
            f"GROUP BY t1.grp "
            f"HAVING COUNT(*) >= 1 AND SUM(t1.amt) > 0 "
            f"{order}" + (f" {tail}" if tail else "")
        )

    def gen_kitchen_sink_query(self) -> str:
        cte1 = (
            f"base_cte AS ("
            f"SELECT t1.id AS id, t1.grp AS grp, {self._cast_expr('t1')} AS c_val, "
            f"{self._window_expr('t1')} AS win_val "
            f"FROM orders AS t1 WHERE {self._predicate('t1')}"
            f")"
        )
        cte2 = (
            "agg_cte AS ("
            "SELECT b.grp AS grp, COUNT(*) AS cnt, MAX(b.win_val) AS mx_win "
            "FROM base_cte AS b GROUP BY b.grp HAVING COUNT(*) > 0"
            ")"
        )
        q_alias = self._q(self.rng.choice(self.SPECIAL_IDENTS))
        order = self._order_by_clause(["a.mx_win", "a.grp"])
        prefix, tail = self._limit_offset_parts(limit=20, offset=self.rng.choice((0, 2)))
        return (
            f"WITH {cte1}, {cte2} "
            f"SELECT {prefix}a.grp, a.cnt, {self._case_expr('a', 1)} AS {q_alias} "
            f"FROM agg_cte AS a "
            f"WHERE EXISTS (SELECT 1 FROM ev_log AS e WHERE e.grp = a.grp) "
            f"{order}" + (f" {tail}" if tail else "")
        )

    def gen_deep_stress_query(self) -> str:
        choice = self.rng.randint(0, 7)
        if choice == 0 and self.profile.supports_grouping_sets:
            mode = self.rng.choice(
                (
                    "ROLLUP(t1.grp, t1.lbl)",
                    "CUBE(t1.grp, t1.lbl)",
                    "GROUPING SETS ((t1.grp, t1.lbl), (t1.grp), ())",
                )
            )
            return f"SELECT t1.grp, t1.lbl, SUM(t1.amt) AS s FROM orders AS t1 GROUP BY {mode}"
        if choice == 1 and self.profile.supports_distinct_on:
            order = self._order_by_clause(["t1.grp", "t1.id"])
            return (
                f"SELECT DISTINCT ON (t1.grp) t1.grp, t1.id, {self._scalar_expr('t1')} AS v "
                f"FROM orders AS t1 {order}"
            )
        if choice == 2:
            return (
                "SELECT -(-t1.amt) + t1.qty * (t1.score - 1) AS calc, "
                "CASE WHEN NOT t1.id = 1 AND t1.grp BETWEEN 1 AND 5 OR t1.amt IS NULL "
                "THEN 1 ELSE 0 END AS flag "
                "FROM orders AS t1 "
                "WHERE NOT (t1.id = 1 OR t1.id = 2) AND t1.amt <> -5"
            )
        if choice == 3:
            q1 = self._q(f"a{self.profile.ident_end}b")
            q2 = self._q("select")
            q3 = self._q("from where")
            return f"SELECT t1.{q1} AS {q2}, t1.id AS {q3} FROM orders AS t1"
        if choice == 4:
            q1 = "SELECT id, grp FROM orders"
            q2 = "SELECT id, grp FROM customers"
            q3 = "SELECT id, grp FROM ev_log"
            inter = "INTERSECT DISTINCT" if self.profile.requires_setop_quantifier else "INTERSECT"
            return f"{q1} UNION ALL {q2} {inter} {q3}"
        if choice == 5:
            return (
                "SELECT t1.id, EXTRACT(YEAR FROM t1.created_at) AS yr, "
                "SUM(t1.amt) OVER w AS s, COUNT(*) OVER w AS c "
                "FROM orders AS t1 "
                "WINDOW w AS (PARTITION BY t1.grp ORDER BY t1.id)"
            )
        if choice == 6:
            return (
                "SELECT JSON_EXTRACT(t1.payload, '$..a[0:2]') AS jp, "
                "JSON_OBJECT('a': 1, 'b': 'x') AS jo "
                "FROM ev_log AS t1"
            )
        return (
            f"SELECT d1.id, {self._cast_expr('d1')} AS c1, {self._json_expr('d2')} AS j1 "
            f"FROM (SELECT id, grp, amt, score FROM orders WHERE {self._predicate('orders', 1)}) AS d1 "
            f"FULL OUTER JOIN ("
            f"SELECT id, grp, payload FROM ev_log WHERE {self._predicate('ev_log', 1)}"
            f") AS d2 ON d1.id = d2.id"
        )

    def generate(self, family: str | None = None) -> str:
        generators = {
            "cte": self.gen_nested_cte_query,
            "window": self.gen_window_query,
            "lateral": self.gen_lateral_query,
            "json": self.gen_json_query,
            "cast_expr": self.gen_cast_and_expr_query,
            "subquery": self.gen_subquery_query,
            "setop": self.gen_setop_query,
            "agg_order": self.gen_agg_ordering_query,
            "kitchen_sink": self.gen_kitchen_sink_query,
        }
        if self.deep:
            generators["deep_stress"] = self.gen_deep_stress_query
        if family is not None:
            return generators[family]()
        chosen = self.rng.choice(tuple(generators.keys()))
        return generators[chosen]()


CORE_FAMILIES: tuple[str, ...] = (
    "cte",
    "window",
    "lateral",
    "json",
    "cast_expr",
    "subquery",
    "setop",
    "agg_order",
    "kitchen_sink",
)


def run_fuzz_session(
    dialects: Sequence[str] = DIALECTS,
    iterations: int = 100,
    seed: int = 42,
    deep: bool = False,
    minimize: bool = True,
    idempotence_only: bool = False,
) -> tuple[int, list[RoundTripFailure]]:
    rng = random.Random(seed)
    total_checked = 0
    seen_keys: set[tuple[str, str, str]] = set()
    failures: list[RoundTripFailure] = []

    for i in range(iterations):
        dialect = dialects[i % len(dialects)]
        gen = SQLGenerator(dialect=dialect, rng=rng, deep=deep)
        sql = gen.generate()
        total_checked += 1
        failure = check_roundtrip(sql, dialect, idempotence_only=idempotence_only)
        if failure is not None:
            min_sql = (
                minimize_roundtrip_failure(sql, dialect, idempotence_only=idempotence_only)
                if minimize
                else sql
            )
            min_failure = (
                check_roundtrip(min_sql, dialect, idempotence_only=idempotence_only) or failure
            )
            key = (dialect, _failure_category(min_failure), min_failure.original_sql)
            if key not in seen_keys:
                seen_keys.add(key)
                failures.append(min_failure)

    return total_checked, failures


class TestRoundTripFuzzer(unittest.TestCase):
    def test_all_dialects_core_families_roundtrip(self) -> None:
        rng = random.Random(1337)
        for dialect in DIALECTS:
            gen = SQLGenerator(dialect=dialect, rng=rng, deep=False)
            for family in CORE_FAMILIES:
                sql = gen.generate(family=family)
                with self.subTest(dialect=dialect or "base", family=family):
                    failure = check_roundtrip(sql, dialect)
                    self.assertIsNone(
                        failure,
                        msg=(
                            f"Round-trip failed for dialect={dialect!r}, family={family!r}\n"
                            f"SQL:  {sql}\n"
                            f"Info: {failure}"
                        ),
                    )

    def test_seeded_fuzz_burst_all_dialects(self) -> None:
        checked, failures = run_fuzz_session(
            dialects=DIALECTS,
            iterations=len(DIALECTS) * 4,
            seed=2026,
            deep=False,
            minimize=True,
        )
        self.assertEqual(checked, len(DIALECTS) * 4)
        self.assertEqual(failures, [], msg=f"Unexpected round-trip failures: {failures[:3]}")

    def test_command_fallback_is_detected(self) -> None:
        failure = check_roundtrip("FOOBAR COMPLETELY INVALID SYNTAX 123", "")
        self.assertIsNotNone(failure)
        assert failure is not None
        self.assertTrue(
            failure.reason.startswith(("ast1_command_fallback", "parse1_error")),
            msg=f"Unexpected reason: {failure.reason}",
        )


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Multi-dialect SQLGlot round-trip fuzzer")
    parser.add_argument("--iterations", type=int, default=500, help="Total queries to generate")
    parser.add_argument("--seed", type=int, default=42, help="PRNG seed")
    parser.add_argument(
        "--dialects",
        type=str,
        default="",
        help="Comma-separated dialect subset (default: all 27 dialects)",
    )
    parser.add_argument(
        "--deep",
        action="store_true",
        help="Enable deep stress patterns (precedence, quotes, dialect syntax corners)",
    )
    parser.add_argument(
        "--idempotence-only",
        action="store_true",
        help="Only report hard failures (parse/generate errors, Command fallback, sql1!=sql2, ast2!=ast3)",
    )
    parser.add_argument(
        "--no-minimize",
        action="store_true",
        help="Disable AST shrinking of discovered failures",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    dialects: Sequence[str] = (
        tuple(d.strip() for d in args.dialects.split(",")) if args.dialects else DIALECTS
    )
    t0 = time.perf_counter()
    checked, failures = run_fuzz_session(
        dialects=dialects,
        iterations=args.iterations,
        seed=args.seed,
        deep=args.deep,
        minimize=not args.no_minimize,
        idempotence_only=args.idempotence_only,
    )
    elapsed = time.perf_counter() - t0
    print(
        f"Round-trip fuzzing complete: {checked} queries across {len(dialects)} dialects "
        f"in {elapsed:.2f}s (seed={args.seed}, deep={args.deep}, "
        f"idempotence_only={args.idempotence_only})"
    )
    print(f"Unique failures discovered: {len(failures)}")
    for idx, f in enumerate(failures, start=1):
        print(f"\n--- Failure #{idx} [{f.dialect or 'base'}] ({f.reason}) ---")
        print(f"  MIN SQL: {f.original_sql}")
        if f.sql1:
            print(f"  SQL 1  : {f.sql1}")
        if f.sql2 and f.sql2 != f.sql1:
            print(f"  SQL 2  : {f.sql2}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
