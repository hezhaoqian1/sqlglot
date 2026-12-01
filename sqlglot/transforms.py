from __future__ import annotations

import datetime
import typing as t

from sqlglot import expressions as exp
from sqlglot.errors import UnsupportedError
from sqlglot.helper import find_new_name, name_sequence, seq_get


if t.TYPE_CHECKING:
    from sqlglot._typing import E
    from sqlglot.generator import Generator


class SqlHandler(t.Protocol):
    def __call__(self, expression: exp.Expr, *args: t.Any, **kwargs: t.Any) -> str: ...


def preprocess(
    transforms: list[t.Callable[[exp.Expr], exp.Expr]],
    generator: t.Callable[[Generator, exp.Expr], str] | None = None,
) -> t.Callable[[Generator, exp.Expr], str]:
    """
    Creates a new transform by chaining a sequence of transformations and converts the resulting
    expression to SQL, using either the "_sql" method corresponding to the resulting expression,
    or the appropriate `Generator.TRANSFORMS` function (when applicable -- see below).

    Args:
        transforms: sequence of transform functions. These will be called in order.

    Returns:
        Function that can be used as a generator transform.
    """

    def _to_sql(self: Generator, expression: exp.Expr) -> str:
        expression_type = type(expression)

        for transform in transforms:
            try:
                expression = transform(expression)
            except UnsupportedError as unsupported_error:
                self.unsupported(str(unsupported_error))

        if generator:
            return generator(self, expression)

        _sql_handler: SqlHandler | None = getattr(self, expression.key + "_sql", None)
        if _sql_handler:
            return _sql_handler(expression)

        transforms_handler = self.TRANSFORMS.get(type(expression))
        if transforms_handler:
            if expression_type is type(expression):
                if isinstance(expression, exp.Func):
                    return self.function_fallback_sql(expression)

                # Ensures we don't enter an infinite loop. This can happen when the original expression
                # has the same type as the final expression and there's no _sql method available for it,
                # because then it'd re-enter _to_sql.
                raise ValueError(
                    f"Expr type {expression.__class__.__name__} requires a _sql method in order to be transformed."
                )

            return transforms_handler(self, expression)

        raise ValueError(f"Unsupported expression type {expression.__class__.__name__}.")

    return _to_sql


def _extract_interval_step_int(step: exp.Interval) -> int | None:
    this = step.this
    if isinstance(this, exp.Neg) and isinstance(this.this, exp.Literal):
        raw = f"-{this.this.name}"
    elif isinstance(this, exp.Literal):
        raw = this.name
    else:
        return None
    try:
        return int(raw.strip())
    except ValueError:
        return None


def _try_parse_iso_date(expr: exp.Expr) -> datetime.date | None:
    node = expr.unnest()
    if isinstance(node, (exp.Cast, exp.TryCast)):
        if not node.is_type(exp.DType.DATE):
            return None
        node = node.this.unnest() if node.this else node
    elif isinstance(node, (exp.DateStrToDate, exp.TsOrDsToDate)):
        node = node.this.unnest() if node.this else node
    if isinstance(node, exp.Literal) and node.is_string:
        try:
            return datetime.date.fromisoformat(node.name)
        except ValueError:
            return None
    return None


def unnest_generate_date_array_using_recursive_cte(expression: exp.Expr) -> exp.Expr:
    if not isinstance(expression, (exp.Select, exp.SetOperation)):
        return expression

    from sqlglot.optimizer.scope import find_all_in_scope

    def _is_eligible(unnest: exp.Unnest) -> bool:
        if (
            not isinstance(unnest.parent, (exp.From, exp.Join))
            or len(unnest.expressions) != 1
            or not isinstance(unnest.expressions[0], exp.GenerateDateArray)
        ):
            return False
        gda = unnest.expressions[0]
        return bool(
            gda.args.get("start")
            and gda.args.get("end")
            and isinstance(gda.args.get("step"), exp.Interval)
        )

    if not any(_is_eligible(u) for u in expression.find_all(exp.Unnest)):
        return expression

    expression = expression.copy()
    with_expression: exp.With | None = expression.args.get("with_")
    existing_ctes: list[exp.CTE] = list(with_expression.expressions) if with_expression else []
    existing_cte_names_lower: set[str] = {cte.alias.lower() for cte in existing_ctes if cte.alias}
    taken_ctes_lower: set[str] = {
        cte.alias.lower() for cte in expression.find_all(exp.CTE) if cte.alias
    }
    nested_cte_names_lower: set[str] = taken_ctes_lower - existing_cte_names_lower

    count = 0
    ctes_before_existing: list[exp.Expr] = []
    ctes_after_existing: list[exp.Expr] = []
    ctes_before_specific: dict[int, list[exp.Expr]] = {}

    for unnest in list(expression.find_all(exp.Unnest)):
        if not _is_eligible(unnest):
            continue

        generate_date_array = unnest.expressions[0]
        start: exp.Expr = generate_date_array.args["start"]
        end: exp.Expr = generate_date_array.args["end"]
        step: exp.Interval = generate_date_array.args["step"]

        step_val = _extract_interval_step_int(step)
        if step_val is None:
            raise UnsupportedError(
                "Cannot transpile GENERATE_DATE_ARRAY with non-literal step using a recursive CTE"
            )
        if step_val == 0:
            raise UnsupportedError(
                "Cannot transpile GENERATE_DATE_ARRAY with step 0 using a recursive CTE"
            )

        if any(find_all_in_scope(start, exp.Column)) or any(find_all_in_scope(end, exp.Column)):
            raise UnsupportedError(
                "Cannot transpile correlated GENERATE_DATE_ARRAY using a recursive CTE"
            )

        alias: exp.TableAlias | None = unnest.args.get("alias")
        if isinstance(alias, exp.TableAlias) and alias.columns:
            column_ident = alias.columns[0].copy()
            subquery_alias: str | exp.Identifier | None = None
        elif isinstance(alias, exp.TableAlias) and alias.this:
            column_ident = alias.this.copy()
            subquery_alias = alias.this.copy()
        else:
            column_ident = exp.to_identifier("date_value")
            subquery_alias = None

        while True:
            cte_name = "_generated_dates" + (f"_{count}" if count else "")
            count += 1
            if cte_name.lower() not in taken_ctes_lower:
                taken_ctes_lower.add(cte_name.lower())
                break

        start_cast = exp.cast(start.copy(), "date")
        end_cast = exp.cast(end.copy(), "date")
        step_unit = step.args.get("unit")
        date_add = exp.func(
            "date_add",
            exp.column(column_ident.copy()),
            exp.Literal.number(step_val),
            step_unit.copy() if isinstance(step_unit, exp.Expr) else step_unit,
        )
        cast_date_add = exp.cast(date_add, "date")

        start_date = _try_parse_iso_date(start)
        end_date = _try_parse_iso_date(end)
        known_non_empty_positive = (
            step_val > 0
            and start_date is not None
            and end_date is not None
            and start_date <= end_date
        )

        base_query = exp.select(start_cast.as_(column_ident.copy()))
        if not known_non_empty_positive:
            anchor_cond = (
                start_cast.copy() <= end_cast.copy()
                if step_val > 0
                else start_cast.copy() >= end_cast.copy()
            )
            base_query = base_query.where(anchor_cond, copy=False)

        rec_cond = (
            cast_date_add.copy() <= end_cast if step_val > 0 else cast_date_add.copy() >= end_cast
        )
        recursive_query = exp.select(cast_date_add).from_(cte_name).where(rec_cond, copy=False)
        cte_query = base_query.union(recursive_query, distinct=False)

        # Walk up to find the top-level CTE in `existing_ctes` enclosing this UNNEST (if any),
        # rather than stopping at an inner nested WITH's CTE.
        enclosing_top_cte_idx: int | None = None
        anc: exp.Expr | None = unnest.parent
        while anc is not None and anc is not expression:
            if isinstance(anc, exp.CTE) and anc in existing_ctes:
                enclosing_top_cte_idx = existing_ctes.index(anc)
                break
            anc = anc.parent

        referenced_tables = {
            tbl.name.lower()
            for bound in (start, end)
            for tbl in bound.find_all(exp.Table)
            if tbl.name
        }
        if referenced_tables & nested_cte_names_lower:
            raise UnsupportedError(
                "Cannot transpile GENERATE_DATE_ARRAY referencing a nested CTE using a top-level recursive CTE"
            )

        generate_dates_query = exp.select(exp.column(column_ident.copy())).from_(cte_name)
        unnest.replace(generate_dates_query.subquery(subquery_alias or cte_name))

        new_cte = exp.alias_(exp.CTE(this=cte_query), cte_name, table=[column_ident.copy()])
        if enclosing_top_cte_idx is not None:
            if referenced_tables & existing_cte_names_lower:
                ctes_before_specific.setdefault(enclosing_top_cte_idx, []).append(new_cte)
            else:
                ctes_before_existing.append(new_cte)
        else:
            ctes_after_existing.append(new_cte)

    if ctes_before_existing or ctes_after_existing or ctes_before_specific:
        with_expr: exp.With = with_expression or exp.With()
        with_expr.set("recursive", True)
        ordered_ctes: list[exp.Expr] = list(ctes_before_existing)
        for idx, existing_cte in enumerate(existing_ctes):
            if idx in ctes_before_specific:
                ordered_ctes.extend(ctes_before_specific[idx])
            ordered_ctes.append(existing_cte)
        ordered_ctes.extend(ctes_after_existing)
        with_expr.set("expressions", ordered_ctes)
        expression.set("with_", with_expr)

    return expression


def unnest_generate_series(expression: exp.Expr) -> exp.Expr:
    """Unnests GENERATE_SERIES or SEQUENCE table references."""
    this = expression.this
    if isinstance(expression, exp.Table) and isinstance(this, exp.GenerateSeries):
        unnest = exp.Unnest(expressions=[this.copy()])
        table_alias = expression.args.get("alias")
        if isinstance(table_alias, exp.TableAlias):
            if table_alias.columns:
                unnest.set("alias", table_alias.copy())
                return unnest
            if table_alias.this:
                return exp.alias_(unnest, alias="_u", table=[table_alias.this.copy()], copy=False)
        elif expression.alias:
            return exp.alias_(unnest, alias="_u", table=[expression.alias], copy=False)

        return unnest

    return expression


def _resolve_select_ordinal(expr: exp.Expr, selects: list[exp.Expr]) -> exp.Expr | None:
    if isinstance(expr, exp.Literal) and expr.is_int:
        pos = int(expr.to_py())
        if 1 <= pos <= len(selects) and not any(s.is_star for s in selects[:pos]):
            return selects[pos - 1].unalias().copy()
    return None


def _expand_select_aliases(
    expr: exp.Expr,
    select: exp.Select,
    expression_by_alias: dict[str, exp.Expr] | None = None,
) -> exp.Expr:
    from sqlglot.optimizer.scope import find_all_in_scope

    if expression_by_alias is None:
        expression_by_alias = {s.alias: s.this for s in select.selects if isinstance(s, exp.Alias)}
    if not expression_by_alias:
        return expr
    for col in list(find_all_in_scope(expr, exp.Column)):
        if not col.table and (aliased := expression_by_alias.get(col.name)):
            replacement: exp.Expr = aliased.copy()
            if isinstance(replacement, exp.Binary) and isinstance(
                col.parent, (exp.Binary, exp.Unary)
            ):
                replacement = exp.paren(replacement, copy=False)
            if col is expr:
                return replacement
            col.replace(replacement)
    return expr


def _find_unique_name_ci(taken: set[str], taken_lower: set[str], base: str) -> str:
    candidate = base
    i = 2
    while candidate in taken or candidate.lower() in taken_lower:
        candidate = f"{base}_{i}"
        i += 1
    taken.add(candidate)
    taken_lower.add(candidate.lower())
    return candidate


def _duplicate_output_names_lower(selects: list[exp.Expr]) -> set[str]:
    seen: set[str] = set()
    dups: set[str] = set()
    for select in selects:
        if select.is_star:
            continue
        name = select.output_name
        if name:
            lower = name.lower()
            if lower in seen:
                dups.add(lower)
            else:
                seen.add(lower)
    return dups


def _retarget_outer_order(
    order: exp.Order,
    inner: exp.Select,
    taken_names: set[str],
    allow_inner_project: bool = True,
    duplicate_outer_aliases_lower: set[str] | None = None,
    subquery_alias: str = "_t",
) -> exp.Order:
    from sqlglot.optimizer.scope import find_all_in_scope

    dup_lower = duplicate_outer_aliases_lower or set()

    def _outer_col(name: str, quoted: bool | None = None) -> exp.Column:
        table = subquery_alias if name.lower() in dup_lower else None
        return exp.column(name, table=table, quoted=quoted)

    projected_names = set(inner.named_selects)
    projected_by_expr: dict[exp.Expr, tuple[str, bool | None]] = {}
    unqualified_col_selects: set[str] = set()
    ambiguous_exprs: set[exp.Expr] = set()
    for select in inner.selects:
        name = select.alias_or_name
        if not name:
            continue
        unaliased = select.unalias()
        ident = select.args.get("alias") or select.this
        quoted = ident.args.get("quoted") if isinstance(ident, exp.Identifier) else None
        if isinstance(unaliased, exp.Column) and not unaliased.table and unaliased.name == name:
            unqualified_col_selects.add(name)
        if unaliased in projected_by_expr:
            ambiguous_exprs.add(unaliased)
        else:
            projected_by_expr[unaliased] = (name, quoted)
    for dup in ambiguous_exprs:
        projected_by_expr.pop(dup, None)

    has_joins = bool(inner.args.get("joins"))
    synth_taken = set(taken_names)
    synth_taken_lower = {name.lower() for name in synth_taken}
    for col in find_all_in_scope(order, exp.Column):
        if not col.table and col.name:
            synth_taken.add(col.name)
            synth_taken_lower.add(col.name.lower())

    def _new_order_alias() -> str:
        alias = _find_unique_name_ci(synth_taken, synth_taken_lower, "_o")
        taken_names.add(alias)
        return alias

    for ordered in order.expressions:
        if not isinstance(ordered, exp.Ordered):
            continue
        expr = ordered.this
        if expr is None or expr.is_int:
            continue

        if isinstance(expr, exp.Column) and not expr.table and expr.name in projected_names:
            continue

        matched = projected_by_expr.get(expr)
        if matched is not None:
            alias_name, quoted = matched
            ordered.set("this", _outer_col(alias_name, quoted=quoted))
            continue

        if isinstance(expr, exp.Column):
            quoted = expr.this.args.get("quoted") if isinstance(expr.this, exp.Identifier) else None
            if expr.table and not has_joins and expr.name in unqualified_col_selects:
                ordered.set("this", _outer_col(expr.name, quoted=quoted))
                continue
            if inner.is_star:
                if not expr.table:
                    continue
                if not has_joins:
                    ordered.set("this", _outer_col(expr.name, quoted=quoted))
                    continue
                if allow_inner_project:
                    alias = _new_order_alias()
                    inner.select(exp.alias_(expr.copy(), alias), copy=False)
                    ordered.set("this", _outer_col(alias))
                continue
            if allow_inner_project:
                if expr.name not in taken_names:
                    inner.select(expr.copy(), copy=False)
                    taken_names.add(expr.name)
                    synth_taken.add(expr.name)
                    synth_taken_lower.add(expr.name.lower())
                    projected_names.add(expr.name)
                    if expr.table or expr.name.lower() in dup_lower:
                        ordered.set("this", _outer_col(expr.name, quoted=quoted))
                else:
                    alias = _new_order_alias()
                    inner.select(exp.alias_(expr.copy(), alias), copy=False)
                    ordered.set("this", _outer_col(alias))
            continue

        if not expr.find(exp.Window, exp.AggFunc, exp.Query):
            cols = list(find_all_in_scope(expr, exp.Column))
            retargets: list[tuple[exp.Column, exp.Column]] = []
            all_projected = True
            for c in cols:
                if not c.table and c.name in projected_names:
                    continue
                col_match = projected_by_expr.get(c)
                if col_match is not None:
                    alias_name, quoted = col_match
                    retargets.append((c, _outer_col(alias_name, quoted=quoted)))
                elif (
                    c.table
                    and not has_joins
                    and (c.name in unqualified_col_selects or inner.is_star)
                ):
                    quoted = (
                        c.this.args.get("quoted") if isinstance(c.this, exp.Identifier) else None
                    )
                    retargets.append((c, _outer_col(c.name, quoted=quoted)))
                else:
                    all_projected = False
                    break
            if all_projected:
                for old_col, new_col in retargets:
                    old_col.replace(new_col)
                continue

        if allow_inner_project:
            alias = _new_order_alias()
            inner.select(exp.alias_(_expand_select_aliases(expr.copy(), inner), alias), copy=False)
            ordered.set("this", _outer_col(alias))

    return order


def eliminate_distinct_on(expression: exp.Expr) -> exp.Expr:
    """
    Convert SELECT DISTINCT ON statements to a subquery with a window function.

    This is useful for dialects that don't support SELECT DISTINCT ON but support window functions.

    Args:
        expression: the expression that will be transformed.

    Returns:
        The transformed expression.
    """
    distinct = expression.args.get("distinct") if isinstance(expression, exp.Select) else None
    distinct_on = distinct.args.get("on") if distinct else None
    if (
        isinstance(expression, exp.Select)
        and isinstance(distinct_on, exp.Tuple)
        and distinct_on.expressions
    ):
        qualify = expression.args.get("qualify")
        if qualify and qualify.this:
            expression = eliminate_qualify(expression)
            if not isinstance(expression, exp.Select):
                return expression
        else:
            expression = expression.copy()

        from sqlglot.optimizer.scope import find_all_in_scope

        orig_selects = list(expression.selects)
        distinct_cols = expression.args["distinct"].pop().args["on"].expressions
        order: exp.Order | None = expression.args.get("order")

        # Reserve unqualified columns referenced in DISTINCT ON / ORDER BY so synthetic
        # `_row_number` / `_col` aliases never shadow table columns in outer ORDER BY.
        clause_col_names: set[str] = set()
        for clause in (*distinct_cols, *(order.expressions if order else ())):
            for col in find_all_in_scope(clause, exp.Column):
                if not col.table and col.name:
                    clause_col_names.add(col.name)

        existing_names = set(expression.named_selects) | clause_col_names
        existing_lower = {name.lower() for name in existing_names}
        row_number_window_alias = _find_unique_name_ci(
            existing_names, existing_lower, "_row_number"
        )

        resolved_distinct_cols: list[exp.Expr] = []
        for col in distinct_cols:
            ordinal_expr = _resolve_select_ordinal(col, orig_selects)
            if ordinal_expr is not None:
                resolved_distinct_cols.append(ordinal_expr)
            else:
                resolved_distinct_cols.append(_expand_select_aliases(col.copy(), expression))

        window = exp.Window(this=exp.RowNumber(), partition_by=resolved_distinct_cols)

        outer_order: exp.Order | None = order.copy() if order else None
        if order:
            window_order = order.pop()
            for ordered in window_order.expressions:
                if isinstance(ordered, exp.Ordered) and ordered.this is not None:
                    ordinal_expr = _resolve_select_ordinal(ordered.this, orig_selects)
                    if ordinal_expr is not None:
                        ordered.set("this", ordinal_expr)
                    else:
                        ordered.set("this", _expand_select_aliases(ordered.this, expression))
            window.set("order", window_order)
        else:
            window.set("order", exp.Order(expressions=[c.copy() for c in resolved_distinct_cols]))

        limit = expression.args.get("limit")
        offset = expression.args.get("offset")
        with_ = expression.args.get("with_")

        expression.select(exp.alias_(window, row_number_window_alias), copy=False)

        # We add aliases to the projections so that we can safely reference them in the outer query
        new_selects: list[exp.Expr] = []
        has_star = False
        taken_names = {row_number_window_alias}
        taken_lower = {row_number_window_alias.lower()}
        synth_reserved = set(taken_names) | clause_col_names
        synth_reserved_lower = {name.lower() for name in synth_reserved}
        for select in expression.selects[:-1]:
            if select.is_star:
                has_star = True
                continue

            if isinstance(select, exp.Alias):
                orig_alias = select.args.get("alias")
                out_name = select.output_name
                if not orig_alias or out_name in taken_names or out_name.lower() in taken_lower:
                    unique_alias = _find_unique_name_ci(
                        synth_reserved, synth_reserved_lower, out_name or "_col"
                    )
                    taken_names.add(unique_alias)
                    taken_lower.add(unique_alias.lower())
                    select.set("alias", exp.to_identifier(unique_alias))
                    if orig_alias:
                        new_selects.append(exp.alias_(exp.column(unique_alias), orig_alias.copy()))
                    else:
                        new_selects.append(exp.column(unique_alias))
                    continue
                taken_names.add(out_name)
                taken_lower.add(out_name.lower())
                synth_reserved.add(out_name)
                synth_reserved_lower.add(out_name.lower())
                new_selects.append(orig_alias.copy())
            else:
                if isinstance(select, exp.Column) and select.output_name:
                    alias = _find_unique_name_ci(taken_names, taken_lower, select.output_name)
                    synth_reserved.add(alias)
                    synth_reserved_lower.add(alias.lower())
                else:
                    alias = _find_unique_name_ci(synth_reserved, synth_reserved_lower, "_col")
                    taken_names.add(alias)
                    taken_lower.add(alias.lower())
                quoted: bool | None = (
                    select.this.args.get("quoted") if isinstance(select, exp.Column) else None
                )
                select = select.replace(exp.alias_(select, alias, quoted=quoted))
                new_selects.append(select.args["alias"].copy())

        if has_star:
            new_selects = [exp.Star()]

        dup_outer_lower = _duplicate_output_names_lower(new_selects)
        outer = (
            exp.select(*new_selects, copy=False)
            .from_(expression.subquery("_t", copy=False), copy=False)
            .where(exp.column(row_number_window_alias).eq(1), copy=False)
        )
        if with_:
            outer.set("with_", with_.pop())
        if limit or offset:
            if outer_order:
                outer.set(
                    "order",
                    _retarget_outer_order(
                        outer_order,
                        expression,
                        taken_names,
                        duplicate_outer_aliases_lower=dup_outer_lower,
                    ),
                )
            if limit:
                outer.set("limit", limit.pop())
            if offset:
                outer.set("offset", offset.pop())
        return outer

    return expression


def eliminate_qualify(expression: exp.Expr) -> exp.Expr:
    """
    Convert SELECT statements that contain the QUALIFY clause into subqueries, filtered equivalently.

    The idea behind this transformation can be seen in Snowflake's documentation for QUALIFY:
    https://docs.snowflake.com/en/sql-reference/constructs/qualify

    Some dialects don't support window functions in the WHERE clause, so we need to include them as
    projections in the subquery, in order to refer to them in the outer filter using aliases. Also,
    if a column is referenced in the QUALIFY clause but is not selected, we need to include it too,
    otherwise we won't be able to refer to it in the outer query's WHERE clause. Finally, if a
    newly aliased projection is referenced in the QUALIFY clause, it will be replaced by the
    corresponding expression to avoid creating invalid column references.
    """
    qualify = expression.args.get("qualify") if isinstance(expression, exp.Select) else None
    if isinstance(expression, exp.Select) and qualify and qualify.this:
        from sqlglot.optimizer.scope import find_all_in_scope

        parent = expression.parent
        if isinstance(parent, exp.Insert) and isinstance(parent.parent, exp.MultitableInserts):
            # A FROM-first multi-table INSERT branch shares its parent's FROM, so it can't be wrapped
            raise UnsupportedError(
                "QUALIFY is not supported in a FROM-first multi-table INSERT branch"
            )

        expression = expression.copy()

        distinct = expression.args.get("distinct")
        distinct_on = distinct.args.get("on") if distinct else None
        order = expression.args.get("order")
        limit = expression.args.get("limit")
        offset = expression.args.get("offset")
        with_ = expression.args.get("with_")
        qualify_filters: exp.Expr = expression.args["qualify"].pop().this

        taken: set[str] = {
            s.alias_or_name
            for s in expression.selects
            if isinstance(s, (exp.Alias, exp.Column)) and not s.is_star and s.alias_or_name
        }
        seen_names: set[str] = set()
        seen_lower: set[str] = set()
        taken_lower: set[str] = {name.lower() for name in taken}

        # Reserve unqualified column names from QUALIFY / ORDER BY / DISTINCT ON before assigning
        # synthetic aliases (`_c`, `_w`, `_a`, `_q`, `_d`, `_o`) so they never shadow table cols.
        synth_reserved = set(taken)
        synth_reserved_lower = set(taken_lower)
        for clause in (
            qualify_filters,
            order,
            distinct_on if isinstance(distinct_on, exp.Tuple) else None,
        ):
            if clause is not None:
                for col in find_all_in_scope(clause, exp.Column):
                    if not col.table and col.name:
                        synth_reserved.add(col.name)
                        synth_reserved_lower.add(col.name.lower())

        outer_select_exprs: list[exp.Expr] = []
        has_star = False
        for select in list(expression.selects):
            if select.is_star:
                has_star = True
                continue

            if isinstance(select, (exp.Alias, exp.Column)):
                orig_name = select.alias_or_name
                identifier = select.args.get("alias") or select.this
                quoted = (
                    identifier.args.get("quoted")
                    if isinstance(identifier, exp.Identifier)
                    else None
                )
                if (
                    orig_name
                    and orig_name not in seen_names
                    and orig_name.lower() not in seen_lower
                ):
                    seen_names.add(orig_name)
                    seen_lower.add(orig_name.lower())
                    outer_select_exprs.append(exp.column(orig_name, quoted=quoted))
                else:
                    unique_alias = _find_unique_name_ci(
                        synth_reserved, synth_reserved_lower, orig_name or "_c"
                    )
                    taken.add(unique_alias)
                    taken_lower.add(unique_alias.lower())
                    seen_names.add(unique_alias)
                    seen_lower.add(unique_alias.lower())
                    if isinstance(select, exp.Alias):
                        orig_alias = select.args.get("alias")
                        select.set("alias", exp.to_identifier(unique_alias))
                        if orig_alias:
                            outer_select_exprs.append(
                                exp.alias_(exp.column(unique_alias), orig_alias.copy())
                            )
                        else:
                            outer_select_exprs.append(exp.column(unique_alias))
                    else:
                        select.replace(exp.alias_(select, unique_alias))
                        if orig_name:
                            outer_select_exprs.append(
                                exp.alias_(
                                    exp.column(unique_alias),
                                    exp.to_identifier(orig_name, quoted=quoted),
                                )
                            )
                        else:
                            outer_select_exprs.append(exp.column(unique_alias))
            else:
                alias = _find_unique_name_ci(synth_reserved, synth_reserved_lower, "_c")
                taken.add(alias)
                taken_lower.add(alias.lower())
                seen_names.add(alias)
                seen_lower.add(alias.lower())
                select.replace(exp.alias_(select, alias))
                outer_select_exprs.append(exp.column(alias))

        if has_star:
            outer_select_exprs = [exp.Star()]

        dup_outer_lower = _duplicate_output_names_lower(outer_select_exprs)
        outer_selects = exp.select(*outer_select_exprs, copy=False)

        orig_alias_map: dict[str, exp.Expr] = {
            s.alias: s.this for s in expression.selects if isinstance(s, exp.Alias) and s.alias
        }

        projected_names: set[str] = set(seen_names)
        projected_by_expr: dict[exp.Expr, tuple[str, bool | None]] = {}
        unqualified_col_selects: set[str] = set()
        ambiguous_exprs: set[exp.Expr] = set()
        for select in expression.selects:
            if select.is_star:
                continue
            name = select.alias_or_name
            if not name:
                continue
            unaliased = select.unalias()
            ident = select.args.get("alias") or select.this
            quoted = ident.args.get("quoted") if isinstance(ident, exp.Identifier) else None
            if isinstance(unaliased, exp.Column) and not unaliased.table and unaliased.name == name:
                unqualified_col_selects.add(name)
            if unaliased in projected_by_expr:
                ambiguous_exprs.add(unaliased)
            else:
                projected_by_expr[unaliased] = (name, quoted)
        for dup in ambiguous_exprs:
            projected_by_expr.pop(dup, None)

        has_joins = bool(expression.args.get("joins"))

        def _project_expr(expr_to_project: exp.Expr, prefix: str) -> exp.Column:
            alias = _find_unique_name_ci(synth_reserved, synth_reserved_lower, prefix)
            taken.add(alias)
            taken_lower.add(alias.lower())
            expression.select(exp.alias_(expr_to_project, alias), copy=False)
            projected_names.add(alias)
            return exp.column(alias)

        # 1. Project top-level window functions in QUALIFY into the inner subquery
        for window in [
            w
            for w in find_all_in_scope(qualify_filters, exp.Window)
            if not w.find_ancestor(exp.Window)
        ]:
            expanded_window = _expand_select_aliases(window.copy(), expression, orig_alias_map)
            col = _project_expr(expanded_window, "_w")
            if window is qualify_filters:
                qualify_filters = col
            else:
                window.replace(col)

        # 2. Project non-window aggregate functions in QUALIFY into the inner subquery
        for agg in [
            a
            for a in find_all_in_scope(qualify_filters, exp.AggFunc)
            if not a.find_ancestor(exp.AggFunc, exp.Window)
        ]:
            matched = projected_by_expr.get(agg)
            if matched is not None:
                alias_name, quoted = matched
                col = exp.column(alias_name, quoted=quoted)
            else:
                expanded_agg = _expand_select_aliases(agg.copy(), expression, orig_alias_map)
                col = _project_expr(expanded_agg, "_a")
            if agg is qualify_filters:
                qualify_filters = col
            else:
                agg.replace(col)

        # 3. Project/retarget columns remaining in QUALIFY outside child scopes
        for col in list(find_all_in_scope(qualify_filters, exp.Column)):
            if not col.table:
                if col.name in projected_names or expression.is_star:
                    continue
                expression.select(col.copy(), copy=False)
                taken.add(col.name)
                taken_lower.add(col.name.lower())
                synth_reserved.add(col.name)
                synth_reserved_lower.add(col.name.lower())
                projected_names.add(col.name)
                continue

            matched = projected_by_expr.get(col)
            if matched is not None:
                alias_name, quoted = matched
                replacement = exp.column(alias_name, quoted=quoted)
            elif not has_joins and (col.name in unqualified_col_selects or expression.is_star):
                quoted = (
                    col.this.args.get("quoted") if isinstance(col.this, exp.Identifier) else None
                )
                replacement = exp.column(col.name, quoted=quoted)
            elif (
                not expression.is_star
                and col.name not in taken
                and col.name.lower() not in taken_lower
            ):
                quoted = (
                    col.this.args.get("quoted") if isinstance(col.this, exp.Identifier) else None
                )
                expression.select(col.copy(), copy=False)
                taken.add(col.name)
                taken_lower.add(col.name.lower())
                synth_reserved.add(col.name)
                synth_reserved_lower.add(col.name.lower())
                projected_names.add(col.name)
                projected_by_expr[col.copy()] = (col.name, quoted)
                replacement = exp.column(col.name, quoted=quoted)
            else:
                col_copy = col.copy()
                replacement = _project_expr(col_copy, "_q")
                projected_by_expr[col_copy] = (replacement.name, None)

            if col is qualify_filters:
                qualify_filters = replacement
            else:
                col.replace(replacement)

        def _outer_col_q(name: str, quoted: bool | None = None) -> exp.Column:
            table = "_t" if name.lower() in dup_outer_lower else None
            return exp.column(name, table=table, quoted=quoted)

        if isinstance(distinct_on, exp.Tuple):
            for on_expr in list(distinct_on.expressions):
                if on_expr.is_int:
                    continue
                if (
                    isinstance(on_expr, exp.Column)
                    and not on_expr.table
                    and (on_expr.name in projected_names or expression.is_star)
                ):
                    continue
                matched = projected_by_expr.get(on_expr)
                if matched is not None:
                    alias_name, quoted = matched
                    on_expr.replace(_outer_col_q(alias_name, quoted=quoted))
                elif isinstance(on_expr, exp.Column):
                    quoted = (
                        on_expr.this.args.get("quoted")
                        if isinstance(on_expr.this, exp.Identifier)
                        else None
                    )
                    if (
                        on_expr.table
                        and not has_joins
                        and (on_expr.name in unqualified_col_selects or expression.is_star)
                    ):
                        on_expr.replace(_outer_col_q(on_expr.name, quoted=quoted))
                    elif (
                        not expression.is_star
                        and on_expr.name not in taken
                        and on_expr.name.lower() not in taken_lower
                    ):
                        expression.select(on_expr.copy(), copy=False)
                        taken.add(on_expr.name)
                        taken_lower.add(on_expr.name.lower())
                        synth_reserved.add(on_expr.name)
                        synth_reserved_lower.add(on_expr.name.lower())
                        projected_names.add(on_expr.name)
                        projected_by_expr[on_expr.copy()] = (on_expr.name, quoted)
                        if on_expr.table or on_expr.name.lower() in dup_outer_lower:
                            on_expr.replace(_outer_col_q(on_expr.name, quoted=quoted))
                    else:
                        on_copy = on_expr.copy()
                        replacement = _project_expr(on_copy, "_d")
                        projected_by_expr[on_copy] = (replacement.name, None)
                        on_expr.replace(_outer_col_q(replacement.name))
                elif not (
                    not on_expr.find(exp.Window, exp.AggFunc, exp.Query)
                    and all(
                        not c.table and (c.name in projected_names or expression.is_star)
                        for c in find_all_in_scope(on_expr, exp.Column)
                    )
                ):
                    expanded_on = _expand_select_aliases(on_expr.copy(), expression, orig_alias_map)
                    replacement = _project_expr(expanded_on, "_d")
                    projected_by_expr[on_expr.copy()] = (replacement.name, None)
                    on_expr.replace(_outer_col_q(replacement.name))

        if distinct:
            outer_selects.set("distinct", distinct.pop())
        if order:
            outer_selects.set(
                "order",
                _retarget_outer_order(
                    order.pop(),
                    expression,
                    taken,
                    allow_inner_project=not bool(distinct) or isinstance(distinct_on, exp.Tuple),
                    duplicate_outer_aliases_lower=dup_outer_lower,
                ),
            )
        if limit:
            outer_selects.set("limit", limit.pop())
        if offset:
            outer_selects.set("offset", offset.pop())
        if with_:
            outer_selects.set("with_", with_.pop())

        return outer_selects.from_(expression.subquery(alias="_t", copy=False), copy=False).where(
            qualify_filters, copy=False
        )

    return expression


def remove_precision_parameterized_types(expression: exp.Expr) -> exp.Expr:
    """
    Some dialects only allow the precision for parameterized types to be defined in the DDL and not in
    other expressions. This transforms removes the precision from parameterized types in expressions.
    """
    for node in expression.find_all(exp.DataType):
        node.set(
            "expressions", [e for e in node.expressions if not isinstance(e, exp.DataTypeParam)]
        )

    return expression


def unnest_with_offset(
    expression: exp.Unnest,
    *,
    require_alias: bool = False,
    input_columns: tuple[str, str] | None = None,
) -> exp.Subquery | None:
    """Expose zero-based offsets from UNNEST WITH ORDINALITY."""
    offset = expression.args.get("offset")
    alias = expression.args.get("alias")
    valid_alias = (
        alias is None
        or (isinstance(alias, exp.TableAlias) and len(alias.columns) == 1)
        or (isinstance(alias, exp.TableAlias) and not alias.columns and bool(alias.this))
    )
    if (
        expression.args.get("offset_base") == 0
        and isinstance(offset, exp.Identifier)
        and valid_alias
        and len(expression.expressions) == 1
        and not expression.args.get("explode_array")
    ):
        unnest: exp.Expr = exp.Unnest(
            expressions=[e.copy() for e in expression.expressions], offset=True
        )
        if input_columns:
            unnest = unnest.as_("_u", table=input_columns, copy=False)
        value_name, ordinality_name = input_columns or ("unnest", "ordinality")
        if isinstance(alias, exp.TableAlias) and len(alias.columns) == 1:
            value: exp.Expr = exp.column(value_name).as_(alias.columns[0].copy())
            value.add_comments(alias.comments)
            table_alias: exp.Expr | str | None = alias.this or (
                alias.columns[0] if require_alias else None
            )
        elif isinstance(alias, exp.TableAlias) and alias.this:
            value = exp.column(value_name).as_(alias.this.copy())
            value.add_comments(alias.comments)
            table_alias = alias.this if require_alias else None
        else:
            value = exp.column(value_name)
            table_alias = "_u" if require_alias else None
        query = exp.select(value, (exp.column(ordinality_name) - 1).as_(offset.copy())).from_(
            unnest, copy=False
        )
        if isinstance(table_alias, exp.Expr):
            table_alias = table_alias.copy()
        return query.subquery(table_alias, copy=False)

    return None


def unqualify_unnest(expression: exp.Expr) -> exp.Expr:
    """Remove references to unnest table aliases, added by the optimizer's qualify_columns step."""
    from sqlglot.optimizer.scope import find_all_in_scope

    if isinstance(expression, exp.Select):
        unnest_aliases = {
            unnest.alias
            for unnest in find_all_in_scope(expression, exp.Unnest)
            if unnest.alias and isinstance(unnest.parent, (exp.From, exp.Join))
        }
        if unnest_aliases:
            for column in find_all_in_scope(expression, exp.Column, include_udtfs=True):
                if column.parts:
                    leftmost_part = column.parts[0]
                    if leftmost_part.arg_key != "this" and leftmost_part.this in unnest_aliases:
                        leftmost_part.pop()

    return expression


def unnest_to_explode(
    expression: exp.Expr,
    unnest_using_arrays_zip: bool = True,
) -> exp.Expr:
    """Convert cross join unnest into lateral view explode."""

    def _unnest_zip_expr(unnest_exprs: list[exp.Expr], has_multi_expr: bool) -> exp.Expr:
        if has_multi_expr:
            if not unnest_using_arrays_zip:
                raise UnsupportedError("Cannot transpile UNNEST with multiple input arrays")

            # Use INLINE(ARRAYS_ZIP(...)) for multiple expressions
            return exp.Anonymous(this="ARRAYS_ZIP", expressions=[e.copy() for e in unnest_exprs])
        return unnest_exprs[0].copy()

    def _udtf_type(u: exp.Unnest, has_multi_expr: bool) -> type[exp.Func]:
        if u.args.get("offset"):
            if has_multi_expr:
                raise UnsupportedError(
                    "Cannot transpile multi-expression UNNEST WITH ORDINALITY to POSEXPLODE"
                )
            return exp.Posexplode
        return exp.Inline if has_multi_expr else exp.Explode

    if isinstance(expression, exp.Select):
        from_ = expression.args.get("from_")
        joins_orig: list[exp.Join] = expression.args.get("joins") or []
        has_unnest = (from_ and isinstance(from_.this, exp.Unnest)) or any(
            isinstance(
                j.this.this if isinstance(j.this, exp.Lateral) else j.this,
                exp.Unnest,
            )
            for j in joins_orig
        )
        if not has_unnest:
            return expression

        expression = expression.copy()
        from_ = expression.args.get("from_")
        from_replacement: tuple[exp.Unnest, exp.Table] | None = None

        if from_ and isinstance(from_.this, exp.Unnest):
            unnest: exp.Unnest = from_.this
            exprs: list[exp.Expr] = unnest.expressions
            if not exprs:
                raise UnsupportedError("Cannot transpile empty UNNEST to EXPLODE")

            has_multi_expr = len(exprs) > 1
            udtf_cls = _udtf_type(unnest, has_multi_expr)
            this = _unnest_zip_expr(exprs, has_multi_expr)

            alias: exp.TableAlias | None = unnest.args.get("alias")
            columns: list[exp.Identifier] = [c.copy() for c in alias.columns] if alias else []
            offset: exp.Expr | None = unnest.args.get("offset")
            if offset:
                columns.insert(
                    0,
                    offset.copy()
                    if isinstance(offset, exp.Identifier)
                    else exp.to_identifier("pos"),
                )

            from_replacement = (
                unnest,
                exp.Table(
                    this=udtf_cls(this=this),
                    alias=exp.TableAlias(
                        this=alias.this.copy() if alias.this else None, columns=columns
                    )
                    if alias
                    else None,
                ),
            )

        joins: list[exp.Join] = expression.args.get("joins") or []
        join_conversions: list[tuple[exp.Join, exp.Lateral]] = []

        for j_idx, join in enumerate(joins):
            join_expr = join.this
            is_lateral = isinstance(join_expr, exp.Lateral)
            unnest = join_expr.this if is_lateral else join_expr

            if isinstance(unnest, exp.Unnest):
                alias = join_expr.args.get("alias") if is_lateral else unnest.args.get("alias")

                if alias is None:
                    raise UnsupportedError(
                        "CROSS JOIN UNNEST to LATERAL VIEW EXPLODE transformation requires an alias"
                    )

                if (
                    join.side in ("RIGHT", "FULL")
                    or join.kind not in ("", "INNER", "OUTER", "CROSS")
                    or join.method
                    or join.args.get("nearest")
                ):
                    raise UnsupportedError(f"Cannot transpile {join.sql()} to LATERAL VIEW EXPLODE")

                on = join.args.get("on")
                on_expr = on.unnest() if on else None
                if join.args.get("using") or (
                    on_expr and not (isinstance(on_expr, exp.Boolean) and on_expr.this)
                ):
                    raise UnsupportedError(
                        "Cannot transpile JOIN UNNEST with an ON/USING condition to LATERAL VIEW EXPLODE"
                    )

                exprs = unnest.expressions
                if not exprs:
                    raise UnsupportedError("Cannot transpile empty UNNEST to LATERAL VIEW EXPLODE")

                has_multi_expr = len(exprs) > 1
                alias_cols: list[exp.Identifier] = [c.copy() for c in alias.columns]

                # Spark LATERAL VIEW EXPLODE requires single alias for array/struct and two for Map type column unlike unnest in trino/presto which can take an arbitrary amount.
                # Refs: https://spark.apache.org/docs/latest/sql-ref-syntax-qry-select-lateral-view.html
                if not alias_cols or (not has_multi_expr and len(alias_cols) > 2):
                    raise UnsupportedError(
                        "CROSS JOIN UNNEST to LATERAL VIEW EXPLODE transformation requires explicit column aliases"
                    )

                udtf_cls = _udtf_type(unnest, has_multi_expr)
                this = _unnest_zip_expr(exprs, has_multi_expr)

                offset = unnest.args.get("offset")
                if offset:
                    alias_cols.insert(
                        0,
                        offset.copy()
                        if isinstance(offset, exp.Identifier)
                        else exp.to_identifier("pos"),
                    )

                # LATERAL VIEW is emitted after all JOINs in Spark/Hive, so reordering an UNNEST
                # past RIGHT/FULL/NATURAL JOIN or any subsequent JOIN referencing its aliases
                # would silently corrupt results or emit unresolved column references.
                unnest_table_lower = alias.this.name.lower() if alias.this else ""
                unnest_cols_lower = {c.name.lower() for c in alias_cols}
                for later_join in joins[j_idx + 1 :]:
                    if later_join.side in ("RIGHT", "FULL") or later_join.method == "NATURAL":
                        raise UnsupportedError(
                            f"Cannot transpile UNNEST followed by {later_join.sql()} to LATERAL VIEW EXPLODE"
                        )
                    later_inner = (
                        later_join.this.this
                        if isinstance(later_join.this, exp.Lateral)
                        else later_join.this
                    )
                    if isinstance(later_inner, exp.Unnest):
                        continue
                    later_using = {c.name.lower() for c in (later_join.args.get("using") or [])}
                    if later_using & unnest_cols_lower:
                        raise UnsupportedError(
                            "Cannot transpile UNNEST referenced by a subsequent JOIN to LATERAL VIEW EXPLODE"
                        )
                    scan_nodes = (
                        (later_join.args.get("on"),)
                        if isinstance(later_join.this, exp.Subquery)
                        else (later_join.args.get("on"), later_join.this)
                    )
                    for scan_node in scan_nodes:
                        if not scan_node:
                            continue
                        for col in scan_node.find_all(exp.Column):
                            if (col.table and col.table.lower() == unnest_table_lower) or (
                                not col.table and col.name.lower() in unnest_cols_lower
                            ):
                                raise UnsupportedError(
                                    "Cannot transpile UNNEST referenced by a subsequent JOIN to LATERAL VIEW EXPLODE"
                                )

                join_conversions.append(
                    (
                        join,
                        exp.Lateral(
                            this=udtf_cls(this=this),
                            view=True,
                            outer=join.side == "LEFT",
                            alias=exp.TableAlias(
                                this=alias.this.copy() if alias.this else None, columns=alias_cols
                            ),
                        ),
                    )
                )

        if from_replacement is not None:
            from_replacement[0].replace(from_replacement[1])

        for join, lateral in join_conversions:
            joins.remove(join)
            expression.append("laterals", lateral)

    return expression


def explode_projection_to_unnest(
    index_offset: int = 0,
    unnest_map: bool = False,
) -> t.Callable[[exp.Expr], exp.Expr]:
    """Convert explode/posexplode projections into unnests."""

    def _explode_projection_to_unnest(expression: exp.Expr) -> exp.Expr:
        if isinstance(expression, exp.Select):
            from sqlglot.optimizer.scope import Scope, find_in_scope

            if not any(find_in_scope(s, exp.Explode) for s in expression.selects):
                return expression

            expression = expression.copy()
            taken_select_names = set(expression.named_selects)
            taken_source_names = {name for name, _ in Scope(expression).references}

            def new_name(names: set[str], name: str) -> str:
                name = find_new_name(names, name)
                names.add(name)
                return name

            arrays: list[exp.Condition] = []
            series_alias = new_name(taken_select_names, "pos")
            series = exp.alias_(
                exp.Unnest(
                    expressions=[exp.GenerateSeries(start=exp.Literal.number(index_offset))]
                ),
                new_name(taken_source_names, "_u"),
                table=[series_alias],
            )

            # we use list here because expression.selects is mutated inside the loop
            for select in list(expression.selects):
                explode = find_in_scope(select, exp.Explode)

                if explode:
                    is_two_alias_explode = (
                        type(explode) is exp.Explode
                        and isinstance(select, exp.Aliases)
                        and len(select.aliases) == 2
                    )
                    if (
                        unnest_map
                        and type(explode) is exp.Explode
                        and (explode.this.is_type(exp.DType.MAP) or is_two_alias_explode)
                        and (select is explode or is_two_alias_explode)
                    ):
                        map_key_alias: t.Any
                        map_value_alias: t.Any
                        if isinstance(select, exp.Aliases):
                            map_key_alias, map_value_alias = select.aliases
                        else:
                            map_key_alias = new_name(taken_select_names, "key")
                            map_value_alias = new_name(taken_select_names, "value")
                        map_unnest_source = new_name(taken_source_names, "_u")

                        map_key_select = select.replace(
                            exp.column(map_key_alias, table=map_unnest_source).as_(map_key_alias)
                        )

                        expressions = expression.expressions
                        expressions.insert(
                            expressions.index(map_key_select) + 1,
                            exp.column(map_value_alias, table=map_unnest_source).as_(
                                map_value_alias
                            ),
                        )
                        expression.set("expressions", expressions)

                        unnest = exp.alias_(
                            exp.Unnest(expressions=[explode.this.copy()]),
                            map_unnest_source,
                            table=[map_key_alias, map_value_alias],
                        )
                        if expression.args.get("from_"):
                            expression.join(unnest, copy=False, join_type="CROSS")
                        else:
                            expression.from_(unnest, copy=False)

                        continue

                    is_posexplode = isinstance(explode, exp.Posexplode)
                    if (
                        not is_posexplode
                        and isinstance(select, exp.Aliases)
                        and len(select.aliases) >= 2
                    ):
                        raise UnsupportedError(
                            f"Cannot transpile multi-alias {explode.sql_name()} to UNNEST"
                        )

                    pos_alias: t.Any = ""
                    explode_alias: t.Any = ""

                    if isinstance(select, exp.Alias):
                        explode_alias = select.args["alias"]
                        alias: exp.Expr = select
                    elif isinstance(select, exp.Aliases):
                        if len(select.aliases) >= 2:
                            pos_alias = select.aliases[0]
                            explode_alias = select.aliases[1]
                        elif len(select.aliases) == 1:
                            explode_alias = select.aliases[0]
                        alias = select.replace(exp.alias_(select.this, "", copy=False))
                    else:
                        alias = select.replace(exp.alias_(select, ""))
                        explode = find_in_scope(alias, exp.Explode)
                        assert explode

                    explode_arg = explode.this

                    if isinstance(explode, exp.ExplodeOuter):
                        bracket = explode_arg.copy()[0]
                        bracket.set("safe", True)
                        bracket.set("offset", 0)
                        explode_arg = exp.func(
                            "IF",
                            exp.func(
                                "ARRAY_SIZE", exp.func("COALESCE", explode_arg, exp.Array())
                            ).eq(0),
                            exp.array(bracket, copy=False),
                            explode_arg,
                        )

                    # This ensures that we won't use [POS]EXPLODE's argument as a new selection
                    if isinstance(explode_arg, exp.Column):
                        taken_select_names.add(explode_arg.output_name)

                    unnest_source_alias = new_name(taken_source_names, "_u")

                    if not explode_alias:
                        explode_alias = new_name(taken_select_names, "col")

                        if is_posexplode:
                            pos_alias = new_name(taken_select_names, "pos")

                    if not pos_alias:
                        pos_alias = new_name(taken_select_names, "pos")

                    alias.set("alias", exp.to_identifier(explode_alias))

                    series_table_alias = series.args["alias"].this
                    column = exp.If(
                        this=exp.column(series_alias, table=series_table_alias).eq(
                            exp.column(pos_alias, table=unnest_source_alias)
                        ),
                        true=exp.column(explode_alias, table=unnest_source_alias),
                    )

                    explode.replace(column)

                    if is_posexplode:
                        expressions = expression.expressions
                        expressions.insert(
                            expressions.index(alias) + 1,
                            exp.If(
                                this=exp.column(series_alias, table=series_table_alias).eq(
                                    exp.column(pos_alias, table=unnest_source_alias)
                                ),
                                true=exp.column(pos_alias, table=unnest_source_alias),
                            ).as_(pos_alias),
                        )
                        expression.set("expressions", expressions)

                    if not arrays:
                        if expression.args.get("from_"):
                            expression.join(series, copy=False, join_type="CROSS")
                        else:
                            expression.from_(series, copy=False)

                    size: exp.Condition = exp.ArraySize(this=explode_arg.copy())
                    arrays.append(size)

                    # trino doesn't support left join unnest with on conditions
                    # if it did, this would be much simpler
                    expression.join(
                        exp.alias_(
                            exp.Unnest(
                                expressions=[explode_arg.copy()],
                                offset=exp.to_identifier(pos_alias),
                            ),
                            unnest_source_alias,
                            table=[explode_alias],
                        ),
                        join_type="CROSS",
                        copy=False,
                    )

                    if index_offset != 1:
                        size = size - 1

                    expression.where(
                        exp.column(series_alias, table=series_table_alias)
                        .eq(exp.column(pos_alias, table=unnest_source_alias))
                        .or_(
                            (exp.column(series_alias, table=series_table_alias) > size).and_(
                                exp.column(pos_alias, table=unnest_source_alias).eq(size)
                            )
                        ),
                        copy=False,
                    )

            if arrays:
                end: exp.Condition = exp.Greatest(this=arrays[0], expressions=arrays[1:])

                if index_offset != 1:
                    end = end - (1 - index_offset)
                series.expressions[0].set("end", end)

        return expression

    return _explode_projection_to_unnest


def add_within_group_for_percentiles(expression: exp.Expr) -> exp.Expr:
    """Transforms percentiles by adding a WITHIN GROUP clause to them."""
    if (
        isinstance(expression, exp.PERCENTILES)
        and not isinstance(expression.parent, exp.WithinGroup)
        and expression.this
        and expression.expression
    ):
        column = expression.this.copy()
        percentile = expression.copy()
        percentile.set("this", expression.expression.copy())
        percentile.set("expression", None)
        order = exp.Order(expressions=[exp.Ordered(this=column)])
        return exp.WithinGroup(this=percentile, expression=order)

    return expression


def remove_within_group_for_percentiles(expression: exp.Expr) -> exp.Expr:
    """Transforms percentiles by getting rid of their corresponding WITHIN GROUP clause."""
    if (
        isinstance(expression, exp.WithinGroup)
        and isinstance(expression.this, exp.PERCENTILES)
        and isinstance(expression.expression, exp.Order)
    ):
        ordered = expression.expression.find(exp.Ordered)
        if not ordered:
            return expression

        quantile = expression.this.this
        return exp.ApproxQuantile(
            this=ordered.this.copy() if ordered.this else None,
            quantile=quantile.copy() if quantile is not None else None,
        )

    return expression


def add_recursive_cte_column_names(expression: exp.Expr) -> exp.Expr:
    """Uses projection output names in recursive CTE definitions to define the CTEs' columns."""
    if isinstance(expression, exp.With) and expression.recursive:
        for cte in expression.expressions:
            alias = cte.args.get("alias")
            if not alias or alias.columns:
                continue

            query = cte.this
            while isinstance(query, (exp.SetOperation, exp.Subquery)):
                query = query.this

            selects = query.selects if isinstance(query, exp.Query) else []
            if not selects or any(s.is_star for s in selects):
                continue

            next_name = name_sequence("_c_")
            taken = {s.alias_or_name.lower() for s in selects if s.alias_or_name}
            columns: list[exp.Identifier] = []
            for s in selects:
                name = s.alias_or_name
                if not name:
                    name = next_name()
                    while name.lower() in taken:
                        name = next_name()
                    taken.add(name.lower())
                columns.append(exp.to_identifier(name))
            alias.set("columns", columns)

    return expression


def epoch_cast_to_ts(expression: exp.Expr) -> exp.Expr:
    """Replace 'epoch' in casts by the equivalent date literal."""
    if (
        isinstance(expression, (exp.Cast, exp.TryCast))
        and expression.this
        and expression.this.is_string
        and expression.name.lower() == "epoch"
        and expression.to.this in exp.DataType.TEMPORAL_TYPES
    ):
        expression = expression.copy()
        expression.set("this", exp.Literal.string("1970-01-01 00:00:00"))

    return expression


def eliminate_semi_and_anti_joins(expression: exp.Expr) -> exp.Expr:
    """Convert SEMI and ANTI joins into equivalent forms that use EXISTS instead."""
    if not isinstance(expression, exp.Select):
        return expression

    joins: list[exp.Join] = expression.args.get("joins") or []
    if not any(join.kind in ("SEMI", "ANTI") for join in joins):
        return expression

    expression = expression.copy()
    from_: exp.From | None = expression.args.get("from_")
    if not from_:
        return expression

    i = 0
    while True:
        joins = expression.args.get("joins") or []
        if i >= len(joins):
            break

        join = joins[i]
        if join.kind not in ("SEMI", "ANTI"):
            i += 1
            continue

        on: exp.Expr | None = join.args.get("on")
        using: list[exp.Identifier] | None = join.args.get("using")
        if not on:
            if using and i == 0:
                left_alias = from_.alias_or_name
                right_alias = join.alias_or_name
                if left_alias and right_alias and left_alias.lower() != right_alias.lower():
                    on = exp.and_(
                        *[
                            exp.column(col.copy(), left_alias).eq(
                                exp.column(col.copy(), right_alias)
                            )
                            for col in using
                        ]
                    )
            if not on:
                i += 1
                continue

        has_following_right_or_full = any(j.side in ("RIGHT", "FULL") for j in joins[i + 1 :])

        if join.side == "RIGHT":
            subquery = exp.select("1").from_(from_.this.copy())
            for prev_join in joins[:i]:
                subquery.join(prev_join.copy(), copy=False)
            subquery.where(on.copy(), copy=False)

            exists: exp.Exists | exp.Not = exp.Exists(this=subquery)
            if join.kind == "ANTI":
                exists = exists.not_(copy=False)

            right_source = join.this.copy()
            for prev_join in list(joins[:i]):
                prev_join.pop()
            join.pop()

            if has_following_right_or_full:
                right_alias = right_source.alias_or_name
                if not right_alias:
                    raise UnsupportedError(
                        "Cannot transpile RIGHT SEMI/ANTI JOIN followed by RIGHT/FULL OUTER JOIN without an alias"
                    )
                wrapped = exp.select("*").from_(right_source).where(exists, copy=False)
                expression.set("from_", exp.From(this=wrapped.subquery(right_alias, copy=False)))
            else:
                expression.set("from_", exp.From(this=right_source))
                expression.where(exists, copy=False)

            from_ = expression.args["from_"]
            i = 0
            continue

        subquery = exp.select("1").from_(join.this.copy()).where(on.copy(), copy=False)
        exists = exp.Exists(this=subquery)
        if join.kind == "ANTI":
            exists = exists.not_(copy=False)

        if has_following_right_or_full:
            if i == 0:
                left_alias = from_.alias_or_name
                if not left_alias:
                    raise UnsupportedError(
                        "Cannot transpile SEMI/ANTI JOIN followed by RIGHT/FULL OUTER JOIN without an alias"
                    )
                join.pop()
                wrapped = exp.select("*").from_(from_.this.copy()).where(exists, copy=False)
                expression.set("from_", exp.From(this=wrapped.subquery(left_alias, copy=False)))
                from_ = expression.args["from_"]
                continue
            raise UnsupportedError(
                "Cannot transpile SEMI/ANTI JOIN after other joins when followed by RIGHT/FULL OUTER JOIN"
            )

        join.pop()
        expression.where(exists, copy=False)

    return expression


def eliminate_full_outer_join(expression: exp.Expr) -> exp.Expr:
    """
    Converts a query with a FULL OUTER join to a union of identical queries that
    use LEFT/RIGHT OUTER joins instead. This transformation currently only works
    for queries that have a single FULL OUTER join.
    """
    if not isinstance(expression, exp.Select):
        return expression

    joins: list[exp.Join] = expression.args.get("joins") or []
    full_outer_joins: list[tuple[int, exp.Join]] = [
        (index, join) for index, join in enumerate(joins) if join.side == "FULL"
    ]
    if len(full_outer_joins) != 1:
        return expression

    index, full_outer_join = full_outer_joins[0]
    from_: exp.From | None = expression.args.get("from_")
    if not from_:
        return expression

    on: exp.Expr | None = full_outer_join.args.get("on")
    using: list[exp.Identifier] | None = full_outer_join.args.get("using")
    if not on and (not using or index > 0):
        return expression

    if any(j.side in ("RIGHT", "FULL") for j in joins[index + 1 :]):
        raise UnsupportedError("Cannot transpile FULL OUTER JOIN followed by RIGHT/FULL OUTER JOIN")

    from sqlglot.optimizer.scope import find_all_in_scope

    expression = expression.copy()
    joins = expression.args["joins"]
    full_outer_join = joins[index]
    from_ = expression.args["from_"]
    on = full_outer_join.args.get("on")
    using = full_outer_join.args.get("using")

    tables = (from_.alias_or_name, full_outer_join.alias_or_name)
    join_conditions = on or exp.and_(
        *[
            exp.column(col.copy(), tables[0]).eq(exp.column(col.copy(), tables[1]))
            for col in t.cast(list[exp.Identifier], using)
        ]
    )

    anti_join_clause = exp.select("1").from_(from_.this.copy())
    for prev_join in joins[:index]:
        anti_join_clause.join(prev_join.copy(), copy=False)
    anti_join_clause.where(join_conditions.copy(), copy=False)

    distinct = expression.args.get("distinct")
    has_distinct_on = bool(distinct and distinct.args.get("on"))
    order = expression.args.get("order")
    named_selects = set(expression.named_selects)
    has_nontrivial_order = bool(
        order
        and any(
            isinstance(o, exp.Ordered)
            and o.this is not None
            and not o.this.is_int
            and not (
                isinstance(o.this, exp.Column) and not o.this.table and o.this.name in named_selects
            )
            for o in order.expressions
        )
    )
    has_agg_or_window = any(True for _ in find_all_in_scope(expression, exp.AggFunc, exp.Window))
    needs_wrapper = bool(
        expression.args.get("group")
        or expression.args.get("having")
        or expression.args.get("qualify")
        or expression.args.get("windows")
        or has_distinct_on
        or has_agg_or_window
        or has_nontrivial_order
    )

    if not needs_wrapper:
        expression_copy = expression.copy()
        full_outer_join.set("side", "left")
        expression_copy.args["joins"][index].set("side", "right")
        expression_copy = expression_copy.where(exp.Exists(this=anti_join_clause).not_())

        use_distinct_union = bool(distinct and not has_distinct_on)
        if use_distinct_union:
            expression.set("distinct", None)
            expression_copy.set("distinct", None)

        union = exp.union(expression, expression_copy, copy=False, distinct=use_distinct_union)
        for arg in ("with_", "order", "limit", "offset"):
            value = expression.args.get(arg)
            if value:
                expression.set(arg, None)
                expression_copy.set(arg, None)
                union.set(arg, value)
        return union

    if expression.is_star:
        raise UnsupportedError(
            "Cannot transpile FULL OUTER JOIN with SELECT * and aggregation/window/complex clauses"
        )

    # Wrap the LEFT/RIGHT UNION ALL in a derived table so outer WHERE/GROUP BY/HAVING/
    # aggregates/windows/QUALIFY/DISTINCT ON/ORDER BY operate on the complete joined relation.
    with_ = expression.args.get("with_")
    outer_select_aliases = {
        s.alias.lower() for s in expression.selects if isinstance(s, exp.Alias) and s.alias
    }
    taken: set[str] = set()
    taken_lower: set[str] = set(outer_select_aliases)

    col_to_alias: dict[tuple[str, str, str, str], tuple[str, bool | None]] = {}
    inner_projections: list[exp.Expr] = []

    def _map_column(col: exp.Column) -> exp.Column:
        key = (col.catalog.lower(), col.db.lower(), col.table.lower(), col.name.lower())
        mapped = col_to_alias.get(key)
        if mapped is None:
            quoted = col.this.args.get("quoted") if isinstance(col.this, exp.Identifier) else None
            alias = _find_unique_name_ci(taken, taken_lower, col.name or "_c")
            col_to_alias[key] = (alias, quoted)
            inner_projections.append(exp.alias_(col.copy(), alias, quoted=quoted))
            mapped = (alias, quoted)
        alias_name, quoted = mapped
        return exp.column(alias_name, quoted=quoted)

    # First rewrite columns in SELECT and WHERE (all columns here are base table columns)
    for select in list(expression.selects):
        if isinstance(select, exp.Column):
            orig_name = select.name
            quoted = (
                select.this.args.get("quoted") if isinstance(select.this, exp.Identifier) else None
            )
            mapped_col = _map_column(select)
            if mapped_col.name != orig_name and orig_name:
                select.replace(exp.alias_(mapped_col, exp.to_identifier(orig_name, quoted=quoted)))
            else:
                select.replace(mapped_col)
        else:
            for col in list(find_all_in_scope(select, exp.Column)):
                col.replace(_map_column(col))

    where = expression.args.get("where")
    if where:
        for col in list(find_all_in_scope(where, exp.Column)):
            col.replace(_map_column(col))

    # Rewrite columns in clauses that may reference outer SELECT aliases
    dup_outer_lower = _duplicate_output_names_lower(expression.selects)
    for clause_key in ("group", "having", "qualify", "windows", "order", "distinct"):
        clause = expression.args.get(clause_key)
        if not clause:
            continue
        qualify_dups = clause_key in ("order", "distinct")
        clauses = clause if isinstance(clause, list) else [clause]
        for node in clauses:
            for col in list(find_all_in_scope(node, exp.Column)):
                in_agg = isinstance(col.find_ancestor(exp.AggFunc, exp.Select), exp.AggFunc)
                if not col.table and col.name.lower() in outer_select_aliases and not in_agg:
                    continue
                mapped_col = _map_column(col)
                if qualify_dups and mapped_col.name.lower() in dup_outer_lower:
                    quoted = (
                        mapped_col.this.args.get("quoted")
                        if isinstance(mapped_col.this, exp.Identifier)
                        else None
                    )
                    mapped_col = exp.column(mapped_col.name, table="_t", quoted=quoted)
                col.replace(mapped_col)

    # Also rewrite correlated column references inside child subqueries located in outer clauses
    # (never in FROM/JOIN/WITH) that explicitly qualify a table from this FROM/JOIN scope.
    outer_tables_lower = {
        name.lower() for name in (from_.alias_or_name, *(j.alias_or_name for j in joins)) if name
    }
    outer_clause_roots: list[exp.Expr] = [*expression.selects]
    for clause_key in ("where", "group", "having", "qualify", "windows", "order", "distinct"):
        clause = expression.args.get(clause_key)
        if not clause:
            continue
        if isinstance(clause, list):
            outer_clause_roots.extend(clause)
        else:
            outer_clause_roots.append(clause)

    for root in outer_clause_roots:
        for subq in root.find_all(exp.Select):
            shadowed_tables: set[str] = set()
            anc: exp.Expr | None = subq
            while anc is not None and anc is not expression:
                if isinstance(anc, exp.Select):
                    anc_from = anc.args.get("from_")
                    if anc_from and anc_from.alias_or_name:
                        shadowed_tables.add(anc_from.alias_or_name.lower())
                    for anc_j in anc.args.get("joins") or []:
                        if anc_j.alias_or_name:
                            shadowed_tables.add(anc_j.alias_or_name.lower())
                anc = anc.parent
            for col in list(find_all_in_scope(subq, exp.Column)):
                if (
                    col.table
                    and col.table.lower() in outer_tables_lower
                    and col.table.lower() not in shadowed_tables
                ):
                    mapped_col = _map_column(col)
                    col.replace(
                        exp.column(
                            mapped_col.name,
                            table="_t",
                            quoted=mapped_col.this.args.get("quoted"),
                        )
                    )

    if not inner_projections:
        inner_projections.append(exp.alias_(exp.Literal.number(1), "_c"))

    left_branch = exp.select(*[p.copy() for p in inner_projections], copy=False).from_(
        from_.this.copy(), copy=False
    )
    right_branch = exp.select(*[p.copy() for p in inner_projections], copy=False).from_(
        from_.this.copy(), copy=False
    )
    for j_idx, j in enumerate(joins):
        left_j = j.copy()
        right_j = j.copy()
        if j_idx == index:
            left_j.set("side", "left")
            right_j.set("side", "right")
        left_branch.join(left_j, copy=False)
        right_branch.join(right_j, copy=False)

    right_branch.where(exp.Exists(this=anti_join_clause).not_(), copy=False)
    inner_union = exp.union(left_branch, right_branch, copy=False, distinct=False)

    expression.set("from_", exp.From(this=inner_union.subquery("_t", copy=False)))
    expression.set("joins", None)
    if with_:
        expression.set("with_", with_)
    return expression


def _rename_cte_refs(
    scope_root: exp.Expr,
    old_lower: str,
    new_name: str,
    skip_with: exp.With | None = None,
) -> None:
    stack: list[exp.Expr] = [scope_root]
    while stack:
        node = stack.pop()
        if node is skip_with:
            continue
        if isinstance(node, exp.Table):
            if not node.db and not node.catalog and node.name.lower() == old_lower:
                orig_ident = node.this
                node.set("this", exp.to_identifier(new_name))
                if not node.args.get("alias") and isinstance(orig_ident, exp.Identifier):
                    node.set("alias", exp.TableAlias(this=orig_ident.copy()))
            continue
        child_with = node.args.get("with_") if node is not scope_root else None
        if (
            isinstance(child_with, exp.With)
            and child_with is not skip_with
            and any(c.alias and c.alias.lower() == old_lower for c in child_with.expressions)
        ):
            for child_cte in child_with.expressions:
                if child_cte.alias and child_cte.alias.lower() == old_lower:
                    if not child_with.recursive and child_cte.this:
                        stack.append(child_cte.this)
                    break
                stack.append(child_cte)
            continue
        for child in node.iter_expressions():
            stack.append(child)


def _has_outer_table_ref(
    root: exp.Expr,
    owner: exp.Expr | None,
    alias_lower: str,
) -> bool:
    for tbl in root.find_all(exp.Table):
        if tbl.db or tbl.catalog or tbl.name.lower() != alias_lower:
            continue
        shadowed_or_inside = False
        prev: exp.Expr = tbl
        anc: exp.Expr | None = tbl.parent
        while anc is not None:
            if anc is owner:
                shadowed_or_inside = True
                break
            anc_with = anc.args.get("with_")
            if isinstance(anc_with, exp.With):
                defining_idx: int | None = None
                for idx, cte in enumerate(anc_with.expressions):
                    if cte.alias and cte.alias.lower() == alias_lower:
                        defining_idx = idx
                        break
                if defining_idx is not None:
                    # References inside a CTE that precedes the defining CTE (or inside the
                    # defining CTE itself when non-recursive) are NOT shadowed by this WITH.
                    if prev is anc_with:
                        # Find which CTE of anc_with contains tbl
                        cte_anc: exp.Expr | None = tbl.parent
                        while cte_anc is not None and cte_anc.parent is not anc_with:
                            cte_anc = cte_anc.parent
                        if isinstance(cte_anc, exp.CTE):
                            cte_idx = anc_with.expressions.index(cte_anc)
                            if cte_idx > defining_idx or (
                                cte_idx == defining_idx and anc_with.recursive
                            ):
                                shadowed_or_inside = True
                                break
                    else:
                        shadowed_or_inside = True
                        break
            if anc is root:
                break
            prev = anc
            anc = anc.parent
        if not shadowed_or_inside:
            return True
    return False


def move_ctes_to_top_level(expression: E) -> E:
    """
    Some dialects (e.g. Hive, T-SQL, Spark prior to version 3) only allow CTEs to be
    defined at the top-level, so for example queries like:

        SELECT * FROM (WITH t(c) AS (SELECT 1) SELECT * FROM t) AS subq

    are invalid in those dialects. This transformation can be used to ensure all CTEs are
    moved to the top level so that the final SQL code is valid from a syntax standpoint.
    """
    top_level_with: exp.With | None = expression.args.get("with_")
    occupied_cte_lower: set[str] = {
        cte.alias.lower()
        for cte in (top_level_with.expressions if top_level_with else ())
        if cte.alias
    }
    reserved_names: set[str] = {cte.alias for cte in expression.find_all(exp.CTE) if cte.alias} | {
        tbl.name
        for tbl in expression.find_all(exp.Table)
        if not tbl.db and not tbl.catalog and tbl.name
    }
    reserved_lower: set[str] = {name.lower() for name in reserved_names}

    for inner_with in list(expression.find_all(exp.With)):
        if inner_with.parent is expression:
            continue

        owner = inner_with.parent
        ctes = list(inner_with.expressions)
        for idx, cte in enumerate(ctes):
            alias = cte.alias
            if not alias:
                continue
            alias_lower = alias.lower()
            if alias_lower in occupied_cte_lower or _has_outer_table_ref(
                expression, owner, alias_lower
            ):
                new_name = _find_unique_name_ci(reserved_names, reserved_lower, alias)
                occupied_cte_lower.add(new_name.lower())
                cte_alias = cte.args.get("alias")
                if isinstance(cte_alias, exp.TableAlias):
                    cte_alias.set("this", exp.to_identifier(new_name))
                else:
                    cte.set("alias", exp.TableAlias(this=exp.to_identifier(new_name)))
                if inner_with.recursive and cte.this:
                    _rename_cte_refs(cte.this, alias_lower, new_name)
                for later_cte in ctes[idx + 1 :]:
                    _rename_cte_refs(later_cte, alias_lower, new_name)
                if owner is not None:
                    _rename_cte_refs(owner, alias_lower, new_name, skip_with=inner_with)
            else:
                occupied_cte_lower.add(alias_lower)
                reserved_names.add(alias)
                reserved_lower.add(alias_lower)

        if not top_level_with:
            top_level_with = inner_with.pop()
            expression.set("with_", top_level_with)
        else:
            if inner_with.recursive:
                top_level_with.set("recursive", True)

            parent_cte: exp.CTE | None = None
            anc: exp.Expr | None = inner_with.parent
            while anc is not None and anc is not expression:
                if isinstance(anc, exp.CTE) and anc in top_level_with.expressions:
                    parent_cte = anc
                    break
                anc = anc.parent

            inner_with.pop()

            if parent_cte is not None:
                i = top_level_with.expressions.index(parent_cte)
                top_level_with.expressions[i:i] = inner_with.expressions
                top_level_with.set("expressions", top_level_with.expressions)
            else:
                top_level_with.set(
                    "expressions", top_level_with.expressions + inner_with.expressions
                )

    return expression


def ensure_bools(expression: exp.Expr) -> exp.Expr:
    """Converts numeric values and boolean casts in conditions into explicit comparisons."""
    from sqlglot.optimizer.canonicalize import ensure_bools

    def _ensure_bool(node: exp.Expr) -> None:
        if (
            node.is_number
            or (isinstance(node, exp.Cast) and node.is_type(exp.DType.BOOLEAN))
            or (
                not isinstance(node, exp.SubqueryPredicate)
                and node.is_type(exp.DType.UNKNOWN, *exp.DataType.NUMERIC_TYPES)
            )
            or (isinstance(node, exp.Column) and not node.type)
        ):
            node.replace(node.neq(0))

    for node in expression.walk():
        ensure_bools(node, _ensure_bool)

    return expression


def unqualify_columns(expression: exp.Expr) -> exp.Expr:
    for column in expression.find_all(exp.Column):
        # We only wanna pop off the table, db, catalog args
        for part in column.parts[:-1]:
            part.pop()

    return expression


def unqualify_pivot_fields(expression: exp.Expr) -> exp.Expr:
    """
    Some dialects only accept simple column names in a (UN)PIVOT's FOR clause and IN-list
    (Oracle raises ORA-01748), even though the aggregate itself may stay qualified.

    Example:
        >>> from sqlglot import parse_one
        >>> expr = parse_one("SELECT * FROM tbl PIVOT (SUM(tbl.sales) FOR tbl.quarter IN ('Q1', 'Q2'))")
        >>> print(unqualify_pivot_fields(expr).sql(dialect="spark"))
        SELECT * FROM tbl PIVOT(SUM(tbl.sales) FOR quarter IN ('Q1', 'Q2'))
    """
    if isinstance(expression, exp.Pivot):
        expression.set("fields", [unqualify_columns(field) for field in expression.fields])

    return expression


def remove_unique_constraints(expression: exp.Expr) -> exp.Expr:
    assert isinstance(expression, exp.Create)
    for constraint in expression.find_all(exp.UniqueColumnConstraint):
        parent = constraint.parent
        (parent if isinstance(parent, (exp.ColumnConstraint, exp.Constraint)) else constraint).pop()

    return expression


def ctas_with_tmp_tables_to_create_tmp_view(
    expression: exp.Expr,
    tmp_storage_provider: t.Callable[[exp.Expr], exp.Expr] = lambda e: e,
) -> exp.Expr:
    assert isinstance(expression, exp.Create)
    properties: exp.Properties | None = expression.args.get("properties")
    temporary = any(
        isinstance(prop, exp.TemporaryProperty)
        for prop in (properties.expressions if properties is not None else [])
    )

    # CTAS with temp tables map to CREATE TEMPORARY VIEW
    if expression.kind == "TABLE" and temporary:
        if expression.expression:
            return exp.Create(
                kind="TEMPORARY VIEW",
                this=expression.this.copy() if expression.this else None,
                expression=expression.expression.copy(),
                replace=expression.args.get("replace"),
                exists=expression.args.get("exists"),
            )
        return tmp_storage_provider(expression)

    return expression


def move_schema_columns_to_partitioned_by(expression: exp.Expr) -> exp.Expr:
    """
    In Hive, the PARTITIONED BY property acts as an extension of a table's schema. When the
    PARTITIONED BY value is an array of column names, they are transformed into a schema.
    The corresponding columns are removed from the create statement.
    """
    assert isinstance(expression, exp.Create)
    schema = expression.this
    is_partitionable = expression.kind in {"TABLE", "VIEW"}

    if isinstance(schema, exp.Schema) and is_partitionable:
        prop = expression.find(exp.PartitionedByProperty)
        if prop and prop.this and prop.this.expressions:
            col_defs: dict[str, exp.ColumnDef] = {
                col.name.upper(): col
                for col in schema.expressions
                if isinstance(col, exp.ColumnDef) and col.name
            }
            ordered_names: list[str] = []
            for v in prop.this.expressions:
                if not (
                    isinstance(v, exp.Identifier)
                    or (isinstance(v, exp.Column) and not v.table)
                    or (isinstance(v, exp.Literal) and v.is_string)
                ):
                    return expression
                key = v.name.upper()
                if key not in col_defs:
                    return expression
                if key not in ordered_names:
                    ordered_names.append(key)

            expression = expression.copy()
            schema = expression.this
            prop = expression.find(exp.PartitionedByProperty)
            assert isinstance(schema, exp.Schema) and prop is not None
            col_defs = {
                col.name.upper(): col
                for col in schema.expressions
                if isinstance(col, exp.ColumnDef) and col.name
            }
            partitions: list[exp.Expr] = [col_defs[key] for key in ordered_names]
            partition_set = set(ordered_names)
            schema.set(
                "expressions",
                [
                    e
                    for e in schema.expressions
                    if not (isinstance(e, exp.ColumnDef) and e.name.upper() in partition_set)
                ],
            )
            prop.replace(exp.PartitionedByProperty(this=exp.Schema(expressions=partitions)))
            expression.set("this", schema)

    return expression


def move_partitioned_by_to_schema_columns(expression: exp.Expr) -> exp.Expr:
    """
    Spark 3 supports both "HIVEFORMAT" and "DATASOURCE" formats for CREATE TABLE.

    Currently, SQLGlot uses the DATASOURCE format for Spark 3.
    """
    assert isinstance(expression, exp.Create)
    prop = expression.find(exp.PartitionedByProperty)
    if (
        isinstance(expression.this, exp.Schema)
        and prop
        and prop.this
        and isinstance(prop.this, exp.Schema)
        and prop.this.expressions
        and all(isinstance(e, exp.ColumnDef) and e.kind for e in prop.this.expressions)
    ):
        expression = expression.copy()
        schema = expression.this
        prop = expression.find(exp.PartitionedByProperty)
        assert (
            isinstance(schema, exp.Schema)
            and prop is not None
            and isinstance(prop.this, exp.Schema)
        )
        prop_this = exp.Tuple(
            expressions=[exp.to_identifier(e.this.copy()) for e in prop.this.expressions]
        )
        existing_cols = {
            e.name.upper() for e in schema.expressions if isinstance(e, exp.ColumnDef) and e.name
        }
        for e in prop.this.expressions:
            if e.name.upper() not in existing_cols:
                schema.append("expressions", e.copy())
                existing_cols.add(e.name.upper())
        prop.set("this", prop_this)

    return expression


def struct_kv_to_alias(expression: exp.Expr) -> exp.Expr:
    """Converts struct arguments to aliases, e.g. STRUCT(1 AS y)."""
    if isinstance(expression, exp.Struct):
        expression.set(
            "expressions",
            [
                exp.alias_(e.expression, e.this) if isinstance(e, exp.PropertyEQ) else e
                for e in expression.expressions
            ],
        )

    return expression


def eliminate_join_marks(expression: exp.Expr) -> exp.Expr:
    """https://docs.oracle.com/cd/B19306_01/server.102/b14200/queries006.htm#sthref3178

    1. You cannot specify the (+) operator in a query block that also contains FROM clause join syntax.

    2. The (+) operator can appear only in the WHERE clause or, in the context of left-correlation (that is, when specifying the TABLE clause) in the FROM clause, and can be applied only to a column of a table or view.

    The (+) operator does not produce an outer join if you specify one table in the outer query and the other table in an inner query.

    You cannot use the (+) operator to outer-join a table to itself, although self joins are valid.

    The (+) operator can be applied only to a column, not to an arbitrary expression. However, an arbitrary expression can contain one or more columns marked with the (+) operator.

    A WHERE condition containing the (+) operator cannot be combined with another condition using the OR logical operator.

    A WHERE condition cannot use the IN comparison condition to compare a column marked with the (+) operator with an expression.

    A WHERE condition cannot compare any column marked with the (+) operator with a subquery.

    -- example with WHERE
    SELECT d.department_name, sum(e.salary) as total_salary
    FROM departments d, employees e
    WHERE e.department_id(+) = d.department_id
    group by department_name

    -- example of left correlation in select
    SELECT d.department_name, (
        SELECT SUM(e.salary)
            FROM employees e
            WHERE e.department_id(+) = d.department_id) AS total_salary
    FROM departments d;

    -- example of left correlation in from
    SELECT d.department_name, t.total_salary
    FROM departments d, (
            SELECT SUM(e.salary) AS total_salary
            FROM employees e
            WHERE e.department_id(+) = d.department_id
        ) t
    """

    from sqlglot.optimizer.scope import find_all_in_scope, traverse_scope
    from sqlglot.optimizer.normalize import normalize, normalized
    from collections import defaultdict

    if not any(c.args.get("join_mark") for c in expression.find_all(exp.Column)):
        return expression

    expression = expression.copy()

    # Transform inner scopes before outer scopes so derived tables copied into LEFT JOINs
    # are already transformed; traverse_scope has already computed is_correlated_subquery.
    for scope in traverse_scope(expression):
        query = scope.expression

        where_clause: exp.Where | None = query.args.get("where")
        joins: list[exp.Join] = query.args.get("joins", [])
        query_from: exp.From | None = query.args.get("from_")

        if (
            not where_clause
            or not query_from
            or not any(c.args.get("join_mark") for c in find_all_in_scope(where_clause, exp.Column))
        ):
            continue

        # knockout: we do not support left correlation (see point 2)
        assert not scope.is_correlated_subquery, "Correlated queries are not supported"

        # make sure we have AND of ORs to have clear join terms
        where = normalize(where_clause.this)
        assert normalized(where), "Cannot normalize JOIN predicates"
        where_clause.set("this", where)

        old_joins = {join.alias_or_name: join for join in joins}
        old_joins_lower = {name.lower(): name for name in old_joins}
        from_alias = query_from.alias_or_name
        from_alias_lower = from_alias.lower()

        # dict of {canonical_table_name: list of join AND conditions}
        joins_ons: defaultdict[str, list[exp.Expr]] = defaultdict(list)
        marked_cols_to_clear: list[exp.Column] = []
        for cond in [where] if not isinstance(where, exp.And) else where.flatten():
            join_cols = [col for col in cond.find_all(exp.Column) if col.args.get("join_mark")]

            left_join_tables = {col.table.lower() for col in join_cols}
            if not left_join_tables:
                continue

            assert len(left_join_tables) == 1, (
                "Cannot combine JOIN predicates from different tables"
            )

            target_lower = left_join_tables.pop()
            assert target_lower, "JOIN (+) predicate must reference a table-qualified column"

            if target_lower in old_joins_lower:
                canonical = old_joins_lower[target_lower]
            elif target_lower == from_alias_lower:
                canonical = from_alias
            else:
                raise AssertionError(f"Unknown table '{target_lower}' in JOIN (+) predicate")

            marked_cols_to_clear.extend(join_cols)
            joins_ons[canonical].append(cond)

        if from_alias in joins_ons:
            remaining_old_joins = [n for n in old_joins if n not in joins_ons]
            assert len(remaining_old_joins) >= 1, (
                "Cannot determine which table to use in the new FROM clause"
            )
            new_from_name: str | None = remaining_old_joins[0]
        else:
            new_from_name = None

        # All validations passed; now mutate the copied AST atomically.
        for col in marked_cols_to_clear:
            col.set("join_mark", False)

        new_joins: dict[str, exp.Join] = {}
        for table, predicates in joins_ons.items():
            join_what = (old_joins[table] if table in old_joins else query_from).this.copy()
            new_joins[join_what.alias_or_name] = exp.Join(
                this=join_what, on=exp.and_(*predicates), side="LEFT"
            )

            for p in predicates:
                while isinstance(p.parent, exp.Paren):
                    p.parent.replace(p)

                parent = p.parent
                p.pop()
                if isinstance(parent, exp.Binary):
                    left = parent.args.get("this")
                    parent.replace(parent.right if left is None else left)
                elif isinstance(parent, exp.Where):
                    parent.pop()

        if new_from_name is not None:
            query.set("from_", exp.From(this=old_joins[new_from_name].this.copy()))

        if new_joins:
            current_from_alias = query.args["from_"].alias_or_name
            preserved_joins: list[exp.Join] = []
            available_lower = {current_from_alias.lower()}
            for n, j in old_joins.items():  # preserve non-participating joins before LEFT JOINs
                if n not in new_joins and n.lower() != current_from_alias.lower():
                    if not j.kind and not j.side:
                        j.set("kind", "CROSS")
                    preserved_joins.append(j)
                    available_lower.add(n.lower())

            # Topologically order LEFT JOINs so every table referenced in ON is already in scope
            pending = list(new_joins.items())
            ordered_left_joins: list[exp.Join] = []
            while pending:
                progressed = False
                next_pending: list[tuple[str, exp.Join]] = []
                for name, left_join in pending:
                    name_lower = name.lower()
                    on_expr = left_join.args.get("on")
                    deps = {
                        c.table.lower()
                        for c in (on_expr.find_all(exp.Column) if on_expr else ())
                        if c.table and c.table.lower() != name_lower
                    }
                    if deps <= available_lower:
                        ordered_left_joins.append(left_join)
                        available_lower.add(name_lower)
                        progressed = True
                    else:
                        next_pending.append((name, left_join))
                if not progressed:
                    raise AssertionError("Circular JOIN (+) predicates are not supported")
                pending = next_pending

            query.set("joins", [*preserved_joins, *ordered_left_joins])

    return expression


def any_to_exists(expression: exp.Expr) -> exp.Expr:
    """
    Transform ANY operator to Spark's EXISTS

    For example,
        - Postgres: SELECT * FROM tbl WHERE 5 > ANY(tbl.col)
        - Spark: SELECT * FROM tbl WHERE EXISTS(tbl.col, x -> x < 5)

    Both ANY and EXISTS accept queries but currently only array expressions are supported for this
    transformation
    """
    if isinstance(expression, exp.Select):
        for any_expr in expression.find_all(exp.Any):
            this: exp.Expr | None = any_expr.this
            if not this:
                continue
            unwrapped = this.unnest()
            if isinstance(unwrapped, (exp.Query, exp.Values)) or isinstance(
                any_expr.parent, (exp.Like, exp.ILike)
            ):
                continue

            binop = any_expr.parent
            if isinstance(binop, exp.Binary):
                other = binop.expression if binop.this is any_expr else binop.this
                taken = (
                    {ident.name.lower() for ident in other.find_all(exp.Identifier)}
                    if other
                    else set()
                )
                lambda_arg = exp.to_identifier(find_new_name(taken, "x"))
                any_expr.replace(lambda_arg)
                lambda_expr = exp.Lambda(this=binop.copy(), expressions=[lambda_arg.copy()])
                binop.replace(exp.Exists(this=unwrapped, expression=lambda_expr))

    return expression


def eliminate_window_clause(
    expression: exp.Expr,
    should_inline: t.Callable[[exp.Window, exp.Window], bool] | None = None,
) -> exp.Expr:
    """Inline named windows. If provided, should_inline takes a use and its resolved definition."""
    windows: list[exp.Window] | None = expression.args.get("windows")
    if isinstance(expression, exp.Select) and windows is not None:
        from sqlglot.optimizer.scope import find_all_in_scope

        expression.set("windows", None)
        definitions: dict[str, exp.Window] = {}

        def _inline(window: exp.Window, inherited: exp.Window) -> None:
            window.set("alias", None)
            for key in ("partition_by", "order", "spec"):
                arg = inherited.args.get(key)
                if arg is not None:
                    window.set(
                        key, [e.copy() for e in arg] if isinstance(arg, list) else arg.copy()
                    )

        for window in windows:
            if inherited := definitions.get(window.alias.lower()):
                if should_inline:
                    window = window.copy()
                _inline(window, inherited)
            definitions[window.name.lower()] = window

        keep = set()
        inlined = set()
        for window in find_all_in_scope(expression, exp.Window):
            if inherited := definitions.get(window.alias.lower()):
                if should_inline is None or should_inline(window, inherited):
                    inlined.add(window.alias.lower())
                    _inline(window, inherited)
                else:
                    keep.add(window.alias.lower())

        if should_inline:
            retained = []
            for window in reversed(windows):
                if window.name.lower() in inlined and window.name.lower() not in keep:
                    inlined.add(window.alias.lower())
                else:
                    retained.append(window)
                    keep.add(window.alias.lower())
            expression.set("windows", retained[::-1] or None)

    return expression


def inherit_struct_field_names(expression: exp.Expr) -> exp.Expr:
    """
    Inherit field names from the first struct in an array.

    BigQuery supports implicitly inheriting names from the first STRUCT in an array:

    Example:
        ARRAY[
          STRUCT('Alice' AS name, 85 AS score),  -- defines names
          STRUCT('Bob', 92),                     -- inherits names
          STRUCT('Diana', 95)                    -- inherits names
        ]

    This transformation makes the field names explicit on all structs by adding
    PropertyEQ nodes, in order to facilitate transpilation to other dialects.

    Args:
        expression: The expression tree to transform

    Returns:
        The modified expression with field names inherited in all structs
    """
    if (
        isinstance(expression, exp.Array)
        and expression.args.get("struct_name_inheritance")
        and isinstance(first_item := seq_get(expression.expressions, 0), exp.Struct)
        and all(isinstance(fld, exp.PropertyEQ) for fld in first_item.expressions)
    ):
        field_names: list[exp.Identifier] = [fld.this for fld in first_item.expressions]

        # Apply field names to subsequent structs/tuples that don't have them
        for item in expression.expressions[1:]:
            named_fields: list[exp.PropertyEQ] = []

            if isinstance(item, exp.Tuple) and len(item.expressions) == len(field_names):
                for j, val in enumerate(item.expressions):
                    property_eq = exp.PropertyEQ(this=field_names[j].copy(), expression=val)
                    property_eq.type = val.type
                    named_fields.append(property_eq)
                new_struct = exp.Struct(expressions=named_fields)
                new_struct.type = item.type
                item.replace(new_struct)
            elif isinstance(item, exp.Struct) and len(item.expressions) == len(field_names):
                for j, expr in enumerate(item.expressions):
                    if not isinstance(expr, exp.PropertyEQ):
                        property_eq = exp.PropertyEQ(
                            this=field_names[j].copy(),
                            expression=expr,
                        )
                        property_eq.type = expr.type
                        named_fields.append(property_eq)
                    else:
                        named_fields.append(expr)

                item.set("expressions", named_fields)

    return expression
