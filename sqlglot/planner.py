from __future__ import annotations

from collections import Counter
import math
import typing as t

from sqlglot import alias, exp
from sqlglot.errors import ExecuteError
from sqlglot.helper import name_sequence
from sqlglot.optimizer.eliminate_joins import join_condition
from sqlglot.optimizer.scope import build_scope, find_all_in_scope, walk_in_scope
from collections.abc import Iterator, Sequence, Iterable

_AGG_WRAPPERS = (exp.Filter, exp.WithinGroup, exp.IgnoreNulls, exp.RespectNulls)


def _find_aggregate_roots(expression: exp.Expr) -> list[exp.Expr]:
    windowed_aggregates: set[int] = set()
    roots: list[exp.Expr] = []
    seen_roots: set[int] = set()

    def _lift_root(agg: exp.Expr) -> exp.Expr:
        root = agg
        while (
            root is not expression
            and isinstance(root.parent, _AGG_WRAPPERS)
            and root.arg_key == "this"
        ):
            root = root.parent
        return root

    def _in_seen_root(node: exp.Expr) -> bool:
        cur = node.parent
        while cur is not None:
            if id(cur) in seen_roots:
                return True
            if cur is expression:
                break
            cur = cur.parent
        return False

    for node in walk_in_scope(expression, prune=lambda n: id(n) in seen_roots):
        if isinstance(node, exp.Window):
            target = node.this
            while isinstance(target, exp.Expr) and not isinstance(target, exp.Func):
                target = target.this
            if isinstance(target, exp.AggFunc):
                windowed_aggregates.add(id(target))
        elif (
            isinstance(node, exp.AggFunc)
            and id(node) not in windowed_aggregates
            and not _in_seen_root(node)
        ):
            root = _lift_root(node)
            if id(root) not in seen_roots:
                seen_roots.add(id(root))
                roots.append(root)

    return roots


def check_subquery_modifiers(expression: exp.Expr | None) -> None:
    cur = expression
    while isinstance(cur, exp.Subquery):
        if cur.args.get("sample"):
            raise ExecuteError("TABLESAMPLE is not supported")
        if any(
            cur.args.get(k)
            for k in (
                "limit",
                "offset",
                "order",
                "with_",
                "qualify",
                "where",
                "group",
                "having",
                "prewhere",
                "laterals",
                "pivots",
                "joins",
                "match",
                "connect",
            )
        ):
            raise ExecuteError(f"Unsupported subquery modifier: {cur.sql()}")
        cur = cur.this


def _parse_non_negative_int(expression: exp.Expr | None, message: str) -> int:
    if isinstance(expression, exp.Literal) and expression.is_int:
        value = int(expression.to_py())
        if value >= 0:
            return value
    raise ExecuteError(message)


def _has_recursive_cte_ref(with_: exp.With) -> bool:
    if not with_.args.get("recursive"):
        return False
    ctes = with_.expressions
    for i, cte in enumerate(ctes):
        if cte.this is None:
            continue
        later_names = {c.alias.lower() for c in ctes[i:] if c.alias}
        if any(
            table.name.lower() in later_names
            for table in cte.this.find_all(exp.Table)
            if not table.db and not table.catalog
        ):
            return True
    return False


class Plan:
    def __init__(self, expression: exp.Expr) -> None:
        self.expression: exp.Expr = expression.copy()
        with_: exp.With | None = self.expression.args.get("with_")
        self.ctes: exp.With | None = with_.copy() if with_ is not None else None
        self.root: Step = Step.from_expression(self.expression)
        self._dag: dict[Step, set[Step]] = {}

    @property
    def dag(self) -> dict[Step, set[Step]]:
        if not self._dag:
            dag: dict[Step, set[Step]] = {}
            nodes = {self.root}

            while nodes:
                node = nodes.pop()
                dag[node] = set()

                for dep in node.dependencies:
                    dag[node].add(dep)
                    nodes.add(dep)

            self._dag = dag

        return self._dag

    @property
    def leaves(self) -> Iterator[Step]:
        return (node for node, deps in self.dag.items() if not deps)

    def __repr__(self) -> str:
        return f"Plan\n----\n{repr(self.root)}"


class Step:
    @classmethod
    def from_expression(cls, expression: exp.Expr, ctes: dict[str, Step] | None = None) -> Step:
        """
        Builds a DAG of Steps from a SQL expression so that it's easier to execute in an engine.
        Note: the expression's tables and subqueries must be aliased for this method to work. For
        example, given the following expression:

        SELECT
          x.a,
          SUM(x.b)
        FROM x AS x
        JOIN y AS y
          ON x.a = y.a
        GROUP BY x.a

        the following DAG is produced (the expression IDs might differ per execution):

        - Aggregate: x (4347984624)
            Context:
              Aggregations:
                - SUM(x.b)
              Group:
                - x.a
            Projections:
              - x.a
              - "x".""
            Dependencies:
            - Join: x (4347985296)
              Context:
                y:
                On: x.a = y.a
              Projections:
              Dependencies:
              - Scan: x (4347983136)
                Context:
                  Source: x AS x
                Projections:
              - Scan: y (4343416624)
                Context:
                  Source: y AS y
                Projections:

        Args:
            expression: the expression to build the DAG from.
            ctes: a dictionary that maps CTEs to their corresponding Step DAG by name.

        Returns:
            A Step DAG corresponding to `expression`.
        """
        ctes = ctes or {}
        check_subquery_modifiers(expression)
        expression = expression.unnest()
        if expression.args.get("qualify"):
            raise ExecuteError("QUALIFY is not supported")
        if expression.args.get("sample"):
            raise ExecuteError("TABLESAMPLE is not supported")
        if expression.args.get("prewhere"):
            raise ExecuteError("PREWHERE is not supported")
        if expression.args.get("laterals"):
            raise ExecuteError("LATERAL is not supported")
        if isinstance(expression, exp.Pivot) or expression.args.get("pivots"):
            raise ExecuteError("PIVOT / UNPIVOT is not supported")
        if expression.args.get("match"):
            raise ExecuteError("MATCH_RECOGNIZE is not supported")
        if expression.args.get("connect"):
            raise ExecuteError("CONNECT BY is not supported")
        if expression.args.get("joins") and not isinstance(expression, exp.Select):
            raise ExecuteError("Nested joins are not supported")
        with_: exp.With | None = expression.args.get("with_")

        # CTEs break the mold of scope and introduce themselves to all in the context.
        if with_ is not None:
            if _has_recursive_cte_ref(with_):
                raise ExecuteError("Recursive CTEs are not supported")
            ctes = ctes.copy()
            for cte in with_.expressions:
                if cte.args.get("scalar"):
                    raise ExecuteError("Scalar CTEs are not supported")
                step = Step.from_expression(cte.this, ctes)
                step.name = cte.alias
                ctes[step.name] = step  # type: ignore

        from_ = expression.args.get("from_")

        if isinstance(expression, exp.Select) and from_:
            if from_.args.get("joins"):
                raise ExecuteError("Nested joins are not supported")
            step = Scan.from_expression(from_.this, ctes)
        elif isinstance(expression, exp.SetOperation):
            step = SetOperation.from_expression(expression, ctes)
        else:
            step = Scan()

        joins: list[exp.Join] | None = expression.args.get("joins")

        if joins is not None:
            join = Join.from_joins(joins, ctes)
            join.name = step.name
            join.source_name = step.name
            join.add_dependency(step)
            step = join

        # final selects in this chain of steps representing a select
        projections: list[exp.Expr] = []
        # intermediate computations of agg funcs eg x + 1 in SUM(x + 1)
        operands: dict[exp.Expr, str] = {}
        aggregations: dict[exp.Expr, None] = {}
        group: exp.Group | None = expression.args.get("group")
        if group is not None and (
            group.args.get("grouping_sets")
            or group.args.get("cube")
            or group.args.get("rollup")
            or group.args.get("totals")
            or group.args.get("all")
            or any(e.find(exp.Rollup, exp.Cube, exp.GroupingSets) for e in group.expressions)
        ):
            raise ExecuteError(f"Unsupported GROUP BY modifier: {group.sql()}")
        having: exp.Having | None = expression.args.get("having")
        used_agg_names: set[str] = {f"_g{i}" for i in range(len(group.expressions) if group else 0)}
        agg_col_ids: set[int] = set()
        next_operand_name = name_sequence("_a_")
        next_agg_name = name_sequence("_agg_")

        def alloc_agg_name(next_name: t.Callable[[], str]) -> str:
            agg_name = next_name()
            while agg_name in used_agg_names:
                agg_name = next_name()
            used_agg_names.add(agg_name)
            return agg_name

        def _filter_condition(agg: exp.AggFunc) -> exp.Expr | None:
            cur: exp.Expr = agg
            while (
                isinstance(
                    cur.parent, (exp.Paren, exp.WithinGroup, exp.IgnoreNulls, exp.RespectNulls)
                )
                and cur.arg_key == "this"
            ):
                cur = cur.parent
            if isinstance(cur.parent, exp.Filter) and cur.arg_key == "this":
                where = cur.parent.expression
                if isinstance(where, exp.Where):
                    return where.this
            return None

        def extract_agg_operands(expression: exp.Expr) -> bool:
            agg_funcs = tuple(find_all_in_scope(expression, exp.AggFunc))
            if agg_funcs:
                aggregations[expression] = None

            for agg in agg_funcs:
                filter_cond = _filter_condition(agg)
                for operand in agg.unnest_operands():
                    unwrapped_op = operand
                    while isinstance(unwrapped_op, (exp.IgnoreNulls, exp.RespectNulls)):
                        if unwrapped_op.this is None:
                            break
                        unwrapped_op = unwrapped_op.this.unnest()
                    raw_targets = (
                        unwrapped_op.expressions
                        if isinstance(unwrapped_op, exp.Distinct)
                        else [unwrapped_op]
                    )

                    for raw_target in raw_targets:
                        target = raw_target.unnest()
                        while isinstance(target, (exp.IgnoreNulls, exp.RespectNulls)):
                            if target.this is None:
                                break
                            target = target.this.unnest()
                        if isinstance(target, exp.Column):
                            continue
                        operand_expr = (
                            exp.If(this=filter_cond.copy(), true=target.copy())
                            if filter_cond is not None
                            and not isinstance(
                                target, (exp.Star, exp.Literal, exp.Null, exp.Boolean)
                            )
                            else target
                        )
                        if operand_expr not in operands:
                            operands[operand_expr] = next_operand_name()

                        target.replace(exp.column(operands[operand_expr], quoted=True))

            for filt in find_all_in_scope(expression, exp.Filter):
                where = filt.expression
                if isinstance(where, exp.Where) and where.this is not None:
                    cond = where.this
                    if not isinstance(cond, exp.Column):
                        if cond not in operands:
                            operands[cond] = next_operand_name()

                        cond.replace(exp.column(operands[cond], quoted=True))

            return bool(agg_funcs)

        def extract_aggs(
            expression: exp.Expr,
            table_name: str | None,
            prefix: str | None = None,
            agg_roots: list[exp.Expr] | None = None,
        ) -> exp.Expr:
            roots = _find_aggregate_roots(expression) if agg_roots is None else agg_roots
            if not roots:
                return expression

            next_name = name_sequence(prefix) if prefix else next_agg_name
            for agg in roots:
                agg_name = alloc_agg_name(next_name)
                col = exp.column(agg_name, table_name, quoted=True)
                agg_col_ids.add(id(col))
                if agg is expression:
                    expression = col
                else:
                    agg.replace(col)
                extract_agg_operands(exp.alias_(agg, agg_name, quoted=True))

            return expression

        def set_ops_and_aggs(step) -> None:
            step.operands = tuple(alias(operand, alias_) for operand, alias_ in operands.items())
            step.aggregations = list(aggregations)

        for e in expression.expressions:
            agg_roots = _find_aggregate_roots(e)
            if not agg_roots:
                projections.append(e)
            elif len(agg_roots) == 1 and agg_roots[0] is e.unalias():
                out_name = e.alias_or_name
                if out_name and out_name not in used_agg_names:
                    used_agg_names.add(out_name)
                    col = exp.column(out_name, step.name, quoted=True)
                    agg_col_ids.add(id(col))
                    projections.append(col)
                    extract_agg_operands(e)
                else:
                    agg_name = alloc_agg_name(next_agg_name)
                    col = exp.column(agg_name, step.name, quoted=True)
                    agg_col_ids.add(id(col))
                    projections.append(exp.alias_(col, out_name, quoted=True) if out_name else col)
                    extract_agg_operands(exp.alias_(e.unalias(), agg_name, quoted=True))
            else:
                projections.append(extract_aggs(e, step.name, agg_roots=agg_roots))

        where: exp.Where | None = expression.args.get("where")

        if where is not None:
            step.condition = where.this

        intermediate: dict[exp.Expr, str] = {}
        bare_names: dict[str, str | None] = {}

        def replace_group_refs(
            target: exp.Expr, table_name: str | None, allow_bare_name: bool = False
        ) -> exp.Expr:
            replaced: set[int] = set()

            for node in walk_in_scope(
                target, prune=lambda n: id(n) in replaced or id(n) in agg_col_ids
            ):
                if id(node) in agg_col_ids:
                    continue
                name = intermediate.get(node) or (
                    bare_names.get(node.name)
                    if allow_bare_name and isinstance(node, exp.Column) and not node.table
                    else None
                )
                if name:
                    col = exp.column(name, table_name, quoted=True)
                    if node is target:
                        return col
                    node.replace(col)
                    replaced.add(id(node))

            for subquery in find_all_in_scope(target, *exp.UNWRAPPED_QUERIES):
                sub_scope = build_scope(subquery)
                if sub_scope:
                    for col in sub_scope.external_columns:
                        name = intermediate.get(col)
                        if name:
                            col.replace(exp.column(name, table_name, quoted=True))

            return target

        if group is not None or aggregations or having is not None:
            aggregate = Aggregate()
            aggregate.source = step.name
            aggregate.name = step.name

            if having is not None:
                aggregate.condition = extract_aggs(having.this, step.name, "_h_")

            set_ops_and_aggs(aggregate)

            # give aggregates names and replace projections with references to them
            aggregate.group = {
                f"_g{i}": e for i, e in enumerate(group.expressions if group else [])
            }

            for k, v in aggregate.group.items():
                unwrapped = v.unnest()
                if isinstance(unwrapped, exp.CONSTANTS):
                    continue
                intermediate[v] = k
                intermediate[unwrapped] = k
                if isinstance(unwrapped, exp.Column):
                    if unwrapped.name in bare_names:
                        bare_names[unwrapped.name] = None
                    else:
                        bare_names[unwrapped.name] = k

            for i, projection in enumerate(projections):
                projections[i] = replace_group_refs(projection, step.name)

            if aggregate.condition:
                aggregate.condition = replace_group_refs(
                    aggregate.condition, step.name, allow_bare_name=True
                )

            aggregate.add_dependency(step)
            step = aggregate
        else:
            aggregate = None

        # Plan DISTINCT before ORDER BY, since Aggregate sorts by its own group key
        distinct_output_exprs: dict[str, exp.Expr] = {}
        distinct_arg = (
            expression.args.get("distinct") if isinstance(expression, exp.Select) else None
        )
        if isinstance(distinct_arg, exp.Distinct) and distinct_arg.args.get("on"):
            raise ExecuteError("DISTINCT ON is not supported")
        if distinct_arg:
            distinct = Aggregate()
            distinct.source = step.name
            distinct.name = step.name
            distinct_exprs = projections or expression.expressions
            output_name_counts = Counter(e.alias_or_name for e in distinct_exprs)
            reserved_distinct_names = {name for name in output_name_counts if name}
            next_distinct_name = name_sequence("_d")
            distinct.group = {}
            distinct_projections: list[exp.Expr] = []
            for e in distinct_exprs:
                out_name = e.alias_or_name
                unaliased = e.unalias()
                if out_name:
                    distinct_output_exprs[out_name] = unaliased
                if (
                    out_name
                    and output_name_counts[out_name] == 1
                    and out_name not in distinct.group
                ):
                    key = out_name
                else:
                    key = next_distinct_name()
                    while key in reserved_distinct_names or key in distinct.group:
                        key = next_distinct_name()
                distinct.group[key] = unaliased
                col = exp.column(key, step.name, quoted=True)
                distinct_projections.append(
                    col
                    if key == out_name or not out_name
                    else exp.alias_(col, out_name, quoted=True)
                )
            projections = distinct_projections
            distinct.add_dependency(step)
            step = distinct
        else:
            distinct = None

        order: exp.Order | None = expression.args.get("order")

        if order is not None:
            if any(ordered.args.get("with_fill") for ordered in order.expressions):
                raise ExecuteError("ORDER BY WITH FILL is not supported")
            if aggregate is not None:
                for i, ordered in enumerate(order.expressions):
                    ordered.set("this", extract_aggs(ordered.this, aggregate.name, f"_o_{i}_"))
                    if intermediate:
                        ordered.set("this", replace_group_refs(ordered.this, aggregate.name))

                set_ops_and_aggs(aggregate)

            if distinct is not None:
                used_distinct_names = (
                    set(distinct.group)
                    | set(distinct_output_exprs)
                    | {agg.alias_or_name for agg in distinct.aggregations}
                )
                next_distinct_order_name = name_sequence("_o_")
                for i, ordered in enumerate(order.expressions):
                    key = ordered.this
                    group_name = next((n for n, e in distinct.group.items() if e == key), None)
                    if group_name:
                        key.replace(exp.column(group_name, step.name, quoted=True))
                        continue

                    # a bare column is a reference to an output name
                    if (
                        isinstance(key, exp.Column)
                        and not key.table
                        and key.name in distinct_output_exprs
                    ):
                        continue

                    key = key.copy()
                    for node in [
                        n
                        for n in walk_in_scope(key)
                        if isinstance(n, exp.Column)
                        and not n.table
                        and n.name in distinct_output_exprs
                    ]:
                        node.replace(distinct_output_exprs[node.name].copy())

                    # the key has no single value once DISTINCT collapses rows; follow
                    # duckdb/sqlite and take an arbitrary one
                    if not isinstance(key, exp.Column):
                        distinct.operands += (alias(key, f"_a_{i}"),)
                        key = exp.column(f"_a_{i}", quoted=True)

                    order_agg_name = next_distinct_order_name()
                    while order_agg_name in used_distinct_names:
                        order_agg_name = next_distinct_order_name()
                    used_distinct_names.add(order_agg_name)
                    distinct.aggregations.append(
                        exp.alias_(exp.First(this=key), order_agg_name, quoted=True)
                    )
                    ordered.this.replace(exp.column(order_agg_name, step.name, quoted=True))

            sort = Sort()
            sort.name = step.name
            sort.key = order.expressions
            sort.add_dependency(step)
            step = sort

        step.projections = projections

        limit: exp.Limit | exp.Fetch | None = expression.args.get("limit")

        if isinstance(limit, exp.Fetch):
            limit_options = limit.args.get("limit_options")
            if isinstance(limit_options, exp.LimitOptions) and (
                limit_options.args.get("percent") or limit_options.args.get("with_ties")
            ):
                raise ExecuteError("FETCH PERCENT / WITH TIES is not supported")
            step.limit = _parse_non_negative_int(
                limit.args.get("count"), f"Unsupported FETCH count: {limit.sql()}"
            )
        elif isinstance(limit, exp.Limit):
            limit_options = limit.args.get("limit_options")
            if (
                limit.args.get("expressions")
                or limit.args.get("offset")
                or (
                    isinstance(limit_options, exp.LimitOptions)
                    and (limit_options.args.get("percent") or limit_options.args.get("with_ties"))
                )
            ):
                raise ExecuteError(f"Unsupported LIMIT modifier: {limit.sql()}")
            if not limit.is_limit_all:
                step.limit = _parse_non_negative_int(
                    limit.expression, f"Unsupported LIMIT expression: {limit.sql()}"
                )
        elif limit is not None:
            raise ExecuteError(f"Unsupported LIMIT clause: {limit.sql()}")

        offset: exp.Offset | None = expression.args.get("offset")

        if offset is not None:
            if offset.args.get("expressions"):
                raise ExecuteError(f"Unsupported OFFSET modifier: {offset.sql()}")
            step.offset = _parse_non_negative_int(
                offset.expression, f"Unsupported OFFSET expression: {offset.sql()}"
            )

        return step

    def __init__(self) -> None:
        self.name: str | None = None
        self.dependencies: set[Step] = set()
        self.dependents: set[Step] = set()
        self.projections: Sequence[exp.Expr] = []
        self.limit: float = math.inf
        self.offset: int = 0
        self.condition: exp.Expr | None = None

    def add_dependency(self, dependency: Step) -> None:
        self.dependencies.add(dependency)
        dependency.dependents.add(self)

    def __repr__(self) -> str:
        return self.to_s()

    def to_s(self, level: int = 0) -> str:
        indent = "  " * level
        nested = f"{indent}    "

        context = self._to_s(f"{nested}  ")

        if context:
            context = [f"{nested}Context:"] + context

        lines = [
            f"{indent}- {self.id}",
            *context,
            f"{nested}Projections:",
        ]

        for expression in self.projections:
            lines.append(f"{nested}  - {expression.sql()}")

        if self.condition:
            lines.append(f"{nested}Condition: {self.condition.sql()}")

        if self.limit is not math.inf:
            lines.append(f"{nested}Limit: {self.limit}")

        if self.offset:
            lines.append(f"{nested}Offset: {self.offset}")

        if self.dependencies:
            lines.append(f"{nested}Dependencies:")
            for dependency in self.dependencies:
                lines.append("  " + dependency.to_s(level + 1))

        return "\n".join(lines)

    @property
    def type_name(self) -> str:
        return self.__class__.__name__

    @property
    def id(self) -> str:
        name = self.name
        name = f" {name}" if name else ""
        return f"{self.type_name}:{name} ({id(self)})"

    def _to_s(self, _indent: str) -> list[str]:
        return []


class Scan(Step):
    @classmethod
    def from_expression(cls, expression: exp.Expr, ctes: dict[str, Step] | None = None) -> Step:
        if expression.args.get("sample"):
            raise ExecuteError("TABLESAMPLE is not supported")
        if isinstance(expression, exp.Pivot) or expression.args.get("pivots"):
            raise ExecuteError("PIVOT / UNPIVOT is not supported")
        if expression.args.get("match"):
            raise ExecuteError("MATCH_RECOGNIZE is not supported")
        if expression.args.get("connect"):
            raise ExecuteError("CONNECT BY is not supported")
        if expression.args.get("laterals") or isinstance(expression, exp.Lateral):
            raise ExecuteError("LATERAL is not supported")
        if expression.args.get("joins"):
            raise ExecuteError("Nested joins are not supported")
        table: exp.Expr = expression
        alias_ = expression.alias_or_name

        if isinstance(expression, exp.Subquery):
            check_subquery_modifiers(expression)
            table = expression.this
            step = Step.from_expression(table, ctes)
            step.name = alias_
            return step

        step = Scan()
        step.name = alias_
        step.source = expression
        if ctes and table.name in ctes:
            step.add_dependency(ctes[table.name])

        return step

    def __init__(self) -> None:
        super().__init__()
        self.source: exp.Expr | None = None

    def _to_s(self, indent: str) -> list[str]:
        return [f"{indent}Source: {self.source.sql() if self.source else '-static-'}"]  # type: ignore


class Join(Step):
    @classmethod
    def from_joins(cls, joins: Iterable[exp.Join], ctes: dict[str, Step] | None = None) -> Join:
        step = Join()

        for join in joins:
            if join.method in ("POSITIONAL", "ASOF", "NATURAL"):
                raise ExecuteError(f"{join.method} JOIN is not supported")
            if join.kind in ("PASTE", "ARRAY", "ASOF", "ANY"):
                raise ExecuteError(f"{join.kind} JOIN is not supported")
            if join.args.get("nearest"):
                raise ExecuteError("NEAREST JOIN is not supported")
            if join.args.get("match_condition"):
                raise ExecuteError("MATCH_CONDITION is not supported")
            if join.args.get("pivots"):
                raise ExecuteError("PIVOT / UNPIVOT is not supported")
            if join.args.get("joins"):
                raise ExecuteError("Nested joins are not supported")
            if join.args.get("using"):
                raise ExecuteError("JOIN USING is not supported")
            if isinstance(join.this, exp.Lateral):
                raise ExecuteError("LATERAL / APPLY join is not supported")
            source_key, join_key, condition = join_condition(join)
            step.joins[join.alias_or_name] = {
                "side": join.side,
                "kind": join.kind,
                "join_key": join_key,
                "source_key": source_key,
                "condition": condition,
            }

            step.add_dependency(Scan.from_expression(join.this, ctes))

        return step

    def __init__(self) -> None:
        super().__init__()
        self.source_name: str | None = None
        self.joins: dict[str, dict[str, str | None | list[str] | exp.Expr | list[exp.Expr]]] = {}

    def _to_s(self, indent: str) -> list[str]:
        lines = [f"{indent}Source: {self.source_name or self.name}"]
        for name, join in self.joins.items():
            kind = join.get("kind")
            side = join.get("side") or ""
            if kind in ("SEMI", "ANTI"):
                join_type = f"{side} {kind}".strip()
            else:
                join_type = str(side or "INNER")
            lines.append(f"{indent}{name}: {join_type}")
            join_key = ", ".join(str(key) for key in t.cast(list[str], join.get("join_key") or []))
            if join_key:
                lines.append(f"{indent}Key: {join_key}")
            if join.get("condition"):
                lines.append(f"{indent}On: {join['condition'].sql()}")  # type: ignore
        return lines


class Aggregate(Step):
    def __init__(self) -> None:
        super().__init__()
        self.aggregations: list[exp.Expr] = []
        self.operands: tuple[exp.Expr, ...] = ()
        self.group: dict[str, exp.Expr] = {}
        self.source: str | None = None

    def _to_s(self, indent: str) -> list[str]:
        lines = [f"{indent}Aggregations:"]

        for expression in self.aggregations:
            lines.append(f"{indent}  - {expression.sql()}")

        if self.group:
            lines.append(f"{indent}Group:")
            for expression in self.group.values():
                lines.append(f"{indent}  - {expression.sql()}")
        if self.condition:
            lines.append(f"{indent}Having:")
            lines.append(f"{indent}  - {self.condition.sql()}")
        if self.operands:
            lines.append(f"{indent}Operands:")
            for expression in self.operands:
                lines.append(f"{indent}  - {expression.sql()}")

        return lines


class Sort(Step):
    def __init__(self) -> None:
        super().__init__()
        self.key: list[exp.Expr] | None = None

    def _to_s(self, indent: str) -> list[str]:
        lines = [f"{indent}Key:"]

        for expression in self.key:  # type: ignore
            lines.append(f"{indent}  - {expression.sql()}")

        return lines


class SetOperation(Step):
    def __init__(
        self,
        op: type[exp.Expr],
        left: str,
        right: str,
        distinct: bool = False,
        left_step: Step | None = None,
        right_step: Step | None = None,
    ) -> None:
        super().__init__()
        self.op: type[exp.Expr] = op
        self.left: str = left
        self.right: str = right
        self.distinct: bool = distinct
        self.left_step: Step | None = left_step
        self.right_step: Step | None = right_step

    @classmethod
    def from_expression(
        cls, expression: exp.Expr, ctes: dict[str, Step] | None = None
    ) -> SetOperation:
        assert isinstance(expression, exp.SetOperation)
        if (
            expression.args.get("by_name")
            or expression.args.get("on")
            or expression.args.get("side")
            or expression.args.get("kind")
        ):
            raise ExecuteError("Set operation BY NAME / modifiers are not supported")

        left = Step.from_expression(expression.left, ctes)
        # SELECT 1 UNION SELECT 2  <-- these subqueries don't have names
        left.name = left.name or "left"
        right = Step.from_expression(expression.right, ctes)
        right.name = right.name or "right"
        step = cls(
            op=expression.__class__,
            left=left.name,
            right=right.name,
            distinct=bool(expression.args.get("distinct")),
            left_step=left,
            right_step=right,
        )

        step.add_dependency(left)
        step.add_dependency(right)

        return step

    def _to_s(self, indent: str) -> list[str]:
        lines: list[str] = []
        if self.distinct:
            lines.append(f"{indent}Distinct: {self.distinct}")
        return lines

    @property
    def type_name(self) -> str:
        return self.op.__name__
