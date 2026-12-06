import collections
from decimal import Decimal
import itertools
import math

from sqlglot import exp, planner, tokens
from sqlglot.dialects.dialect import Dialect
from sqlglot.errors import ExecuteError
from sqlglot.executor.context import Context
from sqlglot.executor.env import ENV, sortable
from sqlglot.executor.table import RowReader, Table
from sqlglot.generators.python import PythonGenerator
from sqlglot.optimizer.scope import build_scope

SUBQUERY_NODES = (exp.Subquery, exp.Exists, exp.All, exp.Any)
_NO_MATCH = object()


def _make_hashable(value):
    if isinstance(value, (int, str, bytes)):
        return value
    if isinstance(value, float):
        return _NO_MATCH if math.isnan(value) else value
    if isinstance(value, Decimal):
        return _NO_MATCH if value.is_nan() else value
    if isinstance(value, list):
        items = []
        for item in value:
            hashed = _make_hashable(item)
            if hashed is _NO_MATCH:
                return _NO_MATCH
            items.append(hashed)
        return (list, tuple(items))
    if isinstance(value, tuple):
        items = []
        for item in value:
            hashed = _make_hashable(item)
            if hashed is _NO_MATCH:
                return _NO_MATCH
            items.append(hashed)
        return (tuple, tuple(items))
    if isinstance(value, dict):
        items = []
        for k, v in value.items():
            hk = _make_hashable(k)
            if hk is _NO_MATCH:
                return _NO_MATCH
            hv = _make_hashable(v)
            if hv is _NO_MATCH:
                return _NO_MATCH
            items.append((hk, hv))
        return (dict, frozenset(items))
    if isinstance(value, (set, frozenset)):
        items = []
        for item in value:
            hashed = _make_hashable(item)
            if hashed is _NO_MATCH:
                return _NO_MATCH
            items.append(hashed)
        return (set, frozenset(items))
    if isinstance(value, bytearray):
        return bytes(value)
    if value is not None and value != value:
        return _NO_MATCH
    return value


def _hash_join_key(key):
    result = []
    for value in key:
        if value is None:
            return _NO_MATCH
        hashed = _make_hashable(value)
        if hashed is _NO_MATCH:
            return _NO_MATCH
        result.append(hashed)
    return tuple(result)


class _CteBinding:
    __slots__ = ("token", "plan", "outer_scope", "cte_env", "table")

    def __init__(self, token, plan, outer_scope, cte_env):
        self.token = token
        self.plan = plan
        self.outer_scope = outer_scope
        self.cte_env = cte_env
        self.table = None


class PythonExecutor:
    def __init__(self, env=None, tables=None):
        self.generator = Python().generator(identify=True, comments=False)
        self.env = {**ENV, **(env or {})}
        self.tables = tables or {}
        self._subquery_plans = {}
        self._subquery_free_tables = {}
        self._plan_names_by_sql = {}
        self._cte_plans = {}
        self._scan_cte_env = {}
        self._subquery_cte_env = {}
        self._next_cte_token = 0
        self._outer_scope = None
        self.env.update(
            SUBQUERY_COMPARISON=self._subquery_comparison,
            SUBQUERY_EXISTS=self._subquery_exists,
            SUBQUERY_SCALAR=self._subquery_scalar,
        )

    def execute(self, plan, outer_scope=None, cte_env=None):
        prev_scan_env = self._scan_cte_env
        prev_subquery_env = self._subquery_cte_env
        prev_scope = self._outer_scope
        base_cte_env = prev_subquery_env if cte_env is None else cte_env
        step_cte_envs = {}

        if plan.ctes is not None:
            local_cte_env = dict(base_cte_env)
            cte_preceding_env = {}
            for cte in plan.ctes.expressions:
                cte_name = cte.alias
                preceding_env = dict(local_cte_env)
                cte_preceding_env[cte_name] = preceding_env
                cte_plan = self._get_cte_plan(cte.this)
                self._next_cte_token += 1
                local_cte_env[cte_name] = _CteBinding(
                    self._next_cte_token,
                    cte_plan,
                    outer_scope,
                    preceding_env,
                )
            step_cte_envs = self._map_cte_step_envs(plan, cte_preceding_env)
        else:
            local_cte_env = base_cte_env

        self._scan_cte_env = base_cte_env
        self._subquery_cte_env = local_cte_env
        self._outer_scope = outer_scope
        try:
            return self._execute(plan, local_cte_env, step_cte_envs)
        finally:
            self._scan_cte_env = prev_scan_env
            self._subquery_cte_env = prev_subquery_env
            self._outer_scope = prev_scope

    def _get_cte_plan(self, expr):
        sql = expr.sql()
        plan = self._cte_plans.get(sql)
        if plan is None:
            plan = self._cte_plans[sql] = planner.Plan(expr)
        return plan

    @staticmethod
    def _map_cte_step_envs(plan, cte_preceding_env):
        cte_roots = {}
        for node in plan.dag:
            if (
                isinstance(node, planner.Scan)
                and isinstance(node.source, exp.Table)
                and not node.source.db
                and not node.source.catalog
                and node.source.name in cte_preceding_env
            ):
                for dep in node.dependencies:
                    if dep.name == node.source.name:
                        cte_roots[dep] = node.source.name

        step_cte_envs = {}
        for root, cte_name in cte_roots.items():
            env = cte_preceding_env[cte_name]
            stack = [root]
            while stack:
                step = stack.pop()
                if step in step_cte_envs:
                    continue
                step_cte_envs[step] = env
                for dep in step.dependencies:
                    if dep not in cte_roots:
                        stack.append(dep)
        return step_cte_envs

    def _resolve_cte(self, binding):
        if binding.table is None:
            binding.table = self.execute(
                binding.plan,
                outer_scope=binding.outer_scope,
                cte_env=binding.cte_env,
            )
        return binding.table

    def _execute(self, plan, default_cte_env=None, step_cte_envs=None):
        finished = set()
        queue = set(plan.leaves)
        contexts = {}

        while queue:
            node = queue.pop()
            if step_cte_envs:
                self._subquery_cte_env = step_cte_envs.get(node, default_cte_env)
            try:
                if isinstance(node, planner.SetOperation):
                    left_table = (
                        contexts[node.left_step].tables[node.left_step.name]
                        if node.left_step is not None
                        else None
                    )
                    right_table = (
                        contexts[node.right_step].tables[node.right_step.name]
                        if node.right_step is not None
                        else None
                    )
                    context = (
                        self.context({})
                        if left_table is not None and right_table is not None
                        else self.context(
                            {
                                name: table
                                for dep in node.dependencies
                                for name, table in contexts[dep].tables.items()
                            }
                        )
                    )
                    contexts[node] = self.set_operation(node, context, left_table, right_table)
                else:
                    context = self.context(
                        {
                            name: table
                            for dep in node.dependencies
                            for name, table in contexts[dep].tables.items()
                        }
                    )

                    if isinstance(node, planner.Scan):
                        contexts[node] = self.scan(node, context)
                    elif isinstance(node, planner.Aggregate):
                        contexts[node] = self.aggregate(node, context)
                    elif isinstance(node, planner.Join):
                        contexts[node] = self.join(node, context)
                    elif isinstance(node, planner.Sort):
                        contexts[node] = self.sort(node, context)
                    else:
                        raise NotImplementedError

                if node.offset:
                    for table in set(contexts[node].tables.values()):
                        table.rows = table.rows[node.offset :]

                finished.add(node)

                for dep in node.dependents:
                    if all(d in contexts for d in dep.dependencies):
                        queue.add(dep)

                for dep in node.dependencies:
                    if all(d in finished for d in dep.dependents):
                        contexts.pop(dep)
            except Exception as e:
                raise ExecuteError(f"Step '{node.id}' failed: {e}") from e

        root = plan.root
        return contexts[root].tables[root.name]

    def generate(self, expression):
        """Convert a SQL expression into literal Python code and compile it into bytecode."""
        if not expression:
            return None

        expression = self._replace_subqueries(expression)
        sql = self.generator.generate(expression)
        return compile(sql, sql, "eval", optimize=2)

    def _replace_subqueries(self, expression):
        if not expression.find(*SUBQUERY_NODES):
            return expression

        expression = expression.copy()

        while True:
            subquery = expression.find(*SUBQUERY_NODES)

            if subquery is None:
                return expression

            target, replacement = self._compile_subquery(subquery)

            if target is expression:
                expression = replacement
            else:
                target.replace(replacement)

    def _compile_subquery(self, subquery):
        planner.check_subquery_modifiers(
            subquery if isinstance(subquery, exp.Subquery) else subquery.this
        )
        query = subquery.this.unnest()
        wrapper_scope = build_scope(exp.select(query.copy().subquery()))
        sub_scope = (
            wrapper_scope.subquery_scopes[0]
            if wrapper_scope and wrapper_scope.subquery_scopes
            else None
        )
        outer_columns = list(dict.fromkeys(sub_scope.external_columns)) if sub_scope else []
        free_tables = (
            tuple(
                dict.fromkeys(
                    source.name
                    for s in sub_scope.traverse()
                    for source in s.sources.values()
                    if isinstance(source, exp.Table)
                    and source.name
                    and not source.db
                    and not source.catalog
                )
            )
            if sub_scope
            else ()
        )

        plan = self._register_subquery(query, free_tables)
        parent = subquery.parent

        if isinstance(subquery, exp.Exists):
            return subquery, exp.func(
                "SUBQUERY_EXISTS", plan, exp.var("scope"), *outer_columns, copy=False
            )

        if len(query.selects) != 1:
            raise ExecuteError(
                f"Subquery used as an expression returned {len(query.selects)} columns"
            )

        if isinstance(subquery, (exp.All, exp.Any)):
            return self._compile_quantified(parent, subquery.key.upper(), plan, outer_columns)

        if isinstance(parent, exp.In) and subquery is parent.args.get("query"):
            return self._compile_quantified(parent, "ANY", plan, outer_columns, op="EQ")

        return subquery, exp.func(
            "SUBQUERY_SCALAR", plan, exp.var("scope"), *outer_columns, copy=False
        )

    def _compile_quantified(self, comparison, quantifier, plan, outer_columns, op=None):
        if not isinstance(comparison, (exp.Binary, exp.In)):
            raise ExecuteError(f"Unsupported {quantifier} subquery: expected a comparison")

        op_name = op or comparison.key.upper()
        if op is None and comparison.args.get("negate"):
            op_name = f"NOT {op_name}"

        return comparison, exp.func(
            "SUBQUERY_COMPARISON",
            comparison.this,
            plan,
            exp.var("scope"),
            exp.Literal.string(op_name),
            exp.Literal.string(quantifier),
            *outer_columns,
            copy=False,
        )

    def _register_subquery(self, query, free_tables=()):
        sql = query.sql()
        name = self._plan_names_by_sql.get(sql)

        if name is None:
            name = self._plan_names_by_sql[sql] = f"_sq_{len(self._subquery_plans)}"
            self._subquery_plans[name] = (planner.Plan(query), {})
            self._subquery_free_tables[name] = free_tables

        return exp.Literal.string(name)

    def _subquery_table(self, plan_name, scope, args):
        plan, cache = self._subquery_plans[plan_name]
        cte_env = self._subquery_cte_env
        free_tables = self._subquery_free_tables[plan_name]
        if cte_env and free_tables:
            cte_key = tuple((name, cte_env[name].token) for name in free_tables if name in cte_env)
            cache_key = (args, cte_key) if cte_key else args
        else:
            cache_key = args

        try:
            return cache[cache_key]
        except KeyError:
            pass
        except TypeError:  # an unhashable correlated value can't be memoized
            cache = None

        table = self.execute(plan, scope)

        if cache is not None:
            cache[cache_key] = table

        return table

    def _subquery_exists(self, plan_name, scope, *args):
        return bool(self._subquery_table(plan_name, scope, args).rows)

    def _subquery_scalar(self, plan_name, scope, *args):
        rows = self._subquery_table(plan_name, scope, args).rows

        if len(rows) > 1:
            raise ExecuteError("More than one row returned by a subquery used as an expression")

        return rows[0][0] if rows else None

    def _subquery_comparison(self, value, plan_name, scope, op, quantifier, *args):
        negate = op.startswith("NOT ")
        compare = self.env[op[4:] if negate else op]
        is_any = quantifier == "ANY"
        saw_null = False

        for row in self._subquery_table(plan_name, scope, args).rows:
            result = compare(value, row[0])

            if result is None:
                saw_null = True
            else:
                matched = not bool(result) if negate else bool(result)
                if matched is is_any:
                    return is_any

        return None if saw_null else not is_any

    def generate_tuple(self, expressions):
        """Convert an array of SQL expressions into tuple of Python byte code."""
        if not expressions:
            return tuple()
        return tuple(self.generate(expression) for expression in expressions)

    def context(self, tables):
        return Context(tables, env=self.env, outer=self._outer_scope)

    def table(self, expressions):
        return Table(
            expression.alias_or_name if isinstance(expression, exp.Expr) else expression
            for expression in expressions
        )

    def scan(self, step, context):
        source = step.source
        is_qualified_table = isinstance(source, exp.Table) and bool(source.db or source.catalog)

        if source and isinstance(source, exp.Expr):
            source = source.name or source.alias

        if source is None:
            context, table_iter = self.static()
        elif source in context or (not is_qualified_table and source in self._scan_cte_env):
            if source in context:
                table = context.tables[source]
            else:
                table = self._resolve_cte(self._scan_cte_env[source])
            if not step.projections and not step.condition:
                rows = (
                    table.rows[: step.offset + step.limit]
                    if not math.isinf(step.limit)
                    else list(table.rows)
                )
                return self.context({step.name: Table(table.columns, rows, table.column_range)})
            source_alias = (
                step.source.alias_or_name if isinstance(step.source, exp.Expr) else source
            )
            isolated = Table(table.columns, table.rows, table.column_range)
            context = self.context({source_alias or source: isolated})
            table_iter = context.table_iter(source_alias or source)
        else:
            context, table_iter = self.scan_table(step)

        return self.context({step.name: self._project_and_filter(context, step, table_iter)})

    def _project_and_filter(self, context, step, table_iter):
        sink = self.table(step.projections if step.projections else context.columns)
        condition = self.generate(step.condition)
        projections = self.generate_tuple(step.projections)

        for reader in table_iter:
            if len(sink) >= step.offset + step.limit:
                break

            if condition and not context.eval(condition):
                continue

            if projections:
                sink.append(context.eval_tuple(projections))
            else:
                sink.append(reader.row)

        return sink

    def static(self):
        return self.context({}), [RowReader(())]

    def scan_table(self, step):
        table = self.tables.find(step.source)
        table = Table(table.columns, table.rows, table.column_range)
        context = self.context({step.source.alias_or_name: table})
        return context, iter(table)

    def join(self, step, context):
        source = step.source_name

        source_table = context.tables[source]
        source_context = self.context({source: source_table})
        column_ranges = {source: range(0, len(source_table.columns))}

        for name, join in step.joins.items():
            kind = join.get("kind") or ""
            side = join.get("side") or ""
            is_semi_or_anti = kind in ("SEMI", "ANTI")
            if is_semi_or_anti and side not in ("", "LEFT"):
                raise ExecuteError(f"Unsupported join type: {side} {kind}")

            table = context.tables[name]
            start = max(r.stop for r in column_ranges.values())
            if is_semi_or_anti:
                cond_column_ranges = {
                    **column_ranges,
                    name: range(start, len(table.columns) + start),
                }
            else:
                column_ranges[name] = range(start, len(table.columns) + start)
                cond_column_ranges = column_ranges
            join_context = self.context({name: table})
            condition = self.generate(join["condition"])
            condition_context = (
                self.context(
                    {
                        col_name: Table(
                            source_context.columns + join_context.columns,
                            column_range=column_range,
                        )
                        for col_name, column_range in cond_column_ranges.items()
                    }
                )
                if condition
                else None
            )

            if join.get("source_key"):
                table = self.hash_join(
                    join, source_context, join_context, condition, condition_context
                )
            else:
                table = self.nested_loop_join(
                    join, source_context, join_context, condition, condition_context
                )

            source_context = self.context(
                {
                    col_name: Table(table.columns, table.rows, column_range)
                    for col_name, column_range in column_ranges.items()
                }
            )
        if not step.condition and not step.projections:
            return source_context

        sink = self._project_and_filter(
            source_context,
            step,
            (reader for reader, _ in iter(source_context)),
        )

        if step.projections:
            return self.context({step.name: sink})
        else:
            return self.context(
                {
                    name: Table(table.columns, sink.rows, table.column_range)
                    for name, table in source_context.tables.items()
                }
            )

    @staticmethod
    def _join_matches(row, condition, condition_context):
        if not condition:
            return True

        condition_context.set_row(row)
        return bool(condition_context.eval(condition))

    def nested_loop_join(self, join, source_context, join_context, condition, condition_context):
        source_rows = source_context.table.rows
        join_rows = join_context.table.rows
        kind = join.get("kind") or ""
        if kind in ("SEMI", "ANTI"):
            want_matched = kind == "SEMI"
            rows = []
            for source_row in source_rows:
                matched = False
                for join_row in join_rows:
                    if self._join_matches(source_row + join_row, condition, condition_context):
                        matched = True
                        break
                if matched is want_matched:
                    rows.append(source_row)
            return Table(source_context.columns, rows=rows)

        table = Table(source_context.columns + join_context.columns)
        matched_source = set()
        matched_join = set()

        for source_index, source_row in enumerate(source_rows):
            for join_index, join_row in enumerate(join_rows):
                row = source_row + join_row
                if self._join_matches(row, condition, condition_context):
                    table.append(row)
                    matched_source.add(source_index)
                    matched_join.add(join_index)

        self._append_unmatched_join_rows(
            table, join, source_rows, join_rows, matched_source, matched_join
        )

        return table

    def hash_join(self, join, source_context, join_context, condition, condition_context):
        source_key = self.generate_tuple(join["source_key"])
        join_key = self.generate_tuple(join["join_key"])
        results = collections.defaultdict(lambda: ([], []))

        for index, (reader, ctx) in enumerate(source_context):
            key = _hash_join_key(ctx.eval_tuple(source_key))
            if key is not _NO_MATCH:
                results[key][0].append((index, reader.row))
        for index, (reader, ctx) in enumerate(join_context):
            key = _hash_join_key(ctx.eval_tuple(join_key))
            if key is not _NO_MATCH:
                results[key][1].append((index, reader.row))

        kind = join.get("kind") or ""
        if kind in ("SEMI", "ANTI"):
            matched_source = set()
            for source_group, join_group in results.values():
                if not join_group:
                    continue
                if not condition:
                    for source_index, _ in source_group:
                        matched_source.add(source_index)
                else:
                    for source_index, source_row in source_group:
                        for _, join_row in join_group:
                            if self._join_matches(
                                source_row + join_row, condition, condition_context
                            ):
                                matched_source.add(source_index)
                                break

            source_rows = source_context.table.rows
            want_matched = kind == "SEMI"
            rows = [
                row
                for index, row in enumerate(source_rows)
                if (index in matched_source) is want_matched
            ]
            return Table(source_context.columns, rows=rows)

        table = Table(source_context.columns + join_context.columns)
        matched_source = set()
        matched_join = set()

        for source_group, join_group in results.values():
            for (source_index, source_row), (join_index, join_row) in itertools.product(
                source_group, join_group
            ):
                row = source_row + join_row
                if self._join_matches(row, condition, condition_context):
                    table.append(row)
                    matched_source.add(source_index)
                    matched_join.add(join_index)

        self._append_unmatched_join_rows(
            table,
            join,
            source_context.table.rows,
            join_context.table.rows,
            matched_source,
            matched_join,
        )

        return table

    @staticmethod
    def _append_unmatched_join_rows(
        table, join, source_rows, join_rows, matched_source, matched_join
    ):
        side = join.get("side")
        if side in ("LEFT", "FULL"):
            join_nulls = (None,) * (len(table.columns) - len(source_rows[0]) if source_rows else 0)
            for index, row in enumerate(source_rows):
                if index not in matched_source:
                    table.append(row + join_nulls)

        if side in ("RIGHT", "FULL"):
            source_width = len(table.columns) - (len(join_rows[0]) if join_rows else 0)
            source_nulls = (None,) * source_width
            for index, row in enumerate(join_rows):
                if index not in matched_join:
                    table.append(source_nulls + row)

    def aggregate(self, step, context):
        group_by = self.generate_tuple(step.group.values())
        aggregations = self.generate_tuple(step.aggregations)
        operands = self.generate_tuple(step.operands)

        if operands:
            operand_table = Table(self.table(step.operands).columns)

            for reader, ctx in context:
                operand_table.append(ctx.eval_tuple(operands))

            width = len(context.columns)
            all_columns = context.columns + operand_table.columns
            rows = [a + b for a, b in zip(context.table.rows, operand_table.rows)]

            operand_table = Table(
                all_columns,
                rows,
                range(width, width + len(operand_table.columns)),
            )

            context = self.context(
                {
                    **{
                        name: Table(
                            all_columns,
                            rows,
                            table.column_range
                            if table.column_range is not None
                            else range(0, width),
                        )
                        for name, table in context.tables.items()
                        if name is not None
                    },
                    None: operand_table,
                }
            )
        elif group_by:
            rows = list(context.table.rows)
            context = self.context(
                {
                    name: Table(table.columns, rows, table.column_range)
                    for name, table in context.tables.items()
                }
            )

        if group_by:
            context.sort(group_by)

        group = None
        group_key = None
        start = 0
        end = 1
        length = len(context.table)
        table = self.table(list(step.group) + step.aggregations)

        def add_row():
            table.append(group + context.eval_tuple(aggregations))

        if length:
            for i in range(length):
                context.set_index(i)
                key = context.eval_tuple(group_by)
                norm_key = tuple(sortable(v) for v in key)
                if group is None:
                    group = key
                    group_key = norm_key
                end += 1
                if norm_key != group_key:
                    context.set_range(start, end - 2)
                    add_row()
                    group = key
                    group_key = norm_key
                    start = end - 2
                if not step.condition and len(table.rows) >= step.offset + step.limit:
                    break
                if i == length - 1:
                    context.set_range(start, end - 1)
                    add_row()
        elif step.limit > 0 and not group_by:
            context.set_range(0, 0)
            table.append(context.eval_tuple(aggregations))

        context = self.context({step.name: table, **{name: table for name in context.tables}})

        if step.projections or step.condition:
            return self.context(
                {step.name: self._project_and_filter(context, step, context.table_iter(step.name))}
            )
        return context

    def sort(self, step, context):
        projections = self.generate_tuple(step.projections)
        projection_columns = [p.alias_or_name for p in step.projections]
        n_input = len(context.columns)
        all_columns = list(context.columns) + projection_columns
        sink = self.table(all_columns)
        for reader, ctx in context:
            sink.append(reader.row + ctx.eval_tuple(projections))

        sort_ctx = self.context(
            {
                **{
                    name: Table(
                        all_columns,
                        sink.rows,
                        table.column_range
                        if table.column_range is not None
                        else (range(0, n_input) if n_input else None),
                    )
                    for name, table in context.tables.items()
                    if name is not None
                },
                None: sink,
            }
        )
        sort_ctx.sort(self.generate_tuple(step.key))

        if not math.isinf(step.limit):
            sort_ctx.table.rows = sort_ctx.table.rows[0 : step.offset + step.limit]

        rows = sort_ctx.table.rows

        if projection_columns:
            rows = [row[len(context.columns) : len(all_columns)] for row in rows]

        output = Table(projection_columns or context.columns, rows=rows)
        return self.context({step.name: output})

    def set_operation(self, step, context, left=None, right=None):
        left = context.tables[step.left] if left is None else left
        right = context.tables[step.right] if right is None else right

        sink = self.table(left.columns)

        if issubclass(step.op, exp.Intersect):
            right_counts = collections.Counter(
                tuple(sortable(v) for v in row) for row in right.rows
            )
            seen = set()
            for row in left.rows:
                key = tuple(sortable(v) for v in row)
                if right_counts[key] and (not step.distinct or key not in seen):
                    sink.append(row)
                    if step.distinct:
                        seen.add(key)
                    else:
                        right_counts[key] -= 1
        elif issubclass(step.op, exp.Except):
            right_counts = collections.Counter(
                tuple(sortable(v) for v in row) for row in right.rows
            )
            seen = set()
            for row in left.rows:
                key = tuple(sortable(v) for v in row)
                if right_counts[key] and not step.distinct:
                    right_counts[key] -= 1
                elif not right_counts[key] and (not step.distinct or key not in seen):
                    sink.append(row)
                    if step.distinct:
                        seen.add(key)
        elif issubclass(step.op, exp.Union) and step.distinct:
            seen = set()
            for row in itertools.chain(left.rows, right.rows):
                key = tuple(sortable(v) for v in row)
                if key not in seen:
                    seen.add(key)
                    sink.append(row)
        else:
            sink.rows = left.rows + right.rows

        if not math.isinf(step.limit):
            sink.rows = sink.rows[0 : step.offset + step.limit]

        return self.context({step.name: sink})


class Python(Dialect):
    class Tokenizer(tokens.Tokenizer):
        STRING_ESCAPES = ["\\"]

    Generator = PythonGenerator
