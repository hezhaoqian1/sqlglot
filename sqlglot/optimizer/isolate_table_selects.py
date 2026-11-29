from __future__ import annotations

import typing as t

from sqlglot import alias, exp
from sqlglot.errors import OptimizeError
from sqlglot.optimizer.scope import traverse_scope
from sqlglot.schema import ensure_schema

if t.TYPE_CHECKING:
    from sqlglot._typing import E
    from sqlglot.schema import Schema
    from sqlglot.dialects.dialect import DialectType


def isolate_table_selects(
    expression: E,
    schema: dict[str, object] | Schema | None = None,
    dialect: DialectType = None,
) -> E:
    schema = ensure_schema(schema, dialect=dialect)

    for scope in traverse_scope(expression):
        if len(scope.selected_sources) == 1:
            continue

        for _, source in scope.selected_sources.values():
            assert source.parent

            if (
                not isinstance(source, exp.Table)
                or not schema.column_names(source)
                or source.args.get("joins")
                or source.args.get("pivots")
                or isinstance(source.parent, exp.Subquery)
                or (
                    isinstance(source.parent, exp.Join)
                    and not isinstance(source.parent.parent, exp.Select)
                )
            ):
                continue

            if not source.alias:
                raise OptimizeError("Tables require an alias. Run qualify_tables optimization.")

            table_alias = source.args.get("alias")
            alias_columns = (
                [c.copy() for c in table_alias.columns]
                if isinstance(table_alias, exp.TableAlias) and table_alias.columns
                else None
            )
            quoted = (
                True
                if isinstance(table_alias, exp.TableAlias)
                and isinstance(table_alias.this, exp.Identifier)
                and table_alias.this.quoted
                else None
            )
            inner_alias = exp.to_identifier(source.alias_or_name, quoted=quoted)
            outer_alias: str | exp.TableAlias = (
                exp.TableAlias(this=inner_alias.copy(), columns=alias_columns)
                if alias_columns or quoted
                else source.alias
            )

            source.replace(
                exp.select("*")
                .from_(
                    alias(source, inner_alias, table=True),
                    copy=False,
                )
                .subquery(outer_alias, copy=False)
            )

    return expression
