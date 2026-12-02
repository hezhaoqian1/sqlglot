from __future__ import annotations


from sqlglot import exp, generator
from sqlglot.dialects.dialect import mod_func_sql


class DruidGenerator(generator.Generator):
    SELECT_KINDS = ()
    TRY_SUPPORTED = False
    SUPPORTS_UESCAPE = False
    SUPPORTS_DECODE_CASE = False
    SUPPORTS_CEIL_FLOOR_SCALE = True

    AFTER_HAVING_MODIFIER_TRANSFORMS = generator.AFTER_HAVING_MODIFIER_TRANSFORMS

    # https://druid.apache.org/docs/latest/querying/sql-data-types/
    TYPE_MAPPING = {
        **generator.Generator.TYPE_MAPPING,
        exp.DType.NCHAR: "STRING",
        exp.DType.NVARCHAR: "STRING",
        exp.DType.TEXT: "STRING",
        exp.DType.UUID: "STRING",
    }

    TRANSFORMS = {
        **generator.Generator.TRANSFORMS,
        exp.CurrentTimestamp: lambda *_: "CURRENT_TIMESTAMP",
        exp.Mod: mod_func_sql,
    }

    def array_sql(self, expression: exp.Array) -> str:
        if (
            len(expression.expressions) == 1
            and isinstance(expression.expressions[0], (exp.Query, exp.Values))
            and not expression.args.get("value_constructor")
        ):
            return self.func("ARRAY", expression.expressions[0])
        return f"ARRAY[{self.expressions(expression)}]"
