from __future__ import annotations

import unittest

import sqlglot
from sqlglot import Dialect, ErrorLevel, exp
from sqlglot.errors import UnsupportedError
from sqlglot.optimizer.annotate_types import TypeAnnotator, annotate_types
from sqlglot.schema import MappingSchema
from sqlglot.typing.hive import EXPRESSION_METADATA as HIVE_EXPRESSION_METADATA


class TestRegressionsC4GlobalStatePollution(unittest.TestCase):
    def test_c4_1_mapping_schema_name_cache_separates_quoted_and_unquoted(self) -> None:
        # Table has BOTH quoted "MyCol" (INT) and unquoted mycol (VARCHAR) in Postgres
        schema = MappingSchema({"t": {'"MyCol"': "INT", "mycol": "VARCHAR"}}, dialect="postgres")

        # Quoted lookup first must NOT poison subsequent unquoted lookup
        quoted_col = exp.column(exp.Identifier(this="MyCol", quoted=True))
        unquoted_col = exp.column(exp.Identifier(this="MyCol", quoted=False))

        self.assertEqual(schema.get_column_type("t", quoted_col), exp.DataType.build("INT"))
        self.assertEqual(schema.get_column_type("t", unquoted_col), exp.DataType.build("VARCHAR"))

        # Reverse order on a fresh schema: unquoted first must NOT poison quoted
        schema2 = MappingSchema({"t": {'"MyCol"': "INT", "mycol": "VARCHAR"}}, dialect="postgres")
        self.assertEqual(schema2.get_column_type("t", unquoted_col), exp.DataType.build("VARCHAR"))
        self.assertEqual(schema2.get_column_type("t", quoted_col), exp.DataType.build("INT"))

    def test_c4_2_mapping_schema_caches_separate_dialect_normalization_strategies(self) -> None:
        pg_lower = Dialect.get_or_raise("postgres")
        pg_upper = Dialect.get_or_raise("postgres,normalization_strategy=uppercase")

        schema = MappingSchema(
            {"t": {"foo": "INT", '"FOO"': "VARCHAR"}, '"T"': {'"FOO"': "DOUBLE"}},
            dialect=pg_lower,
        )

        # Table & column normalization caches must not collide across different strategies
        self.assertEqual(schema._normalize_name("Foo", dialect=pg_lower), "foo")
        self.assertEqual(schema._normalize_name("Foo", dialect=pg_upper), "FOO")
        self.assertEqual(schema._normalize_table_parts("T", dialect=pg_lower), ("t",))
        self.assertEqual(schema._normalize_table_parts("T", dialect=pg_upper), ("T",))

        # _type_mapping_cache must also isolate dialect & normalization_strategy
        t_lower = schema._to_data_type("STRUCT<A INT>", dialect=pg_lower)
        t_upper = schema._to_data_type("STRUCT<A INT>", dialect=pg_upper)
        self.assertEqual(t_lower.sql("postgres"), "STRUCT<a INT>")
        self.assertEqual(t_upper.sql("postgres"), "STRUCT<A INT>")

    def test_c4_3_datatype_singletons_and_schema_cache_never_mutated(self) -> None:
        # 1. Hive/Spark EXPRESSION_METADATA global DataType singletons must not be mutated
        hive_arr = HIVE_EXPRESSION_METADATA[exp.RegexpSplit]["returns"]
        hive_map = HIVE_EXPRESSION_METADATA[exp.StrToMap]["returns"]
        self.assertIsInstance(hive_arr, exp.DataType)
        self.assertIsInstance(hive_map, exp.DataType)
        assert isinstance(hive_arr, exp.DataType)
        assert isinstance(hive_map, exp.DataType)
        self.assertIsNone(hive_arr.parent)
        self.assertIsNone(hive_map.parent)

        e1 = annotate_types(
            sqlglot.parse_one("SELECT SPLIT(a, ','), STR_TO_MAP(a)", dialect="spark"),
            dialect="spark",
        )
        t_arr = e1.expressions[0].type
        t_map = e1.expressions[1].type
        self.assertIsNot(t_arr, hive_arr)
        self.assertIsNot(t_map, hive_map)

        # Mutating returned/annotated DataType must NOT pollute global metadata or subsequent queries
        assert t_arr is not None
        t_arr.set("this", exp.DType.TEXT)
        e2 = annotate_types(
            sqlglot.parse_one("SELECT SPLIT(a, ',')", dialect="spark"), dialect="spark"
        )
        self.assertEqual(e2.expressions[0].type, exp.DataType.from_str("ARRAY<STRING>"))
        self.assertEqual(hive_arr, exp.DataType.from_str("ARRAY<STRING>"))

        # 2. MappingSchema.get_column_type / get_udf_type / DuckDB add_months must not mutate cached DataTypes
        schema = MappingSchema(
            {"t": {"d": "DATE"}},
            udf_mapping={"my_udf": exp.DataType.build("DATE")},
            dialect="duckdb",
        )
        expr = annotate_types(
            sqlglot.parse_one("SELECT ADD_MONTHS(d, 1) FROM t", dialect="snowflake"),
            schema=schema,
            dialect="snowflake",
        )
        _ = expr.sql("duckdb")
        col_type_a = schema.get_column_type("t", "d")
        col_type_b = schema.get_column_type("t", "d")
        self.assertIsNone(col_type_a.parent)
        self.assertIsNot(col_type_a, col_type_b)
        col_type_a.set("this", exp.DType.INT)
        self.assertEqual(schema.get_column_type("t", "d"), exp.DataType.build("DATE"))

        udf_type_a = schema.get_udf_type("my_udf()")
        udf_type_b = schema.get_udf_type("my_udf()")
        self.assertIsNot(udf_type_a, udf_type_b)
        udf_type_a.set("this", exp.DType.INT)
        self.assertEqual(schema.get_udf_type("my_udf()"), exp.DataType.build("DATE"))

        # 3. BigQuery APPROX_TOP_COUNT must not reparent operand's `.type`
        bq_expr = annotate_types(
            sqlglot.parse_one("SELECT APPROX_TOP_COUNT(a, 2) FROM t", dialect="bigquery"),
            schema={"t": {"a": "STRING"}},
            dialect="bigquery",
        )
        approx_arg = bq_expr.expressions[0].this
        assert approx_arg.type is not None
        self.assertIsNone(approx_arg.type.parent)

    def test_c4_4_generator_no_identify_restores_flag_on_exception(self) -> None:
        gen = Dialect.get_or_raise("postgres").generator(
            identify=True, unsupported_level=ErrorLevel.RAISE
        )

        def boom() -> str:
            raise UnsupportedError("forced failure")

        with self.assertRaises(UnsupportedError):
            gen.no_identify(boom)

        self.assertTrue(gen.identify)
        self.assertEqual(gen.sql(sqlglot.parse_one("SELECT a FROM t")), 'SELECT "a" FROM "t"')

    def test_c4_5_mapping_schema_init_and_copy_do_not_alias_nested_dicts(self) -> None:
        # 1. MappingSchema(normalize=False) must not mutate caller's nested dicts
        raw: dict[str, object] = {"db": {"t1": {"a": "INT"}}}
        raw_visible: dict[str, object] = {"db": {"t1": {"a"}}}
        raw_udfs: dict[str, object] = {"db": {"f1": "INT"}}
        ms = MappingSchema(raw, visible=raw_visible, udf_mapping=raw_udfs, normalize=False)
        ms.add_table("db.t2", {"b": "VARCHAR"})
        raw_db = raw["db"]
        self.assertIsInstance(raw_db, dict)
        assert isinstance(raw_db, dict)
        self.assertNotIn("t2", raw_db)

        # 2. MappingSchema.copy() must deep-copy mapping so mutating copy never desyncs original
        orig = MappingSchema({"db": {"t1": {"a": "INT"}}})
        cloned = orig.copy()
        cloned.add_table("db.t2", {"b": "VARCHAR"})

        orig_db = orig.mapping["db"]
        self.assertIsInstance(orig_db, dict)
        assert isinstance(orig_db, dict)
        self.assertNotIn("t2", orig_db)
        self.assertEqual(orig.column_names("db.t1"), ["a"])
        self.assertEqual(orig.find(exp.to_table("db.t2"), raise_on_missing=False), None)
        self.assertEqual(cloned.column_names("db.t2"), ["b"])

    def test_c4_6_type_annotator_reuse_clears_stale_state(self) -> None:
        annotator = TypeAnnotator(schema=MappingSchema({"t": {"a": "INT"}}))
        e1 = sqlglot.parse_one("SELECT NULL AS x, a FROM t")
        annotator.annotate(e1)
        self.assertFalse(annotator._visited)
        self.assertFalse(annotator._null_expressions)

        # Reusing the same annotator on a modified / second expression must re-annotate cleanly
        e1.expressions[0].set("this", exp.Literal.string("hello"))
        annotator.annotate(e1)
        self.assertEqual(e1.expressions[0].type, exp.DataType.build("VARCHAR"))


if __name__ == "__main__":
    unittest.main()
