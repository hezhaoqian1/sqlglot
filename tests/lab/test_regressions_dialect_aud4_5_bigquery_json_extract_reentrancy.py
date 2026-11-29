import unittest

import sqlglot
from sqlglot import ErrorLevel, UnsupportedError, exp


class TestAUD45BigQueryJSONExtractReentrancy(unittest.TestCase):
    def test_nested_dquote_and_bracket_json_extract_functions(self):
        cases = [
            (
                """SELECT JSON_VALUE(JSON_VALUE(x, '$.a'), '$."b c"')""",
                """SELECT JSON_VALUE(JSON_VALUE(x, '$.a'), '$."b c"')""",
            ),
            (
                """SELECT JSON_QUERY(JSON_QUERY(x, '$."a b"'), '$."c d"')""",
                """SELECT JSON_QUERY(JSON_QUERY(x, '$."a b"'), '$."c d"')""",
            ),
            (
                """SELECT JSON_QUERY_ARRAY(JSON_VALUE(x, '$.a'), '$."b c"')""",
                """SELECT JSON_QUERY_ARRAY(JSON_VALUE(x, '$.a'), '$."b c"')""",
            ),
            (
                """SELECT JSON_VALUE(JSON_QUERY(JSON_VALUE(x, '$."a 1"'), '$."b 2"'), '$."c 3"')""",
                """SELECT JSON_VALUE(JSON_QUERY(JSON_VALUE(x, '$."a 1"'), '$."b 2"'), '$."c 3"')""",
            ),
            (
                """SELECT JSON_VALUE(JSON_EXTRACT(x, "$['a b']"), '$."c d"')""",
                """SELECT JSON_VALUE(JSON_EXTRACT(x, '$[\\'a b\\']'), '$."c d"')""",
            ),
            (
                """SELECT JSON_EXTRACT(JSON_VALUE(x, '$."a b"'), "$['c d']")""",
                """SELECT JSON_EXTRACT(JSON_VALUE(x, '$."a b"'), '$[\\'c d\\']')""",
            ),
            (
                """SELECT JSON_VALUE(JSON_EXTRACT_SCALAR(x, "$['a b']"), '$."c d"')""",
                """SELECT JSON_VALUE(JSON_EXTRACT_SCALAR(x, '$[\\'a b\\']'), '$."c d"')""",
            ),
            (
                """SELECT JSON_VALUE(JSON_EXTRACT_ARRAY(x, "$['a b']")[0], '$."c d"')""",
                """SELECT JSON_VALUE(JSON_EXTRACT_ARRAY(x, '$[\\'a b\\']')[0], '$."c d"')""",
            ),
            (
                """SELECT JSON_VALUE_ARRAY(x, '$."a b"')""",
                """SELECT JSON_VALUE_ARRAY(x, '$."a b"')""",
            ),
            (
                """SELECT JSON_EXTRACT_STRING_ARRAY(x, "$['a b']")""",
                """SELECT JSON_VALUE_ARRAY(x, '$."a b"')""",
            ),
            (
                """SELECT JSON_VALUE(JSON_VALUE_ARRAY(x, '$."a b"')[0], '$."c d"')""",
                """SELECT JSON_VALUE(JSON_VALUE_ARRAY(x, '$."a b"')[0], '$."c d"')""",
            ),
            (
                """SELECT JSON_VALUE(x, CONCAT('$.', JSON_EXTRACT(y, "$['a b']")))""",
                """SELECT JSON_VALUE(x, CONCAT('$.', JSON_EXTRACT(y, '$[\\'a b\\']')))""",
            ),
        ]

        for sql, expected in cases:
            with self.subTest(sql=sql):
                self.assertEqual(sqlglot.parse_one(sql, read="bigquery").sql("bigquery"), expected)

        # Unrelated JSONPath inside JSON_VALUE's first argument must not see leaked False state.
        nested_path = exp.JSONExtractScalar(
            this=exp.Anonymous(
                this="CUSTOM_JSON",
                expressions=[
                    exp.column("x"),
                    exp.JSONPath(expressions=[exp.JSONPathRoot(), exp.JSONPathKey(this="a b")]),
                ],
            ),
            expression=exp.JSONPath(expressions=[exp.JSONPathRoot(), exp.JSONPathKey(this="c d")]),
        )
        nested_path.meta["bigquery_name"] = "JSON_VALUE"
        self.assertEqual(
            nested_path.sql("bigquery"),
            """JSON_VALUE(CUSTOM_JSON(x, '$[\\'a b\\']'), '$."c d"')""",
        )

        # Inner JSON_EXTRACT inside outer JSON_VALUE's path arg must isolate its own `this` arg
        inner_custom = exp.Anonymous(
            this="CUSTOM_JSON",
            expressions=[
                exp.column("y"),
                exp.JSONPath(expressions=[exp.JSONPathRoot(), exp.JSONPathKey(this="a b")]),
            ],
        )
        inner_ext = exp.JSONExtract(
            this=inner_custom,
            expression=exp.JSONPath(expressions=[exp.JSONPathRoot(), exp.JSONPathKey(this="c d")]),
        )
        outer_val = exp.JSONExtractScalar(this=exp.column("x"), expression=inner_ext)
        outer_val.meta["bigquery_name"] = "JSON_VALUE"
        self.assertEqual(
            outer_val.sql("bigquery"),
            """JSON_VALUE(x, JSON_EXTRACT(CUSTOM_JSON(y, '$[\\'a b\\']'), '$[\\'c d\\']'))""",
        )

        # Malformed JSONExtract(this=None, ...) must not emit a stray leading comma
        missing_this = exp.JSONExtract(
            this=None,
            expression=exp.JSONPath(expressions=[exp.JSONPathRoot(), exp.JSONPathKey(this="a b")]),
        )
        self.assertEqual(missing_this.sql("bigquery"), """JSON_EXTRACT('$[\\'a b\\']')""")

    def test_exception_inside_json_value_does_not_poison_generator_instance(self):
        gen = sqlglot.Dialect.get_or_raise("bigquery").generator(
            unsupported_level=ErrorLevel.IMMEDIATE
        )
        # Immediate UnsupportedError while generating the path argument inside JSON_VALUE
        bad_path = sqlglot.parse_one("""SELECT JSON_VALUE(x, '$..a')""", read="bigquery")
        with self.assertRaises(UnsupportedError):
            gen.generate(bad_path)
        self.assertTrue(gen._quote_json_path_key_using_brackets)

        # Immediate UnsupportedError while generating the document argument inside JSON_VALUE
        bad_doc = sqlglot.parse_one(
            """SELECT JSON_VALUE(JSON_VALUE(x, '$..a'), '$."b c"')""", read="bigquery"
        )
        with self.assertRaises(UnsupportedError):
            gen.generate(bad_doc)
        self.assertTrue(gen._quote_json_path_key_using_brackets)

        # Subsequent generation on the same generator instance must stay uncorrupted
        follow_up = sqlglot.parse_one("""SELECT JSON_EXTRACT(x, "$['a b']")""", read="bigquery")
        self.assertEqual(
            gen.generate(follow_up),
            """SELECT JSON_EXTRACT(x, '$[\\'a b\\']')""",
        )
