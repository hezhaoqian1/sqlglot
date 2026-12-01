from __future__ import annotations

import unittest

import sqlglot
from sqlglot import exp
from sqlglot.errors import ErrorLevel, ParseError


class TestRegressionsDT13cEmptyFormatTime(unittest.TestCase):
    def test_tsql_format_and_datename_empty_format_never_emits_none(self) -> None:
        # Transpiling empty format string TO T-SQL previously emitted FORMAT(x, 'None')
        for src, sql, expected in (
            ("postgres", "SELECT TO_CHAR(x, '')", "SELECT FORMAT(x, '')"),
            ("duckdb", "SELECT STRFTIME(x, '')", "SELECT FORMAT(x, '')"),
            ("mysql", "SELECT DATE_FORMAT(x, '')", "SELECT FORMAT(CAST(x AS DATETIME2), '')"),
            ("bigquery", "SELECT FORMAT_DATE('', x)", "SELECT FORMAT(CAST(x AS DATE), '')"),
        ):
            with self.subTest(src=src, sql=sql):
                out = sqlglot.transpile(sql, read=src, write="tsql")[0]
                self.assertNotIn("'None'", out)
                self.assertEqual(out, expected)

        # T-SQL DATENAME('', ...) previously emitted FORMAT(..., 'None')
        out_datename = sqlglot.transpile(
            "SELECT DATENAME('', '2024-01-01')", read="tsql", write="tsql"
        )[0]
        self.assertNotIn("'None'", out_datename)
        self.assertEqual(out_datename, "SELECT FORMAT(CAST('2024-01-01' AS DATETIME2), '')")

        # copy=False AST non-mutation check on T-SQL generator
        tree = sqlglot.parse_one("SELECT TO_CHAR(x, '')", read="postgres")
        before = repr(tree)
        self.assertEqual(tree.sql("tsql", copy=False), "SELECT FORMAT(x, '')")
        self.assertEqual(tree.sql("tsql", copy=False), "SELECT FORMAT(x, '')")
        self.assertEqual(repr(tree), before)

    def test_cast_as_temporal_format_empty_and_missing(self) -> None:
        # CAST(x AS DATE/TIMESTAMP FORMAT '') previously emitted 'None' across dialects
        cases = (
            ("bigquery", "SELECT CAST(x AS DATE FORMAT '')", "SELECT PARSE_DATE('', x)"),
            (
                "bigquery",
                "SELECT CAST(x AS TIMESTAMP FORMAT '')",
                "SELECT PARSE_TIMESTAMP('', x)",
            ),
            ("teradata", "SELECT CAST(x AS DATE FORMAT '')", "SELECT CAST(x AS DATE FORMAT '')"),
            ("oracle", "SELECT CAST(x AS DATE FORMAT '')", "SELECT TO_DATE(x, '')"),
        )
        for dialect, sql, expected in cases:
            with self.subTest(dialect=dialect, sql=sql):
                tree = sqlglot.parse_one(sql, read=dialect)
                node = tree.expressions[0]
                self.assertIsInstance(node, (exp.StrToDate, exp.StrToTime))
                self.assertEqual(node.args.get("format"), exp.Literal.string(""))
                self.assertEqual(tree.sql(dialect), expected)

        # Missing format string after FORMAT must raise ParseError under RAISE (not fabricate 'None')
        for sql in ("SELECT CAST(x AS DATE FORMAT)", "SELECT CAST(x AS TIMESTAMP FORMAT)"):
            with self.subTest(missing_sql=sql):
                with self.assertRaises(ParseError):
                    sqlglot.parse_one(sql, read="bigquery", error_level=ErrorLevel.RAISE)
                ignored = sqlglot.parse_one(sql, read="bigquery", error_level=ErrorLevel.IGNORE)
                self.assertIsNone(ignored.expressions[0].args.get("format"))
                self.assertNotIn("'None'", ignored.sql("bigquery"))


if __name__ == "__main__":
    unittest.main()
