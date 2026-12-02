import unittest

import sqlglot
from sqlglot import exp
from sqlglot.errors import ErrorLevel, UnsupportedError


class TestMath2cRoundThirdArg(unittest.TestCase):
    """Cross-dialect regressions for base Generator.round_sql 3rd-arg guard and BROUND lowering."""

    def test_default_modes_drop_third_arg_without_warning(self):
        default_mode_queries = [
            ("tsql", "SELECT ROUND(3.789, 2, 0)"),
            ("tsql", "SELECT ROUND(3.789, 2, (-0))"),
            ("bigquery", "SELECT ROUND(3.789, 2, 'ROUND_HALF_AWAY_FROM_ZERO')"),
            ("snowflake", "SELECT ROUND(3.789, 2, 'HALF_AWAY_FROM_ZERO')"),
        ]
        two_arg_targets = (
            "mysql",
            "doris",
            "starrocks",
            "oracle",
            "presto",
            "trino",
            "redshift",
            "teradata",
            "spark",
            "hive",
            "databricks",
            "clickhouse",
        )
        for src, q in default_mode_queries:
            for tgt in two_arg_targets:
                with self.subTest(src=src, q=q, tgt=tgt):
                    out = sqlglot.transpile(
                        q, read=src, write=tgt, unsupported_level=ErrorLevel.RAISE
                    )[0]
                    self.assertEqual(out, "SELECT ROUND(3.789, 2)")

        # Native 3-arg ROUND dialects still preserve their own mode arguments
        self.assertEqual(
            sqlglot.transpile("SELECT ROUND(x, 1, 0)", read="tsql", write="tsql")[0],
            "SELECT ROUND(x, 1, 0)",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT ROUND(2.25, 1, 'ROUND_HALF_EVEN')", read="bigquery", write="bigquery"
            )[0],
            "SELECT ROUND(2.25, 1, 'ROUND_HALF_EVEN')",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT ROUND(2.25, 1, 'HALF_TO_EVEN')", read="snowflake", write="snowflake"
            )[0],
            "SELECT ROUND(2.25, 1, 'HALF_TO_EVEN')",
        )
        # Base sqlglot dialect preserves 3rd arg on round-trip
        self.assertEqual(
            sqlglot.transpile("SELECT ROUND(x, 2, 1)", read="", write="")[0],
            "SELECT ROUND(x, 2, 1)",
        )

    def test_half_even_lowering_and_unsupported_modes(self):
        half_even_queries = [
            ("bigquery", "SELECT ROUND(2.25, 1, 'ROUND_HALF_EVEN')"),
            ("snowflake", "SELECT ROUND(2.25, 1, 'HALF_TO_EVEN')"),
            ("snowflake", "SELECT ROUND(2.25, 1, ('half_to_even'))"),
        ]
        for src, q in half_even_queries:
            for tgt in ("hive", "spark2", "spark", "databricks"):
                with self.subTest(src=src, q=q, tgt=tgt):
                    out = sqlglot.transpile(
                        q, read=src, write=tgt, unsupported_level=ErrorLevel.RAISE
                    )[0]
                    self.assertEqual(out, "SELECT BROUND(2.25, 1)")

            with self.subTest(src=src, q=q, tgt="doris"):
                out = sqlglot.transpile(
                    q, read=src, write="doris", unsupported_level=ErrorLevel.RAISE
                )[0]
                self.assertEqual(out, "SELECT ROUND_BANKERS(2.25, 1)")

            for tgt in (
                "mysql",
                "starrocks",
                "oracle",
                "presto",
                "trino",
                "redshift",
                "teradata",
            ):
                with self.subTest(src=src, q=q, tgt=tgt):
                    with self.assertRaises(UnsupportedError):
                        sqlglot.transpile(
                            q, read=src, write=tgt, unsupported_level=ErrorLevel.RAISE
                        )
                    out = sqlglot.transpile(
                        q, read=src, write=tgt, unsupported_level=ErrorLevel.IGNORE
                    )[0]
                    self.assertEqual(out, "SELECT ROUND(2.25, 1)")

        # Dynamic / unknown / negated-string 3rd arg drops to valid 2-arg ROUND with warning
        for src, q in (
            ("tsql", "SELECT ROUND(3.789, 2, flag_col)"),
            ("bigquery", "SELECT ROUND(3.789, 2, 'UNKNOWN_MODE')"),
            ("snowflake", "SELECT ROUND(3.789, 2, -'HALF_TO_EVEN')"),
            ("snowflake", "SELECT ROUND(3.789, 2, -(-'HALF_TO_EVEN'))"),
            ("snowflake", "SELECT ROUND(3.789, 2, -(-'HALF_AWAY_FROM_ZERO'))"),
        ):
            for tgt in ("mysql", "oracle", "spark", "trino", "redshift", "teradata"):
                with self.subTest(src=src, q=q, tgt=tgt):
                    with self.assertRaises(UnsupportedError):
                        sqlglot.transpile(
                            q, read=src, write=tgt, unsupported_level=ErrorLevel.RAISE
                        )
                    out = sqlglot.transpile(
                        q, read=src, write=tgt, unsupported_level=ErrorLevel.IGNORE
                    )[0]
                    self.assertEqual(out, "SELECT ROUND(3.789, 2)")

    def test_copy_false_non_mutation_and_malformed(self):
        cases = [
            ("bigquery", "SELECT ROUND(x, 2, 'ROUND_HALF_EVEN')", "spark"),
            ("bigquery", "SELECT ROUND(x, 2, 'ROUND_HALF_EVEN')", "mysql"),
            ("tsql", "SELECT ROUND(x, 2, 0)", "mysql"),
            ("tsql", "SELECT ROUND(x, 2, 0)", "tsql"),
            ("snowflake", "SELECT ROUND(x, 2, 'HALF_TO_EVEN')", "snowflake"),
            ("bigquery", "SELECT ROUND(x, 2, 'ROUND_HALF_EVEN')", "bigquery"),
        ]
        for src, q, tgt in cases:
            with self.subTest(src=src, q=q, tgt=tgt):
                ast = sqlglot.parse_one(q, read=src)
                before_repr = repr(ast)
                before_parents = [(id(n), id(n.parent)) for n in ast.walk()]
                out1 = ast.sql(tgt, copy=False, unsupported_level=ErrorLevel.IGNORE)
                out2 = ast.sql(tgt, copy=False, unsupported_level=ErrorLevel.IGNORE)
                self.assertEqual(out1, out2)
                self.assertEqual(repr(ast), before_repr)
                self.assertEqual([(id(n), id(n.parent)) for n in ast.walk()], before_parents)

        # Malformed ASTs must not crash
        for malformed in (
            exp.Round(),
            exp.Round(
                this=exp.column("x"),
                decimals=exp.Literal.number(2),
                truncate=exp.Literal(this="not_a_num", is_string=False),
            ),
            exp.Round(
                this=exp.column("x"),
                truncate=exp.Literal.string("HALF_TO_EVEN"),
            ),
        ):
            for tgt in ("mysql", "spark", "bigquery", "snowflake", "tsql", ""):
                with self.subTest(malformed=repr(malformed), tgt=tgt):
                    self.assertIsInstance(
                        malformed.sql(tgt, unsupported_level=ErrorLevel.IGNORE), str
                    )


if __name__ == "__main__":
    unittest.main()
