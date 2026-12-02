import unittest

import sqlglot
from sqlglot import exp


class TestAuditR3CopyFalseAstMutation(unittest.TestCase):
    """TDD regressions for AUDIT-9 (copy=False AST pollution in T-SQL, BigQuery/mod_func, and bracket guard)."""

    def test_tsql_prepare_limit_offset_and_set_ops_non_mutating_copy_false(self):
        cases = [
            # FETCH WITH TIES without OFFSET (previously deleted WITH TIES & injected OFFSET 0)
            ("postgres", "SELECT a FROM t ORDER BY a FETCH FIRST 5 ROWS WITH TIES"),
            # FETCH without ORDER BY or OFFSET (previously injected ORDER BY (SELECT NULL) & OFFSET 0)
            ("postgres", "SELECT a FROM t FETCH FIRST 5 ROWS ONLY"),
            # Plain LIMIT (previously popped Limit from Select under LIMIT_IS_TOP)
            ("postgres", "SELECT a FROM t LIMIT 5"),
            # LIMIT + OFFSET (previously replaced Limit with Fetch in-place)
            ("postgres", "SELECT a FROM t ORDER BY a LIMIT 5 OFFSET 10"),
            # LIMIT + OFFSET without ORDER BY
            ("postgres", "SELECT a FROM t LIMIT 5 OFFSET 10"),
            # SetOperation with LIMIT (previously stripped LIMIT from SetOperation in-place)
            ("postgres", "SELECT 1 AS a UNION ALL SELECT 2 AS a LIMIT 1"),
            # Branch of SetOperation with ORDER BY + FETCH
            (
                "postgres",
                "(SELECT 1 AS x ORDER BY x FETCH FIRST 1 ROWS ONLY) UNION ALL SELECT 2 AS x",
            ),
        ]
        for src, sql in cases:
            with self.subTest(src=src, sql=sql):
                ast = sqlglot.parse_one(sql, read=src)
                before_sql = ast.sql(src)
                before_repr = repr(ast)
                before_parents = [(id(n), id(n.parent)) for n in ast.walk()]

                out1 = ast.sql("tsql", copy=False)
                out2 = ast.sql("tsql", copy=False)
                self.assertEqual(out1, out2)
                self.assertEqual(ast.sql(src), before_sql)
                self.assertEqual(repr(ast), before_repr)
                self.assertEqual([(id(n), id(n.parent)) for n in ast.walk()], before_parents)

    def test_bigquery_and_oracle_mod_sql_non_mutating_copy_false(self):
        for target in ("bigquery", "oracle", "postgres", "snowflake"):
            with self.subTest(target=target):
                ast = sqlglot.parse_one("SELECT 7 % 2", read="sqlite")
                before_repr = repr(ast)
                before_parents = [(id(n), id(n.parent)) for n in ast.walk()]

                out1 = ast.sql(target, copy=False)
                out2 = ast.sql(target, copy=False)
                self.assertEqual(out1, out2)
                self.assertEqual(ast.sql("sqlite"), "SELECT 7 % 2")
                self.assertEqual(repr(ast), before_repr)
                self.assertEqual([(id(n), id(n.parent)) for n in ast.walk()], before_parents)

    def test_guard_safe_zero_based_bracket_non_mutating_copy_false(self):
        for target in ("duckdb", "presto", "spark", "clickhouse"):
            with self.subTest(target=target):
                ast = sqlglot.parse_one("SELECT [1, 2, 3][SAFE_OFFSET(0)]", read="bigquery")
                arr = ast.find(exp.Array)
                assert arr is not None
                self.assertIsNone(arr._type)
                before_repr = repr(ast)
                before_parents = [(id(n), id(n.parent)) for n in ast.walk()]

                out1 = ast.sql(target, copy=False)
                out2 = ast.sql(target, copy=False)
                self.assertEqual(out1, out2)
                self.assertIsNone(arr._type)
                self.assertEqual(repr(ast), before_repr)
                self.assertEqual([(id(n), id(n.parent)) for n in ast.walk()], before_parents)


if __name__ == "__main__":
    unittest.main()
