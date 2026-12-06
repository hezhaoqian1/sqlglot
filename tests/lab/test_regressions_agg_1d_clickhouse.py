import unittest

import sqlglot
from sqlglot import exp


class TestAgg1dClickhouseLogicalAgg(unittest.TestCase):
    def test_clickhouse_logical_or_and_distinct_predicates_and_none_safety(self) -> None:
        # 1. Plain column preserves existing minOrNull(x <> 0) / maxOrNull(x <> 0) contract
        self.assertEqual(
            sqlglot.transpile(
                "SELECT BOOL_AND(x), BOOL_OR(x) FROM t", read="postgres", write="clickhouse"
            )[0],
            "SELECT minOrNull(x <> 0), maxOrNull(x <> 0) FROM t",
        )
        # 2. DISTINCT uses ClickHouse chained combinators maxDistinctOrNull / minDistinctOrNull
        self.assertEqual(
            sqlglot.transpile(
                "SELECT BOOL_OR(DISTINCT x), BOOL_AND(DISTINCT x) FROM t",
                read="postgres",
                write="clickhouse",
            )[0],
            "SELECT maxDistinctOrNull(x <> 0), minDistinctOrNull(x <> 0) FROM t",
        )
        # 3. Predicates & boolean literals avoid invalid non-associative `x > 0 <> 0`
        self.assertEqual(
            sqlglot.transpile(
                "SELECT BOOL_OR(x > 0), BOOL_AND(DISTINCT x > 0), BOOL_OR(TRUE) FROM t",
                read="postgres",
                write="clickhouse",
            )[0],
            "SELECT maxOrNull(x > 0), minDistinctOrNull(x > 0), maxOrNull(TRUE) FROM t",
        )
        # 4. Inner IGNORE NULLS stripped (maxOrNull/minOrNull already skip NULLs)
        self.assertEqual(
            sqlglot.transpile(
                "SELECT BOOL_OR(x > 0 IGNORE NULLS) FILTER (WHERE y = 1) FROM t",
                read="duckdb",
                write="clickhouse",
            )[0],
            "SELECT maxOrNull(x > 0) FILTER(WHERE y = 1) FROM t",
        )
        # 5. Missing arg & empty Distinct do not crash with AttributeError
        self.assertEqual(exp.LogicalOr().sql("clickhouse"), "maxOrNull()")
        self.assertEqual(exp.LogicalAnd().sql("clickhouse"), "minOrNull()")
        self.assertEqual(
            exp.LogicalOr(this=exp.Distinct(expressions=[])).sql("clickhouse"), "maxOrNull()"
        )
        # 6. copy=False AST immutability
        for src in (
            "SELECT BOOL_OR(x) FROM t",
            "SELECT BOOL_AND(DISTINCT x > 0) FROM t",
        ):
            parsed = sqlglot.parse_one(src, read="postgres")
            before = repr(parsed)
            self.assertEqual(
                parsed.sql("clickhouse", copy=False), parsed.sql("clickhouse", copy=False)
            )
            self.assertEqual(repr(parsed), before)


if __name__ == "__main__":
    unittest.main()
