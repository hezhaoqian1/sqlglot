import unittest

import sqlglot
from sqlglot import ErrorLevel, exp
from sqlglot.errors import UnsupportedError


class TestAudit17StddevNameTransforms(unittest.TestCase):
    def test_oracle_stddev_single_value_zero_not_bypassed_by_transforms(self) -> None:
        # Oracle STDDEV(x) returns 0 on a single non-NULL row; targets that rename exp.Stddev
        # must route through STDDEV_NAME/stddev_sql rather than TRANSFORMS[exp.Stddev].
        expected = {
            "mysql": "SELECT CASE COUNT(x) WHEN 0 THEN NULL WHEN 1 THEN 0 ELSE STDDEV_SAMP(x) END FROM t",
            "doris": "SELECT CASE COUNT(x) WHEN 0 THEN NULL WHEN 1 THEN 0 ELSE STDDEV_SAMP(x) END FROM t",
            "starrocks": "SELECT CASE COUNT(x) WHEN 0 THEN NULL WHEN 1 THEN 0 ELSE STDDEV_SAMP(x) END FROM t",
            "singlestore": "SELECT CASE COUNT(x) WHEN 0 THEN NULL WHEN 1 THEN 0 ELSE STDDEV_SAMP(x) END FROM t",
            "hive": "SELECT CASE COUNT(x) WHEN 0 THEN NULL WHEN 1 THEN 0 ELSE STDDEV_SAMP(x) END FROM t",
            "clickhouse": "SELECT CASE COUNT(x) WHEN 0 THEN NULL WHEN 1 THEN 0 ELSE stddevSamp(x) END FROM t",
            "tsql": "SELECT CASE COUNT(x) WHEN 0 THEN NULL WHEN 1 THEN 0 ELSE STDEV(x) END FROM t",
            "fabric": "SELECT CASE COUNT(x) WHEN 0 THEN NULL WHEN 1 THEN 0 ELSE STDEV(x) END FROM t",
            "spark2": "SELECT CASE COUNT(x) WHEN 0 THEN NULL WHEN 1 THEN 0 ELSE STDDEV(x) END FROM t",
            "spark": "SELECT CASE COUNT(x) WHEN 0 THEN NULL WHEN 1 THEN 0 ELSE STDDEV(x) END FROM t",
            "databricks": "SELECT CASE COUNT(x) WHEN 0 THEN NULL WHEN 1 THEN 0 ELSE STDDEV(x) END FROM t",
        }
        for target, sql in expected.items():
            with self.subTest(target=target):
                self.assertEqual(
                    sqlglot.transpile("SELECT STDDEV(x) FROM t", read="oracle", write=target)[0],
                    sql,
                )

    def test_standard_stddev_preserves_target_function_names(self) -> None:
        expected = {
            "mysql": "SELECT STDDEV_SAMP(x) FROM t",
            "doris": "SELECT STDDEV_SAMP(x) FROM t",
            "starrocks": "SELECT STDDEV_SAMP(x) FROM t",
            "singlestore": "SELECT STDDEV_SAMP(x) FROM t",
            "hive": "SELECT STDDEV_SAMP(x) FROM t",
            "clickhouse": "SELECT stddevSamp(x) FROM t",
            "tsql": "SELECT STDEV(x) FROM t",
            "fabric": "SELECT STDEV(x) FROM t",
            "spark2": "SELECT STDDEV(x) FROM t",
            "spark": "SELECT STDDEV(x) FROM t",
            "databricks": "SELECT STDDEV(x) FROM t",
        }
        for target, sql in expected.items():
            with self.subTest(target=target):
                self.assertEqual(
                    sqlglot.transpile("SELECT STDDEV(x) FROM t", read="duckdb", write=target)[0],
                    sql,
                )

    def test_hive_contains_warns_on_unsupported_json_scope(self) -> None:
        expr = exp.Contains(
            this=exp.column("s"),
            expression=exp.Literal.string("a"),
            json_scope=exp.var("JSON_KEYS"),
        )
        with self.assertRaises(UnsupportedError):
            expr.sql("hive", unsupported_level=ErrorLevel.RAISE)


if __name__ == "__main__":
    unittest.main()
