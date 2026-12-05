import unittest

import sqlglot
from sqlglot import exp


class TestMath10cMySQLNan(unittest.TestCase):
    def test_mysql_isnan_isinf_nanvl_lowering(self) -> None:
        self.assertEqual(
            sqlglot.transpile("SELECT IS_NAN(x)", read="bigquery", write="mysql")[0],
            "SELECT CASE WHEN x IS NULL THEN NULL ELSE FALSE END",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT IS_INF(x)", read="bigquery", write="mysql")[0],
            "SELECT CASE WHEN x IS NULL THEN NULL ELSE FALSE END",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT * FROM t WHERE IS_NAN(x)", read="bigquery", write="mysql")[0],
            "SELECT * FROM t WHERE CASE WHEN x IS NULL THEN NULL ELSE FALSE END",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT * FROM t WHERE NOT IS_NAN(x) AND NOT IS_INF(y)",
                read="bigquery",
                write="mysql",
            )[0],
            "SELECT * FROM t WHERE NOT CASE WHEN x IS NULL THEN NULL ELSE FALSE END AND NOT CASE WHEN y IS NULL THEN NULL ELSE FALSE END",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT * FROM t WHERE x IS NAN AND y IS NOT INFINITE",
                read="oracle",
                write="mysql",
            )[0],
            "SELECT * FROM t WHERE CASE WHEN x IS NULL THEN NULL ELSE FALSE END AND NOT CASE WHEN y IS NULL THEN NULL ELSE FALSE END",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT IS_NAN(a = b)", read="bigquery", write="mysql")[0],
            "SELECT CASE WHEN (a = b) IS NULL THEN NULL ELSE FALSE END",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT NANVL(x, 0)", read="oracle", write="mysql")[0],
            "SELECT CASE WHEN FALSE THEN 0 ELSE x END",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT NANVL(x, y)", read="spark", write="mysql")[0],
            "SELECT CASE WHEN FALSE THEN y ELSE x END",
        )

    def test_mysql_subclasses_with_ieee_special_floats_protected(self) -> None:
        # Doris has native ISNAN/ISINF and lowers NANVL using ISNAN.
        self.assertEqual(
            sqlglot.transpile("SELECT IS_NAN(x), IS_INF(x)", read="bigquery", write="doris")[0],
            "SELECT ISNAN(x), ISINF(x)",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT NANVL(x, 0)", read="oracle", write="doris")[0],
            "SELECT CASE WHEN ISNAN(x) THEN 0 ELSE x END",
        )

        # StarRocks and SingleStore can store IEEE 754 NaN/Inf in FLOAT/DOUBLE;
        # they must NOT inherit MySQL's always-FALSE lowering.
        for dialect in ("starrocks", "singlestore"):
            with self.subTest(dialect=dialect):
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT IS_NAN(x), IS_INF(x), NANVL(x, 0)",
                        read="bigquery",
                        write=dialect,
                    )[0],
                    "SELECT IS_NAN(x), IS_INF(x), NANVL(x, 0)",
                )

    def test_mysql_malformed_and_copy_false(self) -> None:
        self.assertEqual(exp.IsNan().sql("mysql"), "IS_NAN()")
        self.assertEqual(exp.IsInf().sql("mysql"), "IS_INF()")
        self.assertEqual(exp.Nanvl().sql("mysql"), "NANVL()")

        tree = sqlglot.parse_one(
            "SELECT IS_NAN(x), IS_INF(x), NANVL(x, 0) FROM t WHERE IS_NAN(x)",
            read="bigquery",
        )
        before = repr(tree)
        _ = tree.sql("mysql", copy=False)
        self.assertEqual(repr(tree), before)


if __name__ == "__main__":
    unittest.main()
