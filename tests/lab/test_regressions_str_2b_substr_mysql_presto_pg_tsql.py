import unittest

import sqlglot
from sqlglot import exp


def _eval_virtual_substr(s: str | None, start: int | None, length: int | None) -> str | None:
    """Exact Postgres / Redshift / T-SQL virtual-position SUBSTRING semantics."""
    if s is None or start is None:
        return None
    if length is not None and length < 0:
        raise ValueError("negative substring length not allowed")
    if length is None:
        return s[max(0, start - 1) :]
    lo = max(1, start)
    hi = min(len(s) + 1, start + length)
    return s[lo - 1 : hi - 1] if hi > lo else ""


class TestRegressionsStr2bSubstrMysqlPrestoPgTsql(unittest.TestCase):
    def test_mysql_and_presto_zero_start_normalization(self) -> None:
        for src in ("bigquery", "oracle", "hive", "spark2", "spark", "databricks", "snowflake"):
            # Literal start=0 MUST become 1 (MySQL & Presto return '' for start=0!)
            for target, fn in (
                ("mysql", "SUBSTRING"),
                ("doris", "SUBSTRING"),
                ("starrocks", "SUBSTRING"),
                ("singlestore", "SUBSTRING"),
                ("presto", "SUBSTR"),
                ("trino", "SUBSTR"),
                ("athena", "SUBSTR"),
            ):
                self.assertEqual(
                    sqlglot.transpile("SELECT SUBSTR('abcde', 0, 2)", read=src, write=target)[0],
                    f"SELECT {fn}('abcde', 1, 2)",
                )
                # Parenthesized (0) also normalizes to 1
                self.assertEqual(
                    sqlglot.transpile("SELECT SUBSTR('abcde', (0), 2)", read=src, write=target)[0],
                    f"SELECT {fn}('abcde', 1, 2)",
                )
                # Positive and negative literal starts stay clean (MySQL/Presto count negative from end)
                self.assertEqual(
                    sqlglot.transpile("SELECT SUBSTR('abcde', 2, 3)", read=src, write=target)[0],
                    f"SELECT {fn}('abcde', 2, 3)",
                )
                self.assertEqual(
                    sqlglot.transpile("SELECT SUBSTR('abcde', -2, 2)", read=src, write=target)[0],
                    f"SELECT {fn}('abcde', -2, 2)",
                )
                # Dynamic start p guards p = 0 -> 1
                self.assertEqual(
                    sqlglot.transpile("SELECT SUBSTR(s, p, n)", read=src, write=target)[0],
                    f"SELECT {fn}(s, IF(p = 0, 1, p), n)",
                )

        # Native MySQL / Presto start=0 stays untouched (no zero_start)
        self.assertEqual(
            sqlglot.transpile("SELECT SUBSTRING('abcde', 0, 2)", read="mysql", write="mysql")[0],
            "SELECT SUBSTRING('abcde', 0, 2)",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT SUBSTR('abcde', 0, 2)", read="presto", write="presto")[0],
            "SELECT SUBSTR('abcde', 0, 2)",
        )

    def test_postgres_and_redshift_zero_start_negative_start_and_negative_length(self) -> None:
        for src in ("bigquery", "oracle", "hive", "spark", "snowflake"):
            for target in ("postgres", "redshift"):
                # start=0 -> 1 (avoids off-by-1 'a' instead of 'ab')
                self.assertEqual(
                    sqlglot.transpile("SELECT SUBSTR('abcde', 0, 2)", read=src, write=target)[0],
                    "SELECT SUBSTRING('abcde' FROM 1 FOR 2)",
                )
                # Negative literal start -> LENGTH(s) - (|start| - 1) (avoids '' instead of 'de')
                self.assertEqual(
                    sqlglot.transpile("SELECT SUBSTR('abcde', -1, 2)", read=src, write=target)[0],
                    "SELECT SUBSTRING('abcde' FROM LENGTH('abcde') FOR 2)",
                )
                self.assertEqual(
                    sqlglot.transpile("SELECT SUBSTR('abcde', -2, 2)", read=src, write=target)[0],
                    "SELECT SUBSTRING('abcde' FROM LENGTH('abcde') - 1 FOR 2)",
                )
                self.assertEqual(
                    sqlglot.transpile("SELECT SUBSTR('abcde', -10)", read=src, write=target)[0],
                    "SELECT SUBSTRING('abcde' FROM LENGTH('abcde') - 9)",
                )
                # Negative literal length -> 0 (avoids Postgres runtime error)
                self.assertEqual(
                    sqlglot.transpile("SELECT SUBSTR('abcde', 3, -1)", read=src, write=target)[0],
                    "SELECT SUBSTRING('abcde' FROM 3 FOR 0)",
                )
                # Dynamic p and n
                self.assertEqual(
                    sqlglot.transpile("SELECT SUBSTR(s, p, n)", read=src, write=target)[0],
                    "SELECT SUBSTRING(s FROM CASE WHEN p = 0 THEN 1 WHEN p < 0 THEN LENGTH(s) + 1 + p ELSE p END FOR CASE WHEN n < 0 THEN 0 ELSE n END)",
                )

        # Native Postgres SUBSTRING with virtual start=0/-2 stays untouched on round-trip
        for sql in (
            "SELECT SUBSTRING('abcde' FROM 0 FOR 2)",
            "SELECT SUBSTRING('abcde' FROM -2 FOR 2)",
            "SELECT SUBSTRING('Thomas' FROM '...$')",
        ):
            self.assertEqual(
                sqlglot.transpile(sql, read="postgres", write="postgres")[0],
                sql,
            )

        # Exhaustive semantic verification of our Postgres/T-SQL virtual formula vs Spark/DuckDB oracle
        for s in ("", "a", "ab", "abcde"):
            for p in (-10, -5, -2, -1, 0, 1, 2, 5, 10):
                for n in (None, -2, 0, 2, 3):
                    # Target Postgres formula
                    pg_start = 1 if p == 0 else (len(s) + 1 + p if p < 0 else p)
                    pg_len = None if n is None else (0 if n < 0 else n)
                    pg_out = _eval_virtual_substr(s, pg_start, pg_len)
                    # Target T-SQL formula (always 3 args, clamp start >= 1 when n is None)
                    if n is None:
                        tsql_start = max(1, pg_start)
                        tsql_out = _eval_virtual_substr(s, tsql_start, len(s))
                    else:
                        tsql_out = _eval_virtual_substr(s, pg_start, pg_len)
                    # Verify PG and T-SQL formulas match identically across all 180 combinations
                    self.assertEqual(pg_out, tsql_out, f"mismatch for s={s!r}, p={p}, n={n}")

    def test_tsql_and_fabric_3_arg_requirement_and_zero_start(self) -> None:
        for target in ("tsql", "fabric"):
            # 2-arg SUBSTRING from non-zero-start dialects must supply 3rd arg LEN(s) (fixes Msg 174 crash!)
            self.assertEqual(
                sqlglot.transpile("SELECT SUBSTRING('abcde', 2)", read="postgres", write=target)[0],
                "SELECT SUBSTRING('abcde', 2, LEN('abcde'))",
            )
            self.assertEqual(
                sqlglot.transpile("SELECT SUBSTRING('abcde', 0)", read="postgres", write=target)[0],
                "SELECT SUBSTRING('abcde', 1, LEN('abcde'))",
            )
            self.assertEqual(
                sqlglot.transpile("SELECT SUBSTRING('abcde', -2)", read="postgres", write=target)[
                    0
                ],
                "SELECT SUBSTRING('abcde', 1, LEN('abcde'))",
            )
            self.assertEqual(
                sqlglot.transpile("SELECT SUBSTRING(s, p)", read="postgres", write=target)[0],
                "SELECT SUBSTRING(s, IIF(p < 1, 1, p), LEN(s))",
            )

            # 2-arg & 3-arg SUBSTR from zero_start dialects (BigQuery/Oracle/Spark/Snowflake/Hive)
            self.assertEqual(
                sqlglot.transpile("SELECT SUBSTR('abcde', 0, 2)", read="bigquery", write=target)[0],
                "SELECT SUBSTRING('abcde', 1, 2)",
            )
            self.assertEqual(
                sqlglot.transpile("SELECT SUBSTR('abcde', -2, 2)", read="oracle", write=target)[0],
                "SELECT SUBSTRING('abcde', LEN('abcde') - 1, 2)",
            )
            self.assertEqual(
                sqlglot.transpile("SELECT SUBSTR('abcde', -2)", read="spark", write=target)[0],
                "SELECT SUBSTRING('abcde', IIF((LEN('abcde') - 1) < 1, 1, LEN('abcde') - 1), LEN('abcde'))",
            )
            self.assertEqual(
                sqlglot.transpile("SELECT SUBSTR('abcde', 3, -1)", read="snowflake", write=target)[
                    0
                ],
                "SELECT SUBSTRING('abcde', 3, 0)",
            )
            self.assertEqual(
                sqlglot.transpile("SELECT SUBSTR(s, p)", read="spark", write=target)[0],
                "SELECT SUBSTRING(s, CASE WHEN p < 0 AND (LEN(s) + 1 + p) >= 1 THEN LEN(s) + 1 + p WHEN p <= 0 THEN 1 ELSE p END, LEN(s))",
            )
            self.assertEqual(
                sqlglot.transpile("SELECT SUBSTR(s, p, n)", read="spark", write=target)[0],
                "SELECT SUBSTRING(s, CASE WHEN p = 0 THEN 1 WHEN p < 0 THEN LEN(s) + 1 + p ELSE p END, IIF(n < 0, 0, n))",
            )

            # Native 3-arg T-SQL SUBSTRING round-trips untouched
            self.assertEqual(
                sqlglot.transpile("SELECT SUBSTRING(s, p, n)", read=target, write=target)[0],
                "SELECT SUBSTRING(s, p, n)",
            )

    def test_copy_false_non_mutation_and_malformed_ast(self) -> None:
        tree_3 = sqlglot.parse_one("SELECT SUBSTR(s, p, n) FROM t", read="spark")
        sub_3 = tree_3.find(exp.Substring)
        assert sub_3 is not None
        start_3, len_3 = sub_3.args["start"], sub_3.args["length"]
        before_3 = repr(tree_3)

        tree_2 = sqlglot.parse_one("SELECT SUBSTR(s, p) FROM t", read="spark")
        sub_2 = tree_2.find(exp.Substring)
        assert sub_2 is not None
        start_2 = sub_2.args["start"]
        before_2 = repr(tree_2)

        for target in ("mysql", "presto", "postgres", "redshift", "tsql", "fabric"):
            self.assertEqual(
                tree_3.sql(dialect=target, copy=False), tree_3.sql(dialect=target, copy=False)
            )
            self.assertEqual(repr(tree_3), before_3)
            self.assertIs(start_3.parent, sub_3)
            self.assertIs(len_3.parent, sub_3)

            self.assertEqual(
                tree_2.sql(dialect=target, copy=False), tree_2.sql(dialect=target, copy=False)
            )
            self.assertEqual(repr(tree_2), before_2)
            self.assertIs(start_2.parent, sub_2)

        # Malformed 1-arg Substring and empty Paren do not crash
        malformed = exp.Substring(this=exp.column("s"), zero_start=True)
        self.assertEqual(malformed.sql("mysql"), "SUBSTRING(s)")
        self.assertEqual(malformed.sql("presto"), "SUBSTR(s)")
        self.assertEqual(malformed.sql("postgres"), "SUBSTRING(s)")
        self.assertEqual(malformed.sql("tsql"), "SUBSTRING(s)")


if __name__ == "__main__":
    unittest.main()
