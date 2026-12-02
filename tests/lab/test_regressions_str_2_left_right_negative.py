import unittest

import duckdb
import sqlglot
from sqlglot import exp


class TestStr2LeftRightNegativeLength(unittest.TestCase):
    """Cross-dialect TDD regressions for LEFT / RIGHT negative-length semantics."""

    def test_empty_return_sources_clamp_negative_length_in_bigquery_and_tsql(self):
        # MySQL, Doris, StarRocks, Snowflake, Spark, and Databricks return '' for negative
        # LEFT/RIGHT lengths, whereas BigQuery and T-SQL/Fabric raise runtime errors.
        for src in ("mysql", "doris", "starrocks", "snowflake", "spark2", "spark", "databricks"):
            for tgt in ("bigquery", "tsql", "fabric"):
                for fn in ("LEFT", "RIGHT"):
                    with self.subTest(src=src, tgt=tgt, fn=fn):
                        # Negative int literal -> 0 (preserves NULL on NULL input, no runtime crash)
                        self.assertEqual(
                            sqlglot.transpile(f"SELECT {fn}(x, -2)", read=src, write=tgt)[0],
                            f"SELECT {fn}(x, 0)",
                        )
                        self.assertEqual(
                            sqlglot.transpile(f"SELECT {fn}(x, (-2))", read=src, write=tgt)[0],
                            f"SELECT {fn}(x, 0)",
                        )
                        # Non-negative int literal -> untouched (no bloat)
                        self.assertEqual(
                            sqlglot.transpile(f"SELECT {fn}(x, 2)", read=src, write=tgt)[0],
                            f"SELECT {fn}(x, 2)",
                        )
                        self.assertEqual(
                            sqlglot.transpile(f"SELECT {fn}(x, 0)", read=src, write=tgt)[0],
                            f"SELECT {fn}(x, 0)",
                        )
                        # Double negation --2 is positive (+2), not negative
                        self.assertEqual(
                            sqlglot.transpile(f"SELECT {fn}(x, -(-2))", read=src, write=tgt)[0],
                            f"SELECT {fn}(x, -(-2))",
                        )
                        # Dynamic length -> clamped to 0 when < 0
                        self.assertEqual(
                            sqlglot.transpile(f"SELECT {fn}(x, n)", read=src, write=tgt)[0],
                            f"SELECT {fn}(x, CASE WHEN n < 0 THEN 0 ELSE n END)",
                        )

    def test_tsql_uncast_text_preserved_and_same_dialect_untouched(self):
        # T-SQL CAST(x AS TEXT) unwrapping still works alongside negative-length clamping
        self.assertEqual(
            sqlglot.transpile("SELECT LEFT(CAST(x AS CHAR), -2)", read="mysql", write="tsql")[0],
            "SELECT LEFT(CAST(x AS CHAR), 0)",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT LEFT(CAST(x AS TEXT), -2)", read="mysql", write="tsql")[0],
            "SELECT LEFT(x, 0)",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT RIGHT(CAST(x AS TEXT), n)", read="mysql", write="tsql")[0],
            "SELECT RIGHT(x, CASE WHEN n < 0 THEN 0 ELSE n END)",
        )

        # Native BigQuery / T-SQL / ClickHouse round-trip unchanged
        self.assertEqual(
            sqlglot.transpile("SELECT LEFT(x, n)", read="bigquery", write="bigquery")[0],
            "SELECT LEFT(x, n)",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT LEFT(x, n)", read="tsql", write="tsql")[0],
            "SELECT LEFT(x, n)",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT left(x, 2)", read="clickhouse", write="clickhouse")[0],
            "SELECT left(x, 2)",
        )

    def test_drop_mode_lowering_live_parity_in_duckdb(self):
        # Verify the generated CASE WHEN LENGTH(s) <= k ... formula matches native DuckDB
        # negative-length LEFT/RIGHT across all edge cases (normal, short, empty, NULL, dynamic).
        ddb = duckdb.connect()
        for fn in ("LEFT", "RIGHT"):
            expr_cls = exp.Left if fn == "LEFT" else exp.Right
            for s_sql, n_sql in (
                ("'abcdef'", "-2"),
                ("'abcdef'", "2"),
                ("'abcdef'", "0"),
                ("'ab'", "-2"),
                ("'ab'", "-5"),
                ("''", "-2"),
                ("NULL", "-2"),
                ("'abcdef'", "NULL"),
            ):
                with self.subTest(fn=fn, s=s_sql, n=n_sql):
                    node = expr_cls(
                        this=sqlglot.parse_one(s_sql),
                        expression=sqlglot.parse_one(n_sql),
                        negative_length_returns_empty=False,
                    )
                    bq_sql = f"SELECT {node.sql('bigquery')}"
                    expected = ddb.execute(f"SELECT {fn}({s_sql}, {n_sql})").fetchone()[0]
                    actual = ddb.execute(bq_sql).fetchone()[0]
                    self.assertEqual(actual, expected, bq_sql)

            # Dynamic column expression (-2, -5, 0, 2, NULL)
            ddb.execute(
                "CREATE OR REPLACE TEMP TABLE t_lr AS SELECT * FROM "
                "(VALUES ('abcdef', -2), ('ab', -5), ('abcdef', 0), ('abcdef', 2), "
                "(NULL, -2), ('abcdef', NULL)) AS t(s, n)"
            )
            dyn_node = expr_cls(
                this=exp.column("s"),
                expression=exp.column("n"),
                negative_length_returns_empty=False,
            )
            bq_dyn_sql = f"SELECT {dyn_node.sql('bigquery')} FROM t_lr"
            expected_rows = ddb.execute(f"SELECT {fn}(s, n) FROM t_lr").fetchall()
            actual_rows = ddb.execute(bq_dyn_sql).fetchall()
            self.assertEqual(actual_rows, expected_rows, bq_dyn_sql)

            # Negated dynamic expression -x must emit -(-x), never SQL line comment --x
            neg_dyn = expr_cls(
                this=exp.column("s"),
                expression=sqlglot.parse_one("-n"),
                negative_length_returns_empty=False,
            )
            self.assertNotIn("--", neg_dyn.sql("bigquery"))
            self.assertNotIn("--", neg_dyn.sql("tsql"))

    def test_copy_false_non_mutation_and_malformed(self):
        for q in (
            "SELECT LEFT(x, -2)",
            "SELECT RIGHT(x, n)",
            "SELECT LEFT(CAST(x AS TEXT), n)",
        ):
            for tgt in ("bigquery", "tsql", "fabric"):
                with self.subTest(q=q, tgt=tgt):
                    ast = sqlglot.parse_one(q, read="mysql")
                    before_repr = repr(ast)
                    before_parents = [(id(n), id(n.parent)) for n in ast.walk()]
                    out1 = ast.sql(tgt, copy=False)
                    out2 = ast.sql(tgt, copy=False)
                    self.assertEqual(out1, out2)
                    self.assertEqual(repr(ast), before_repr)
                    self.assertEqual([(id(n), id(n.parent)) for n in ast.walk()], before_parents)

        # Malformed ASTs must not crash
        for cls in (exp.Left, exp.Right):
            for malformed in (
                cls(this=exp.column("x"), negative_length_returns_empty=True),
                cls(expression=exp.Literal.number(-2), negative_length_returns_empty=True),
                cls(
                    this=exp.column("x"),
                    expression=exp.Paren(),
                    negative_length_returns_empty=True,
                ),
                cls(
                    this=exp.column("x"),
                    expression=exp.Paren(),
                    negative_length_returns_empty=False,
                ),
            ):
                for tgt in ("bigquery", "tsql"):
                    with self.subTest(cls=cls.__name__, tgt=tgt):
                        self.assertIsInstance(malformed.sql(tgt), str)

    def test_postgres_duckdb_negative_length_to_mysql_bigquery_tsql(self):
        # Postgres and DuckDB drop |n| characters from the opposite end for negative LEFT/RIGHT
        # lengths; MySQL/Doris/StarRocks would silently return '', BigQuery/T-SQL would error.
        for src in ("postgres", "duckdb"):
            for fn in ("LEFT", "RIGHT"):
                # Literal negative length
                for tgt, len_fn in (
                    ("mysql", "CHAR_LENGTH"),
                    ("doris", "CHAR_LENGTH"),
                    ("starrocks", "CHAR_LENGTH"),
                    ("bigquery", "LENGTH"),
                    ("tsql", "LEN"),
                    ("fabric", "LEN"),
                ):
                    with self.subTest(src=src, tgt=tgt, fn=fn):
                        self.assertEqual(
                            sqlglot.transpile(f"SELECT {fn}(x, -2)", read=src, write=tgt)[0],
                            f"SELECT {fn}(x, CASE WHEN {len_fn}(x) <= 2 THEN 0 ELSE {len_fn}(x) - 2 END)",
                        )
                        # Non-negative literal stays clean with zero bloat
                        self.assertEqual(
                            sqlglot.transpile(f"SELECT {fn}(x, 2)", read=src, write=tgt)[0],
                            f"SELECT {fn}(x, 2)",
                        )
                        # Dynamic length guards negative drop without unsigned subtraction underflow
                        self.assertEqual(
                            sqlglot.transpile(f"SELECT {fn}(x, n)", read=src, write=tgt)[0],
                            f"SELECT {fn}(x, CASE WHEN n < 0 THEN CASE WHEN {len_fn}(x) <= -n THEN 0 ELSE {len_fn}(x) - (-n) END ELSE n END)",
                        )

                # Same-semantics round-trips stay clean
                self.assertEqual(
                    sqlglot.transpile(f"SELECT {fn}(x, -2)", read=src, write="postgres")[0],
                    f"SELECT {fn}(x, -2)",
                )
                self.assertEqual(
                    sqlglot.transpile(f"SELECT {fn}(x, -2)", read=src, write="duckdb")[0],
                    f"SELECT {fn}(x, -2)",
                )

        # Redshift does not support negative-length drop (does not inherit Postgres drop tagging)
        self.assertEqual(
            sqlglot.transpile("SELECT LEFT(x, n)", read="redshift", write="mysql")[0],
            "SELECT LEFT(x, n)",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT RIGHT(x, n)", read="redshift", write="bigquery")[0],
            "SELECT RIGHT(x, n)",
        )

        # copy=False AST non-mutation for Postgres/DuckDB -> MySQL/BigQuery/T-SQL
        for src in ("postgres", "duckdb"):
            for tgt in ("mysql", "bigquery", "tsql"):
                with self.subTest(copy_false_src=src, copy_false_tgt=tgt):
                    ast = sqlglot.parse_one("SELECT LEFT(x, -2), RIGHT(x, n)", read=src)
                    before_repr = repr(ast)
                    before_parents = [(id(n), id(n.parent)) for n in ast.walk()]
                    out1 = ast.sql(tgt, copy=False)
                    out2 = ast.sql(tgt, copy=False)
                    self.assertEqual(out1, out2)
                    self.assertEqual(repr(ast), before_repr)
                    self.assertEqual([(id(n), id(n.parent)) for n in ast.walk()], before_parents)

    def test_snowflake_spark_and_redshift_negative_length_lowering(self):
        # Postgres/DuckDB drop-from-opposite-end -> Snowflake, Spark2, Spark, Databricks, Redshift
        for src in ("postgres", "duckdb"):
            for tgt in ("snowflake", "spark2", "spark", "databricks", "redshift"):
                for fn in ("LEFT", "RIGHT"):
                    with self.subTest(src=src, tgt=tgt, fn=fn):
                        self.assertEqual(
                            sqlglot.transpile(f"SELECT {fn}(x, -2)", read=src, write=tgt)[0],
                            f"SELECT {fn}(x, CASE WHEN LENGTH(x) <= 2 THEN 0 ELSE LENGTH(x) - 2 END)",
                        )
                        self.assertEqual(
                            sqlglot.transpile(f"SELECT {fn}(x, 2)", read=src, write=tgt)[0],
                            f"SELECT {fn}(x, 2)",
                        )
                        self.assertEqual(
                            sqlglot.transpile(f"SELECT {fn}(x, n)", read=src, write=tgt)[0],
                            f"SELECT {fn}(x, CASE WHEN n < 0 THEN CASE WHEN LENGTH(x) <= -n THEN 0 ELSE LENGTH(x) - (-n) END ELSE n END)",
                        )

        # Redshift clamps negative-empty sources (MySQL/Snowflake/Spark) to 0 without crashing
        for src in ("mysql", "snowflake", "spark", "databricks"):
            for fn in ("LEFT", "RIGHT"):
                with self.subTest(redshift_clamp_src=src, fn=fn):
                    self.assertEqual(
                        sqlglot.transpile(f"SELECT {fn}(x, -2)", read=src, write="redshift")[0],
                        f"SELECT {fn}(x, 0)",
                    )
                    self.assertEqual(
                        sqlglot.transpile(f"SELECT {fn}(x, 2)", read=src, write="redshift")[0],
                        f"SELECT {fn}(x, 2)",
                    )
                    self.assertEqual(
                        sqlglot.transpile(f"SELECT {fn}(x, n)", read=src, write="redshift")[0],
                        f"SELECT {fn}(x, CASE WHEN n < 0 THEN 0 ELSE n END)",
                    )

        # Same-semantics empty-returning cross-dialect pairs stay clean with zero bloat
        for src, tgt in (
            ("mysql", "snowflake"),
            ("snowflake", "spark"),
            ("spark", "databricks"),
            ("databricks", "mysql"),
        ):
            with self.subTest(same_empty_src=src, same_empty_tgt=tgt):
                self.assertEqual(
                    sqlglot.transpile("SELECT LEFT(x, -2), RIGHT(x, n)", read=src, write=tgt)[0],
                    "SELECT LEFT(x, -2), RIGHT(x, n)",
                )


if __name__ == "__main__":
    unittest.main()
