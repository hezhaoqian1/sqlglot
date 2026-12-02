import itertools
import sqlite3
import unittest

import duckdb
import sqlglot
from sqlglot import exp


class TestNull1LeastGreatestSemantics(unittest.TestCase):
    """Cross-dialect TDD regressions for LEAST / GREATEST NULL propagation semantics."""

    def test_dialect_least_greatest_ignores_nulls_flags(self):
        for dialect in (
            "mysql",
            "doris",
            "starrocks",
            "bigquery",
            "presto",
            "trino",
            "snowflake",
            "sqlite",
            "oracle",
            "teradata",
        ):
            with self.subTest(dialect=dialect, expected=False):
                cls = sqlglot.Dialect.get_or_raise(dialect).__class__
                self.assertFalse(cls.LEAST_GREATEST_IGNORES_NULLS)
                q = "SELECT MIN(a, b)" if dialect == "sqlite" else "SELECT LEAST(a, b)"
                node = sqlglot.parse_one(q, read=dialect).find(exp.Least)
                self.assertIsNotNone(node)
                assert node is not None
                self.assertIs(node.args.get("ignore_nulls"), False)

        for dialect in (
            "postgres",
            "duckdb",
            "spark",
            "databricks",
            "tsql",
            "redshift",
            "clickhouse",
        ):
            with self.subTest(dialect=dialect, expected=True):
                cls = sqlglot.Dialect.get_or_raise(dialect).__class__
                self.assertTrue(cls.LEAST_GREATEST_IGNORES_NULLS)
                node = sqlglot.parse_one("SELECT LEAST(a, b)", read=dialect).find(exp.Least)
                self.assertIsNotNone(node)
                assert node is not None
                self.assertIs(node.args.get("ignore_nulls"), True)

    def test_null_propagating_to_null_ignoring_targets(self):
        ddb = duckdb.connect()
        sq = sqlite3.connect(":memory:")

        for src in ("mysql", "bigquery", "snowflake", "presto", "trino", "oracle", "teradata"):
            for tgt in (
                "postgres",
                "spark",
                "databricks",
                "tsql",
                "redshift",
                "clickhouse",
                "duckdb",
            ):
                with self.subTest(src=src, tgt=tgt):
                    self.assertEqual(
                        sqlglot.transpile("SELECT LEAST(a, b)", read=src, write=tgt)[0],
                        "SELECT CASE WHEN a IS NULL OR b IS NULL THEN NULL ELSE LEAST(a, b) END",
                    )
                    self.assertEqual(
                        sqlglot.transpile("SELECT GREATEST(a, b, c)", read=src, write=tgt)[0],
                        "SELECT CASE WHEN a IS NULL OR b IS NULL OR c IS NULL THEN NULL ELSE GREATEST(a, b, c) END",
                    )

        # SQLite MIN/MAX -> Postgres / Spark / T-SQL / Redshift
        for tgt in ("postgres", "spark", "tsql", "redshift"):
            with self.subTest(src="sqlite", tgt=tgt):
                self.assertEqual(
                    sqlglot.transpile("SELECT MIN(a, b)", read="sqlite", write=tgt)[0],
                    "SELECT CASE WHEN a IS NULL OR b IS NULL THEN NULL ELSE LEAST(a, b) END",
                )
                self.assertEqual(
                    sqlglot.transpile("SELECT MAX(a, b)", read="sqlite", write=tgt)[0],
                    "SELECT CASE WHEN a IS NULL OR b IS NULL THEN NULL ELSE GREATEST(a, b) END",
                )

        # Live parity: Postgres SQL executed in DuckDB (same NULL-ignoring semantics as Postgres)
        # must match SQLite NULL-propagating MIN/MAX across all 8 NULL combinations.
        for vals in list(itertools.product([3, None], [1, None], [2, None])) + [
            (-5, 0, None),
            ("b", None, "a"),
        ]:
            lits = ", ".join("NULL" if v is None else repr(v) for v in vals)
            for fn, sq_fn in (("LEAST", "MIN"), ("GREATEST", "MAX")):
                with self.subTest(fn=fn, vals=vals):
                    pg_sql = sqlglot.transpile(
                        f"SELECT {fn}({lits})", read="mysql", write="postgres"
                    )[0]
                    ddb_val = ddb.execute(pg_sql).fetchone()[0]
                    sq_val = sq.execute(f"SELECT {sq_fn}({lits})").fetchone()[0]
                    self.assertEqual(ddb_val, sq_val, pg_sql)

    def test_null_ignoring_to_null_propagating_targets(self):
        ddb = duckdb.connect()
        sq = sqlite3.connect(":memory:")

        for src in ("postgres", "duckdb", "spark", "tsql", "redshift"):
            for tgt in (
                "mysql",
                "doris",
                "starrocks",
                "bigquery",
                "presto",
                "trino",
                "oracle",
                "teradata",
            ):
                with self.subTest(src=src, tgt=tgt):
                    self.assertEqual(
                        sqlglot.transpile("SELECT LEAST(a, b)", read=src, write=tgt)[0],
                        "SELECT LEAST(COALESCE(a, b), COALESCE(b, a))",
                    )
                    self.assertEqual(
                        sqlglot.transpile("SELECT GREATEST(a, b, c)", read=src, write=tgt)[0],
                        "SELECT GREATEST(COALESCE(a, b, c), COALESCE(b, c, a), COALESCE(c, a, b))",
                    )

        # Snowflake explicit *_IGNORE_NULLS -> MySQL / BigQuery / Presto / Oracle / Teradata
        for tgt in ("mysql", "bigquery", "presto", "oracle", "teradata"):
            with self.subTest(src="snowflake_ignore_nulls", tgt=tgt):
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT LEAST_IGNORE_NULLS(a, b)", read="snowflake", write=tgt
                    )[0],
                    "SELECT LEAST(COALESCE(a, b), COALESCE(b, a))",
                )
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT GREATEST_IGNORE_NULLS(a, b)", read="snowflake", write=tgt
                    )[0],
                    "SELECT GREATEST(COALESCE(a, b), COALESCE(b, a))",
                )

        # Live parity: verify the generated COALESCE-rotation SQL evaluated under NULL-propagating
        # semantics (SQLite MIN/MAX) matches native DuckDB/Postgres LEAST/GREATEST on all 8 combinations.
        for vals in list(itertools.product([3, None], [1, None], [2, None])) + [
            (-5, 0, None),
            ("b", None, "a"),
        ]:
            lits = ", ".join("NULL" if v is None else repr(v) for v in vals)
            for fn, sq_fn in (("LEAST", "MIN"), ("GREATEST", "MAX")):
                with self.subTest(fn=fn, vals=vals):
                    mysql_sql = sqlglot.transpile(
                        f"SELECT {fn}({lits})", read="postgres", write="mysql"
                    )[0]
                    # Evaluate the exact COALESCE-rotation body using SQLite's NULL-propagating MIN/MAX
                    sq_sql = mysql_sql.replace(f"{fn}(", f"{sq_fn}(", 1)
                    sq_val = sq.execute(sq_sql).fetchone()[0]
                    ddb_val = ddb.execute(f"SELECT {fn}({lits})").fetchone()[0]
                    self.assertEqual(sq_val, ddb_val, mysql_sql)

    def test_same_semantics_no_bloat_and_synthesized_expressions(self):
        # Same-semantics cross-dialect pairs emit native LEAST/GREATEST without wrapping
        for src, tgt in (
            ("postgres", "spark"),
            ("spark", "postgres"),
            ("duckdb", "tsql"),
            ("mysql", "bigquery"),
            ("bigquery", "presto"),
            ("oracle", "mysql"),
            ("teradata", "oracle"),
            ("snowflake", "bigquery"),
        ):
            with self.subTest(src=src, tgt=tgt):
                self.assertEqual(
                    sqlglot.transpile("SELECT LEAST(a, b)", read=src, write=tgt)[0],
                    "SELECT LEAST(a, b)",
                )

        # Single-argument LEAST(a) needs no NULL wrapping regardless of dialect
        self.assertEqual(
            sqlglot.transpile("SELECT LEAST(a)", read="mysql", write="postgres")[0],
            "SELECT LEAST(a)",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT LEAST(a)", read="postgres", write="mysql")[0],
            "SELECT LEAST(a)",
        )

        # Synthesized exp.Greatest / exp.Least with ignore_nulls=None stays unwrapped on base Generator
        synth = exp.Greatest(this=exp.column("a"), expressions=[exp.column("b")])
        for tgt in ("postgres", "mysql", "bigquery", "presto", "oracle", "spark"):
            with self.subTest(synth_tgt=tgt):
                self.assertEqual(synth.sql(tgt), "GREATEST(a, b)")

        # Complex expression and non-Binary Predicate operands in CASE WHEN are parenthesized safely
        self.assertEqual(
            sqlglot.transpile("SELECT LEAST(a = 1, b OR c)", read="mysql", write="postgres")[0],
            "SELECT CASE WHEN (a = 1) IS NULL OR (b OR c) IS NULL THEN NULL ELSE LEAST(a = 1, b OR c) END",
        )
        for tgt in ("spark", "postgres"):
            with self.subTest(predicate_tgt=tgt):
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT LEAST(a BETWEEN 1 AND 2, b)", read="mysql", write=tgt
                    )[0],
                    "SELECT CASE WHEN (a BETWEEN 1 AND 2) IS NULL OR b IS NULL THEN NULL ELSE LEAST(a BETWEEN 1 AND 2, b) END",
                )
                self.assertEqual(
                    sqlglot.transpile("SELECT LEAST(a IN (1, 2), b)", read="mysql", write=tgt)[0],
                    "SELECT CASE WHEN (a IN (1, 2)) IS NULL OR b IS NULL THEN NULL ELSE LEAST(a IN (1, 2), b) END",
                )

    def test_copy_false_non_mutation_and_malformed(self):
        for src, q, tgts in (
            ("mysql", "SELECT LEAST(a, b, c)", ("postgres", "spark", "tsql", "duckdb")),
            (
                "postgres",
                "SELECT LEAST(a, b, c)",
                ("mysql", "bigquery", "presto", "oracle", "sqlite"),
            ),
            ("postgres", "SELECT GREATEST(a, b)", ("mysql", "teradata", "sqlite")),
        ):
            for tgt in tgts:
                with self.subTest(src=src, tgt=tgt, q=q):
                    ast = sqlglot.parse_one(q, read=src)
                    before_repr = repr(ast)
                    before_parents = [(id(n), id(n.parent)) for n in ast.walk()]
                    out1 = ast.sql(tgt, copy=False)
                    out2 = ast.sql(tgt, copy=False)
                    self.assertEqual(out1, out2)
                    self.assertEqual(repr(ast), before_repr)
                    self.assertEqual([(id(n), id(n.parent)) for n in ast.walk()], before_parents)

        # Malformed ASTs (missing this or None expression) must not crash
        for cls in (exp.Greatest, exp.Least):
            for malformed in (
                cls(ignore_nulls=False),
                cls(ignore_nulls=True),
                cls(expressions=[exp.column("b")], ignore_nulls=False),
                cls(expressions=[exp.column("b")], ignore_nulls=True),
                cls(this=exp.column("a"), expressions=[None], ignore_nulls=False),
                cls(this=exp.column("a"), expressions=[None], ignore_nulls=True),
            ):
                for tgt in ("postgres", "mysql", "bigquery", "sqlite"):
                    with self.subTest(cls=cls.__name__, tgt=tgt):
                        self.assertIsInstance(malformed.sql(tgt), str)

    def test_null_1b_hive_spark_exasol_and_duckdb_guards(self):
        # Hive (HIVE-12082) and Exasol propagate NULLs; Spark2 / Spark / Databricks ignore NULLs
        for dialect in ("hive", "exasol"):
            with self.subTest(dialect=dialect, expected=False):
                self.assertFalse(
                    sqlglot.Dialect.get_or_raise(dialect).__class__.LEAST_GREATEST_IGNORES_NULLS
                )
                self.assertEqual(
                    sqlglot.transpile("SELECT LEAST(a, b)", read=dialect, write="postgres")[0],
                    "SELECT CASE WHEN a IS NULL OR b IS NULL THEN NULL ELSE LEAST(a, b) END",
                )
                self.assertEqual(
                    sqlglot.transpile("SELECT LEAST(a, b)", read="postgres", write=dialect)[0],
                    "SELECT LEAST(COALESCE(a, b), COALESCE(b, a))",
                )

        for dialect in ("spark2", "spark", "databricks"):
            with self.subTest(dialect=dialect, expected=True):
                self.assertTrue(
                    sqlglot.Dialect.get_or_raise(dialect).__class__.LEAST_GREATEST_IGNORES_NULLS
                )
                self.assertEqual(
                    sqlglot.transpile("SELECT LEAST(a, b)", read="hive", write=dialect)[0],
                    "SELECT CASE WHEN a IS NULL OR b IS NULL THEN NULL ELSE LEAST(a, b) END",
                )
                self.assertEqual(
                    sqlglot.transpile("SELECT LEAST(a, b)", read=dialect, write="hive")[0],
                    "SELECT LEAST(COALESCE(a, b), COALESCE(b, a))",
                )

        # DuckDB: 1-arg unwrap, Predicate wrapping (BETWEEN / IN), and malformed AST non-crash
        self.assertEqual(
            sqlglot.transpile("SELECT LEAST(a)", read="mysql", write="duckdb")[0],
            "SELECT LEAST(a)",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT LEAST(a BETWEEN 1 AND 2, b)", read="mysql", write="duckdb")[
                0
            ],
            "SELECT CASE WHEN (a BETWEEN 1 AND 2) IS NULL OR b IS NULL THEN NULL ELSE LEAST(a BETWEEN 1 AND 2, b) END",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT LEAST(a IN (1, 2), b)", read="mysql", write="duckdb")[0],
            "SELECT CASE WHEN (a IN (1, 2)) IS NULL OR b IS NULL THEN NULL ELSE LEAST(a IN (1, 2), b) END",
        )
        for cls in (exp.Greatest, exp.Least):
            for malformed in (
                cls(ignore_nulls=False),
                cls(expressions=[exp.column("b")], ignore_nulls=False),
                cls(this=exp.column("a"), expressions=[None], ignore_nulls=False),
            ):
                self.assertIsInstance(malformed.sql("duckdb"), str)


if __name__ == "__main__":
    unittest.main()
