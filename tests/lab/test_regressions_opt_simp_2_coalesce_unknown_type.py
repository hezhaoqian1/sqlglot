import sqlite3
import unittest

import duckdb

import sqlglot
from sqlglot import exp
from sqlglot.optimizer import optimize
from sqlglot.optimizer.annotate_types import annotate_types
from sqlglot.optimizer.simplify import simplify


class TestOptSimp2CoalesceUnknownType(unittest.TestCase):
    def setUp(self) -> None:
        self.con = duckdb.connect()
        self.con.execute(
            """
            CREATE TABLE t (id INT, s VARCHAR, n INT, d DOUBLE, f FLOAT);
            INSERT INTO t VALUES
                (1, '10', 10, 10.0, 10.0),
                (2, '2', 2, 2.0, 2.0),
                (3, NULL, NULL, NULL, NULL);
            """
        )
        self.sqlite = sqlite3.connect(":memory:")
        self.sqlite.executescript(
            """
            CREATE TABLE t (id INT, s TEXT, n INT);
            INSERT INTO t VALUES (1, '10', 10), (2, '2', 2), (3, NULL, NULL);
            """
        )
        self.schema = {
            "t": {"id": "INT", "s": "VARCHAR", "n": "INT", "d": "DOUBLE", "f": "FLOAT"},
        }

    def tearDown(self) -> None:
        self.con.close()
        self.sqlite.close()

    def _optimize_coalesce(self, sql: str, *, dialect: str = "duckdb") -> str:
        tree = sqlglot.parse_one(sql, read=dialect)
        opt = optimize(tree, schema=self.schema, dialect=dialect)
        opt = simplify(opt, dialect=dialect, coalesce_simplification=True)
        return opt.sql(dialect)

    def _assert_duckdb_matches(self, sql: str) -> str:
        expected = self.con.execute(sql).fetchall()
        opt_sql = self._optimize_coalesce(sql, dialect="duckdb")
        actual = self.con.execute(opt_sql).fetchall()
        self.assertEqual(actual, expected, f"SQL: {sql}\nOPT: {opt_sql}")
        return opt_sql

    def test_nonnull_first_arg_preserves_cross_type_coercion(self) -> None:
        cases = [
            "SELECT COALESCE('10', 2) < '9'",
            "SELECT COALESCE('10', 2) > '9'",
            "SELECT COALESCE('10', 2, '3') < '9'",
            "SELECT COALESCE('10', 2)",
            "SELECT typeof(COALESCE('10', 2))",
            "SELECT typeof(COALESCE('1.5', 2.0))",
            "SELECT COALESCE('2024-01-01', DATE '2024-01-02')",
            "SELECT typeof(COALESCE('2024-01-01', DATE '2024-01-02'))",
            "SELECT COALESCE(DATE '2024-01-01', 'not-a-date')",
            "SELECT COALESCE('1.5', 2) < '9'",
            "SELECT COALESCE('10', n) < '9' FROM t ORDER BY id",
            "SELECT typeof(COALESCE('10', n)) FROM t ORDER BY id",
            "SELECT COALESCE('10', LIST_EXTRACT([n], 1)) < '9' FROM t ORDER BY id",
            "SELECT COALESCE(1, LIST_EXTRACT([d], 1)) < '10.5' FROM t ORDER BY id",
            "SELECT typeof(COALESCE(1, LIST_EXTRACT([d], 1))) FROM t ORDER BY id",
            "SELECT CAST(COALESCE(CAST(1 AS DECIMAL), CAST(2 AS DECIMAL(10, 4))) AS VARCHAR)",
            "SELECT CAST(COALESCE(1.0, CAST(2 AS DECIMAL(10, 4))) AS VARCHAR)",
            "SELECT typeof(COALESCE(CAST(1 AS DECIMAL), CAST(2 AS BIGINT)))",
            "SELECT typeof(COALESCE(CAST(1 AS UBIGINT), CAST(2 AS BIGINT)))",
            "SELECT typeof(COALESCE(1, CAST(2 AS BIGINT)))",
            "SELECT CAST(COALESCE(1.0, 2.55) AS VARCHAR)",
            "SELECT typeof(COALESCE(1.0, 2.55))",
            "SELECT typeof(COALESCE(1.0, 10.0))",
            "SELECT typeof(COALESCE(1.0, 1e0))",
            "SELECT typeof(COALESCE(1e0, 1.0))",
            "SELECT COALESCE('a', 'b' COLLATE 'nocase') = 'A'",
            # Audit #1.1: TRY_CAST / non-ISO / numeric literal casts can evaluate to NULL.
            "SELECT COALESCE(TRY_CAST('20240101' AS DATE), DATE '2024-01-02')",
            "SELECT COALESCE(TRY_CAST('2024-W01-1' AS DATE), DATE '2024-01-02')",
            "SELECT COALESCE(TRY_CAST(20240101 AS DATE), DATE '2024-01-02')",
            # c3250500 07:21 & Audit #1.3: leading-zero / edge fixed-point decimals.
            "SELECT typeof(COALESCE(01.0, 20.0))",
            "SELECT typeof(COALESCE(00.5, 10.5))",
            "SELECT typeof(COALESCE(0.5, 00.5))",
            "SELECT typeof(COALESCE(01.0, 1.0))",
            "SELECT typeof(COALESCE(.5, 0.5))",
            "SELECT typeof(COALESCE(0., 0.0))",
        ]
        for sql in cases:
            with self.subTest(sql=sql):
                self._assert_duckdb_matches(sql)

        # Runtime conversion errors must not be silently suppressed by dropping integer/decimal/date args.
        for err_sql in (
            "SELECT COALESCE('a', 1)",
            "SELECT COALESCE('1.5', 2.0) < '10'",
            "SELECT COALESCE('not-a-date', DATE '2024-01-01')",
        ):
            with self.subTest(err_sql=err_sql):
                opt_sql = self._optimize_coalesce(err_sql)
                with self.assertRaises(duckdb.ConversionException):
                    self.con.execute(opt_sql).fetchall()

    def test_coalesce_comparison_preserves_cross_type_coercion(self) -> None:
        # Live DuckDB silent wrong result: COALESCE(n, '10') coerces '10' to INT (10 < 9 is FALSE),
        # whereas substituting '10' < '9' compares strings (TRUE) and wrongly includes row 3!
        cases = [
            "SELECT id FROM t WHERE COALESCE(n, '10') < '9' ORDER BY id",
            "SELECT id FROM t WHERE '9' > COALESCE(n, '10') ORDER BY id",
            "SELECT id, COALESCE(n, '10') < '9' FROM t ORDER BY id",
            "SELECT id FROM t WHERE COALESCE(n, NULL, '10') < '9' ORDER BY id",
            "SELECT id FROM t WHERE COALESCE(n, 10, '2') < '9' ORDER BY id",
            "SELECT id FROM t WHERE COALESCE(n, '10', 2) < '9' ORDER BY id",
            "SELECT id FROM t WHERE COALESCE(LIST_EXTRACT([n], 1), '10') < '9' ORDER BY id",
            "SELECT id FROM t WHERE COALESCE(LIST_EXTRACT([d], 1), 10) < '10.5' ORDER BY id",
            "SELECT id FROM t WHERE COALESCE(n, 10, LIST_EXTRACT([d], 1)) < '10.5' ORDER BY id",
            # Blocker #1: lossy numeric widening (DOUBLE/FLOAT vs BIGINT/INT/FLOAT) must not fold.
            "SELECT id FROM t WHERE COALESCE(d, 9007199254740993) = 9007199254740992 ORDER BY id",
            "SELECT id FROM t WHERE COALESCE(f, 16777217) = 16777216 ORDER BY id",
            "SELECT id FROM t WHERE COALESCE(d, CAST(16777216.0 AS FLOAT)) = 16777217 ORDER BY id",
            # Blocker #4: unknown non-Column kept_args (LIST_EXTRACT) must not bypass guard.
            "SELECT id FROM t WHERE COALESCE(LIST_EXTRACT([d], 1), 9007199254740993) = 9007199254740992 ORDER BY id",
            # Audit #1.1: TRY_CAST in comparison rewrite must not drop fallback DATE.
            "SELECT COALESCE(x, TRY_CAST('20240101' AS DATE), DATE '2024-01-02') = DATE '2024-01-02' FROM (VALUES (CAST(NULL AS DATE))) AS v(x)",
        ]
        for sql in cases:
            with self.subTest(sql=sql):
                self._assert_duckdb_matches(sql)

        # Runtime conversion error on incompatible fallback literal must not be suppressed.
        opt_conv = self._optimize_coalesce("SELECT id FROM t WHERE COALESCE(n, 'abc') < '9'")
        with self.assertRaises(duckdb.ConversionException):
            self.con.execute(opt_conv).fetchall()

        # Binder errors from mixed-type COALESCE must not be silently swallowed.
        for binder_sql in (
            "SELECT COALESCE('10', NULL, 2) < '9'",
            "SELECT COALESCE(NULL, '10', 2) < '9'",
            "SELECT id FROM t WHERE COALESCE(s, 2) < '9' ORDER BY id",
            "SELECT id FROM t WHERE COALESCE(s, '5', 2) < '9' ORDER BY id",
            "SELECT id FROM t WHERE COALESCE(s, n, '10') < '9' ORDER BY id",
            "SELECT id FROM t WHERE COALESCE(s, DATE '2024-01-02') > '2024-01-01'",
            "SELECT id FROM t WHERE COALESCE(LIST_EXTRACT([s], 1), 10) < 9 ORDER BY id",
            "SELECT COALESCE('2', -'10')",
            "SELECT COALESCE(TRUE, -TRUE)",
            "SELECT COALESCE(DATE '2024-01-01', -DATE '2024-01-02')",
        ):
            with self.subTest(binder_sql=binder_sql):
                opt_sql = self._optimize_coalesce(binder_sql)
                with self.assertRaises(duckdb.BinderException):
                    self.con.execute(opt_sql).fetchall()

        # Narrower fallback arg (INT inside DOUBLE COALESCE) compared against cross-family string
        # literal must not substitute `10 < '10.5'` (which fails in Postgres).
        pg_opt = self._optimize_coalesce(
            "SELECT id FROM t WHERE COALESCE(d, 10) < '10.5'", dialect="postgres"
        )
        self.assertIn("COALESCE", pg_opt)

        # Blocker #2: permissive dialect.COERCES_TO (databricks/hive/bigquery) must not allow cross-family folding.
        for dialect, sql in (
            ("databricks", "SELECT id FROM t WHERE COALESCE(n, '10') < '9'"),
            ("databricks", "SELECT COALESCE(1, 'a')"),
            ("hive", "SELECT id FROM t WHERE COALESCE(s, 10) < '9'"),
            ("bigquery", "SELECT COALESCE(DATE '2024-01-01', 'not-a-date')"),
            (
                "bigquery",
                "SELECT COALESCE(TIMESTAMP '2024-01-01 00:00:00+00:00', DATE '2024-01-02')",
            ),
        ):
            with self.subTest(cross_family_dialect=dialect, sql=sql):
                opt_sql = self._optimize_coalesce(sql, dialect=dialect)
                self.assertIn("COALESCE", opt_sql)

        # Blocker #5: distinct USERDEFINED types, differing collations, semi-structured types,
        # and malformed Cast(to=None) must never fold or crash.
        for dialect, sql in (
            ("postgres", "SELECT COALESCE(CAST(1 AS my_type_a), CAST(2 AS my_type_b))"),
            (
                "postgres",
                "SELECT COALESCE(CAST('a' AS VARCHAR COLLATE \"C\"), CAST('b' AS VARCHAR COLLATE \"POSIX\"))",
            ),
            ("snowflake", "SELECT COALESCE(CAST(1 AS VARIANT), CAST(2 AS INT))"),
            ("redshift", "SELECT COALESCE(CAST(1 AS SUPER), CAST(2 AS INT))"),
            ("clickhouse", "SELECT COALESCE(CAST(1 AS Dynamic), CAST(2 AS Int32))"),
        ):
            with self.subTest(opaque_dialect=dialect, sql=sql):
                annotated = annotate_types(sqlglot.parse_one(sql, read=dialect), dialect=dialect)
                simplified = simplify(annotated, dialect=dialect, coalesce_simplification=True)
                self.assertIn("COALESCE", simplified.sql(dialect))

        malformed_coalesce = exp.Coalesce(
            this=exp.Cast(this=exp.Literal.number(1), to=None),
            expressions=[exp.Literal.number(2)],
        )
        malformed_res = simplify(malformed_coalesce, dialect="duckdb", coalesce_simplification=True)
        self.assertIsInstance(malformed_res, exp.Coalesce)

        # Programmatic leading-dot literal '.5' vs '0.5' must not fold.
        dot_coal = exp.Coalesce(
            this=exp.Literal(this=".5", is_string=False),
            expressions=[exp.Literal(this="0.5", is_string=False)],
        )
        self.assertIsInstance(
            simplify(dot_coal, dialect="duckdb", coalesce_simplification=True), exp.Coalesce
        )

        # Unannotated columns on a concrete dialect must not fold (type could be DOUBLE/FLOAT/VARCHAR/DATE).
        for sql in (
            "SELECT typeof(COALESCE(1, d)) FROM t ORDER BY id",
            "SELECT id FROM t WHERE COALESCE(d, 9007199254740993) = 9007199254740992 ORDER BY id",
            "SELECT id FROM t WHERE COALESCE(f, 16777217) = 16777216 ORDER BY id",
            "SELECT id FROM t WHERE COALESCE(f, 16777217) = 16777217 ORDER BY id",
        ):
            with self.subTest(unannotated_duckdb=sql):
                expected = self.con.execute(sql).fetchall()
                simplified = simplify(
                    annotate_types(sqlglot.parse_one(sql, read="duckdb"), dialect="duckdb"),
                    dialect="duckdb",
                    coalesce_simplification=True,
                )
                self.assertIn("COALESCE", simplified.sql("duckdb"))
                self.assertEqual(self.con.execute(simplified.sql("duckdb")).fetchall(), expected)

        # Cross-dialect literal range, fixed-point vs DECIMAL(p, s), T-SQL TEXT, ClickHouse widths,
        # and nested/unparameterized equal-type safety.
        for dialect, sql in (
            ("spark", "SELECT COALESCE(1, 9007199254740993)"),
            ("spark", "SELECT COALESCE(1, 99999999999999999999)"),
            ("spark", "SELECT id FROM t WHERE COALESCE(d, 9007199254740993) = 9007199254740992"),
            ("presto", "SELECT COALESCE(1, -9007199254740993)"),
            ("clickhouse", "SELECT COALESCE(1, 300)"),
            ("clickhouse", "SELECT COALESCE(1, -1)"),
            ("clickhouse", "SELECT id FROM t WHERE COALESCE(u, -1) = -1"),
            ("postgres", "SELECT COALESCE(1, -2147483648)"),
            ("postgres", "SELECT COALESCE(-2147483648, 2147483648)"),
            ("bigquery", "SELECT COALESCE(2.0, CAST(1 AS DECIMAL(2, 1)))"),
            ("bigquery", "SELECT id FROM t WHERE COALESCE(CAST(n AS DECIMAL(2, 1)), 2.0) = 2.0"),
            ("clickhouse", "SELECT COALESCE(2.0, CAST(1 AS Decimal(2, 1)))"),
            ("clickhouse", "SELECT id FROM t WHERE COALESCE(CAST(n AS Decimal(2, 1)), 2.0) = 2.0"),
            ("tsql", "SELECT COALESCE('a', CAST('b' AS TEXT)) = 'a'"),
            ("oracle", "SELECT COALESCE('a', CAST('b' AS TEXT)) = 'a' FROM DUAL"),
            ("mysql", "SELECT COALESCE('a', CAST('b' AS TEXT)) = 'a'"),
            ("oracle", "SELECT COALESCE('', 'fallback') FROM DUAL"),
            ("oracle", "SELECT COALESCE(t.s, '', 'fallback') = 'fallback' FROM t"),
            (
                "bigquery",
                "SELECT COALESCE(SAFE_CAST('2024-01-01 12:34:56' AS DATE), DATE '2024-01-02')",
            ),
            (
                "",
                "SELECT COALESCE(CAST(TS_OR_DS_TO_DATE('2024-01-01 12') AS DATE), DATE '2024-01-02')",
            ),
            (
                "",
                "SELECT COALESCE(CAST(TS_OR_DS_TO_DATE('2024-01-01 120000') AS DATE), DATE '2024-01-02')",
            ),
            (
                "",
                "SELECT COALESCE(CAST(TS_OR_DS_TO_DATE('2024-01-01') AS DATE), DATE '2024-01-02')",
            ),
            ("postgres", "SELECT COALESCE(1e20, CAST(1 AS DOUBLE PRECISION)) + 1 = 1e20"),
            ("oracle", "SELECT COALESCE(1e20, CAST(1 AS BINARY_DOUBLE)) FROM DUAL"),
            ("duckdb", "SELECT COALESCE(1e400, 1e0)"),
            ("spark", "SELECT COALESCE(01.0, 20.0)"),
            ("spark", "SELECT COALESCE(00.5, 10.5)"),
            ("spark", "SELECT COALESCE(0.5, 1.5)"),
            ("snowflake", "SELECT COALESCE(0.5, 1.5)"),
            ("duckdb", "SELECT COALESCE(01.0, 20.0)"),
            ("duckdb", "SELECT COALESCE(0.5, 00.5)"),
            ("duckdb", "SELECT COALESCE(0., 0.0)"),
            (
                "postgres",
                "SELECT COALESCE(1, CAST(json_array_elements_text('[10, 20, 30]') AS INT))",
            ),
            (
                "postgres",
                "SELECT id FROM t WHERE COALESCE(CAST(s AS BPCHAR), CAST('a' AS BPCHAR)) = CAST('a' AS BPCHAR)",
            ),
            ("duckdb", "SELECT COALESCE('2', -'10')"),
            ("duckdb", "SELECT COALESCE(TRUE, -TRUE)"),
            ("duckdb", "SELECT COALESCE(DATE '2024-01-01', -DATE '2024-01-02')"),
            (
                "duckdb",
                "SELECT id FROM t WHERE COALESCE(CAST(n AS DECIMAL), CAST(2 AS DECIMAL)) = CAST(2 AS DECIMAL)",
            ),
        ):
            with self.subTest(r3_dialect=dialect, sql=sql):
                for use_annotate in (False, True):
                    expr = sqlglot.parse_one(sql, read=dialect)
                    if use_annotate:
                        expr = annotate_types(expr, dialect=dialect)
                    simplified = simplify(expr, dialect=dialect, coalesce_simplification=True)
                    self.assertIn("COALESCE", simplified.sql(dialect))

        # Identical nested/opaque/unparameterized DataTypes (e.g. ARRAY<UNKNOWN>, ARRAY<VARIANT>)
        # must not bypass _type_dominates via `kept == dropped`.
        for dtype_sql in ("ARRAY<UNKNOWN>", "ARRAY<VARIANT>", "STRUCT<a UNKNOWN>"):
            with self.subTest(nested_opaque_dtype=dtype_sql):
                dt = exp.DataType.build(dtype_sql)
                a1 = exp.Literal.number(1)
                a2 = exp.Literal.number(2)
                a1.type = dt.copy()
                a2.type = dt.copy()
                # Wrap as Cast with explicit opaque nested type so _coalesce_arg_type sees dt.
                c1 = exp.Cast(this=a1, to=dt.copy())
                c2 = exp.Cast(this=a2, to=dt.copy())
                c1.type = dt.copy()
                c2.type = dt.copy()
                coal = exp.Coalesce(this=c1, expressions=[c2])
                res = simplify(coal, dialect="duckdb", coalesce_simplification=True)
                self.assertIsInstance(res, exp.Coalesce)

        # Also test nonnull constant with opaque nested type on both args directly.
        for dtype_sql in ("ARRAY<UNKNOWN>", "ARRAY<VARIANT>", "STRUCT<a UNKNOWN>"):
            with self.subTest(nested_opaque_const=dtype_sql):
                dt = exp.DataType.build(dtype_sql)
                k1 = exp.Literal.string("a")
                k2 = exp.Literal.string("b")
                k1.type = dt.copy()
                k2.type = dt.copy()
                coal = exp.Coalesce(this=k1, expressions=[k2])
                res = simplify(coal, dialect="duckdb", coalesce_simplification=True)
                self.assertIsInstance(res, exp.Coalesce)

        unannotated_err = simplify(
            annotate_types(
                sqlglot.parse_one(
                    "SELECT typeof(COALESCE(1, s)) FROM t ORDER BY id", read="duckdb"
                ),
                dialect="duckdb",
            ),
            dialect="duckdb",
            coalesce_simplification=True,
        ).sql("duckdb")
        self.assertIn("COALESCE", unannotated_err)
        with self.assertRaises(duckdb.BinderException):
            self.con.execute(unannotated_err).fetchall()

        # Formatted CAST and Spark/Hive safe TO_DATE with Python-3.11-only compact/hour-only
        # timestamps must not fold to TRUE.
        for dialect, sql in (
            (
                "bigquery",
                "SELECT CAST('2024-01-02' AS DATE FORMAT 'YYYY-DD-MM') = DATE '2024-01-02'",
            ),
            ("spark", "SELECT TO_DATE('2024-01-01 12') = DATE '2024-01-01'"),
            ("spark", "SELECT TO_DATE('2024-01-01 120000') = DATE '2024-01-01'"),
        ):
            with self.subTest(date_fold_dialect=dialect, sql=sql):
                res = simplify(
                    annotate_types(sqlglot.parse_one(sql, read=dialect), dialect=dialect),
                    dialect=dialect,
                    coalesce_simplification=True,
                )
                self.assertNotEqual(res.sql(dialect), "SELECT TRUE")

        # SQLite flexible-typing parity: must preserve results too.
        for sql in (
            "SELECT COALESCE('10', 2) < '9'",
            "SELECT id FROM t WHERE COALESCE(s, 2) < '9' ORDER BY id",
            "SELECT id FROM t WHERE COALESCE(n, '10') < '9' ORDER BY id",
        ):
            with self.subTest(sqlite_sql=sql):
                expected = self.sqlite.execute(sql).fetchall()
                opt_sql = self._optimize_coalesce(sql, dialect="sqlite")
                self.assertEqual(self.sqlite.execute(opt_sql).fetchall(), expected, opt_sql)

    def test_unannotated_and_standalone_cross_type_coalesce_not_folded(self) -> None:
        for sql in (
            "SELECT COALESCE('10', 2) < '9'",
            "SELECT COALESCE('10', 2)",
            "SELECT COALESCE('10', -2) < '9'",
            "SELECT COALESCE('a', 1)",
            "SELECT COALESCE(1, '2')",
            "SELECT COALESCE(1, 2.5)",
            "SELECT COALESCE('10', x) < '9'",
            "SELECT COALESCE(x, '10') < '9'",
            "SELECT COALESCE(x, 10) < '10.5'",
        ):
            with self.subTest(sql=sql):
                # Without annotate_types
                unannotated = simplify(
                    sqlglot.parse_one(sql, read="duckdb"),
                    dialect="duckdb",
                    coalesce_simplification=True,
                )
                self.assertIn("COALESCE", unannotated.sql("duckdb"))

                # With annotate_types
                annotated = annotate_types(sqlglot.parse_one(sql, read="duckdb"), dialect="duckdb")
                simplified = simplify(annotated, dialect="duckdb", coalesce_simplification=True)
                self.assertIn("COALESCE", simplified.sql("duckdb"))

    def test_compatible_and_null_only_coalesce_still_simplifies(self) -> None:
        opt_same_str = self._assert_duckdb_matches("SELECT COALESCE('10', '20')")
        self.assertNotIn("COALESCE", opt_same_str)

        opt_null_str = self._assert_duckdb_matches("SELECT COALESCE('10', NULL)")
        self.assertNotIn("COALESCE", opt_null_str)

        # Dialects where SUPPORTS_NULL_TYPE=False (BigQuery DEFAULT_NULL_TYPE=INT64) must still
        # treat untyped literal NULL as non-coercing while keeping CAST(NULL AS INT64) typed.
        bq_null = simplify(
            annotate_types(
                sqlglot.parse_one("SELECT COALESCE('10', NULL)", read="bigquery"),
                dialect="bigquery",
            ),
            dialect="bigquery",
            coalesce_simplification=True,
        ).sql("bigquery")
        self.assertEqual(bq_null, "SELECT '10'")

        bq_cast_null = simplify(
            annotate_types(
                sqlglot.parse_one("SELECT COALESCE('10', CAST(NULL AS INT64))", read="bigquery"),
                dialect="bigquery",
            ),
            dialect="bigquery",
            coalesce_simplification=True,
        ).sql("bigquery")
        self.assertIn("COALESCE", bq_cast_null)

        opt_same_int = self._assert_duckdb_matches("SELECT COALESCE(10, 20)")
        self.assertNotIn("COALESCE", opt_same_int)

        opt_same_dec = self._assert_duckdb_matches("SELECT CAST(COALESCE(1.0, 2.0) AS VARCHAR)")
        self.assertNotIn("COALESCE", opt_same_dec)

        opt_same_zero_dec = self._assert_duckdb_matches(
            "SELECT CAST(COALESCE(0.5, 0.2) AS VARCHAR)"
        )
        self.assertNotIn("COALESCE", opt_same_zero_dec)

        opt_wider_int = self._assert_duckdb_matches("SELECT typeof(COALESCE(9007199254740993, 2))")
        self.assertNotIn("COALESCE", opt_wider_int)

        opt_wider_int_cmp = self._assert_duckdb_matches(
            "SELECT id FROM t WHERE COALESCE(CAST(n AS BIGINT), 2) = 2 ORDER BY id"
        )
        self.assertNotIn("COALESCE", opt_wider_int_cmp)

        opt_col_same = self._assert_duckdb_matches(
            "SELECT id FROM t WHERE COALESCE(n, 2) = 2 ORDER BY id"
        )
        self.assertNotIn("COALESCE", opt_col_same)

        opt_col_str = self._assert_duckdb_matches(
            "SELECT id FROM t WHERE COALESCE(s, '5') = '5' ORDER BY id"
        )
        self.assertNotIn("COALESCE", opt_col_str)

        # Unannotated column / Window on default Dialect still simplifies (matches simplify.sql).
        self.assertEqual(
            simplify(sqlglot.parse_one("COALESCE(x, 1) = 2"), coalesce_simplification=True).sql(),
            "NOT x IS NULL AND x = 2",
        )
        self.assertEqual(
            simplify(
                sqlglot.parse_one("COALESCE(ROW() OVER (), 1) = 1"), coalesce_simplification=True
            ).sql(),
            "ROW() OVER () = 1 OR ROW() OVER () IS NULL",
        )
        self.assertEqual(
            simplify(
                sqlglot.parse_one("COALESCE(CAST(CAST('2023-01-01' AS TIMESTAMP) AS DATE), x)"),
                coalesce_simplification=True,
            ).sql(),
            "CAST(CAST('2023-01-01' AS TIMESTAMP) AS DATE)",
        )


if __name__ == "__main__":
    unittest.main()
