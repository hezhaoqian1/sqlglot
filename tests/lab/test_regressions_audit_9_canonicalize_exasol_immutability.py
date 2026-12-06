import unittest

import duckdb

import sqlglot
from sqlglot import exp
from sqlglot.optimizer import optimize
from sqlglot.optimizer.annotate_types import annotate_types
from sqlglot.optimizer.canonicalize import canonicalize
from sqlglot.optimizer.qualify import qualify


class TestAuditFix9CanonicalizeExasolImmutability(unittest.TestCase):
    def setUp(self) -> None:
        self.duck = duckdb.connect(":memory:")
        self.duck.execute("CREATE TABLE t_dates (id INT, d DATE, d2 DATE, ts TIMESTAMP)")
        self.duck.execute(
            """
            INSERT INTO t_dates VALUES
                (1, DATE '2024-01-01', DATE '2024-01-05', TIMESTAMP '2024-01-01 08:00:00'),
                (2, DATE '2024-01-15', DATE '2024-01-10', TIMESTAMP '2024-01-15 12:30:00'),
                (3, DATE '2024-01-31', DATE '2024-01-20', TIMESTAMP '2024-01-31 18:00:00'),
                (4, DATE '2024-02-01', DATE '2024-01-25', TIMESTAMP '2024-02-01 00:00:00')
            """
        )

    def tearDown(self) -> None:
        self.duck.close()

    def test_canonicalize_between_coerces_high_and_mixed_temporal(self) -> None:
        schema = {
            "t_dates": {
                "id": "INT",
                "d": "DATE",
                "d2": "DATE",
                "ts": "TIMESTAMP",
            }
        }

        # Both low and high string bounds must be coerced to DATE
        q1 = "SELECT id FROM t_dates WHERE d BETWEEN '2024-01-01' AND '2024-01-31' ORDER BY id"
        opt1 = optimize(
            sqlglot.parse_one(q1, read="duckdb"),
            schema=schema,
            dialect="duckdb",
            rules=(qualify, annotate_types, canonicalize),
        )
        between1 = opt1.find(exp.Between)
        self.assertIsNotNone(between1)
        assert between1 is not None
        self.assertIsInstance(between1.args["low"], exp.Cast)
        self.assertIsInstance(between1.args["high"], exp.Cast)
        self.assertEqual(between1.args["low"].to, exp.DataType.build("DATE"))
        self.assertEqual(between1.args["high"].to, exp.DataType.build("DATE"))
        self.assertEqual(
            self.duck.execute(q1).fetchall(),
            self.duck.execute(opt1.sql("duckdb")).fetchall(),
        )
        # Presto SQL must have CAST on both bounds so strict Presto/Trino does not crash
        presto_sql = opt1.sql("presto")
        self.assertIn("CAST('2024-01-01' AS DATE)", presto_sql)
        self.assertIn("CAST('2024-01-31' AS DATE)", presto_sql)

        # Only high is a text literal (low is already DATE column)
        q2 = "SELECT id FROM t_dates WHERE d BETWEEN d2 AND '2024-01-31' ORDER BY id"
        opt2 = optimize(
            sqlglot.parse_one(q2, read="duckdb"),
            schema=schema,
            dialect="duckdb",
            rules=(qualify, annotate_types, canonicalize),
        )
        between2 = opt2.find(exp.Between)
        self.assertIsNotNone(between2)
        assert between2 is not None
        self.assertIsInstance(between2.args["high"], exp.Cast)
        self.assertEqual(between2.args["high"].to, exp.DataType.build("DATE"))
        self.assertEqual(
            self.duck.execute(q2).fetchall(),
            self.duck.execute(opt2.sql("duckdb")).fetchall(),
        )

        # Mixed DATE + DATETIME bounds (low is DATETIME string, high is DATE string)
        expr3 = sqlglot.parse_one(
            "SELECT id FROM t_dates WHERE t_dates.d BETWEEN '2024-01-01 00:00:00' AND '2024-01-31'",
            read="mysql",
        )
        canon3 = canonicalize(annotate_types(expr3, schema=schema, dialect="mysql"), dialect="mysql")
        between3 = canon3.find(exp.Between)
        self.assertIsNotNone(between3)
        assert between3 is not None
        self.assertEqual(between3.this.sql(), "CAST(t_dates.d AS DATETIME)")
        self.assertEqual(between3.args["low"].sql(), "CAST('2024-01-01 00:00:00' AS DATETIME)")
        self.assertEqual(between3.args["high"].sql(), "CAST('2024-01-31' AS DATETIME)")

        # Mixed DATE + DATETIME bounds (low is DATE string, high is DATETIME string)
        expr4 = sqlglot.parse_one(
            "SELECT id FROM t_dates WHERE t_dates.d BETWEEN '2024-01-01' AND '2024-01-31 12:30:00'",
            read="mysql",
        )
        canon4 = canonicalize(annotate_types(expr4, schema=schema, dialect="mysql"), dialect="mysql")
        between4 = canon4.find(exp.Between)
        self.assertIsNotNone(between4)
        assert between4 is not None
        self.assertEqual(between4.this.sql(), "CAST(t_dates.d AS DATETIME)")
        self.assertEqual(between4.args["low"].sql(), "CAST('2024-01-01' AS DATETIME)")
        self.assertEqual(between4.args["high"].sql(), "CAST('2024-01-31 12:30:00' AS DATETIME)")

        # TIMESTAMP column with DATE string bounds keeps TIMESTAMP on both bounds
        expr5 = sqlglot.parse_one(
            "SELECT id FROM t_dates WHERE t_dates.ts BETWEEN '2024-01-01' AND '2024-01-31'"
        )
        canon5 = canonicalize(annotate_types(expr5, schema=schema))
        between5 = canon5.find(exp.Between)
        self.assertIsNotNone(between5)
        assert between5 is not None
        self.assertEqual(between5.args["low"].sql(), "CAST('2024-01-01' AS TIMESTAMP)")
        self.assertEqual(between5.args["high"].sql(), "CAST('2024-01-31' AS TIMESTAMP)")

        # Text `this` + text `low` + DATE `high`: must coerce `low` too (no uncast VARCHAR)
        expr6 = sqlglot.parse_one(
            "SELECT id FROM t_dates WHERE '2024-01-15' BETWEEN '2024-01-01' AND t_dates.d"
        )
        canon6 = canonicalize(annotate_types(expr6, schema=schema))
        between6 = canon6.find(exp.Between)
        self.assertIsNotNone(between6)
        assert between6 is not None
        self.assertEqual(between6.this.sql(), "CAST('2024-01-15' AS DATE)")
        self.assertEqual(between6.args["low"].sql(), "CAST('2024-01-01' AS DATE)")
        self.assertEqual(between6.args["high"].sql(), "t_dates.d")

        # Text `this` + DATETIME text `low` + DATE `high` (MySQL promote=True): single cast on all 3
        expr7 = sqlglot.parse_one(
            "SELECT id FROM t_dates WHERE '2024-01-15' BETWEEN '2024-01-01 12:00:00' AND t_dates.d",
            read="mysql",
        )
        canon7 = canonicalize(annotate_types(expr7, schema=schema, dialect="mysql"), dialect="mysql")
        between7 = canon7.find(exp.Between)
        self.assertIsNotNone(between7)
        assert between7 is not None
        self.assertEqual(between7.this.sql(), "CAST('2024-01-15' AS DATETIME)")
        self.assertEqual(between7.args["low"].sql(), "CAST('2024-01-01 12:00:00' AS DATETIME)")
        self.assertEqual(between7.args["high"].sql(), "CAST(t_dates.d AS DATETIME)")

    def test_exasol_local_prefix_respects_subquery_scope_and_immutability(self) -> None:
        # Subquery in WHERE must not have its inner column rewritten to LOCAL.x
        q1 = "SELECT a + 1 AS x FROM t WHERE EXISTS (SELECT 1 FROM s WHERE x = 1)"
        expr1 = sqlglot.parse_one(q1, read="exasol")
        before1 = repr(expr1)
        self.assertEqual(
            expr1.sql("exasol", copy=False),
            "SELECT a + 1 AS x FROM t WHERE EXISTS(SELECT 1 FROM s WHERE x = 1)",
        )
        self.assertEqual(repr(expr1), before1)

        # Outer x rewritten to LOCAL.x while inner subquery x stays untouched
        q2 = "SELECT a + 1 AS x FROM t WHERE x > 10 AND EXISTS (SELECT 1 FROM s WHERE x = 1)"
        expr2 = sqlglot.parse_one(q2, read="exasol")
        before2 = repr(expr2)
        alias_node = expr2.selects[0].args["alias"]
        self.assertEqual(
            expr2.sql("exasol", copy=False),
            "SELECT a + 1 AS x FROM t WHERE LOCAL.x > 10 AND EXISTS(SELECT 1 FROM s WHERE x = 1)",
        )
        self.assertEqual(repr(expr2), before2)
        self.assertIs(alias_node.parent, expr2.selects[0])

        # IN subquery: LHS gets LOCAL.x, subquery body stays untouched
        q3 = "SELECT a + 1 AS x FROM t WHERE x IN (SELECT x FROM s)"
        self.assertEqual(
            sqlglot.transpile(q3, read="exasol", write="exasol")[0],
            "SELECT a + 1 AS x FROM t WHERE LOCAL.x IN (SELECT x FROM s)",
        )

        # Scalar subquery in SELECT list stays untouched while outer sibling ref gets LOCAL.x
        q4 = "SELECT a + 1 AS x, (SELECT x FROM s WHERE x = 1) AS y, x + 2 AS z FROM t"
        self.assertEqual(
            sqlglot.transpile(q4, read="exasol", write="exasol")[0],
            "SELECT a + 1 AS x, (SELECT x FROM s WHERE x = 1) AS y, LOCAL.x + 2 AS z FROM t",
        )

        # GROUP BY / HAVING with nested EXISTS subquery
        q5 = (
            "SELECT a + 1 AS x FROM t GROUP BY x "
            "HAVING x > 1 AND EXISTS (SELECT 1 FROM s HAVING x > 0)"
        )
        self.assertEqual(
            sqlglot.transpile(q5, read="exasol", write="exasol")[0],
            "SELECT a + 1 AS x FROM t GROUP BY LOCAL.x "
            "HAVING LOCAL.x > 1 AND EXISTS(SELECT 1 FROM s HAVING x > 0)",
        )

        # copy=False immutability on FROM local, qualify_unscoped_star, group_by_all, regexplike
        cases = [
            (
                'SELECT ID FROM local WHERE "LOCAL".ID IS NULL',
                "exasol",
                'SELECT ID FROM "LOCAL" WHERE "LOCAL".ID IS NULL',
            ),
            ("SELECT *, 1 FROM t", "", "SELECT t.*, 1 FROM t"),
            (
                "SELECT id, COUNT(*) FROM t GROUP BY ALL",
                "duckdb",
                "SELECT id, COUNT(*) FROM t GROUP BY 1",
            ),
            (
                "SELECT * FROM t GROUP BY ALL",
                "duckdb",
                "SELECT DISTINCT * FROM t",
            ),
            ("SELECT a RLIKE 'foo'", "hive", "SELECT a REGEXP_LIKE '.*foo.*'"),
            ("SELECT a RLIKE b", "hive", "SELECT a REGEXP_LIKE ('.*' || b || '.*')"),
        ]
        for sql, read_dialect, expected in cases:
            with self.subTest(sql=sql):
                parsed = sqlglot.parse_one(sql, read=read_dialect)
                before_repr = repr(parsed)
                before_src = parsed.sql(read_dialect)
                self.assertEqual(parsed.sql("exasol", copy=False), expected)
                self.assertEqual(parsed.sql("exasol", copy=False), expected)
                self.assertEqual(repr(parsed), before_repr)
                self.assertEqual(parsed.sql(read_dialect), before_src)

    def test_base_generator_copy_false_immutability(self) -> None:
        # 1. SELECT INTO on dialect with SUPPORTS_SELECT_INTO = False (MySQL)
        e_into = sqlglot.parse_one("SELECT a INTO new_t FROM t", read="postgres")
        before_into = repr(e_into)
        self.assertEqual(e_into.sql("mysql", copy=False), "CREATE TABLE new_t AS SELECT a FROM t")
        self.assertEqual(e_into.sql("mysql", copy=False), "CREATE TABLE new_t AS SELECT a FROM t")
        self.assertEqual(repr(e_into), before_into)
        self.assertIsNotNone(e_into.args.get("into"))

        # 2. LIMIT on LIMIT_IS_TOP = True dialect (Teradata and T-SQL)
        e_limit = sqlglot.parse_one("SELECT a FROM t LIMIT 5", read="postgres")
        before_limit = repr(e_limit)
        self.assertEqual(e_limit.sql("teradata", copy=False), "SELECT TOP 5 a FROM t")
        self.assertEqual(e_limit.sql("teradata", copy=False), "SELECT TOP 5 a FROM t")
        self.assertEqual(e_limit.sql("tsql", copy=False), "SELECT TOP 5 a FROM t")
        self.assertEqual(repr(e_limit), before_limit)
        self.assertIsNotNone(e_limit.args.get("limit"))

        # 3. CTE + SELECT comments must not be popped or duplicated
        e_cte_comment = sqlglot.parse_one(
            "WITH c AS (SELECT 1) /* cte_c */ SELECT * FROM c", read="postgres"
        )
        e_cte_comment.comments = [" sel_c "]
        before_cte_comment = repr(e_cte_comment)
        first_sql = e_cte_comment.sql("postgres", copy=False)
        second_sql = e_cte_comment.sql("postgres", copy=False)
        self.assertEqual(first_sql, second_sql)
        self.assertEqual(first_sql.count("cte_c"), 1)
        self.assertEqual(first_sql.count("sel_c"), 1)
        self.assertEqual(repr(e_cte_comment), before_cte_comment)
        self.assertEqual(e_cte_comment.comments, [" sel_c "])

        # Direct gen.sql(..., comment=False) followed by comment=True must not leak skipped IDs
        gen = sqlglot.Dialect.get_or_raise("postgres").generator()
        _ = gen.sql(e_cte_comment, comment=False)
        self.assertEqual(gen._skipped_comment_exprs, set())
        direct_sql = gen.sql(e_cte_comment, comment=True)
        self.assertEqual(direct_sql.count("cte_c"), 1)
        self.assertEqual(direct_sql.count("sel_c"), 1)

        # 4. STAR_EXCLUDE_REQUIRES_DERIVED_TABLE = True (Redshift EXCLUDE -> DuckDB / Postgres)
        e_exclude = sqlglot.parse_one("SELECT *, 4 AS col4 EXCLUDE (a) FROM t", read="redshift")
        before_exclude = repr(e_exclude)
        expected_excl = "SELECT * EXCLUDE (a) FROM (SELECT *, 4 AS col4 FROM t)"
        self.assertEqual(e_exclude.sql("duckdb", copy=False), expected_excl)
        self.assertEqual(e_exclude.sql("duckdb", copy=False), expected_excl)
        self.assertEqual(repr(e_exclude), before_exclude)
        self.assertTrue(e_exclude.args.get("exclude"))

        # 5. Subquery TABLESAMPLE with ALIAS_POST_TABLESAMPLE = True (Snowflake -> Hive)
        e_sample = sqlglot.parse_one(
            "SELECT * FROM (SELECT 1) AS s TABLESAMPLE (10 PERCENT)", read="snowflake"
        )
        before_sample = repr(e_sample)
        expected_sample = "SELECT * FROM (SELECT 1) TABLESAMPLE (10 PERCENT) AS s"
        self.assertEqual(e_sample.sql("hive", copy=False), expected_sample)
        self.assertEqual(e_sample.sql("hive", copy=False), expected_sample)
        self.assertEqual(repr(e_sample), before_sample)
        subq = e_sample.find(exp.Subquery)
        self.assertIsNotNone(subq)
        assert subq is not None
        self.assertIsNotNone(subq.args.get("sample"))

        # 6. UNNEST WITH OFFSET -> UNNEST_WITH_ORDINALITY = True (base Generator.unnest_sql)
        e_unnest = sqlglot.parse_one(
            "SELECT * FROM UNNEST(arr) AS x WITH OFFSET AS pos", read="bigquery"
        )
        before_unnest = repr(e_unnest)
        expected_unnest = "SELECT * FROM UNNEST(arr) WITH ORDINALITY AS _t0(x, pos)"
        self.assertEqual(e_unnest.sql("", copy=False), expected_unnest)
        self.assertEqual(e_unnest.sql("", copy=False), expected_unnest)
        self.assertEqual(repr(e_unnest), before_unnest)
        unnest = e_unnest.find(exp.Unnest)
        self.assertIsNotNone(unnest)
        assert unnest is not None
        self.assertIsNotNone(unnest.args.get("offset"))

    def test_mysql_cast_and_oracle_columndef_copy_false_immutability(self) -> None:
        # MySQL cast_sql mutating DataType.this from INT to SIGNED
        e_cast = sqlglot.parse_one("SELECT CAST(x AS INT)", read="postgres")
        before_cast = repr(e_cast)
        self.assertEqual(e_cast.sql("mysql", copy=False), "SELECT CAST(x AS SIGNED)")
        self.assertEqual(e_cast.sql("mysql", copy=False), "SELECT CAST(x AS SIGNED)")
        self.assertEqual(e_cast.sql("postgres", copy=False), "SELECT CAST(x AS INT)")
        self.assertEqual(repr(e_cast), before_cast)

        # Oracle columndef_sql popping InOutColumnConstraint
        e_proc = sqlglot.parse_one(
            "CREATE PROCEDURE p(a IN INT, b OUT VARCHAR)", read="oracle"
        )
        before_proc = repr(e_proc)
        first_proc = e_proc.sql("oracle", copy=False)
        second_proc = e_proc.sql("oracle", copy=False)
        self.assertEqual(first_proc, second_proc)
        self.assertIn("a IN INT", first_proc)
        self.assertIn("b OUT VARCHAR", first_proc)
        self.assertEqual(repr(e_proc), before_proc)


if __name__ == "__main__":
    unittest.main()
