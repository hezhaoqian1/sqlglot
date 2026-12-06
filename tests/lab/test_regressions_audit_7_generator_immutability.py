import unittest

from sqlglot import exp, parse_one


class TestAuditFix7GeneratorImmutability(unittest.TestCase):
    def test_tsql_copy_false_ast_immutability(self) -> None:
        # 1. CREATE TABLE IF NOT EXISTS must NOT strip `exists` in-place
        create_tbl = parse_one("CREATE TABLE IF NOT EXISTS t (a INT)", read="postgres")
        before = repr(create_tbl)
        tsql_out = create_tbl.sql("tsql", copy=False)
        self.assertIn("IF NOT EXISTS", tsql_out)
        self.assertEqual(repr(create_tbl), before)
        self.assertEqual(create_tbl.sql("postgres"), "CREATE TABLE IF NOT EXISTS t (a INT)")

        # 2. CREATE VIEW with catalog & WITH CTE must NOT drop catalog or move WITH in-place
        create_view = parse_one(
            "WITH cte AS (SELECT 1 AS a) CREATE VIEW cat.db.v AS SELECT a FROM cte",
            read="postgres",
        )
        before_view = repr(create_view)
        view_tsql = create_view.sql("tsql", copy=False)
        self.assertIn("CREATE VIEW db.v", view_tsql)
        self.assertEqual(repr(create_view), before_view)
        self.assertIn("cat.db.v", create_view.sql("postgres"))

        # 3. CTAS must NOT re-parent query or table in-place
        ctas = parse_one("CREATE TABLE t AS SELECT 1 AS a", read="postgres")
        before_ctas = repr(ctas)
        self.assertIn("INTO t", ctas.sql("tsql", copy=False))
        self.assertEqual(repr(ctas), before_ctas)
        self.assertEqual(ctas.sql("postgres"), "CREATE TABLE t AS SELECT 1 AS a")

        # 4. TIME_FROM_PARTS must NOT pop `nano` or mutate `fractions`/`precision` in-place
        tfp = parse_one("SELECT TIME_FROM_PARTS(1, 2, 3, 4)", read="snowflake")
        before_tfp = repr(tfp)
        self.assertEqual(tfp.sql("tsql", copy=False), "SELECT TIMEFROMPARTS(1, 2, 3, 0, 0)")
        self.assertEqual(repr(tfp), before_tfp)
        self.assertEqual(tfp.sql("snowflake"), "SELECT TIME_FROM_PARTS(1, 2, 3, 4)")

        # 5. TIMESTAMP_FROM_PARTS must NOT pop `zone`/`nano` or mutate `milli` in-place
        tsfp = parse_one("SELECT TIMESTAMP_FROM_PARTS(2020, 1, 2, 3, 4, 5, 6)", read="snowflake")
        before_tsfp = repr(tsfp)
        self.assertEqual(
            tsfp.sql("tsql", copy=False),
            "SELECT DATETIMEFROMPARTS(2020, 1, 2, 3, 4, 5, 0)",
        )
        self.assertEqual(repr(tsfp), before_tsfp)
        self.assertEqual(
            tsfp.sql("snowflake"), "SELECT TIMESTAMP_FROM_PARTS(2020, 1, 2, 3, 4, 5, 6)"
        )

        # Also check TimestampFromParts with explicit zone arg
        tsfp_zone = exp.TimestampFromParts(
            year=exp.Literal.number(2020),
            month=exp.Literal.number(1),
            day=exp.Literal.number(2),
            hour=exp.Literal.number(3),
            min=exp.Literal.number(4),
            sec=exp.Literal.number(5),
            nano=exp.Literal.number(6),
            zone=exp.Literal.string("UTC"),
        )
        before_zone = repr(tsfp_zone)
        self.assertEqual(
            tsfp_zone.sql("tsql", copy=False),
            "DATETIMEFROMPARTS(2020, 1, 2, 3, 4, 5, 0)",
        )
        self.assertEqual(repr(tsfp_zone), before_zone)

        # 6. SELECT ... INTO TEMP TABLE must NOT mutate Table.this.args['temporary'] in-place
        into_temp = parse_one("SELECT a INTO TEMP TABLE tmp_t FROM src", read="postgres")
        before_into = repr(into_temp)
        self.assertIn("INTO #tmp_t", into_temp.sql("tsql", copy=False))
        self.assertEqual(repr(into_temp), before_into)
        self.assertIsNone(into_temp.find(exp.Into).find(exp.Table).this.args.get("temporary"))

    def test_snowflake_arrayagg_copy_false_ast_immutability(self) -> None:
        tree = parse_one("SELECT ARRAY_AGG(x ORDER BY y)", read="postgres")
        before = repr(tree)
        self.assertEqual(
            tree.sql("snowflake", copy=False),
            "SELECT ARRAY_AGG(x) WITHIN GROUP (ORDER BY y)",
        )
        self.assertEqual(repr(tree), before)
        self.assertEqual(tree.sql("postgres"), "SELECT ARRAY_AGG(x ORDER BY y)")

    def test_postgres_json_extract_copy_false_ast_immutability(self) -> None:
        for sql, expected_pg in (
            ("SELECT JSON_EXTRACT(j, '$')", "SELECT JSON_EXTRACT_PATH(j, VARIADIC '{}')"),
            (
                "SELECT JSON_EXTRACT_STRING(j, '$')",
                "SELECT JSON_EXTRACT_PATH_TEXT(j, VARIADIC '{}')",
            ),
        ):
            with self.subTest(sql=sql):
                tree = parse_one(sql, read="duckdb")
                before = repr(tree)
                self.assertEqual(tree.sql("postgres", copy=False), expected_pg)
                self.assertEqual(repr(tree), before)
                self.assertNotIn("VARIADIC", tree.sql("duckdb"))

    def test_bigquery_copy_false_ast_immutability(self) -> None:
        # 1. version_sql must NOT mutate TIMESTAMP -> SYSTEM_TIME in-place
        ver = parse_one("SELECT * FROM t FOR TIMESTAMP AS OF '2020-01-01'", read="duckdb")
        before_ver = repr(ver)
        self.assertEqual(
            ver.sql("bigquery", copy=False),
            "SELECT * FROM t FOR SYSTEM_TIME AS OF '2020-01-01'",
        )
        self.assertEqual(repr(ver), before_ver)
        self.assertEqual(ver.sql("duckdb"), "SELECT * FROM t FOR TIMESTAMP AS OF '2020-01-01'")

        # 2. _ts_or_ds_diff_sql must NOT replace this/expression with Cast in-place
        diff = exp.TsOrDsDiff(
            this=exp.Literal.string("2020-01-02"),
            expression=exp.Literal.string("2020-01-01"),
            unit=exp.var("DAY"),
        )
        before_diff = repr(diff)
        self.assertEqual(
            diff.sql("bigquery", copy=False),
            "DATE_DIFF(CAST('2020-01-02' AS DATETIME), CAST('2020-01-01' AS DATETIME), DAY)",
        )
        self.assertEqual(repr(diff), before_diff)


if __name__ == "__main__":
    unittest.main()
