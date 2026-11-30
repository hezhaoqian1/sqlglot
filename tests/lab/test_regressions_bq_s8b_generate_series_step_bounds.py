import unittest

import duckdb

from sqlglot import ErrorLevel, parse_one


class TestBQS8bGenerateSeriesStepBounds(unittest.TestCase):
    def test_inclusive_to_snowflake_negative_and_dynamic_step(self):
        # Negative literal steps subtract 1 instead of adding 1 (avoiding dropped tail / empty array)
        self.assertEqual(
            parse_one("SELECT GENERATE_ARRAY(5, 1, -2)", read="bigquery").sql("snowflake"),
            "SELECT ARRAY_GENERATE_RANGE(5, 1 - 1, -2)",
        )
        self.assertEqual(
            parse_one("SELECT GENERATE_ARRAY(5, 5, -1)", read="bigquery").sql("snowflake"),
            "SELECT ARRAY_GENERATE_RANGE(5, 5 - 1, -1)",
        )
        self.assertEqual(
            parse_one("SELECT GENERATE_ARRAY(5, 1, (-2))", read="bigquery").sql("snowflake"),
            "SELECT ARRAY_GENERATE_RANGE(5, 1 - 1, (-2))",
        )
        self.assertEqual(
            parse_one("SELECT SEQUENCE(5, 1, -2)", read="presto").sql("snowflake"),
            "SELECT ARRAY_GENERATE_RANGE(5, 1 - 1, -2)",
        )

        # Dynamic non-literal step selects direction at runtime
        self.assertEqual(
            parse_one("SELECT GENERATE_ARRAY(a, b, s)", read="bigquery").sql("snowflake"),
            "SELECT ARRAY_GENERATE_RANGE(a, CASE WHEN s < 0 THEN b - 1 ELSE b + 1 END, s)",
        )

        # Positive & omitted steps still add 1; exclusive input stays untouched
        self.assertEqual(
            parse_one("SELECT GENERATE_ARRAY(0, 3)", read="bigquery").sql("snowflake"),
            "SELECT ARRAY_GENERATE_RANGE(0, 3 + 1)",
        )
        self.assertEqual(
            parse_one("SELECT GENERATE_ARRAY(1, 5, 2)", read="bigquery").sql("snowflake"),
            "SELECT ARRAY_GENERATE_RANGE(1, 5 + 1, 2)",
        )
        self.assertEqual(
            parse_one("SELECT ARRAY_GENERATE_RANGE(5, 1, -2)", read="snowflake").sql("snowflake"),
            "SELECT ARRAY_GENERATE_RANGE(5, 1, -2)",
        )

    def test_exclusive_to_inclusive_dynamic_step_and_precedence(self):
        # Dynamic non-literal step selects direction at runtime for exclusive -> inclusive
        sf_dyn = parse_one("SELECT ARRAY_GENERATE_RANGE(a, b, s)", read="snowflake")
        self.assertEqual(
            sf_dyn.copy().sql("bigquery"),
            "SELECT GENERATE_ARRAY(a, CASE WHEN s < 0 THEN b + 1 ELSE b - 1 END, s)",
        )
        self.assertEqual(
            sf_dyn.copy().sql("postgres"),
            "SELECT GENERATE_SERIES(a, CASE WHEN s < 0 THEN b + 1 ELSE b - 1 END, s)",
        )
        self.assertEqual(
            sf_dyn.copy().sql("duckdb"),
            "SELECT RANGE(a, b, s)",
        )

        # Parenthesized negative literal step (-2) still adjusts by +1
        self.assertEqual(
            parse_one("SELECT ARRAY_GENERATE_RANGE(5, 0, (-2))", read="snowflake").sql("bigquery"),
            "SELECT GENERATE_ARRAY(5, 0 + 1, (-2))",
        )

        # Low-precedence bitwise end expression is parenthesized before +/- 1
        self.assertEqual(
            parse_one("SELECT GENERATE_ARRAY(0, x & 1)", read="bigquery").sql("snowflake"),
            "SELECT ARRAY_GENERATE_RANGE(0, (BITAND(x, 1)) + 1)",
        )
        self.assertEqual(
            parse_one("SELECT ARRAY_GENERATE_RANGE(0, x & 1)", read="snowflake").sql("bigquery"),
            "SELECT GENERATE_ARRAY(0, (x & 1) - 1)",
        )
        self.assertEqual(
            parse_one("SELECT ARRAY_GENERATE_RANGE(5, x & 1, -1)", read="snowflake").sql(
                "bigquery"
            ),
            "SELECT GENERATE_ARRAY(5, (x & 1) + 1, -1)",
        )

        # INTERVAL step must NOT emit invalid `INTERVAL ... < 0` comparison
        interval_sql = parse_one(
            "SELECT RANGE(DATE '2024-01-01', DATE '2024-01-05', INTERVAL '1' DAY)",
            read="duckdb",
        ).sql("postgres")
        self.assertNotIn("< 0", interval_sql)
        self.assertEqual(
            interval_sql,
            "SELECT GENERATE_SERIES(CAST('2024-01-01' AS DATE), CAST('2024-01-05' AS DATE) - 1, INTERVAL '1 DAY')",
        )

    def test_duckdb_live_inclusive_exclusive_roundtrip_parity(self):
        con = duckdb.connect()
        try:
            # Verify exclusive RANGE(a, b, s) -> inclusive GENERATE_SERIES (Postgres syntax runs in DuckDB!)
            # and inclusive GENERATE_ARRAY(a, b, s) -> exclusive Snowflake ARRAY_GENERATE_RANGE -> DuckDB RANGE
            con.execute(
                "CREATE TABLE params AS SELECT * FROM (VALUES "
                "(1, 6, 2), (1, 5, 2), (1, 2, 5), (5, 0, -2), (5, 1, -2), "
                "(5, 4, -5), (5, 5, 1), (5, 5, -1), (5, 1, 2), (1, 5, -2)"
                ") AS v(a, b, s)"
            )

            # 1) Dynamic exclusive -> inclusive (Snowflake ARRAY_GENERATE_RANGE -> Postgres GENERATE_SERIES)
            pg_sql = parse_one(
                "SELECT a, b, s, ARRAY_GENERATE_RANGE(a, b, s) FROM params ORDER BY a, b, s",
                read="snowflake",
            ).sql("postgres", unsupported_level=ErrorLevel.RAISE)
            duck_ref = con.execute(
                "SELECT a, b, s, RANGE(a, b, s) FROM params ORDER BY a, b, s"
            ).fetchall()
            self.assertEqual(con.execute(pg_sql).fetchall(), duck_ref, msg=pg_sql)

            # 2) Dynamic inclusive -> exclusive (BigQuery GENERATE_ARRAY -> Snowflake -> DuckDB RANGE)
            sf_sql = parse_one(
                "SELECT a, b, s, GENERATE_ARRAY(a, b, s) FROM params ORDER BY a, b, s",
                read="bigquery",
            ).sql("snowflake", unsupported_level=ErrorLevel.RAISE)
            duck_from_sf = parse_one(sf_sql, read="snowflake").sql(
                "duckdb", unsupported_level=ErrorLevel.RAISE
            )
            incl_ref = con.execute(
                "SELECT a, b, s, GENERATE_SERIES(a, b, s) FROM params ORDER BY a, b, s"
            ).fetchall()
            self.assertEqual(con.execute(duck_from_sf).fetchall(), incl_ref, msg=duck_from_sf)

            # 3) Literal negative steps (BigQuery -> Snowflake -> DuckDB RANGE == DuckDB GENERATE_SERIES)
            for start, end, step in [(5, 1, -2), (5, 5, -1), (5, 0, -2), (1, 5, 2), (0, 3, 1)]:
                with self.subTest(start=start, end=end, step=step):
                    sf_lit = parse_one(
                        f"SELECT GENERATE_ARRAY({start}, {end}, {step})", read="bigquery"
                    ).sql("snowflake")
                    duck_lit = parse_one(sf_lit, read="snowflake").sql("duckdb")
                    expected = con.execute(
                        f"SELECT GENERATE_SERIES({start}, {end}, {step})"
                    ).fetchone()
                    self.assertEqual(con.execute(duck_lit).fetchone(), expected, msg=sf_lit)

            # 4) Bitwise end precedence live check: (3 & 1) + 1 == 2 -> RANGE(0, 2) == [0, 1]
            sf_bit = parse_one("SELECT GENERATE_ARRAY(0, 3 & 1)", read="bigquery").sql("snowflake")
            duck_bit = parse_one(sf_bit, read="snowflake").sql("duckdb")
            self.assertEqual(con.execute(duck_bit).fetchone(), ([0, 1],), msg=sf_bit)

            # 5) Negative and double-negative INTERVAL steps match live DuckDB RANGE
            for interval_expr in (
                "RANGE(DATE '2024-01-05', DATE '2024-01-01', INTERVAL '-1' DAY)",
                "RANGE(DATE '2024-01-05', DATE '2024-01-01', INTERVAL '-2' DAY)",
                "RANGE(DATE '2024-01-01', DATE '2024-01-05', -INTERVAL '-1' DAY)",
            ):
                with self.subTest(interval_expr=interval_expr):
                    pg_int = parse_one(f"SELECT {interval_expr}", read="duckdb").sql("postgres")
                    self.assertNotIn("< 0", pg_int)
                    expected = con.execute(f"SELECT {interval_expr}").fetchone()
                    self.assertEqual(con.execute(pg_int).fetchone(), expected, msg=pg_int)
        finally:
            con.close()

    def test_malformed_and_copy_false_idempotent(self):
        # 4-arg malformed from_arg_list call must NOT treat 4th arg as is_end_exclusive=True
        four_arg = parse_one(
            "SELECT GENERATE_ARRAY(1, 5, 2, x)", read="bigquery", error_level=ErrorLevel.IGNORE
        )
        self.assertEqual(
            four_arg.copy().sql("snowflake"), "SELECT ARRAY_GENERATE_RANGE(1, 5 + 1, 2)"
        )
        self.assertEqual(four_arg.copy().sql("bigquery"), "SELECT GENERATE_ARRAY(1, 5, 2)")
        self.assertEqual(four_arg.copy().sql("duckdb"), "SELECT GENERATE_SERIES(1, 5, 2)")

        # Malformed 0/1-arg calls under ErrorLevel.IGNORE must not raise KeyError/AttributeError
        for bad_sql, src in (
            ("SELECT GENERATE_ARRAY()", "bigquery"),
            ("SELECT GENERATE_ARRAY(1)", "bigquery"),
            ("SELECT ARRAY_GENERATE_RANGE()", "snowflake"),
            ("SELECT ARRAY_GENERATE_RANGE(1)", "snowflake"),
        ):
            bad_tree = parse_one(bad_sql, read=src, error_level=ErrorLevel.IGNORE)
            for target in ("snowflake", "bigquery", "postgres", "sqlite", "duckdb"):
                with self.subTest(bad_sql=bad_sql, target=target):
                    self.assertIsInstance(bad_tree.copy().sql(target), str)

        # copy=False idempotency & zero parent-pointer mutation
        for sql, src in (
            ("SELECT GENERATE_ARRAY(5, 1, -2)", "bigquery"),
            ("SELECT GENERATE_ARRAY(a, b, s)", "bigquery"),
            ("SELECT GENERATE_ARRAY(0, x & 1)", "bigquery"),
            ("SELECT ARRAY_GENERATE_RANGE(5, 0, -2)", "snowflake"),
            ("SELECT ARRAY_GENERATE_RANGE(a, b, s)", "snowflake"),
            ("SELECT ARRAY_GENERATE_RANGE(0, x & 1)", "snowflake"),
        ):
            for target in ("snowflake", "bigquery", "postgres", "sqlite", "duckdb"):
                with self.subTest(sql=sql, src=src, target=target):
                    tree = parse_one(sql, read=src)
                    before = repr(tree)
                    first = tree.sql(target, copy=False)
                    second = tree.sql(target, copy=False)
                    self.assertEqual(first, second)
                    self.assertEqual(repr(tree), before)
                    for node in tree.walk():
                        for child in node.iter_expressions():
                            self.assertIs(child.parent, node)
