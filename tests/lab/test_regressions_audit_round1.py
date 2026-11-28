import sqlite3
import unittest

import duckdb

from sqlglot import ErrorLevel, exp, parse_one
from sqlglot.optimizer import optimize


class TestAuditRound1Regressions(unittest.TestCase):
    def setUp(self) -> None:
        self.con = duckdb.connect()
        for stmt in (
            "CREATE TABLE a (id INT, x INT, s VARCHAR)",
            "INSERT INTO a VALUES (1, 10, 'abc'), (2, 20, 'xyz'), (3, 30, 'def'), (4, NULL, NULL)",
            "CREATE TABLE b (id INT, y INT)",
            "INSERT INTO b VALUES (1, 10), (1, 10), (1, 30), (2, 20), (3, 30)",
            "CREATE TABLE c (k INT)",
            "INSERT INTO c VALUES (10), (99)",
            "CREATE TABLE d (m INT)",
            "INSERT INTO d VALUES (10), (20)",
        ):
            self.con.execute(stmt)
        self.schema = {
            "a": {"id": "INT", "x": "INT", "s": "VARCHAR"},
            "b": {"id": "INT", "y": "INT"},
            "c": {"k": "INT"},
            "d": {"m": "INT"},
        }

    def tearDown(self) -> None:
        self.con.close()

    def _exec_sorted(self, sql: str) -> list[tuple[object, ...]]:
        rows = self.con.execute(sql).fetchall()
        return sorted(rows, key=lambda r: tuple("" if v is None else str(v) for v in r))

    def _assert_duckdb_rt_and_opt(self, sql: str) -> str:
        orig = self._exec_sorted(sql)
        parsed = parse_one(sql, read="duckdb", error_level=ErrorLevel.RAISE)
        rt = parsed.sql("duckdb")
        self.assertEqual(
            self._exec_sorted(rt), orig, f"Roundtrip mismatch!\nORIG: {sql}\nRT:   {rt}"
        )
        opt_sql = optimize(parsed.copy(), schema=self.schema, dialect="duckdb").sql("duckdb")
        self.assertEqual(
            self._exec_sorted(opt_sql), orig, f"Optimize mismatch!\nORIG: {sql}\nOPT:  {opt_sql}"
        )
        return opt_sql

    def test_bug1_optimizer_preserves_nested_joins_duckdb_and_sqlite(self) -> None:
        queries = (
            "SELECT a.id, b.y FROM a LEFT JOIN b CROSS JOIN c ON a.id = b.id",
            "SELECT a.id, b.y FROM a LEFT JOIN b INNER JOIN c ON b.y = c.k ON a.id = b.id",
            "SELECT a.id, b.y, c.k FROM a LEFT JOIN b CROSS JOIN c ON a.id = b.id",
            "SELECT a.id, b.y, c.k FROM a LEFT JOIN b INNER JOIN c ON b.y = c.k ON a.id = b.id",
            "SELECT a.id, b.y, c.k FROM a LEFT JOIN (b CROSS JOIN c) ON a.id = b.id",
            "SELECT a.id, b.y, c.k FROM a LEFT JOIN (b INNER JOIN c ON b.y = c.k) ON a.id = b.id",
            "SELECT a.id, b.y, c.k, d.m FROM a LEFT JOIN b INNER JOIN c ON b.y = c.k INNER JOIN d ON c.k = d.m ON a.id = b.id",
            "SELECT a.id, s.y FROM a LEFT JOIN (SELECT b.id, b.y FROM (b CROSS JOIN c)) AS s ON a.id = s.id",
            "SELECT s.id, s.y FROM (SELECT b.id, b.y FROM (b CROSS JOIN c)) AS s",
            "SELECT a.id, s.y, c.k FROM a LEFT JOIN (SELECT b.id, b.y FROM b) AS s CROSS JOIN c ON a.id = s.id",
            "SELECT a.id FROM a LEFT JOIN (SELECT b.id FROM b GROUP BY b.id) AS s CROSS JOIN c ON a.id = s.id",
            "SELECT a.id, c.k FROM a LEFT JOIN (SELECT b.id FROM b GROUP BY b.id) AS s CROSS JOIN c ON a.id = s.id",
            "SELECT a.id, s.x FROM a LEFT JOIN (SELECT v.x FROM UNNEST([1, 2]) AS v(x)) AS s CROSS JOIN c ON a.id = s.x",
            "SELECT a.id, s.x FROM a LEFT JOIN (SELECT v.x FROM LATERAL (SELECT 1 AS x) AS v) AS s CROSS JOIN c ON a.id = s.x",
            "SELECT a.id, s.x, c.k FROM a LEFT JOIN (SELECT v.id, v.x FROM (VALUES (1, 10)) AS v(id, x)) AS s CROSS JOIN c ON a.id = s.id",
            "SELECT a.id, b.y, v.x, m FROM a LEFT JOIN b INNER JOIN (VALUES (10)) AS v(x) CROSS JOIN d ON b.y = v.x ON a.x = m",
            "SELECT a.id, b.y FROM a LEFT JOIN b SEMI JOIN c ON b.y = k ON a.id = b.id",
            "SELECT a.id, v.x FROM a LEFT JOIN (VALUES (1, 10)) AS v(id, x) SEMI JOIN c ON v.x = k ON a.id = v.id",
            "SELECT a.id, b.y FROM a INNER JOIN d ON a.x = d.m LEFT JOIN b SEMI JOIN c ON b.y = k ON a.id = b.id",
        )
        for sql in queries:
            with self.subTest(sql=sql):
                self._assert_duckdb_rt_and_opt(sql)

        scon = sqlite3.connect(":memory:")
        try:
            scon.executescript(
                """
                CREATE TABLE a (id INT); INSERT INTO a VALUES (1), (2), (3);
                CREATE TABLE b (id INT, y INT); INSERT INTO b VALUES (1, 10), (1, 10), (1, 30), (2, 20), (3, 30);
                CREATE TABLE c (k INT); INSERT INTO c VALUES (10), (99);
                """
            )
            sql = "SELECT a.id, b.y FROM a LEFT JOIN b CROSS JOIN c ON a.id = b.id"
            orig = sorted(scon.execute(sql).fetchall(), key=str)
            opt_sql = optimize(
                parse_one(sql, read="sqlite"), schema=self.schema, dialect="sqlite"
            ).sql("sqlite")
            self.assertEqual(sorted(scon.execute(opt_sql).fetchall(), key=str), orig)
        finally:
            scon.close()

    def test_bug2_unnest_subqueries_respects_fetch(self) -> None:
        for sql in (
            "SELECT a.id FROM a WHERE a.x = SOME(SELECT b.y FROM b ORDER BY b.y FETCH FIRST 2 ROWS ONLY)",
            "SELECT a.id FROM a WHERE a.x = ANY(SELECT b.y FROM b ORDER BY b.y FETCH FIRST 2 ROWS ONLY)",
            "SELECT a.id FROM a WHERE a.x IN (SELECT b.y FROM b ORDER BY b.y FETCH FIRST 2 ROWS ONLY)",
            "SELECT a.id FROM a WHERE a.x = SOME((SELECT b.y FROM b ORDER BY b.y) FETCH FIRST 2 ROWS ONLY)",
            "SELECT a.id FROM a WHERE a.x IN ((SELECT b.y FROM b ORDER BY b.y) FETCH FIRST 2 ROWS ONLY)",
        ):
            with self.subTest(sql=sql):
                self._assert_duckdb_rt_and_opt(sql)

    def test_bug3_regex_quantifiers_duckdb_and_postgres_3vl(self) -> None:
        for sql in (
            "SELECT a.id FROM a WHERE a.s ~ ALL(['^a', 'c$'])",
            "SELECT a.id FROM a WHERE a.s ~* ALL(['^A', 'C$'])",
            "SELECT a.id FROM a WHERE a.s ~ ANY(['^a', '^z'])",
            "SELECT a.id FROM a WHERE a.s ~* SOME(['^A', '^Z'])",
            "SELECT a.id FROM a WHERE a.s !~ ALL(['^a', '^z'])",
            "SELECT a.id FROM a WHERE a.s !~ SOME(['^a', '^z'])",
            "SELECT a.id FROM a WHERE a.s !~ ANY(['^a', '^z'])",
            "SELECT a.id FROM a WHERE a.s !~* ALL(['^A', '^Z'])",
            "SELECT a.id FROM a WHERE a.s !~* SOME(['^A', '^Z'])",
            "SELECT a.id FROM a WHERE a.s !~ ALL([NULL])",
            "SELECT a.id FROM a WHERE a.s !~ SOME([NULL])",
            "SELECT a.id FROM a WHERE a.s !~ ALL([])",
            "SELECT a.id FROM a WHERE a.s !~ SOME([])",
            "SELECT a.id FROM a WHERE a.s !~ ALL(['^a', NULL])",
            "SELECT a.id FROM a WHERE a.s !~ SOME(['^a', NULL])",
        ):
            with self.subTest(sql=sql):
                self._assert_duckdb_rt_and_opt(sql)

        for sql, expected in (
            (
                "SELECT a.id FROM a WHERE a.s !~ ALL(ARRAY['^a', '^z'])",
                "SELECT a.id FROM a WHERE NOT a.s ~ ANY(ARRAY['^a', '^z'])",
            ),
            (
                "SELECT a.id FROM a WHERE a.s !~ SOME(ARRAY['^a', '^z'])",
                "SELECT a.id FROM a WHERE NOT a.s ~ ALL (ARRAY['^a', '^z'])",
            ),
            (
                "SELECT a.id FROM a WHERE a.s !~* ALL(ARRAY['^a', '^z'])",
                "SELECT a.id FROM a WHERE NOT a.s ~* ANY(ARRAY['^a', '^z'])",
            ),
            (
                "SELECT a.id FROM a WHERE a.s NOT SIMILAR TO ALL(ARRAY['a%', 'b%'])",
                "SELECT a.id FROM a WHERE NOT a.s SIMILAR TO ANY(ARRAY['a%', 'b%'])",
            ),
            (
                "SELECT a.id FROM a WHERE a.s NOT SIMILAR TO SOME(ARRAY['a%', 'b%'])",
                "SELECT a.id FROM a WHERE NOT a.s SIMILAR TO ALL (ARRAY['a%', 'b%'])",
            ),
        ):
            with self.subTest(postgres_sql=sql):
                self.assertEqual(parse_one(sql, read="postgres").sql("postgres"), expected)

    def test_bug4_nested_joins_with_values_unnest_lateral_and_optimize(self) -> None:
        for sql in (
            "SELECT a.id, v.x, c.k FROM a LEFT JOIN (VALUES (1, 10)) AS v(id, x) CROSS JOIN c ON a.id = v.id",
            "SELECT a.id, v.x, c.k FROM a LEFT JOIN UNNEST([1, 2]) AS v(x) CROSS JOIN c ON a.id = v.x",
            "SELECT a.id, v.x, c.k FROM a LEFT JOIN LATERAL (SELECT a.id AS x) AS v CROSS JOIN c ON TRUE",
            "SELECT a.id, v.x, c.k FROM a LEFT JOIN (VALUES (1, 10)) AS v(id, x) INNER JOIN c ON v.x < c.k ON a.id = v.id",
            "SELECT a.id, v.x, c.k FROM a LEFT JOIN UNNEST([1, 2]) AS v(x) INNER JOIN c ON v.x < c.k ON a.id = v.x",
            "SELECT a.id FROM a LEFT JOIN (VALUES (1, 10)) AS v(id, x) CROSS JOIN c ON a.id = v.id",
        ):
            with self.subTest(sql=sql):
                self._assert_duckdb_rt_and_opt(sql)

        ch_sql = "SELECT * FROM a LEFT JOIN b FINAL CROSS JOIN c ON a.id = b.id"
        self.assertEqual(parse_one(ch_sql, read="clickhouse").sql("clickhouse"), ch_sql)

        # Speculative nested join memoization prevents O(2^N) backtracking on unconditioned chains
        for chain in (
            "SELECT * FROM a " + ("LEFT JOIN UNNEST(ARRAY[]) " * 25),
            "SELECT * FROM a " + ("LEFT JOIN b " * 25),
        ):
            parsed = parse_one(chain, error_level=ErrorLevel.RAISE)
            self.assertEqual(len(parsed.args["joins"]), 25)

    def test_bug5_clickhouse_array_join_bracket_alias_and_comments(self) -> None:
        for sql in (
            "SELECT x, y FROM a ARRAY JOIN arr1[1] AS x, arr2[1] AS y",
            "SELECT * FROM a ARRAY JOIN arr1 /* c1 */ AS x /* c2 */",
            "SELECT * FROM a ARRAY JOIN arr1[1] /* c1 */ AS x /* c2 */",
            "SELECT * FROM a ARRAY JOIN arr1[1][2] AS x",
            "SELECT * FROM a ARRAY JOIN t.arr1[1] AS x",
        ):
            with self.subTest(sql=sql):
                parsed = parse_one(sql, read="clickhouse", error_level=ErrorLevel.RAISE)
                self.assertEqual(parsed.sql("clickhouse"), sql)

    def test_bug6_quantifier_precedence_and_any_parens(self) -> None:
        for sql in (
            "SELECT 1 = ALL([1]) || [2]",
            "SELECT 1 = ALL([1]) || 'x'",
            "SELECT 1 = SOME([1]) || [2]",
            "SELECT 1 = ANY([1]) || [2]",
            "SELECT 'a' ~ ALL(['^a']) || 'x'",
            "SELECT 1 = ALL([1] || [2])",
            "SELECT 1 = ALL([1])::INT[]",
            "SELECT 1 = SOME([1])::INT[]",
            "SELECT 1 = ANY([1])::INT[]",
            "SELECT 1 = ALL([[1]])[1]",
            "SELECT 1 = SOME([[1]])[1]",
            "SELECT 1 = ANY([[1]])[1]",
            "SELECT 1 = ALL((SELECT 1)) || 'x'",
            "SELECT 1 = SOME((SELECT 1)) || 'x'",
            "SELECT 'a' !~ ALL(['^a']) || 'x'",
            "SELECT 'a' !~ SOME(['^a']) || 'x'",
            "SELECT 'a' !~ ALL(['^b']) || 'x' || 'y'",
        ):
            with self.subTest(sql=sql):
                self._assert_duckdb_rt_and_opt(sql)

        self.assertEqual(
            parse_one("SELECT 1 = SOME(ARRAY[1])::INT[]", read="postgres").sql("postgres"),
            "SELECT 1 = ANY (CAST((ARRAY[1]) AS INT[]))",
        )
        self.assertEqual(
            parse_one("SELECT 1 = ANY(ARRAY[1])::INT[]", read="postgres").sql("postgres"),
            "SELECT 1 = ANY (CAST((ARRAY[1]) AS INT[]))",
        )
        self.assertEqual(
            exp.EQ(
                this=exp.Literal.number(1),
                expression=exp.Any(this=exp.cast(exp.column("x"), "INT[]")),
            ).sql("postgres"),
            "1 = ANY (CAST(x AS INT[]))",
        )
        # Negative control: Snowflake LIKE ANY FUN('foo') stays unwrapped
        self.assertEqual(
            parse_one("a LIKE ANY FUN('foo')", read="snowflake").sql("snowflake"),
            "a LIKE ANY FUN('foo')",
        )

    def test_bug7_cross_dialect_array_query_transpilation_parseable(self) -> None:
        for sql in (
            "SELECT ARRAY(SELECT 1)",
            "SELECT ARRAY((SELECT 1) LIMIT 1)",
            "SELECT ARRAY(VALUES (1), (2))",
            "SELECT ARRAY(TABLE t)",
        ):
            parsed = parse_one(sql, read="postgres", error_level=ErrorLevel.RAISE)
            for dst in (
                "snowflake",
                "clickhouse",
                "trino",
                "presto",
                "athena",
                "starrocks",
                "druid",
            ):
                with self.subTest(sql=sql, dst=dst):
                    out = parsed.sql(dst)
                    reparsed = parse_one(out, read=dst, error_level=ErrorLevel.RAISE)
                    self.assertIsNotNone(reparsed)

    def test_bug8_replace_lambda_case_folding_and_shadowing(self) -> None:
        for sql in (
            "SELECT list_transform([1, 2, 3], LAMBDA x : X + 1)",
            "SELECT list_transform([{'a': {'b': {'c': {'d': 1}}}}], LAMBDA x : X.a.b.c.d)",
            "SELECT list_transform([1, 2], LAMBDA x : list_transform([10, 20], LAMBDA X : x + X))",
            'SELECT list_transform([1, 2], LAMBDA "x" : "X" + 1)',
        ):
            with self.subTest(sql=sql):
                orig = self._exec_sorted(sql)
                opt_sql = optimize(parse_one(sql, read="duckdb"), dialect="duckdb").sql("duckdb")
                self.assertEqual(self._exec_sorted(opt_sql), orig)

        # Snowflake (UPPERCASE): unquoted x and X fold together; quoted "x" stays distinct
        self.assertEqual(
            parse_one("SELECT TRANSFORM(arr, x INT -> X + 1)", read="snowflake").sql("snowflake"),
            "SELECT TRANSFORM(arr, x -> CAST(X AS INT) + 1)",
        )
        self.assertEqual(
            parse_one(
                "SELECT TRANSFORM(arr, x INT -> TRANSFORM(arr2, X -> x + X))",
                read="snowflake",
            ).sql("snowflake"),
            "SELECT TRANSFORM(arr, x -> TRANSFORM(arr2, X -> x + X))",
        )
        self.assertEqual(
            parse_one('SELECT TRANSFORM(arr, x INT -> "x" + 1)', read="snowflake").sql("snowflake"),
            'SELECT TRANSFORM(arr, x -> "x" + 1)',
        )
        self.assertEqual(
            parse_one('SELECT TRANSFORM(arr, x INT -> "X" + 1)', read="snowflake").sql("snowflake"),
            'SELECT TRANSFORM(arr, x -> CAST("X" AS INT) + 1)',
        )

        # ClickHouse (CASE_SENSITIVE): x does not match X
        ch = parse_one("SELECT arrayMap(x -> X + 1, arr)", read="clickhouse")
        lam = ch.find(exp.Lambda)
        self.assertIsNotNone(lam)
        assert lam is not None
        self.assertIsInstance(lam.this.this, exp.Column)


if __name__ == "__main__":
    unittest.main()
