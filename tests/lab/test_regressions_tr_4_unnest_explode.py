from __future__ import annotations

import unittest

import duckdb

import sqlglot
from sqlglot import transforms
from sqlglot.errors import ErrorLevel, UnsupportedError


class TestRegressionsTR4UnnestExplode(unittest.TestCase):
    def setUp(self) -> None:
        self.duck = duckdb.connect()

    def tearDown(self) -> None:
        self.duck.close()

    def test_1_unnest_generate_date_array_recursive_cte(self) -> None:
        # 1. Table alias without explicit column list (`AS d`) previously crashed with IndexError
        q_alias = "SELECT d FROM UNNEST(GENERATE_DATE_ARRAY(DATE '2020-01-01', DATE '2020-01-03', INTERVAL 1 DAY)) AS d"
        mysql_alias = sqlglot.transpile(q_alias, read="bigquery", write="mysql")[0]
        self.assertIn("WITH RECURSIVE _generated_dates(d)", mysql_alias)
        self.assertIn("SELECT d FROM _generated_dates", mysql_alias)

        # 2. Live DuckDB parity on recursive CTE output: positive, negative, reversed, and CTE-backed bounds
        for q, expected in (
            (
                "SELECT d FROM UNNEST(GENERATE_DATE_ARRAY(DATE '2020-01-01', DATE '2020-01-03', INTERVAL 1 DAY)) AS d",
                ["2020-01-01", "2020-01-02", "2020-01-03"],
            ),
            # Reversed positive step: previously returned 1 phantom row instead of 0 rows
            (
                "SELECT d FROM UNNEST(GENERATE_DATE_ARRAY(DATE '2020-01-05', DATE '2020-01-01', INTERVAL 1 DAY)) AS d",
                [],
            ),
            # Negative step descending: previously returned 1 row instead of 5
            (
                "SELECT d FROM UNNEST(GENERATE_DATE_ARRAY(DATE '2020-01-05', DATE '2020-01-01', INTERVAL -1 DAY)) AS d",
                ["2020-01-05", "2020-01-04", "2020-01-03", "2020-01-02", "2020-01-01"],
            ),
            # Negative step reversed: previously caused infinite recursion!
            (
                "SELECT d FROM UNNEST(GENERATE_DATE_ARRAY(DATE '2020-01-01', DATE '2020-01-05', INTERVAL -1 DAY)) AS d",
                [],
            ),
            # Bounds referencing an earlier CTE `bounds`: `_generated_dates` must appear AFTER `bounds`
            (
                "WITH bounds AS (SELECT DATE '2020-01-01' AS s, DATE '2020-01-03' AS e) "
                "SELECT d FROM UNNEST(GENERATE_DATE_ARRAY((SELECT s FROM bounds), (SELECT e FROM bounds), INTERVAL 1 DAY)) AS d",
                ["2020-01-01", "2020-01-02", "2020-01-03"],
            ),
            # CTE name collision: existing `_generated_dates` must not collide with generated CTE
            (
                "WITH _generated_dates AS (SELECT DATE '2020-01-02' AS s) "
                "SELECT d FROM UNNEST(GENERATE_DATE_ARRAY((SELECT s FROM _generated_dates), DATE '2020-01-03', INTERVAL 1 DAY)) AS d",
                ["2020-01-02", "2020-01-03"],
            ),
            # Nested WITH inside outer CTE: `_generated_dates` must be placed BEFORE outer CTE `c`
            (
                "WITH c AS ("
                "  WITH inner_cte AS ("
                "    SELECT d FROM UNNEST(GENERATE_DATE_ARRAY(DATE '2024-01-01', DATE '2024-01-03', INTERVAL 1 DAY)) AS d"
                "  ) SELECT * FROM inner_cte"
                ") SELECT * FROM c",
                ["2024-01-01", "2024-01-02", "2024-01-03"],
            ),
        ):
            with self.subTest(q=q):
                rw = transforms.unnest_generate_date_array_using_recursive_cte(
                    sqlglot.parse_one(q, read="bigquery")
                )
                duck_sql = rw.sql("duckdb")
                actual = [str(row[0]) for row in self.duck.execute(duck_sql).fetchall()]
                self.assertEqual(actual, expected, duck_sql)

        # 3. Step 0, non-literal step, and correlated bounds must raise UnsupportedError
        for bad_q in (
            "SELECT * FROM UNNEST(GENERATE_DATE_ARRAY(DATE '2020-01-01', DATE '2020-01-03', INTERVAL 0 DAY))",
            "SELECT * FROM UNNEST(GENERATE_DATE_ARRAY(DATE '2020-01-01', DATE '2020-01-03', INTERVAL (1 + 1) DAY))",
            "SELECT * FROM t CROSS JOIN UNNEST(GENERATE_DATE_ARRAY(t.s, t.e, INTERVAL 1 DAY)) AS d",
        ):
            with self.subTest(bad_q=bad_q):
                with self.assertRaises(UnsupportedError):
                    sqlglot.transpile(
                        bad_q, read="bigquery", write="mysql", unsupported_level=ErrorLevel.RAISE
                    )

        # 4. copy=False non-mutation
        tree = sqlglot.parse_one(q_alias, read="bigquery")
        before = repr(tree)
        out1 = tree.sql("mysql", copy=False)
        out2 = tree.sql("mysql", copy=False)
        self.assertEqual(out2, out1)
        self.assertEqual(repr(tree), before)

    def test_2_unnest_generate_series_preserves_column_aliases_and_quoting(self) -> None:
        # Explicit table+column alias `AS t(n)` must preserve both `t` and `n`
        self.assertEqual(
            sqlglot.transpile(
                "SELECT t.n FROM GENERATE_SERIES(1, 5) AS t(n)", read="postgres", write="presto"
            )[0],
            "SELECT t.n FROM UNNEST(SEQUENCE(1, 5)) AS t(n)",
        )
        # Quoted alias must preserve quoting
        self.assertEqual(
            sqlglot.transpile(
                'SELECT "S" FROM GENERATE_SERIES(1, 5) AS "S"', read="postgres", write="presto"
            )[0],
            'SELECT "S" FROM UNNEST(SEQUENCE(1, 5)) AS _u("S")',
        )
        # copy=False non-mutation
        tree = sqlglot.parse_one("SELECT t.n FROM GENERATE_SERIES(1, 5) AS t(n)", read="postgres")
        before = repr(tree)
        out1 = tree.sql("presto", copy=False)
        out2 = tree.sql("presto", copy=False)
        self.assertEqual(out2, out1)
        self.assertEqual(repr(tree), before)

    def test_3_unnest_with_offset_without_value_alias(self) -> None:
        # BigQuery unaliased UNNEST(...) WITH OFFSET AS idx must produce 0-based `idx` (not 1-based ordinality)
        q_star = "SELECT * FROM UNNEST([10, 20, 30]) WITH OFFSET AS idx"
        duck_star = sqlglot.transpile(q_star, read="bigquery", write="duckdb")[0]
        self.assertEqual(self.duck.execute(duck_star).fetchall(), [(10, 0), (20, 1), (30, 2)])

        q_idx = "SELECT idx FROM UNNEST([10, 20, 30]) WITH OFFSET AS idx ORDER BY idx"
        duck_idx = sqlglot.transpile(q_idx, read="bigquery", write="duckdb")[0]
        self.assertEqual(self.duck.execute(duck_idx).fetchall(), [(0,), (1,), (2,)])

        # Correlated CROSS JOIN UNNEST(t.arr) WITH OFFSET AS idx
        self.duck.execute(
            "CREATE TEMP TABLE t_off (id INT, arr INT[]); "
            "INSERT INTO t_off VALUES (1, [10, 20]), (2, [30])"
        )
        q_join = "SELECT t_off.id, idx FROM t_off CROSS JOIN UNNEST(t_off.arr) WITH OFFSET AS idx ORDER BY t_off.id, idx"
        duck_join = sqlglot.transpile(q_join, read="bigquery", write="duckdb")[0]
        self.assertEqual(self.duck.execute(duck_join).fetchall(), [(1, 0), (1, 1), (2, 0)])

        # Postgres (requires FROM subquery alias) and Presto (input_columns + LATERAL in JOIN)
        pg_sql = sqlglot.transpile(q_star, read="bigquery", write="postgres")[0]
        self.assertIn("ordinality - 1 AS idx", pg_sql)
        self.assertIn(") AS _u", pg_sql)

        presto_sql = sqlglot.transpile(q_join, read="bigquery", write="presto")[0]
        self.assertIn("_ordinality - 1 AS idx", presto_sql)
        self.assertIn("CROSS JOIN LATERAL", presto_sql)

    def test_4_unnest_to_explode_multi_ordinality_and_dependent_join(self) -> None:
        # Multi-array UNNEST WITH ORDINALITY must raise UnsupportedError (not invalid 3-alias POSEXPLODE)
        for bad_q in (
            "SELECT * FROM UNNEST(ARRAY[1, 2], ARRAY[3, 4]) WITH ORDINALITY AS t(a, b, pos)",
            "SELECT * FROM tbl CROSS JOIN UNNEST(tbl.a, tbl.b) WITH ORDINALITY AS t(x, y, pos)",
            # Subsequent JOIN referencing UNNEST alias, or RIGHT/FULL/NATURAL/LATERAL JOIN after UNNEST
            "SELECT tbl.id, u.x, t2.v FROM tbl CROSS JOIN UNNEST(tbl.arr) AS u(x) JOIN t2 ON t2.id = u.x",
            "SELECT tbl.id, x, t2.v FROM tbl CROSS JOIN UNNEST(tbl.arr) AS u(x) JOIN t2 USING (x)",
            "SELECT tbl.id, u.x, t2.v FROM tbl CROSS JOIN UNNEST(tbl.arr) AS u(x) RIGHT JOIN t2 ON t2.id = tbl.id",
            "SELECT tbl.id, u.x, t2.v FROM tbl LEFT JOIN UNNEST(ARRAY[1, 2]) AS u(x) ON TRUE FULL OUTER JOIN t2 ON t2.id = tbl.id",
            "SELECT tbl.id, u.x FROM tbl CROSS JOIN UNNEST(tbl.arr) AS u(x) NATURAL JOIN t2",
            "SELECT tbl.id, u.x, s.y FROM tbl CROSS JOIN UNNEST(tbl.arr) AS u(x) CROSS JOIN LATERAL (SELECT u.x + 1 AS y) AS s",
        ):
            with self.subTest(bad_q=bad_q):
                with self.assertRaises(UnsupportedError):
                    sqlglot.transpile(
                        bad_q, read="presto", write="spark", unsupported_level=ErrorLevel.RAISE
                    )

        # Independent subsequent JOIN (including non-LATERAL derived table with a same-named column `x`) still converts cleanly
        ok_sql = sqlglot.transpile(
            "SELECT tbl.id, u.x, t2.v FROM tbl CROSS JOIN UNNEST(tbl.arr) AS u(x) JOIN t2 ON t2.id = tbl.id",
            read="presto",
            write="spark",
        )[0]
        self.assertEqual(
            ok_sql,
            "SELECT tbl.id, u.x, t2.v FROM tbl JOIN t2 ON t2.id = tbl.id LATERAL VIEW EXPLODE(tbl.arr) u AS x",
        )
        ok_subq_sql = sqlglot.transpile(
            "SELECT tbl.id, u.x, sub.x FROM tbl CROSS JOIN UNNEST(tbl.arr) AS u(x) "
            "JOIN (SELECT id, x FROM other_tbl) AS sub ON sub.id = tbl.id",
            read="presto",
            write="spark",
            unsupported_level=ErrorLevel.RAISE,
        )[0]
        self.assertEqual(
            ok_subq_sql,
            "SELECT tbl.id, u.x, sub.x FROM tbl JOIN (SELECT id, x FROM other_tbl) AS sub ON sub.id = tbl.id LATERAL VIEW EXPLODE(tbl.arr) u AS x",
        )

        # copy=False non-mutation
        tree = sqlglot.parse_one(
            "SELECT tbl.id, u.x FROM tbl CROSS JOIN UNNEST(tbl.arr) AS u(x)", read="presto"
        )
        before = repr(tree)
        out1 = tree.sql("spark", copy=False)
        out2 = tree.sql("spark", copy=False)
        self.assertEqual(out2, out1)
        self.assertEqual(repr(tree), before)

    def test_5_explode_projection_to_unnest_aliases_map_and_safe_offset(self) -> None:
        # 1. Single-alias `EXPLODE(arr) AS (x)` previously crashed with IndexError
        bq_1 = sqlglot.transpile(
            "SELECT EXPLODE(arr) AS (x) FROM t", read="spark", write="bigquery"
        )[0]
        self.assertIn("AS x", bq_1)
        presto_1 = sqlglot.transpile(
            "SELECT EXPLODE(arr) AS (x) FROM t", read="spark", write="presto"
        )[0]
        self.assertIn("AS x", presto_1)

        # 2. Untyped 2-alias `EXPLODE(m) AS (k, v)` preserves both `k` and `v` in Presto/Trino
        for target in ("presto", "trino"):
            with self.subTest(target=target):
                out = sqlglot.transpile(
                    "SELECT EXPLODE(m) AS (k, v) FROM t", read="spark", write=target
                )[0]
                self.assertEqual(
                    out,
                    "SELECT _u_2.k AS k, _u_2.v AS v FROM t CROSS JOIN UNNEST(m) AS _u_2(k, v)",
                )
        # Multi-alias EXPLODE without map unnest support, EXPLODE_OUTER(m) AS (k, v), and 3-alias EXPLODE must raise UnsupportedError
        for bad_explode, target in (
            ("SELECT EXPLODE(m) AS (k, v) FROM t", "bigquery"),
            ("SELECT EXPLODE_OUTER(m) AS (k, v) FROM t", "bigquery"),
            ("SELECT EXPLODE_OUTER(m) AS (k, v) FROM t", "presto"),
            ("SELECT EXPLODE_OUTER(m) AS (k, v) FROM t", "snowflake"),
            ("SELECT EXPLODE(a) AS (x, y, z) FROM t", "presto"),
        ):
            with self.subTest(bad_explode=bad_explode, target=target):
                with self.assertRaises(UnsupportedError):
                    sqlglot.transpile(
                        bad_explode,
                        read="spark",
                        write=target,
                        unsupported_level=ErrorLevel.RAISE,
                    )

        # 3. EXPLODE_OUTER uses 0-based bracket offset: SAFE_OFFSET(0) / ELEMENT_AT(arr, 1) / arr[0]
        self.assertIn(
            "arr[SAFE_OFFSET(0)]",
            sqlglot.transpile("SELECT EXPLODE_OUTER(arr) FROM t", read="spark", write="bigquery")[
                0
            ],
        )
        self.assertIn(
            "ELEMENT_AT(arr, 1)",
            sqlglot.transpile("SELECT EXPLODE_OUTER(arr) FROM t", read="spark", write="presto")[0],
        )
        self.assertIn(
            "ELEMENT_AT(arr, 1)",
            sqlglot.transpile("SELECT EXPLODE_OUTER(arr) FROM t", read="spark", write="trino")[0],
        )
        self.assertIn(
            "[arr[0]]",
            sqlglot.transpile("SELECT EXPLODE_OUTER(arr) FROM t", read="spark", write="snowflake")[
                0
            ],
        )

        # 4. copy=False non-mutation
        tree = sqlglot.parse_one("SELECT EXPLODE(arr) AS (x) FROM t", read="spark")
        before = repr(tree)
        out1 = tree.sql("bigquery", copy=False)
        out2 = tree.sql("bigquery", copy=False)
        self.assertEqual(out2, out1)
        self.assertEqual(repr(tree), before)


if __name__ == "__main__":
    unittest.main()
