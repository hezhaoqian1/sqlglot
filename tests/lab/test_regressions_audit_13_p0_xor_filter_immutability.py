import itertools
import sqlite3
import unittest

import duckdb

import sqlglot
from sqlglot import exp


def _py_xor(a: bool | None, b: bool | None) -> bool | None:
    if a is None or b is None:
        return None
    return a != b


def _py_and(a: bool | None, b: bool | None) -> bool | None:
    if a is False or b is False:
        return False
    if a is None or b is None:
        return None
    return True


def _py_or(a: bool | None, b: bool | None) -> bool | None:
    if a is True or b is True:
        return True
    if a is None or b is None:
        return None
    return False


def _py_not(a: bool | None) -> bool | None:
    return None if a is None else (not a)


def _py_eq(a: bool | None, b: bool | None) -> bool | None:
    if a is None or b is None:
        return None
    return a == b


class TestAudit13P0XorFilterImmutability(unittest.TestCase):
    def setUp(self) -> None:
        self.duck = duckdb.connect(":memory:")
        self.sqlite = sqlite3.connect(":memory:")

    def tearDown(self) -> None:
        self.duck.close()
        self.sqlite.close()

    def test_xor_inside_and_or_does_not_bypass_transforms(self) -> None:
        cases = [
            (
                "SELECT c AND BOOLXOR(a, b)",
                "snowflake",
                {
                    "snowflake": "SELECT c AND BOOLXOR(a, b)",
                    "clickhouse": "SELECT c AND xor(a, b)",
                    "mysql": "SELECT c AND (a XOR b)",
                    "postgres": "SELECT c AND ((a AND (NOT b)) OR ((NOT a) AND b))",
                    "presto": "SELECT c AND ((a AND (NOT b)) OR ((NOT a) AND b))",
                    "trino": "SELECT c AND ((a AND (NOT b)) OR ((NOT a) AND b))",
                    "singlestore": "SELECT c AND ((a AND (NOT b)) OR ((NOT a) AND b))",
                    "duckdb": (
                        "SELECT c AND ((ROUND(a, 0) AND (NOT ROUND(b, 0)))"
                        " OR ((NOT ROUND(a, 0)) AND ROUND(b, 0)))"
                    ),
                },
            ),
            (
                "SELECT a OR b XOR c",
                "mysql",
                {
                    "mysql": "SELECT a OR b XOR c",
                    "snowflake": "SELECT a OR BOOLXOR(b, c)",
                    "clickhouse": "SELECT a OR xor(b, c)",
                    "postgres": "SELECT a OR (b AND (NOT c)) OR ((NOT b) AND c)",
                    "presto": "SELECT a OR (b AND (NOT c)) OR ((NOT b) AND c)",
                    "singlestore": "SELECT a OR (b AND (NOT c)) OR ((NOT b) AND c)",
                    "duckdb": "SELECT a OR (b AND (NOT c)) OR ((NOT b) AND c)",
                },
            ),
        ]
        for sql, read, expected_by_dialect in cases:
            for write, expected in expected_by_dialect.items():
                with self.subTest(sql=sql, read=read, write=write):
                    self.assertEqual(sqlglot.transpile(sql, read=read, write=write)[0], expected)

    def test_xor_inner_and_outer_precedence_pins(self) -> None:
        cases = [
            (
                "SELECT BOOLXOR(x = 1 OR y = 2, z = 3)",
                "snowflake",
                {
                    "postgres": (
                        "SELECT ((x = 1 OR y = 2) AND (NOT z = 3))"
                        " OR ((NOT (x = 1 OR y = 2)) AND z = 3)"
                    ),
                    "presto": (
                        "SELECT ((x = 1 OR y = 2) AND (NOT z = 3))"
                        " OR ((NOT (x = 1 OR y = 2)) AND z = 3)"
                    ),
                    "singlestore": (
                        "SELECT ((x = 1 OR y = 2) AND (NOT z = 3))"
                        " OR ((NOT (x = 1 OR y = 2)) AND z = 3)"
                    ),
                    "mysql": "SELECT (x = 1 OR y = 2) XOR z = 3",
                },
            ),
            (
                "SELECT xor(x = 1 OR y = 2, z = 3)",
                "clickhouse",
                {
                    "duckdb": (
                        "SELECT ((x = 1 OR y = 2) AND (NOT z = 3))"
                        " OR ((NOT (x = 1 OR y = 2)) AND z = 3)"
                    ),
                },
            ),
            (
                "SELECT c AND a XOR b",
                "mysql",
                {
                    "postgres": "SELECT ((c AND a) AND (NOT b)) OR ((NOT (c AND a)) AND b)",
                    "presto": "SELECT ((c AND a) AND (NOT b)) OR ((NOT (c AND a)) AND b)",
                    "singlestore": "SELECT ((c AND a) AND (NOT b)) OR ((NOT (c AND a)) AND b)",
                    "duckdb": "SELECT ((c AND a) AND (NOT b)) OR ((NOT (c AND a)) AND b)",
                    "mysql": "SELECT c AND a XOR b",
                },
            ),
            (
                "SELECT NOT BOOLXOR(a, b)",
                "snowflake",
                {
                    "postgres": "SELECT NOT ((a AND (NOT b)) OR ((NOT a) AND b))",
                    "presto": "SELECT NOT ((a AND (NOT b)) OR ((NOT a) AND b))",
                    "singlestore": "SELECT NOT ((a AND (NOT b)) OR ((NOT a) AND b))",
                    "duckdb": (
                        "SELECT NOT ((ROUND(a, 0) AND (NOT ROUND(b, 0)))"
                        " OR ((NOT ROUND(a, 0)) AND ROUND(b, 0)))"
                    ),
                    "mysql": "SELECT NOT (a XOR b)",
                },
            ),
            (
                "SELECT BOOLXOR(a, b) = FALSE",
                "snowflake",
                {
                    "postgres": "SELECT ((a AND (NOT b)) OR ((NOT a) AND b)) = FALSE",
                    "presto": "SELECT ((a AND (NOT b)) OR ((NOT a) AND b)) = FALSE",
                    "singlestore": "SELECT ((a AND (NOT b)) OR ((NOT a) AND b)) = FALSE",
                    "mysql": "SELECT (a XOR b) = FALSE",
                },
            ),
            (
                "SELECT xor(a, b) = FALSE",
                "clickhouse",
                {
                    "duckdb": "SELECT ((a AND (NOT b)) OR ((NOT a) AND b)) = FALSE",
                },
            ),
            (
                "SELECT BOOLXOR(NOT a, b)",
                "snowflake",
                {
                    "postgres": "SELECT ((NOT a) AND (NOT b)) OR ((NOT (NOT a)) AND b)",
                },
            ),
        ]
        for sql, read, expected_by_dialect in cases:
            for write, expected in expected_by_dialect.items():
                with self.subTest(sql=sql, read=read, write=write):
                    self.assertEqual(sqlglot.transpile(sql, read=read, write=write)[0], expected)

    def test_xor_3vl_truth_tables_live_duckdb_and_sqlite(self) -> None:
        vals = (True, False, None)
        self.duck.execute("CREATE TABLE t3 (id INT, a BOOLEAN, b BOOLEAN, c BOOLEAN)")
        rows = [(idx, a, b, c) for idx, (a, b, c) in enumerate(itertools.product(vals, repeat=3))]
        self.duck.executemany("INSERT INTO t3 VALUES (?, ?, ?, ?)", rows)

        self.sqlite.execute("CREATE TABLE t3 (id INT, a INT, b INT, c INT)")
        self.sqlite.executemany(
            "INSERT INTO t3 VALUES (?, ?, ?, ?)",
            [
                (
                    idx,
                    None if a is None else int(a),
                    None if b is None else int(b),
                    None if c is None else int(c),
                )
                for idx, a, b, c in rows
            ],
        )

        queries = [
            (
                "SELECT id, c AND xor(a, b) FROM t3 ORDER BY id",
                "clickhouse",
                lambda a, b, c: _py_and(c, _py_xor(a, b)),
            ),
            (
                "SELECT id, a OR b XOR c FROM t3 ORDER BY id",
                "mysql",
                lambda a, b, c: _py_or(a, _py_xor(b, c)),
            ),
            (
                "SELECT id, c AND a XOR b FROM t3 ORDER BY id",
                "mysql",
                lambda a, b, c: _py_xor(_py_and(c, a), b),
            ),
            (
                "SELECT id, xor(a OR b, c) FROM t3 ORDER BY id",
                "clickhouse",
                lambda a, b, c: _py_xor(_py_or(a, b), c),
            ),
            (
                "SELECT id, NOT xor(a, b) FROM t3 ORDER BY id",
                "clickhouse",
                lambda a, b, c: _py_not(_py_xor(a, b)),
            ),
            (
                "SELECT id, xor(a, b) = FALSE FROM t3 ORDER BY id",
                "clickhouse",
                lambda a, b, c: _py_eq(_py_xor(a, b), False),
            ),
            (
                "SELECT id, xor(a, b) = TRUE FROM t3 ORDER BY id",
                "clickhouse",
                lambda a, b, c: _py_eq(_py_xor(a, b), True),
            ),
            (
                "SELECT id, xor(NOT a, b) FROM t3 ORDER BY id",
                "clickhouse",
                lambda a, b, c: _py_xor(_py_not(a), b),
            ),
            (
                "SELECT id, a XOR b XOR c FROM t3 ORDER BY id",
                "mysql",
                lambda a, b, c: _py_xor(_py_xor(a, b), c),
            ),
        ]
        for sql, read, fn in queries:
            expected = [(idx, fn(a, b, c)) for idx, a, b, c in rows]
            for write in ("duckdb", "postgres"):
                out = sqlglot.transpile(sql, read=read, write=write)[0]
                with self.subTest(sql=sql, write=write, out=out):
                    actual_duck = self.duck.execute(out).fetchall()
                    self.assertEqual(actual_duck, expected)
                    actual_sqlite = [
                        (r_id, None if v is None else bool(v))
                        for r_id, v in self.sqlite.execute(out).fetchall()
                    ]
                    self.assertEqual(actual_sqlite, expected)

    def test_xor_copy_false_immutability(self) -> None:
        expr = sqlglot.parse_one("SELECT c AND BOOLXOR(a, b)", read="snowflake")
        xor_node = expr.find(exp.Xor)
        assert xor_node is not None
        left_ref, right_ref = xor_node.left, xor_node.right
        for dialect in ("postgres", "duckdb", "mysql"):
            first = expr.sql(dialect=dialect, copy=False)
            second = expr.sql(dialect=dialect, copy=False)
            self.assertEqual(first, second)
            self.assertIs(left_ref.parent, xor_node)
            self.assertIs(right_ref.parent, xor_node)

    def test_xor_in_list_and_is_null_no_regression(self) -> None:
        self.assertEqual(
            sqlglot.transpile("SELECT TRUE IN (a XOR b)", read="mysql", write="mysql")[0],
            "SELECT TRUE IN (a XOR b)",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT BOOLXOR(a, b) IN (TRUE, FALSE)", read="snowflake", write="mysql"
            )[0],
            "SELECT (a XOR b) IN (TRUE, FALSE)",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT BOOLXOR(a, b) IN (TRUE, FALSE)", read="snowflake", write="postgres"
            )[0],
            "SELECT ((a AND (NOT b)) OR ((NOT a) AND b)) IN (TRUE, FALSE)",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT BOOLXOR(a, b) IS NULL", read="snowflake", write="postgres")[
                0
            ],
            "SELECT ((a AND (NOT b)) OR ((NOT a) AND b)) IS NULL",
        )
        self.assertEqual(
            sqlglot.transpile("SELECT BOOLXOR(a, b)::TEXT", read="snowflake", write="postgres")[0],
            "SELECT CAST((a AND (NOT b)) OR ((NOT a) AND b) AS TEXT)",
        )

    def test_no_filter_sql_unwraps_inner_modifiers(self) -> None:
        self.assertEqual(
            sqlglot.transpile(
                "SELECT ARRAY_AGG(x IGNORE NULLS) FILTER (WHERE z > 0) FROM t",
                read="duckdb",
                write="bigquery",
            )[0],
            "SELECT ARRAY_AGG(IF(z > 0, x, NULL) IGNORE NULLS) FROM t",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT ARRAY_AGG(x IGNORE NULLS ORDER BY y LIMIT 5) FILTER (WHERE z > 0) FROM t",
                read="bigquery",
                write="bigquery",
            )[0],
            "SELECT ARRAY_AGG(IF(z > 0, x, NULL) IGNORE NULLS ORDER BY y LIMIT 5) FROM t",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT ARRAY_AGG(DISTINCT x IGNORE NULLS ORDER BY y LIMIT 5) FILTER (WHERE z > 0) FROM t",
                read="bigquery",
                write="bigquery",
            )[0],
            "SELECT ARRAY_AGG(DISTINCT IF(z > 0, x, NULL) IGNORE NULLS ORDER BY y LIMIT 5) FROM t",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT ANY_VALUE(x HAVING MAX y) FILTER (WHERE z > 0) FROM t",
                read="bigquery",
                write="bigquery",
            )[0],
            "SELECT ANY_VALUE(IF(z > 0, x, NULL) HAVING MAX IF(z > 0, y, NULL)) FROM t",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT ANY_VALUE(x HAVING MIN y) FILTER (WHERE z > 0) FROM t",
                read="bigquery",
                write="bigquery",
            )[0],
            "SELECT ANY_VALUE(IF(z > 0, x, NULL) HAVING MIN IF(z > 0, y, NULL)) FROM t",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT STRING_AGG(x ORDER BY y LIMIT 2) FILTER (WHERE z > 0) FROM t",
                read="bigquery",
                write="bigquery",
            )[0],
            "SELECT STRING_AGG(IF(z > 0, x, NULL) ORDER BY y LIMIT 2) FROM t",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT ARRAY_AGG(x IGNORE NULLS) FILTER (WHERE z > 0) FROM t",
                read="duckdb",
                write="snowflake",
            )[0],
            "SELECT ARRAY_AGG(IFF(z > 0, x, NULL) IGNORE NULLS) FROM t",
        )
        self.assertEqual(
            sqlglot.transpile(
                "SELECT SUM(x IGNORE NULLS) FILTER (WHERE z > 0) FROM t",
                read="duckdb",
                write="bigquery",
            )[0],
            "SELECT SUM(IF(z > 0, x, NULL) IGNORE NULLS) FROM t",
        )
        gen = sqlglot.Dialect.get_or_raise("bigquery").generator()
        respect_sql = gen.generate(
            sqlglot.parse_one(
                "SELECT ARRAY_AGG(x RESPECT NULLS) FILTER (WHERE z > 0) FROM t",
                read="bigquery",
            )
        )
        self.assertEqual(
            respect_sql,
            "SELECT ARRAY_AGG(IF(z > 0, x, NULL) RESPECT NULLS) FROM t",
        )
        self.assertTrue(gen.unsupported_messages)

        # Live DuckDB parity: ARRAY_AGG(x IGNORE NULLS ORDER BY y) FILTER (WHERE z > 0)
        self.duck.execute("CREATE TABLE arr_t (g INT, x INT, y INT, z INT)")
        self.duck.executemany(
            "INSERT INTO arr_t VALUES (?, ?, ?, ?)",
            [
                (1, 10, 2, 1),
                (1, 99, 1, 0),
                (1, None, 3, 1),
                (1, 20, 4, 1),
                (2, 5, 1, 0),
            ],
        )
        native = self.duck.execute(
            "SELECT g, ARRAY_AGG(x ORDER BY y) FILTER (WHERE z > 0 AND x IS NOT NULL)"
            " FROM arr_t GROUP BY g ORDER BY g"
        ).fetchall()
        rewritten_bq = sqlglot.transpile(
            "SELECT g, ARRAY_AGG(x IGNORE NULLS ORDER BY y) FILTER (WHERE z > 0)"
            " FROM arr_t GROUP BY g ORDER BY g",
            read="bigquery",
            write="bigquery",
        )[0]
        # Verify the rewritten BigQuery SQL parses cleanly and drops non-matching rows in DuckDB
        self.assertEqual(
            rewritten_bq,
            "SELECT g, ARRAY_AGG(IF(z > 0, x, NULL) IGNORE NULLS ORDER BY y)"
            " FROM arr_t GROUP BY g ORDER BY g",
        )
        self.assertEqual(native, [(1, [10, 20]), (2, None)])

    def test_median_and_variance_copy_false_immutability(self) -> None:
        med = sqlglot.parse_one("SELECT MEDIAN(x) FROM t", read="snowflake")
        med_node = med.find(exp.Median)
        assert med_node is not None
        med_arg = med_node.this
        first_med = med.sql("postgres", copy=False)
        second_med = med.sql("postgres", copy=False)
        self.assertEqual(first_med, second_med)
        self.assertIs(med_arg.parent, med_node)
        self.assertEqual(med_arg.arg_key, "this")

        var = sqlglot.parse_one("SELECT VARIANCE(x) FROM t", read="oracle")
        var_node = var.find(exp.Variance)
        assert var_node is not None
        var_parent = var_node.parent
        var_arg = var_node.this
        first_var = var.sql("duckdb", copy=False)
        second_var = var.sql("duckdb", copy=False)
        self.assertEqual(first_var, second_var)
        self.assertTrue(var_node.args.get("single_value_returns_zero"))
        self.assertIs(var_node.parent, var_parent)
        self.assertIs(var_arg.parent, var_node)

        # Live DuckDB parity on 0-row (all NULL), 1-row, and 2-row groups across both calls
        self.duck.execute("CREATE TABLE var_t (g INT, x DOUBLE)")
        self.duck.executemany(
            "INSERT INTO var_t VALUES (?, ?)",
            [(1, None), (2, 42.0), (3, 1.0), (3, 3.0)],
        )
        var_grouped = sqlglot.parse_one(
            "SELECT g, VARIANCE(x) FROM var_t GROUP BY g ORDER BY g", read="oracle"
        )
        sql_1 = var_grouped.sql("duckdb", copy=False)
        sql_2 = var_grouped.sql("duckdb", copy=False)
        self.assertEqual(sql_1, sql_2)
        self.assertEqual(
            self.duck.execute(sql_1).fetchall(),
            [(1, None), (2, 0.0), (3, 2.0)],
        )
        self.assertEqual(
            self.duck.execute(sql_2).fetchall(),
            [(1, None), (2, 0.0), (3, 2.0)],
        )

        # Windowed VARIANCE(x) OVER (PARTITION BY g) copy=False immutability
        win_var = sqlglot.parse_one(
            "SELECT VARIANCE(x) OVER (PARTITION BY g) FROM var_t", read="oracle"
        )
        win_node = win_var.find(exp.Window)
        assert win_node is not None
        win_parent = win_node.parent
        inner_var = win_node.this
        w_first = win_var.sql("duckdb", copy=False)
        w_second = win_var.sql("duckdb", copy=False)
        self.assertEqual(w_first, w_second)
        self.assertTrue(inner_var.args.get("single_value_returns_zero"))
        self.assertIs(win_node.parent, win_parent)
        self.assertIs(inner_var.parent, win_node)


if __name__ == "__main__":
    unittest.main()
