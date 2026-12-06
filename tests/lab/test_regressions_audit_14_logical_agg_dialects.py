import unittest

import duckdb

import sqlglot


class TestAudit14LogicalAggDialects(unittest.TestCase):
    def setUp(self) -> None:
        self.duck = duckdb.connect(":memory:")

    def tearDown(self) -> None:
        self.duck.close()

    def test_predicate_context_emits_eq_one_for_oracle_teradata_dremio(self) -> None:
        for dialect in ("oracle", "teradata", "dremio"):
            with self.subTest(dialect=dialect):
                # Scalar SELECT stays MAX(...) without = 1
                self.assertEqual(
                    sqlglot.transpile("SELECT BOOL_OR(x) FROM t", read="duckdb", write=dialect)[0],
                    "SELECT MAX(CASE WHEN x <> 0 THEN 1 WHEN x = 0 THEN 0 END) FROM t",
                )
                # HAVING predicate appends = 1
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT g FROM t GROUP BY g HAVING BOOL_OR(x)",
                        read="duckdb",
                        write=dialect,
                    )[0],
                    "SELECT g FROM t GROUP BY g"
                    " HAVING MAX(CASE WHEN x <> 0 THEN 1 WHEN x = 0 THEN 0 END) = 1",
                )
                # NOT wraps (MAX(...) = 1)
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT g FROM t GROUP BY g HAVING NOT BOOL_AND(x > 0)",
                        read="duckdb",
                        write=dialect,
                    )[0],
                    "SELECT g FROM t GROUP BY g"
                    " HAVING NOT (MIN(CASE WHEN x > 0 THEN 1 WHEN NOT (x > 0) THEN 0 END) = 1)",
                )
                # Searched CASE WHEN appends = 1
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT CASE WHEN BOOL_OR(x > 0) THEN 'y' ELSE 'n' END FROM t",
                        read="duckdb",
                        write=dialect,
                    )[0],
                    "SELECT CASE WHEN MAX(CASE WHEN x > 0 THEN 1 WHEN NOT (x > 0) THEN 0 END) = 1"
                    " THEN 'y' ELSE 'n' END FROM t",
                )
                # AND / OR inside HAVING
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT g FROM t GROUP BY g HAVING BOOL_OR(x > 0) AND BOOL_AND(y > 0)",
                        read="duckdb",
                        write=dialect,
                    )[0],
                    "SELECT g FROM t GROUP BY g"
                    " HAVING MAX(CASE WHEN x > 0 THEN 1 WHEN NOT (x > 0) THEN 0 END) = 1"
                    " AND MIN(CASE WHEN y > 0 THEN 1 WHEN NOT (y > 0) THEN 0 END) = 1",
                )
                # Simple CASE target/branch stays scalar (no = 1)
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT CASE BOOL_OR(x) WHEN 1 THEN 'y' ELSE 'n' END FROM t",
                        read="duckdb",
                        write=dialect,
                    )[0],
                    "SELECT CASE MAX(CASE WHEN x <> 0 THEN 1 WHEN x = 0 THEN 0 END)"
                    " WHEN 1 THEN 'y' ELSE 'n' END FROM t",
                )
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT CASE c WHEN BOOL_OR(x) THEN 'y' END FROM t",
                        read="duckdb",
                        write=dialect,
                    )[0],
                    "SELECT CASE c WHEN MAX(CASE WHEN x <> 0 THEN 1 WHEN x = 0 THEN 0 END)"
                    " THEN 'y' END FROM t",
                )
                # FILTER and OVER must NOT get illegal `= 1 FILTER` or `= 1 OVER`
                filtered = sqlglot.transpile(
                    "SELECT g FROM t GROUP BY g HAVING BOOL_OR(x > 0) FILTER (WHERE y > 0)",
                    read="duckdb",
                    write=dialect,
                )[0]
                self.assertNotIn("= 1 FILTER", filtered)
                windowed = sqlglot.transpile(
                    "SELECT BOOL_OR(x > 0) OVER (PARTITION BY g) FROM t",
                    read="duckdb",
                    write=dialect,
                )[0]
                self.assertNotIn("= 1 OVER", windowed)

    def test_outer_ignore_nulls_stripped(self) -> None:
        for dialect, expected_scalar in (
            ("oracle", "SELECT MAX(CASE WHEN x > 0 THEN 1 WHEN NOT (x > 0) THEN 0 END) FROM t"),
            ("teradata", "SELECT MAX(CASE WHEN x > 0 THEN 1 WHEN NOT (x > 0) THEN 0 END) FROM t"),
            ("dremio", "SELECT MAX(CASE WHEN x > 0 THEN 1 WHEN NOT (x > 0) THEN 0 END) FROM t"),
            ("clickhouse", "SELECT maxOrNull(x > 0) FROM t"),
            ("hive", "SELECT MAX(x > 0) FROM t"),
        ):
            with self.subTest(dialect=dialect):
                out = sqlglot.transpile(
                    "SELECT BOOL_OR(x > 0) IGNORE NULLS FROM t",
                    read="duckdb",
                    write=dialect,
                )[0]
                self.assertEqual(out, expected_scalar)
                self.assertNotIn("IGNORE NULLS", out)

                # With FILTER wrapper under IGNORE NULLS
                out_filtered = sqlglot.transpile(
                    "SELECT BOOL_AND(x > 0) FILTER (WHERE y = 1) IGNORE NULLS FROM t",
                    read="snowflake",
                    write=dialect,
                )[0]
                self.assertNotIn("IGNORE NULLS", out_filtered)

        # Parsed DISTINCT + inner IGNORE NULLS + ORDER BY (hoisted outside LogicalAnd by parser)
        self.assertEqual(
            sqlglot.transpile(
                "SELECT BOOL_AND(DISTINCT x > 0 IGNORE NULLS ORDER BY y) FROM t",
                read="duckdb",
                write="oracle",
            )[0],
            "SELECT MIN(DISTINCT CASE WHEN x > 0 THEN 1 WHEN NOT (x > 0) THEN 0 END) FROM t",
        )

        # HAVING BOOL_OR(x) IGNORE NULLS still detects predicate context and appends = 1
        for dialect in ("oracle", "teradata", "dremio"):
            with self.subTest(having_ignore_nulls=dialect):
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT g FROM t GROUP BY g HAVING BOOL_OR(x) IGNORE NULLS",
                        read="duckdb",
                        write=dialect,
                    )[0],
                    "SELECT g FROM t GROUP BY g"
                    " HAVING MAX(CASE WHEN x <> 0 THEN 1 WHEN x = 0 THEN 0 END) = 1",
                )
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT g FROM t GROUP BY g HAVING NOT BOOL_OR(x) IGNORE NULLS",
                        read="duckdb",
                        write=dialect,
                    )[0],
                    "SELECT g FROM t GROUP BY g"
                    " HAVING NOT (MAX(CASE WHEN x <> 0 THEN 1 WHEN x = 0 THEN 0 END) = 1)",
                )

    def test_having_predicate_3vl_live_duckdb(self) -> None:
        self.duck.execute("CREATE TABLE ht (g INT, x INT)")
        self.duck.executemany(
            "INSERT INTO ht VALUES (?, ?)",
            [
                (1, 0),
                (1, 0),
                (2, 0),
                (2, -3),
                (3, None),
                (3, None),
                (4, 1),
                (4, None),
            ],
        )
        for q in (
            "SELECT g FROM ht GROUP BY g HAVING BOOL_OR(x) ORDER BY g",
            "SELECT g FROM ht GROUP BY g HAVING NOT BOOL_OR(x) ORDER BY g",
            "SELECT g FROM ht GROUP BY g HAVING BOOL_AND(x) ORDER BY g",
            "SELECT g FROM ht GROUP BY g HAVING NOT BOOL_AND(x) ORDER BY g",
        ):
            native = self.duck.execute(
                q.replace("BOOL_OR(x)", "BOOL_OR(CAST(x AS BOOLEAN))").replace(
                    "BOOL_AND(x)", "BOOL_AND(CAST(x AS BOOLEAN))"
                )
            ).fetchall()
            emulated = sqlglot.transpile(q, read="duckdb", write="dremio")[0]
            with self.subTest(q=q, emulated=emulated):
                # Group 3 (all NULL) must be excluded by BOTH HAVING BOOL_OR AND HAVING NOT BOOL_OR!
                self.assertEqual(self.duck.execute(emulated).fetchall(), native)


if __name__ == "__main__":
    unittest.main()
