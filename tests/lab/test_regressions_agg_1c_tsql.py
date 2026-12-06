import unittest

import duckdb

import sqlglot
from sqlglot import exp


class TestAgg1cTsqlLogicalAgg(unittest.TestCase):
    def setUp(self) -> None:
        self.duck = duckdb.connect(":memory:")
        datasets = {
            "empty_t": [],
            "null_t": [(1, None, 1), (1, None, 2)],
            "neg_zero_t": [(1, -1, 1), (1, 0, 2)],
            "pos2_t": [(1, 2, 1), (1, 3, 2)],
            "neg_only_t": [(1, -2, 1), (1, -1, 2)],
            "zero_null_t": [(1, 0, 1), (1, None, 2)],
            "neg_null_t": [(1, -5, 1), (1, None, 2)],
            "mix_t": [
                (1, -1, 1),
                (1, 0, 0),
                (2, 2, 1),
                (2, 3, 1),
                (3, 0, 1),
                (3, None, 1),
                (4, None, 0),
                (4, None, 1),
            ],
        }
        for name, rows in datasets.items():
            self.duck.execute(f"CREATE TABLE {name} (grp INT, c1 INT, y INT)")
            for row in rows:
                self.duck.execute(f"INSERT INTO {name} VALUES (?, ?, ?)", row)

    def tearDown(self) -> None:
        self.duck.close()

    def test_tsql_fabric_logical_or_and_scalar_predicate_window_filter(self) -> None:
        for dialect in ("tsql", "fabric"):
            with self.subTest(dialect=dialect):
                # 1. Scalar context -> CAST(MAX/MIN(CASE ...) AS BIT) (never MAX(BIT) or LOGICAL_OR)
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT BOOL_OR(c1 > 0) FROM mix_t", read="postgres", write=dialect
                    )[0],
                    "SELECT CAST(MAX(CASE WHEN c1 > 0 THEN 1 WHEN NOT (c1 > 0) THEN 0 END) AS BIT) FROM mix_t",
                )
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT BOOL_AND(c1 > 0) FROM mix_t", read="postgres", write=dialect
                    )[0],
                    "SELECT CAST(MIN(CASE WHEN c1 > 0 THEN 1 WHEN NOT (c1 > 0) THEN 0 END) AS BIT) FROM mix_t",
                )
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT BOOLOR_AGG(c1) FROM neg_zero_t", read="snowflake", write=dialect
                    )[0],
                    "SELECT CAST(MAX(CASE WHEN c1 <> 0 THEN 1 WHEN c1 = 0 THEN 0 END) AS BIT) FROM neg_zero_t",
                )
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT BOOLAND_AGG(c1) FROM neg_zero_t", read="snowflake", write=dialect
                    )[0],
                    "SELECT CAST(MIN(CASE WHEN c1 <> 0 THEN 1 WHEN c1 = 0 THEN 0 END) AS BIT) FROM neg_zero_t",
                )
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT BOOL_OR(TRUE), BOOL_AND(FALSE) FROM mix_t",
                        read="postgres",
                        write=dialect,
                    )[0],
                    "SELECT CAST(MAX(1) AS BIT), CAST(MIN(0) AS BIT) FROM mix_t",
                )

                # 2. Predicate context (HAVING / NOT / CASE WHEN / IIF) -> MAX/MIN(...) = 1
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT grp FROM mix_t GROUP BY grp HAVING BOOL_OR(c1 > 0)",
                        read="postgres",
                        write=dialect,
                    )[0],
                    "SELECT grp FROM mix_t GROUP BY grp HAVING MAX(CASE WHEN c1 > 0 THEN 1 WHEN NOT (c1 > 0) THEN 0 END) = 1",
                )
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT grp FROM mix_t GROUP BY grp HAVING NOT BOOL_AND(c1 > 0)",
                        read="postgres",
                        write=dialect,
                    )[0],
                    "SELECT grp FROM mix_t GROUP BY grp HAVING NOT (MIN(CASE WHEN c1 > 0 THEN 1 WHEN NOT (c1 > 0) THEN 0 END) = 1)",
                )

                # 3. Window function OVER (...) attaches OVER to MAX/MIN inside CAST / = 1
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT BOOL_OR(c1 > 0) OVER (PARTITION BY grp) FROM mix_t",
                        read="postgres",
                        write=dialect,
                    )[0],
                    "SELECT CAST(MAX(CASE WHEN c1 > 0 THEN 1 WHEN NOT (c1 > 0) THEN 0 END) OVER (PARTITION BY grp) AS BIT) FROM mix_t",
                )

                # 4. FILTER (WHERE ...), CASE WHEN / IIF with FILTER, IGNORE NULLS, nested IF + FILTER
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT BOOL_OR(c1 > 0) FILTER (WHERE y = 1) FROM mix_t",
                        read="duckdb",
                        write=dialect,
                    )[0],
                    "SELECT CAST(MAX(CASE WHEN y = 1 AND c1 > 0 THEN 1 WHEN y = 1 AND NOT (c1 > 0) THEN 0 END) AS BIT) FROM mix_t",
                )
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT BOOL_AND(c1) FILTER (WHERE y = 1) FROM mix_t",
                        read="duckdb",
                        write=dialect,
                    )[0],
                    "SELECT CAST(MIN(CASE WHEN y = 1 AND c1 <> 0 THEN 1 WHEN y = 1 AND c1 = 0 THEN 0 END) AS BIT) FROM mix_t",
                )
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT grp FROM mix_t GROUP BY grp HAVING BOOL_OR(c1 > 0) FILTER (WHERE y = 1)",
                        read="duckdb",
                        write=dialect,
                    )[0],
                    "SELECT grp FROM mix_t GROUP BY grp HAVING MAX(CASE WHEN y = 1 AND c1 > 0 THEN 1 WHEN y = 1 AND NOT (c1 > 0) THEN 0 END) = 1",
                )
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT grp FROM mix_t GROUP BY grp HAVING NOT BOOL_AND(c1 > 0) FILTER (WHERE y = 1)",
                        read="duckdb",
                        write=dialect,
                    )[0],
                    "SELECT grp FROM mix_t GROUP BY grp HAVING NOT (MIN(CASE WHEN y = 1 AND c1 > 0 THEN 1 WHEN y = 1 AND NOT (c1 > 0) THEN 0 END) = 1)",
                )
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT BOOL_OR(c1 > 0) FILTER (WHERE y = 1) OVER (PARTITION BY grp) FROM mix_t",
                        read="duckdb",
                        write=dialect,
                    )[0],
                    "SELECT CAST(MAX(CASE WHEN y = 1 AND c1 > 0 THEN 1 WHEN y = 1 AND NOT (c1 > 0) THEN 0 END) OVER (PARTITION BY grp) AS BIT) FROM mix_t",
                )
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT BOOL_OR(TRUE) FILTER (WHERE y = 1), BOOL_AND(FALSE) FILTER (WHERE y = 1) FROM mix_t",
                        read="duckdb",
                        write=dialect,
                    )[0],
                    "SELECT CAST(MAX(CASE WHEN y = 1 THEN 1 END) AS BIT), CAST(MIN(CASE WHEN y = 1 THEN 0 END) AS BIT) FROM mix_t",
                )
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT BOOL_OR(c1 > 0 OR c1 < -5) FILTER (WHERE y = 1 OR y = 2) FROM mix_t",
                        read="duckdb",
                        write=dialect,
                    )[0],
                    "SELECT CAST(MAX(CASE WHEN (y = 1 OR y = 2) AND (c1 > 0 OR c1 < -5) THEN 1 WHEN (y = 1 OR y = 2) AND NOT (c1 > 0 OR c1 < -5) THEN 0 END) AS BIT) FROM mix_t",
                )
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT BOOL_OR(c1 > 0) FILTER (WHERE y), BOOL_OR(c1 AND y) FROM mix_t",
                        read="duckdb",
                        write=dialect,
                    )[0],
                    "SELECT CAST(MAX(CASE WHEN y <> 0 AND c1 > 0 THEN 1 WHEN y <> 0 AND NOT (c1 > 0) THEN 0 END) AS BIT), CAST(MAX(CASE WHEN c1 <> 0 AND y <> 0 THEN 1 WHEN NOT (c1 <> 0 AND y <> 0) THEN 0 END) AS BIT) FROM mix_t",
                )
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT CASE WHEN BOOL_OR(c1 > 0) OVER (PARTITION BY grp) THEN 1 ELSE 0 END FROM mix_t",
                        read="postgres",
                        write=dialect,
                    )[0],
                    "SELECT CASE WHEN MAX(CASE WHEN c1 > 0 THEN 1 WHEN NOT (c1 > 0) THEN 0 END) OVER (PARTITION BY grp) = 1 THEN 1 ELSE 0 END FROM mix_t",
                )
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT CASE WHEN BOOL_OR(c1 > 0) FILTER (WHERE y = 1) THEN 1 ELSE 0 END FROM mix_t",
                        read="duckdb",
                        write=dialect,
                    )[0],
                    "SELECT CASE WHEN MAX(CASE WHEN y = 1 AND c1 > 0 THEN 1 WHEN y = 1 AND NOT (c1 > 0) THEN 0 END) = 1 THEN 1 ELSE 0 END FROM mix_t",
                )
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT IF(BOOL_OR(c1 > 0) FILTER (WHERE y = 1), 1, 0) FROM mix_t",
                        read="duckdb",
                        write=dialect,
                    )[0],
                    "SELECT IIF(MAX(CASE WHEN y = 1 AND c1 > 0 THEN 1 WHEN y = 1 AND NOT (c1 > 0) THEN 0 END) = 1, 1, 0) FROM mix_t",
                )
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT BOOL_OR(c1 > 0) IGNORE NULLS FROM mix_t",
                        read="duckdb",
                        write=dialect,
                    )[0],
                    "SELECT CAST(MAX(CASE WHEN c1 > 0 THEN 1 WHEN NOT (c1 > 0) THEN 0 END) AS BIT) FROM mix_t",
                )
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT grp FROM mix_t GROUP BY grp HAVING BOOL_OR(c1 > 0) IGNORE NULLS",
                        read="duckdb",
                        write=dialect,
                    )[0],
                    "SELECT grp FROM mix_t GROUP BY grp HAVING MAX(CASE WHEN c1 > 0 THEN 1 WHEN NOT (c1 > 0) THEN 0 END) = 1",
                )
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT grp FROM mix_t GROUP BY grp HAVING BOOL_OR(c1 > 0 IGNORE NULLS) FILTER (WHERE y = 1)",
                        read="duckdb",
                        write=dialect,
                    )[0],
                    "SELECT grp FROM mix_t GROUP BY grp HAVING MAX(CASE WHEN y = 1 AND c1 > 0 THEN 1 WHEN y = 1 AND NOT (c1 > 0) THEN 0 END) = 1",
                )
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT BOOL_OR(IF(grp = 1, c1 > 0, NULL)) FILTER (WHERE y = 1) FROM mix_t",
                        read="duckdb",
                        write=dialect,
                    )[0],
                    "SELECT CAST(MAX(CASE WHEN (y = 1 AND grp = 1) AND c1 > 0 THEN 1 WHEN (y = 1 AND grp = 1) AND NOT (c1 > 0) THEN 0 END) AS BIT) FROM mix_t",
                )
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT BOOL_OR(IF(grp = 1, c1 > 0, NULL)) FILTER (WHERE y = 1) OVER (PARTITION BY grp) FROM mix_t",
                        read="duckdb",
                        write=dialect,
                    )[0],
                    "SELECT CAST(MAX(CASE WHEN (y = 1 AND grp = 1) AND c1 > 0 THEN 1 WHEN (y = 1 AND grp = 1) AND NOT (c1 > 0) THEN 0 END) OVER (PARTITION BY grp) AS BIT) FROM mix_t",
                )

                # 5. DISTINCT preserved
                self.assertEqual(
                    sqlglot.transpile(
                        "SELECT BOOL_OR(DISTINCT c1 > 0) FROM mix_t",
                        read="postgres",
                        write=dialect,
                    )[0],
                    "SELECT CAST(MAX(DISTINCT CASE WHEN c1 > 0 THEN 1 WHEN NOT (c1 > 0) THEN 0 END) AS BIT) FROM mix_t",
                )

                # 6. Empty Distinct guard and copy=False AST immutability
                self.assertEqual(
                    exp.LogicalOr(this=exp.Distinct(expressions=[])).sql(dialect),
                    "CAST(MAX() AS BIT)",
                )
                for src in (
                    "SELECT BOOL_OR(c1 > 0) FROM mix_t",
                    "SELECT BOOLAND_AGG(c1) FROM mix_t",
                    "SELECT BOOL_OR(c1 > 0) FILTER (WHERE y = 1) FROM mix_t",
                    "SELECT BOOL_OR(c1 > 0) OVER (PARTITION BY grp) FROM mix_t",
                    "SELECT BOOL_OR(IF(grp = 1, c1 > 0, NULL)) FILTER (WHERE y = 1) OVER (PARTITION BY grp) FROM mix_t",
                ):
                    parsed = sqlglot.parse_one(src, read="duckdb")
                    before = repr(parsed)
                    first = parsed.sql(dialect, copy=False)
                    second = parsed.sql(dialect, copy=False)
                    self.assertEqual(first, second)
                    self.assertEqual(repr(parsed), before)

        # 7. Live DuckDB 2.0.1 execution of T-SQL generated SQL (AS BIT -> AS BOOLEAN)
        #    covering empty_t, all-NULL null_t, numeric truthiness, GROUP BY, HAVING, OVER, FILTER
        for tbl in (
            "empty_t",
            "null_t",
            "neg_zero_t",
            "pos2_t",
            "neg_only_t",
            "zero_null_t",
            "neg_null_t",
        ):
            for fn, duck_fn in (("BOOLOR_AGG", "BOOL_OR"), ("BOOLAND_AGG", "BOOL_AND")):
                with self.subTest(live_tsql_num=fn, table=tbl):
                    tsql_out = sqlglot.transpile(
                        f"SELECT {fn}(c1) FROM {tbl}", read="snowflake", write="tsql"
                    )[0]
                    self.assertEqual(
                        self.duck.execute(tsql_out.replace(" AS BIT)", " AS BOOLEAN)")).fetchall(),
                        self.duck.execute(
                            f"SELECT {duck_fn}(CAST(c1 AS BOOLEAN)) FROM {tbl}"
                        ).fetchall(),
                    )
                with self.subTest(live_tsql_pred=duck_fn, table=tbl):
                    tsql_pred = sqlglot.transpile(
                        f"SELECT {duck_fn}(c1 > 0) FROM {tbl}", read="postgres", write="tsql"
                    )[0]
                    self.assertEqual(
                        self.duck.execute(tsql_pred.replace(" AS BIT)", " AS BOOLEAN)")).fetchall(),
                        self.duck.execute(f"SELECT {duck_fn}(c1 > 0) FROM {tbl}").fetchall(),
                    )

        for query, duck_oracle in (
            (
                "SELECT grp, BOOL_OR(c1 > 0) FILTER (WHERE y = 1) FROM mix_t GROUP BY grp ORDER BY grp",
                "SELECT grp, BOOL_OR(c1 > 0) FILTER (WHERE y = 1) FROM mix_t GROUP BY grp ORDER BY grp",
            ),
            (
                "SELECT grp, BOOL_AND(c1) FILTER (WHERE y = 1) FROM mix_t GROUP BY grp ORDER BY grp",
                "SELECT grp, BOOL_AND(CAST(c1 AS BOOLEAN)) FILTER (WHERE y = 1) FROM mix_t GROUP BY grp ORDER BY grp",
            ),
            (
                "SELECT grp FROM mix_t GROUP BY grp HAVING BOOL_OR(c1 > 0) ORDER BY grp",
                "SELECT grp FROM mix_t GROUP BY grp HAVING BOOL_OR(c1 > 0) ORDER BY grp",
            ),
            (
                "SELECT grp FROM mix_t GROUP BY grp HAVING NOT BOOL_AND(c1 > 0) ORDER BY grp",
                "SELECT grp FROM mix_t GROUP BY grp HAVING NOT BOOL_AND(c1 > 0) ORDER BY grp",
            ),
            (
                "SELECT grp, BOOL_OR(c1 > 0) OVER (PARTITION BY grp) FROM mix_t ORDER BY grp, c1",
                "SELECT grp, BOOL_OR(c1 > 0) OVER (PARTITION BY grp) FROM mix_t ORDER BY grp, c1",
            ),
            (
                "SELECT grp, BOOL_OR(c1 > 0) FILTER (WHERE y = 1) OVER (PARTITION BY grp) FROM mix_t ORDER BY grp, c1",
                "SELECT grp, BOOL_OR(c1 > 0) FILTER (WHERE y = 1) OVER (PARTITION BY grp) FROM mix_t ORDER BY grp, c1",
            ),
            (
                "SELECT grp FROM mix_t GROUP BY grp HAVING BOOL_OR(c1 > 0) FILTER (WHERE y = 1) ORDER BY grp",
                "SELECT grp FROM mix_t GROUP BY grp HAVING BOOL_OR(c1 > 0) FILTER (WHERE y = 1) ORDER BY grp",
            ),
            (
                "SELECT grp FROM mix_t GROUP BY grp HAVING NOT BOOL_AND(c1 > 0) FILTER (WHERE y = 1) ORDER BY grp",
                "SELECT grp FROM mix_t GROUP BY grp HAVING NOT BOOL_AND(c1 > 0) FILTER (WHERE y = 1) ORDER BY grp",
            ),
            (
                "SELECT grp, BOOL_OR(TRUE) FILTER (WHERE y = 1), BOOL_AND(FALSE) FILTER (WHERE y = 1) FROM mix_t GROUP BY grp ORDER BY grp",
                "SELECT grp, BOOL_OR(TRUE) FILTER (WHERE y = 1), BOOL_AND(FALSE) FILTER (WHERE y = 1) FROM mix_t GROUP BY grp ORDER BY grp",
            ),
            (
                "SELECT grp, BOOL_OR(c1 > 0 OR c1 < -5) FILTER (WHERE y = 1 OR y = 2) FROM mix_t GROUP BY grp ORDER BY grp",
                "SELECT grp, BOOL_OR(c1 > 0 OR c1 < -5) FILTER (WHERE y = 1 OR y = 2) FROM mix_t GROUP BY grp ORDER BY grp",
            ),
            (
                "SELECT grp, CASE WHEN BOOL_OR(c1 > 0) OVER (PARTITION BY grp) THEN 1 ELSE 0 END FROM mix_t ORDER BY grp, c1",
                "SELECT grp, CASE WHEN BOOL_OR(c1 > 0) OVER (PARTITION BY grp) THEN 1 ELSE 0 END FROM mix_t ORDER BY grp, c1",
            ),
            (
                "SELECT grp, CASE WHEN BOOL_OR(c1 > 0) FILTER (WHERE y = 1) THEN 1 ELSE 0 END FROM mix_t GROUP BY grp ORDER BY grp",
                "SELECT grp, CASE WHEN BOOL_OR(c1 > 0) FILTER (WHERE y = 1) THEN 1 ELSE 0 END FROM mix_t GROUP BY grp ORDER BY grp",
            ),
            (
                "SELECT grp, BOOL_OR(IF(grp = 1, c1 > 0, NULL)) FILTER (WHERE y = 1) FROM mix_t GROUP BY grp ORDER BY grp",
                "SELECT grp, BOOL_OR(IF(grp = 1, c1 > 0, NULL)) FILTER (WHERE y = 1) FROM mix_t GROUP BY grp ORDER BY grp",
            ),
            (
                "SELECT grp, BOOL_OR(IF(grp = 1, c1 > 0, NULL)) FILTER (WHERE y = 1) OVER (PARTITION BY grp) FROM mix_t ORDER BY grp, c1",
                "SELECT grp, BOOL_OR(IF(grp = 1, c1 > 0, NULL)) FILTER (WHERE y = 1) OVER (PARTITION BY grp) FROM mix_t ORDER BY grp, c1",
            ),
        ):
            with self.subTest(live_tsql=query):
                tsql_out = sqlglot.transpile(query, read="duckdb", write="tsql")[0]
                duck_exec_sql = tsql_out.replace(" AS BIT)", " AS BOOLEAN)")
                self.assertEqual(
                    self.duck.execute(duck_exec_sql).fetchall(),
                    self.duck.execute(duck_oracle).fetchall(),
                )


if __name__ == "__main__":
    unittest.main()
