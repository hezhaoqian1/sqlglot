import unittest

import duckdb

from sqlglot import ErrorLevel, exp, parse_one
from sqlglot.errors import ParseError
from sqlglot.optimizer.scope import traverse_scope
from sqlglot.optimizer.simplify import gen


class TestParserPar12MergeJoins(unittest.TestCase):
    def _exec_merge(self, sql: str) -> list[tuple[object, ...]]:
        con = duckdb.connect()
        try:
            for stmt in (
                "CREATE TABLE t (id INT, val INT)",
                "INSERT INTO t VALUES (1, 10), (2, 20), (3, 30)",
                "CREATE TABLE a (id INT, x INT)",
                "INSERT INTO a VALUES (1, 100), (2, 200)",
                "CREATE TABLE u (id INT, mult INT)",
                "INSERT INTO u VALUES (1, 3), (2, 5)",
                "CREATE TABLE w (k INT)",
                "INSERT INTO w VALUES (10)",
            ):
                con.execute(stmt)
            con.execute(sql)
            return con.execute("SELECT id, val FROM t ORDER BY id").fetchall()
        finally:
            con.close()

    def test_duckdb_live_merge_using_joins(self) -> None:
        queries = (
            "MERGE INTO t USING a JOIN u ON a.id = u.id ON t.id = a.id WHEN MATCHED THEN UPDATE SET val = a.x * u.mult",
            "MERGE INTO t USING a LEFT JOIN u ON a.id = u.id ON t.id = a.id WHEN MATCHED THEN UPDATE SET val = a.x * COALESCE(u.mult, 1)",
            "MERGE INTO t USING a CROSS JOIN w ON t.id = a.id WHEN MATCHED THEN UPDATE SET val = a.x + w.k",
            "MERGE INTO t USING a NATURAL JOIN u ON t.id = a.id WHEN MATCHED THEN UPDATE SET val = a.x * u.mult",
            "MERGE INTO t USING a CROSS JOIN w USING (id) WHEN MATCHED THEN UPDATE SET val = a.x + w.k",
            "MERGE INTO t USING a JOIN u USING (id) ON t.id = a.id WHEN MATCHED THEN UPDATE SET val = a.x * u.mult",
            "MERGE INTO t USING a LEFT JOIN u CROSS JOIN w ON a.id = u.id ON t.id = a.id WHEN MATCHED THEN UPDATE SET val = a.x * u.mult + w.k",
            "MERGE INTO t USING (VALUES (1, 100)) AS v(id, x) JOIN u ON v.id = u.id ON t.id = v.id WHEN MATCHED THEN UPDATE SET val = v.x * u.mult",
            "MERGE INTO t USING (VALUES (1, 100)) AS v(id, x) CROSS JOIN w ON t.id = v.id WHEN MATCHED THEN UPDATE SET val = v.x + w.k",
            "MERGE INTO t USING UNNEST([1, 2]) AS v(id) JOIN u ON v.id = u.id ON t.id = v.id WHEN MATCHED THEN UPDATE SET val = u.mult",
            "MERGE INTO t USING (SELECT id, x FROM a) AS s JOIN u ON s.id = u.id ON t.id = s.id WHEN MATCHED THEN UPDATE SET val = s.x * u.mult",
            "MERGE INTO t USING a ASOF JOIN u ON a.id >= u.id ON t.id = a.id WHEN MATCHED THEN UPDATE SET val = a.x * u.mult",
            "MERGE INTO t USING (a JOIN u ON a.id = u.id) ON t.id = a.id WHEN MATCHED THEN UPDATE SET val = a.x * u.mult",
        )
        for sql in queries:
            with self.subTest(sql=sql):
                orig = self._exec_merge(sql)
                parsed = parse_one(sql, read="duckdb", error_level=ErrorLevel.RAISE)
                rt = parsed.sql("duckdb")
                self.assertEqual(rt, sql)
                self.assertEqual(self._exec_merge(rt), orig)
                pretty = parsed.sql("duckdb", pretty=True)
                self.assertEqual(self._exec_merge(pretty), orig)

    def test_cross_dialect_scope_gen_and_negative_controls(self) -> None:
        # Cross-dialect roundtrip (Postgres, Snowflake, T-SQL CROSS APPLY, BigQuery, Databricks STREAM)
        for dialect, sql in (
            (
                "postgres",
                "MERGE INTO t USING a JOIN u ON a.id = u.id ON t.id = a.id WHEN MATCHED THEN UPDATE SET val = a.x * u.mult",
            ),
            (
                "postgres",
                "MERGE INTO t USING (VALUES (1, 100)) AS v(id, x) CROSS JOIN w ON t.id = v.id WHEN MATCHED THEN UPDATE SET val = v.x + w.k RETURNING *",
            ),
            (
                "snowflake",
                "MERGE INTO t USING a JOIN u ON a.id = u.id ON t.id = a.id WHEN MATCHED THEN UPDATE SET val = a.x * u.mult",
            ),
            (
                "tsql",
                "MERGE INTO t USING a CROSS APPLY (SELECT a.id AS k) AS u ON t.id = a.id WHEN MATCHED THEN UPDATE SET val = u.k",
            ),
            (
                "databricks",
                "MERGE INTO t USING STREAM s JOIN u ON s.id = u.id ON t.id = s.id WHEN MATCHED THEN UPDATE SET val = u.mult",
            ),
            (
                "bigquery",
                "MERGE INTO t USING a JOIN u ON a.id = u.id ON t.id = a.id WHEN MATCHED THEN UPDATE SET val = a.x * u.mult",
            ),
        ):
            with self.subTest(dialect=dialect, sql=sql):
                parsed = parse_one(sql, read=dialect, error_level=ErrorLevel.RAISE)
                self.assertEqual(parsed.sql(dialect), sql)

        # Scope traversal discovers tables in Merge.args["joins"], nested subqueries, LATERAL/APPLY, UNNEST, and VALUES
        m1 = parse_one(
            "MERGE INTO t USING (VALUES (1, 100)) AS v(id, x) JOIN (SELECT u.id, u.mult FROM u) AS s ON v.id = s.id LEFT JOIN a CROSS JOIN w ON s.id = a.id ON t.id = v.id WHEN MATCHED THEN UPDATE SET val = v.x",
            read="duckdb",
            error_level=ErrorLevel.RAISE,
        )
        sources = {name for scope in traverse_scope(m1) for name in scope.sources}
        self.assertTrue({"u", "s", "a", "w"}.issubset(sources))

        for dialect, sql in (
            (
                "tsql",
                "MERGE INTO t USING a CROSS APPLY (SELECT x.id AS k FROM x) AS u ON t.id = a.id WHEN MATCHED THEN UPDATE SET val = u.k",
            ),
            (
                "postgres",
                "MERGE INTO t USING a CROSS JOIN LATERAL (SELECT x.id FROM x) AS u ON t.id = a.id WHEN MATCHED THEN UPDATE SET val = u.id",
            ),
            (
                "duckdb",
                "MERGE INTO t USING a JOIN UNNEST(ARRAY(SELECT x.id FROM x)) AS v(id) ON a.id = v.id ON t.id = a.id WHEN MATCHED THEN UPDATE SET val = v.id",
            ),
            (
                "duckdb",
                "MERGE INTO t USING a JOIN (VALUES ((SELECT x.id FROM x))) AS v(id) ON a.id = v.id ON t.id = a.id WHEN MATCHED THEN UPDATE SET val = v.id",
            ),
        ):
            with self.subTest(scope_sql=sql):
                parsed = parse_one(sql, read=dialect, error_level=ErrorLevel.RAISE)
                found_sources = {name for scope in traverse_scope(parsed) for name in scope.sources}
                self.assertIn("x", found_sources)

        # simplify.gen() distinguishes Merge statements differing only by joins
        m2 = parse_one(
            "MERGE INTO t USING a JOIN u ON a.id = u.id ON t.id = a.id WHEN MATCHED THEN UPDATE SET val = a.x",
            read="duckdb",
        )
        m3 = parse_one(
            "MERGE INTO t USING a JOIN w ON a.id = w.k ON t.id = a.id WHEN MATCHED THEN UPDATE SET val = a.x",
            read="duckdb",
        )
        self.assertNotEqual(gen(m2), gen(m3))

        # Standard MERGE without joins does not pollute Merge.args with "joins": None
        plain = parse_one(
            "MERGE INTO t USING a ON t.id = a.id WHEN MATCHED THEN UPDATE SET val = a.x",
            read="duckdb",
        )
        self.assertNotIn("joins", plain.args)

        # Negative control: unparenthesized comma in MERGE USING is rejected (nested=True)
        with self.assertRaises(ParseError):
            parse_one(
                "MERGE INTO t USING a, u ON t.id = a.id WHEN MATCHED THEN UPDATE SET val = a.x",
                read="duckdb",
                error_level=ErrorLevel.RAISE,
            )

        # Malformed MERGE USING JOIN safe under IGNORE
        malformed = parse_one(
            "MERGE INTO t USING a JOIN",
            read="duckdb",
            error_level=ErrorLevel.IGNORE,
        )
        self.assertIsInstance(malformed, exp.Merge)
        self.assertTrue(malformed.sql("duckdb"))


if __name__ == "__main__":
    unittest.main()
