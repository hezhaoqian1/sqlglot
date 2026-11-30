import json
import sqlite3
import unittest

import duckdb

from sqlglot import ErrorLevel, parse_one


class TestAUD63ObjectAggFilterAndToJsonNull(unittest.TestCase):
    def test_object_agg_with_filter_live_duckdb_and_sqlite(self):
        dcon = duckdb.connect()
        scon = sqlite3.connect(":memory:")
        try:
            ddl = "CREATE TABLE items (id INT, grp INT, c INT, k VARCHAR, v VARCHAR, j VARCHAR)"
            dcon.execute(ddl)
            scon.execute(ddl)
            rows = [
                (1, 1, 1, "a", "1", '{"n": 1}'),
                (2, 1, 1, "b", None, None),
                (3, 1, 1, None, "3", '{"n": 3}'),
                (4, 1, 2, "c", "4", '{"n": 4}'),
                (5, 1, 2, "d", None, None),
                (6, 2, 0, "e", "5", '{"n": 5}'),
            ]
            for con in (dcon, scon):
                con.executemany("INSERT INTO items VALUES (?, ?, ?, ?, ?, ?)", rows)

            # 1) Basic FILTER (WHERE c = 1): skips NULL key/value AND respects c = 1, returns {} on empty group
            q_basic = (
                "SELECT grp, OBJECT_AGG(k, v) FILTER (WHERE c = 1) "
                "FROM items GROUP BY grp ORDER BY grp"
            )
            duck_sql = parse_one(q_basic, read="snowflake").sql(
                "duckdb", unsupported_level=ErrorLevel.RAISE
            )
            sqlite_sql = parse_one(q_basic, read="snowflake").sql(
                "sqlite", unsupported_level=ErrorLevel.RAISE
            )
            duck_rows = [(g, json.loads(o)) for g, o in dcon.execute(duck_sql).fetchall()]
            sqlite_rows = [(g, json.loads(o)) for g, o in scon.execute(sqlite_sql).fetchall()]
            expected_basic = [(1, {"a": "1"}), (2, {})]
            self.assertEqual(duck_rows, expected_basic, msg=duck_sql)
            self.assertEqual(sqlite_rows, expected_basic, msg=sqlite_sql)

            # 2) OR predicate in FILTER must be parenthesized so c = 1 with v IS NULL cannot leak
            q_or = (
                "SELECT grp, OBJECT_AGG(k, v) FILTER (WHERE c = 1 OR c = 2) "
                "FROM items GROUP BY grp ORDER BY grp"
            )
            duck_or = parse_one(q_or, read="snowflake").sql(
                "duckdb", unsupported_level=ErrorLevel.RAISE
            )
            sqlite_or = parse_one(q_or, read="snowflake").sql(
                "sqlite", unsupported_level=ErrorLevel.RAISE
            )
            expected_or = [(1, {"a": "1", "c": "4"}), (2, {})]
            self.assertEqual(
                [(g, json.loads(o)) for g, o in dcon.execute(duck_or).fetchall()],
                expected_or,
                msg=duck_or,
            )
            self.assertEqual(
                [(g, json.loads(o)) for g, o in scon.execute(sqlite_or).fetchall()],
                expected_or,
                msg=sqlite_or,
            )

            # 3) ORDER BY + FILTER (must not leak ORDER BY into FILTER and must align DuckDB keys/values)
            q_ord = (
                "SELECT OBJECT_AGG(k, v ORDER BY id DESC) FILTER (WHERE c = 1 OR c = 2) "
                "FROM items WHERE grp = 1"
            )
            duck_ord = parse_one(q_ord, read="snowflake").sql(
                "duckdb", unsupported_level=ErrorLevel.RAISE
            )
            sqlite_ord = parse_one(q_ord, read="snowflake").sql(
                "sqlite", unsupported_level=ErrorLevel.RAISE
            )
            self.assertEqual(
                json.loads(dcon.execute(duck_ord).fetchone()[0]), {"c": "4", "a": "1"}, msg=duck_ord
            )
            self.assertEqual(
                json.loads(scon.execute(sqlite_ord).fetchone()[0]),
                {"c": "4", "a": "1"},
                msg=sqlite_ord,
            )

            # 4) JSON value + FILTER in SQLite: no double-escaping AND NULL keys/values filtered out
            q_json = "SELECT OBJECT_AGG(k, PARSE_JSON(j)) FILTER (WHERE c = 1) FROM items"
            sqlite_json = parse_one(q_json, read="snowflake").sql(
                "sqlite", unsupported_level=ErrorLevel.RAISE
            )
            self.assertEqual(
                json.loads(scon.execute(sqlite_json).fetchone()[0]),
                {"a": {"n": 1}},
                msg=sqlite_json,
            )

            # 5) Windowed FILTER in SQLite executes cleanly and filters NULL keys/values
            q_win = (
                "SELECT id, OBJECT_AGG(k, v) FILTER (WHERE c = 1) OVER (PARTITION BY grp) "
                "FROM items WHERE id IN (1, 6) ORDER BY id"
            )
            sqlite_win = parse_one(q_win, read="snowflake").sql(
                "sqlite", unsupported_level=ErrorLevel.RAISE
            )
            self.assertEqual(
                [(i, json.loads(o)) for i, o in scon.execute(sqlite_win).fetchall()],
                [(1, {"a": "1"}), (6, {})],
                msg=sqlite_win,
            )
        finally:
            dcon.close()
            scon.close()

    def test_object_agg_filter_cross_dialect_postgres_redshift_and_guards(self):
        filtered = parse_one("SELECT OBJECT_AGG(k, v) FILTER (WHERE c = 1 OR c = 2) FROM t")
        self.assertEqual(
            filtered.copy().sql("postgres"),
            "SELECT COALESCE(JSON_OBJECT_AGG(k, v) FILTER(WHERE (c = 1 OR c = 2) AND NOT k IS NULL AND NOT v IS NULL), CAST('{}' AS JSON)) FROM t",
        )
        self.assertEqual(
            filtered.copy().sql("redshift"),
            "SELECT OBJECT_AGG(k, v) FILTER(WHERE c = 1 OR c = 2) FROM t",
        )
        self.assertEqual(
            filtered.copy().sql("duckdb"),
            "SELECT COALESCE(TO_JSON(MAP(ARRAY_AGG(k) FILTER(WHERE (c = 1 OR c = 2) AND NOT k IS NULL AND NOT v IS NULL), ARRAY_AGG(v) FILTER(WHERE (c = 1 OR c = 2) AND NOT k IS NULL AND NOT v IS NULL))), CAST('{}' AS JSON)) FROM t",
        )
        self.assertEqual(
            filtered.copy().sql("sqlite"),
            "SELECT JSON_GROUP_OBJECT(k, v) FILTER(WHERE (c = 1 OR c = 2) AND NOT k IS NULL AND NOT v IS NULL) FROM t",
        )

        # Windowed FILTER in Postgres must merge NOT NULL without wrapping COALESCE inside OVER(...)
        win_filtered = parse_one(
            "SELECT OBJECT_AGG(k, v) FILTER (WHERE c = 1) OVER (PARTITION BY g) FROM t"
        )
        self.assertEqual(
            win_filtered.copy().sql("postgres"),
            "SELECT JSON_OBJECT_AGG(k, v) FILTER(WHERE c = 1 AND NOT k IS NULL AND NOT v IS NULL) OVER (PARTITION BY g) FROM t",
        )
        # DuckDB keeps fallback inside OVER(...) instead of emitting invalid COALESCE(...) OVER(...)
        self.assertEqual(
            win_filtered.copy().sql("duckdb"),
            "SELECT OBJECT_AGG(k, v) FILTER(WHERE c = 1) OVER (PARTITION BY g) FROM t",
        )

        # TYPEOF(OBJECT_AGG(...) FILTER (...)) recognizes filtered OBJECT_AGG as JSON
        self.assertEqual(
            parse_one(
                "SELECT TYPEOF(OBJECT_AGG(k, v) FILTER (WHERE c = 1)) FROM t", read="snowflake"
            ).sql("postgres"),
            "SELECT JSON_TYPEOF(COALESCE(JSON_OBJECT_AGG(k, v) FILTER(WHERE c = 1 AND NOT k IS NULL AND NOT v IS NULL), CAST('{}' AS JSON))) FROM t",
        )

        # Malformed OBJECT_AGG inside FILTER falls back cleanly without dropping FILTER
        for bad_sql in (
            "SELECT OBJECT_AGG() FILTER (WHERE c = 1) FROM t",
            "SELECT OBJECT_AGG(k) FILTER (WHERE c = 1) FROM t",
        ):
            bad = parse_one(bad_sql, error_level=ErrorLevel.IGNORE)
            for target in ("duckdb", "sqlite", "postgres", "redshift"):
                with self.subTest(bad_sql=bad_sql, target=target):
                    out = bad.copy().sql(target)
                    self.assertIn("FILTER(WHERE c = 1)", out)

    def test_sqlite_to_json_null_semantics_live(self):
        dcon = duckdb.connect()
        scon = sqlite3.connect(":memory:")
        try:
            dcon.execute("CREATE TABLE vals (id INT, x VARCHAR, n INT)")
            scon.execute("CREATE TABLE vals (id INT, x VARCHAR, n INT)")
            rows = [(1, None, None), (2, "hello", 42), (3, "null", 0)]
            dcon.executemany("INSERT INTO vals VALUES (?, ?, ?)", rows)
            scon.executemany("INSERT INTO vals VALUES (?, ?, ?)", rows)

            # Snowflake TO_JSON(NULL) and NULL column values must return SQL NULL (matching DuckDB)
            for q in (
                "SELECT TO_JSON(NULL)",
                "SELECT id, TO_JSON(x), TO_JSON(n) FROM vals ORDER BY id",
                "SELECT TO_JSON(PARSE_JSON('null'))",
                "SELECT TO_JSON(PARSE_JSON(NULL))",
            ):
                with self.subTest(q=q):
                    duck_sql = parse_one(q, read="snowflake").sql(
                        "duckdb", unsupported_level=ErrorLevel.RAISE
                    )
                    sqlite_sql = parse_one(q, read="snowflake").sql(
                        "sqlite", unsupported_level=ErrorLevel.RAISE
                    )
                    self.assertEqual(
                        scon.execute(sqlite_sql).fetchall(),
                        dcon.execute(duck_sql).fetchall(),
                        msg=f"sqlite={sqlite_sql} vs duckdb={duck_sql}",
                    )

            # Predicate argument in TO_JSON must be parenthesized before IS NULL
            pred_sql = parse_one(
                "SELECT TO_JSON(n = 42) FROM vals ORDER BY id", read="snowflake"
            ).sql("sqlite", unsupported_level=ErrorLevel.RAISE)
            self.assertEqual(
                scon.execute(pred_sql).fetchall(), [(None,), ("1",), ("0",)], msg=pred_sql
            )

            # BigQuery TO_JSON(NULL) (to_json=True) returns JSON 'null' (not SQL NULL)
            bq_null = parse_one("SELECT TO_JSON(NULL)", read="bigquery").sql(
                "sqlite", unsupported_level=ErrorLevel.RAISE
            )
            self.assertEqual(scon.execute(bq_null).fetchall(), [("null",)], msg=bq_null)

            # copy=False idempotency
            for sql, src in (
                ("SELECT OBJECT_AGG(k, v) FILTER (WHERE c = 1) FROM t", "snowflake"),
                ("SELECT TO_JSON(x) FROM vals", "snowflake"),
            ):
                for target in ("duckdb", "sqlite", "postgres", "redshift"):
                    with self.subTest(sql=sql, target=target):
                        tree = parse_one(sql, read=src)
                        before = repr(tree)
                        first = tree.sql(target, copy=False)
                        second = tree.sql(target, copy=False)
                        self.assertEqual(first, second)
                        self.assertEqual(repr(tree), before)
        finally:
            dcon.close()
            scon.close()


if __name__ == "__main__":
    unittest.main()
