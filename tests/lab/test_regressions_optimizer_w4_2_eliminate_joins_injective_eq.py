import sqlite3
import unittest

import duckdb

import sqlglot
from sqlglot import exp
from sqlglot.optimizer import optimize
from sqlglot.optimizer.eliminate_joins import eliminate_joins


class TestRegressionsOptimizerW42EliminateJoinsInjectiveEq(unittest.TestCase):
    def test_duckdb_collate_and_lossy_cross_type_left_joins_not_eliminated(self):
        con = duckdb.connect()
        try:
            con.execute(
                "CREATE TABLE x_str (id INT, s VARCHAR); INSERT INTO x_str VALUES (1, 'a');"
            )
            con.execute("CREATE TABLE y_str (s VARCHAR); INSERT INTO y_str VALUES ('a'), ('A');")
            con.execute("CREATE TABLE x_int (id INT, k INT); INSERT INTO x_int VALUES (1, 1);")
            con.execute(
                "CREATE TABLE y_vchar (s VARCHAR); INSERT INTO y_vchar VALUES ('1'), ('01');"
            )
            con.execute(
                "CREATE TABLE x_dbl (id INT, d DOUBLE); INSERT INTO x_dbl VALUES (1, 9007199254740992.0);"
            )
            con.execute(
                "CREATE TABLE x_dbl_neg (id INT, d DOUBLE); INSERT INTO x_dbl_neg VALUES (1, -9007199254740992.0);"
            )
            con.execute(
                "CREATE TABLE y_big (b BIGINT); INSERT INTO y_big VALUES (9007199254740992), (9007199254740993);"
            )
            con.execute(
                "CREATE TABLE x_flt (id INT, f FLOAT); INSERT INTO x_flt VALUES (1, 16777216.0);"
            )
            con.execute(
                "CREATE TABLE y_int2 (i INT); INSERT INTO y_int2 VALUES (16777216), (16777217);"
            )
            con.execute(
                "CREATE TABLE x_dt (id INT, d DATE); INSERT INTO x_dt VALUES (1, DATE '2024-01-01');"
            )
            con.execute(
                "CREATE TABLE y_dtstr (s VARCHAR); INSERT INTO y_dtstr VALUES ('2024-01-01'), ('2024-01-01 00:00:00');"
            )
            con.execute(
                "CREATE TABLE x_dec (id INT, d DECIMAL(10, 2)); INSERT INTO x_dec VALUES (1, 1.00);"
            )
            con.execute(
                "CREATE TABLE y_decstr (s VARCHAR); INSERT INTO y_decstr VALUES ('1.0'), ('1.00');"
            )
            con.execute(
                "CREATE TABLE x_bool (id INT, b BOOLEAN); INSERT INTO x_bool VALUES (1, TRUE);"
            )
            con.execute(
                "CREATE TABLE y_bstr (s VARCHAR); INSERT INTO y_bstr VALUES ('true'), ('TRUE');"
            )
            con.execute(
                "CREATE TABLE x_huge (id INT, d DOUBLE); INSERT INTO x_huge VALUES (1, 1e20);"
            )
            con.execute(
                "CREATE TABLE y_huge (h HUGEINT); INSERT INTO y_huge VALUES (100000000000000000000), (100000000000000000001);"
            )
            con.execute(
                "CREATE TABLE x_dec38 (id INT, d DOUBLE); INSERT INTO x_dec38 VALUES (1, 1e20);"
            )
            con.execute(
                "CREATE TABLE y_dec38 (v DECIMAL(38, 0)); INSERT INTO y_dec38 VALUES (100000000000000000000), (100000000000000000001);"
            )
            con.execute(
                "CREATE TABLE x_fd (id INT, f FLOAT); INSERT INTO x_fd VALUES (1, 16777216.0);"
            )
            con.execute(
                "CREATE TABLE y_fd (d DECIMAL(10, 0)); INSERT INTO y_fd VALUES (16777216), (16777217);"
            )
            con.execute(
                "CREATE TABLE x_arr (id INT, a DOUBLE[]); INSERT INTO x_arr VALUES (1, [9007199254740992.0]);"
            )
            con.execute(
                "CREATE TABLE y_arr (a BIGINT[]); INSERT INTO y_arr VALUES ([9007199254740992]), ([9007199254740993]);"
            )
            con.execute(
                "CREATE TABLE x_struct (id INT, s STRUCT(k DOUBLE)); INSERT INTO x_struct VALUES (1, {'k': 9007199254740992.0});"
            )
            con.execute(
                "CREATE TABLE y_struct (s STRUCT(k BIGINT)); INSERT INTO y_struct VALUES ({'k': 9007199254740992}), ({'k': 9007199254740993});"
            )

            schema = {
                "x_str": {"id": "INT", "s": "VARCHAR"},
                "y_str": {"s": "VARCHAR"},
                "x_int": {"id": "INT", "k": "INT"},
                "y_vchar": {"s": "VARCHAR"},
                "x_dbl": {"id": "INT", "d": "DOUBLE"},
                "x_dbl_neg": {"id": "INT", "d": "DOUBLE"},
                "y_big": {"b": "BIGINT"},
                "x_flt": {"id": "INT", "f": "FLOAT"},
                "y_int2": {"i": "INT"},
                "x_dt": {"id": "INT", "d": "DATE"},
                "y_dtstr": {"s": "VARCHAR"},
                "x_dec": {"id": "INT", "d": "DECIMAL(10, 2)"},
                "y_decstr": {"s": "VARCHAR"},
                "x_bool": {"id": "INT", "b": "BOOLEAN"},
                "y_bstr": {"s": "VARCHAR"},
                "x_huge": {"id": "INT", "d": "DOUBLE"},
                "y_huge": {"h": "HUGEINT"},
                "x_dec38": {"id": "INT", "d": "DOUBLE"},
                "y_dec38": {"v": "DECIMAL(38, 0)"},
                "x_fd": {"id": "INT", "f": "FLOAT"},
                "y_fd": {"d": "DECIMAL(10, 0)"},
                "x_arr": {"id": "INT", "a": "DOUBLE[]"},
                "y_arr": {"a": "BIGINT[]"},
                "x_struct": {"id": "INT", "s": "STRUCT(k DOUBLE)"},
                "y_struct": {"s": "STRUCT(k BIGINT)"},
            }

            cases = [
                (
                    "COLLATE NOCASE direct",
                    "SELECT x_str.id FROM x_str LEFT JOIN (SELECT DISTINCT s FROM y_str) AS y ON (x_str.s COLLATE NOCASE) = y.s",
                ),
                (
                    "COLLATE NOCASE nested COALESCE",
                    "SELECT x_str.id FROM x_str LEFT JOIN (SELECT DISTINCT s FROM y_str) AS y ON COALESCE(x_str.s COLLATE NOCASE, 'z') = y.s",
                ),
                (
                    "COLLATE NOCASE from unmerged CTE",
                    "WITH x AS (SELECT id, s COLLATE NOCASE AS s FROM x_str LIMIT 10) SELECT x.id FROM x LEFT JOIN (SELECT DISTINCT s FROM y_str) AS y ON x.s = y.s",
                ),
                (
                    "INT = VARCHAR",
                    "SELECT x_int.id FROM x_int LEFT JOIN (SELECT DISTINCT s FROM y_vchar) AS y ON x_int.k = y.s",
                ),
                (
                    "CTE alias list INT = VARCHAR",
                    "WITH c(a) AS (SELECT DISTINCT s FROM y_vchar) SELECT x_int.id FROM x_int LEFT JOIN c ON x_int.k = c.a",
                ),
                (
                    "Derived alias list INT = VARCHAR",
                    "SELECT x_int.id FROM x_int LEFT JOIN (SELECT DISTINCT s FROM y_vchar) AS y(a) ON x_int.k = y.a",
                ),
                (
                    "DOUBLE = BIGINT",
                    "SELECT x_dbl.id FROM x_dbl LEFT JOIN (SELECT DISTINCT b FROM y_big) AS y ON x_dbl.d = y.b",
                ),
                (
                    "FLOAT = INT",
                    "SELECT x_flt.id FROM x_flt LEFT JOIN (SELECT DISTINCT i FROM y_int2) AS y ON x_flt.f = y.i",
                ),
                (
                    "DATE = VARCHAR",
                    "SELECT x_dt.id FROM x_dt LEFT JOIN (SELECT DISTINCT s FROM y_dtstr) AS y ON x_dt.d = y.s",
                ),
                (
                    "DECIMAL = VARCHAR",
                    "SELECT x_dec.id FROM x_dec LEFT JOIN (SELECT DISTINCT s FROM y_decstr) AS y ON x_dec.d = y.s",
                ),
                (
                    "BOOLEAN = VARCHAR",
                    "SELECT x_bool.id FROM x_bool LEFT JOIN (SELECT DISTINCT s FROM y_bstr) AS y ON x_bool.b = y.s",
                ),
                (
                    "DOUBLE = HUGEINT",
                    "SELECT x_huge.id FROM x_huge LEFT JOIN (SELECT DISTINCT h FROM y_huge) AS y ON x_huge.d = y.h",
                ),
                (
                    "DOUBLE = DECIMAL(38, 0)",
                    "SELECT x_dec38.id FROM x_dec38 LEFT JOIN (SELECT DISTINCT v FROM y_dec38) AS y ON x_dec38.d = y.v",
                ),
                (
                    "FLOAT = DECIMAL(10, 0)",
                    "SELECT x_fd.id FROM x_fd LEFT JOIN (SELECT DISTINCT d FROM y_fd) AS y ON x_fd.f = y.d",
                ),
                (
                    "ARRAY<DOUBLE> = ARRAY<BIGINT>",
                    "SELECT x_arr.id FROM x_arr LEFT JOIN (SELECT DISTINCT a FROM y_arr) AS y ON x_arr.a = y.a",
                ),
                (
                    "STRUCT<DOUBLE> = STRUCT<BIGINT>",
                    "SELECT x_struct.id FROM x_struct LEFT JOIN (SELECT DISTINCT s FROM y_struct) AS y ON x_struct.s = y.s",
                ),
                (
                    "Mixed-type UNION INT vs VARCHAR",
                    "SELECT x_int.id FROM x_int LEFT JOIN (SELECT 1 AS s UNION SELECT '01' AS s) AS y ON x_int.k = y.s",
                ),
                (
                    "Compound AND predicate on INT = VARCHAR",
                    "SELECT x_int.id FROM x_int LEFT JOIN (SELECT DISTINCT s FROM y_vchar) AS y ON x_int.k = y.s AND x_int.id = 1",
                ),
                (
                    "Compound IS NOT NULL predicate on INT = VARCHAR",
                    "SELECT x_int.id FROM x_int LEFT JOIN (SELECT DISTINCT s FROM y_vchar) AS y ON x_int.k = y.s AND y.s IS NOT NULL",
                ),
                (
                    "DNF OR predicate on INT = VARCHAR",
                    "SELECT x_int.id FROM x_int LEFT JOIN (SELECT DISTINCT s FROM y_vchar) AS y ON (x_int.k = y.s AND x_int.id = 1) OR (x_int.k = y.s AND x_int.id = 2)",
                ),
                (
                    "Compound AND predicate on STRUCT<DOUBLE> = STRUCT<BIGINT>",
                    "SELECT x_struct.id FROM x_struct LEFT JOIN (SELECT DISTINCT s FROM y_struct) AS y ON x_struct.s = y.s AND x_struct.id = 1",
                ),
                (
                    "COLLATE propagated through UNION",
                    "WITH c1 AS (SELECT id, s COLLATE NOCASE AS s FROM x_str LIMIT 10), c2 AS (SELECT id, s FROM c1 UNION SELECT id, s FROM x_str) SELECT c2.id FROM c2 LEFT JOIN (SELECT DISTINCT s FROM y_str) AS y ON c2.s = y.s",
                ),
                (
                    "COLLATE propagated through UNION BY NAME",
                    "WITH c1 AS (SELECT id, s COLLATE NOCASE AS s FROM x_str LIMIT 10), c2 AS (SELECT id, s FROM x_str UNION BY NAME SELECT s, id FROM c1) SELECT c2.id FROM c2 LEFT JOIN (SELECT DISTINCT s FROM y_str) AS y ON c2.s = y.s",
                ),
                (
                    "COLLATE inside CASE in CTE",
                    "WITH c1 AS (SELECT id, CASE WHEN id = 1 THEN s COLLATE NOCASE ELSE s END AS s FROM x_str LIMIT 10) SELECT c1.id FROM c1 LEFT JOIN (SELECT DISTINCT s FROM y_str) AS y ON c1.s = y.s",
                ),
                (
                    "CTE table-ref column alias list COLLATE (FROM)",
                    "WITH x AS (SELECT id, s COLLATE NOCASE AS s FROM x_str LIMIT 10) SELECT x2.id FROM x AS x2(id, s2) LEFT JOIN (SELECT DISTINCT s FROM y_str) AS y ON x2.s2 = y.s",
                ),
                (
                    "CTE table-ref column alias list COLLATE (JOIN)",
                    "WITH x AS (SELECT id, s COLLATE NOCASE AS s FROM x_str LIMIT 10) SELECT x_int.id FROM x_int JOIN x AS x2(id, s2) ON x_int.id = x2.id LEFT JOIN (SELECT DISTINCT s FROM y_str) AS y ON x2.s2 = y.s",
                ),
                (
                    "CTE table-ref column alias list INT = VARCHAR",
                    "WITH x AS (SELECT id, k FROM x_int LIMIT 10) SELECT x2.id FROM x AS x2(id, k2) LEFT JOIN (SELECT DISTINCT s FROM y_vchar) AS y ON x2.k2 = y.s",
                ),
                (
                    "Chained CTE table-ref alias list DOUBLE = BIGINT",
                    "WITH c1 AS (SELECT id, d FROM x_dbl LIMIT 10), c2 AS (SELECT id, d FROM c1 LIMIT 10) SELECT x2.id FROM c2 AS x2(id, d2) LEFT JOIN (SELECT DISTINCT b FROM y_big) AS y ON x2.d2 = y.b",
                ),
                (
                    "CASE wrapping CTE table-ref alias DOUBLE = BIGINT",
                    "WITH x AS (SELECT id, d FROM x_dbl LIMIT 10) SELECT x2.id FROM x AS x2(id, d2) LEFT JOIN (SELECT DISTINCT b FROM y_big) AS y ON (CASE WHEN TRUE THEN x2.d2 END) = y.b",
                ),
                (
                    "COALESCE wrapping CTE table-ref alias DOUBLE = BIGINT",
                    "WITH x AS (SELECT id, d FROM x_dbl LIMIT 10) SELECT x2.id FROM x AS x2(id, d2) LEFT JOIN (SELECT DISTINCT b FROM y_big) AS y ON COALESCE(x2.d2, NULL) = y.b",
                ),
                (
                    "Negation over CTE table-ref alias DOUBLE = BIGINT",
                    "WITH x AS (SELECT id, d FROM x_dbl_neg LIMIT 10) SELECT x2.id FROM x AS x2(id, d2) LEFT JOIN (SELECT DISTINCT b FROM y_big) AS y ON (-x2.d2) = y.b",
                ),
                (
                    "Arithmetic over CTE table-ref alias DOUBLE = BIGINT",
                    "WITH x AS (SELECT id, d FROM x_dbl LIMIT 10) SELECT x2.id FROM x AS x2(id, d2) LEFT JOIN (SELECT DISTINCT b FROM y_big) AS y ON (x2.d2 + 0) = y.b",
                ),
                (
                    "Array literal over CTE table-ref alias DOUBLE[] = BIGINT[]",
                    "WITH x AS (SELECT id, d FROM x_dbl LIMIT 10) SELECT x2.id FROM x AS x2(id, d2) LEFT JOIN (SELECT DISTINCT a FROM y_arr) AS y ON [x2.d2] = y.a",
                ),
                (
                    "Struct literal over CTE table-ref alias STRUCT(k DOUBLE) = STRUCT(k BIGINT)",
                    "WITH x AS (SELECT id, d FROM x_dbl LIMIT 10) SELECT x2.id FROM x AS x2(id, d2) LEFT JOIN (SELECT DISTINCT s FROM y_struct) AS y ON {'k': x2.d2} = y.s",
                ),
                (
                    "Join-side CTE table-ref alias list INT = VARCHAR",
                    "WITH c AS (SELECT s FROM y_vchar LIMIT 10) SELECT x_int.id FROM x_int LEFT JOIN (SELECT DISTINCT c2.a FROM c AS c2(a)) AS y ON x_int.k = y.a",
                ),
                (
                    "Chained CTE wrapping mixed-type UNION",
                    "WITH u AS (SELECT 1 AS s UNION SELECT '01' AS s), y AS (SELECT DISTINCT s FROM u) SELECT x_int.id FROM x_int LEFT JOIN y ON x_int.k = y.s",
                ),
                (
                    "Derived table wrapping mixed-type UNION",
                    "SELECT x_int.id FROM x_int LEFT JOIN (SELECT DISTINCT s FROM (SELECT 1 AS s UNION SELECT '01' AS s) AS u) AS y ON x_int.k = y.s",
                ),
                (
                    "GROUP BY wrapping mixed-type UNION ALL",
                    "SELECT x_int.id FROM x_int LEFT JOIN (SELECT s FROM (SELECT 1 AS s UNION ALL SELECT '01' AS s) AS u GROUP BY s) AS y ON x_int.k = y.s",
                ),
                (
                    "Chained CTE wrapping mixed-type UNION BY NAME",
                    "WITH u AS (SELECT 1 AS s UNION BY NAME SELECT '01' AS s), y AS (SELECT DISTINCT s FROM u) SELECT x_int.id FROM x_int LEFT JOIN y ON x_int.k = y.s",
                ),
                (
                    "Chained CTE wrapping table-column mixed-type UNION ALL",
                    "WITH u AS (SELECT k AS s FROM x_int UNION ALL SELECT s FROM y_vchar), y AS (SELECT DISTINCT s FROM u) SELECT x_int.id FROM x_int LEFT JOIN y ON x_int.k = y.s",
                ),
            ]

            for label, sql in cases:
                with self.subTest(label=label):
                    orig = con.execute(sql).fetchall()
                    self.assertEqual(orig, [(1,), (1,)])
                    opt_sql = optimize(sql, schema=schema, dialect="duckdb").sql("duckdb")
                    after = con.execute(opt_sql).fetchall()
                    self.assertEqual(after, orig, f"{label}: {opt_sql}")

            # Multi-row UNION ALL COLLATE (4 rows -> must not drop to 2)
            for label, sql in [
                (
                    "COLLATE propagated through UNION ALL both branches",
                    "WITH c1 AS (SELECT id, s COLLATE NOCASE AS s FROM x_str LIMIT 10), c2 AS (SELECT id, s FROM c1 UNION ALL SELECT id, s FROM c1) SELECT c2.id FROM c2 LEFT JOIN (SELECT DISTINCT s FROM y_str) AS y ON c2.s = y.s",
                ),
                (
                    "COLLATE propagated through UNION ALL second branch",
                    "WITH c1 AS (SELECT id, s COLLATE NOCASE AS s FROM x_str LIMIT 10), c2 AS (SELECT id, s FROM x_str UNION ALL SELECT id, s FROM c1) SELECT c2.id FROM c2 LEFT JOIN (SELECT DISTINCT s FROM y_str) AS y ON c2.s = y.s",
                ),
            ]:
                with self.subTest(label=label):
                    orig = con.execute(sql).fetchall()
                    self.assertEqual(len(orig), 4)
                    opt_sql = optimize(sql, schema=schema, dialect="duckdb").sql("duckdb")
                    after = con.execute(opt_sql).fetchall()
                    self.assertEqual(after, orig, f"{label}: {opt_sql}")

            # Unparameterized ARRAY / STRUCT / MAP container schemas must not be assumed injective
            unparam_schema = {
                "x_arr": {"id": "INT", "a": "ARRAY"},
                "y_arr": {"a": "ARRAY"},
                "x_struct": {"id": "INT", "s": "STRUCT"},
                "y_struct": {"s": "STRUCT"},
            }
            for label, sql in [
                (
                    "Unparameterized ARRAY schema",
                    "SELECT x_arr.id FROM x_arr LEFT JOIN (SELECT DISTINCT a FROM y_arr) AS y ON x_arr.a = y.a",
                ),
                (
                    "Unparameterized STRUCT schema",
                    "SELECT x_struct.id FROM x_struct LEFT JOIN (SELECT DISTINCT s FROM y_struct) AS y ON x_struct.s = y.s",
                ),
            ]:
                with self.subTest(label=label):
                    orig = con.execute(sql).fetchall()
                    self.assertEqual(orig, [(1,), (1,)])
                    opt_sql = optimize(sql, schema=unparam_schema, dialect="duckdb").sql("duckdb")
                    after = con.execute(opt_sql).fetchall()
                    self.assertEqual(after, orig, f"{label}: {opt_sql}")

            # Schema-free optimize() with pre-typed compound ON predicates
            for no_schema_sql in (
                "SELECT x_int.id FROM x_int LEFT JOIN (SELECT DISTINCT t.s FROM (VALUES ('1'), ('01')) AS t(s)) AS y ON CAST(x_int.k AS INT) = y.s AND x_int.id = 1",
                "WITH x AS (SELECT x_int.id, CAST(x_int.k AS INT) AS k FROM x_int LIMIT 10) SELECT x.id FROM x LEFT JOIN (SELECT DISTINCT t.s FROM (VALUES ('1'), ('01')) AS t(s)) AS y ON (x.k + 0) = y.s AND x.id = 1",
            ):
                with self.subTest(no_schema_sql=no_schema_sql):
                    orig = con.execute(no_schema_sql).fetchall()
                    self.assertEqual(orig, [(1,), (1,)])
                    opt_sql = optimize(no_schema_sql, dialect="duckdb").sql("duckdb")
                    self.assertEqual(con.execute(opt_sql).fetchall(), orig, opt_sql)
        finally:
            con.close()

    def test_sqlite_collate_and_cross_type_left_joins_not_eliminated(self):
        con = sqlite3.connect(":memory:")
        try:
            con.executescript(
                """
                CREATE TABLE x_str (id INT, s TEXT); INSERT INTO x_str VALUES (1, 'a');
                CREATE TABLE y_str (s TEXT); INSERT INTO y_str VALUES ('a'), ('A');
                CREATE TABLE x_int (id INT, k INT); INSERT INTO x_int VALUES (1, 1);
                CREATE TABLE y_txt (s TEXT); INSERT INTO y_txt VALUES ('1'), ('01');
                """
            )
            schema = {
                "x_str": {"id": "INT", "s": "TEXT"},
                "y_str": {"s": "TEXT"},
                "x_int": {"id": "INT", "k": "INT"},
                "y_txt": {"s": "TEXT"},
            }
            cases = [
                (
                    "SQLite COLLATE NOCASE",
                    "SELECT x_str.id FROM x_str LEFT JOIN (SELECT DISTINCT s FROM y_str) AS y ON (x_str.s COLLATE NOCASE) = y.s",
                ),
                (
                    "SQLite COLLATE from unmerged CTE",
                    "WITH x AS (SELECT id, s COLLATE NOCASE AS s FROM x_str LIMIT 10) SELECT x.id FROM x LEFT JOIN (SELECT DISTINCT s FROM y_str) AS y ON x.s = y.s",
                ),
                (
                    "SQLite INT = TEXT",
                    "SELECT x_int.id FROM x_int LEFT JOIN (SELECT DISTINCT s FROM y_txt) AS y ON x_int.k = y.s",
                ),
                (
                    "SQLite mixed-type UNION",
                    "SELECT x_int.id FROM x_int LEFT JOIN (SELECT 1 AS s UNION SELECT '01' AS s) AS y ON x_int.k = y.s",
                ),
                (
                    "SQLite compound AND predicate on INT = TEXT",
                    "SELECT x_int.id FROM x_int LEFT JOIN (SELECT DISTINCT s FROM y_txt) AS y ON x_int.k = y.s AND x_int.id = 1",
                ),
                (
                    "SQLite chained CTE wrapping mixed-type UNION",
                    "WITH u AS (SELECT 1 AS s UNION SELECT '01' AS s), y AS (SELECT DISTINCT s FROM u) SELECT x_int.id FROM x_int LEFT JOIN y ON x_int.k = y.s",
                ),
            ]
            for label, sql in cases:
                with self.subTest(label=label):
                    orig = con.execute(sql).fetchall()
                    self.assertEqual(orig, [(1,), (1,)])
                    opt_sql = optimize(sql, schema=schema, dialect="sqlite").sql("sqlite")
                    after = con.execute(opt_sql).fetchall()
                    self.assertEqual(after, orig, f"{label}: {opt_sql}")

            union_all_collate = "WITH c1 AS (SELECT id, s COLLATE NOCASE AS s FROM x_str LIMIT 10), c2 AS (SELECT id, s FROM c1 UNION ALL SELECT id, s FROM c1) SELECT c2.id FROM c2 LEFT JOIN (SELECT DISTINCT s FROM y_str) AS y ON c2.s = y.s"
            orig = con.execute(union_all_collate).fetchall()
            self.assertEqual(len(orig), 4)
            opt_sql = optimize(union_all_collate, schema=schema, dialect="sqlite").sql("sqlite")
            self.assertEqual(con.execute(opt_sql).fetchall(), orig, opt_sql)
        finally:
            con.close()

    def test_standalone_eliminate_joins_without_schema_blocks_literal_and_cast_mismatches(self):
        cases = [
            "SELECT x.id FROM x LEFT JOIN (SELECT DISTINCT t.s FROM (VALUES ('1'), ('01')) AS t(s)) AS y ON 1 = y.s",
            "SELECT x.id FROM x LEFT JOIN (SELECT DISTINCT CAST(y.s AS VARCHAR) AS s FROM y) AS y ON CAST(x.k AS INT) = y.s",
            "SELECT x.id FROM x LEFT JOIN (SELECT DISTINCT y.s FROM y) AS y ON (x.s COLLATE NOCASE) = y.s",
            "WITH c1 AS (SELECT x_str.id, x_str.s COLLATE NOCASE AS s FROM x_str LIMIT 10), c2 AS (SELECT * FROM c1 UNION ALL SELECT * FROM x_str) SELECT c2.id FROM c2 LEFT JOIN (SELECT DISTINCT y_str.s FROM y_str) AS y ON c2.s = y.s",
            "WITH c1 AS (SELECT x_str.id, x_str.s COLLATE NOCASE AS s2 FROM x_str LIMIT 10), c2 AS (SELECT x_str.id, x_str.s FROM x_str UNION ALL SELECT * FROM c1) SELECT c2.id FROM c2 LEFT JOIN (SELECT DISTINCT y_str.s FROM y_str) AS y ON c2.s = y.s",
        ]
        for sql in cases:
            with self.subTest(sql=sql):
                out = eliminate_joins(sqlglot.parse_one(sql, read="duckdb"))
                self.assertTrue(out.args.get("joins"), out.sql("duckdb"))

    def test_safe_injective_left_joins_are_still_eliminated(self):
        schema = {
            "x": {
                "id": "INT",
                "k_int": "INT",
                "k_flt": "FLOAT",
                "k_str": "VARCHAR",
                "k_arr": "INT[]",
            },
            "y": {
                "k_int": "INT",
                "k_big": "BIGINT",
                "k_dbl": "DOUBLE",
                "k_txt": "TEXT",
                "k_arr": "BIGINT[]",
            },
        }
        cases = [
            "SELECT x.id FROM x LEFT JOIN (SELECT DISTINCT k_int FROM y) AS y ON x.k_int = y.k_int",
            "SELECT x.id FROM x LEFT JOIN (SELECT DISTINCT k_big FROM y) AS y ON x.k_int = y.k_big",
            "SELECT x.id FROM x LEFT JOIN (SELECT DISTINCT k_dbl FROM y) AS y ON x.k_flt = y.k_dbl",
            "SELECT x.id FROM x LEFT JOIN (SELECT DISTINCT k_txt FROM y) AS y ON x.k_str = y.k_txt",
            "SELECT x.id FROM x LEFT JOIN (SELECT DISTINCT k_arr FROM y) AS y ON x.k_arr = y.k_arr",
            "SELECT x.id FROM x LEFT JOIN (SELECT 1 AS s UNION SELECT 2 AS s) AS y ON x.k_int = y.s",
            "SELECT x.id FROM x LEFT JOIN (SELECT DISTINCT k_txt FROM y) AS y ON (x.k_str COLLATE NOCASE) = y.k_txt AND x.k_str = y.k_txt",
        ]
        for sql in cases:
            with self.subTest(sql=sql):
                opt = optimize(sql, schema=schema, dialect="duckdb")
                self.assertFalse(list(opt.find_all(exp.Join)), opt.sql("duckdb"))


if __name__ == "__main__":
    unittest.main()
