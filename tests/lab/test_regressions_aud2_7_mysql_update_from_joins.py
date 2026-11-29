import unittest

import duckdb

import sqlglot
from sqlglot import exp


class TestAud27MySQLUpdateFromJoins(unittest.TestCase):
    def test_mysql_and_singlestore_preserve_comma_before_tighter_joins(self) -> None:
        cases = [
            (
                "UPDATE t SET x = u.v FROM s RIGHT JOIN u ON s.id = u.id WHERE t.id = u.id",
                "UPDATE t, s RIGHT JOIN u ON s.id = u.id SET t.x = u.v WHERE t.id = u.id",
            ),
            (
                "UPDATE t SET x = u.v FROM s FULL JOIN u ON s.id = u.id WHERE t.id = u.id",
                "UPDATE t, s FULL JOIN u ON s.id = u.id SET t.x = u.v WHERE t.id = u.id",
            ),
            (
                "UPDATE t SET x = u.v FROM s NATURAL JOIN u WHERE t.id = u.id",
                "UPDATE t, s NATURAL JOIN u SET t.x = u.v WHERE t.id = u.id",
            ),
            (
                "UPDATE t SET x = u.v FROM s JOIN u USING (id) WHERE t.id = u.id",
                "UPDATE t, s JOIN u USING (id) SET t.x = u.v WHERE t.id = u.id",
            ),
            (
                "UPDATE t SET x = u.v FROM s JOIN u ON id = u.id WHERE t.id = u.id",
                "UPDATE t, s JOIN u ON id = u.id SET t.x = u.v WHERE t.id = u.id",
            ),
            (
                "UPDATE t SET x = w.v FROM s LEFT JOIN u ON s.id = u.id RIGHT JOIN w ON u.id = w.id",
                "UPDATE t, s LEFT JOIN u ON s.id = u.id RIGHT JOIN w ON u.id = w.id SET t.x = w.v",
            ),
            (
                "UPDATE t SET x = u.v FROM a, s RIGHT JOIN u ON s.id = u.id WHERE t.id = u.id",
                "UPDATE t JOIN a ON TRUE, s RIGHT JOIN u ON s.id = u.id SET t.x = u.v WHERE t.id = u.id",
            ),
            (
                "UPDATE t SET x = u.v FROM a, s NATURAL JOIN u WHERE t.id = u.id",
                "UPDATE t JOIN a ON TRUE, s NATURAL JOIN u SET t.x = u.v WHERE t.id = u.id",
            ),
            (
                "UPDATE t SET x = u.v FROM (VALUES (1)) AS s(id) RIGHT JOIN u ON s.id = u.id WHERE t.id = u.id",
                "UPDATE t, (SELECT 1 AS id) AS s RIGHT JOIN u ON s.id = u.id SET t.x = u.v WHERE t.id = u.id",
            ),
            # Unqualified correlated LATERAL / UDTF preserves comma join
            (
                "UPDATE t SET x = u.v FROM s JOIN LATERAL (SELECT id + 100 AS v) AS u ON TRUE WHERE t.id = s.id",
                "UPDATE t, s JOIN LATERAL (SELECT id + 100 AS v) AS u ON TRUE SET t.x = u.v WHERE t.id = s.id",
            ),
            (
                "UPDATE t SET x = u.v FROM s JOIN UNNEST(arr) AS u(v) ON TRUE WHERE t.id = s.id",
                "UPDATE t, s JOIN UNNEST(arr) AS u(v) ON TRUE SET t.x = u.v WHERE t.id = s.id",
            ),
            # Positive control: qualified INNER/LEFT/LATERAL and non-lateral subquery stay JOIN ... ON TRUE
            (
                "UPDATE t SET x = u.v FROM s JOIN LATERAL (SELECT s.id + 100 AS v) AS u ON TRUE WHERE t.id = s.id",
                "UPDATE t JOIN s ON TRUE JOIN LATERAL (SELECT s.id + 100 AS v) AS u ON TRUE SET t.x = u.v WHERE t.id = s.id",
            ),
            (
                "UPDATE t SET x = u.v FROM s JOIN (SELECT id FROM w) AS u ON s.id = u.id WHERE t.id = s.id",
                "UPDATE t JOIN s ON TRUE JOIN (SELECT id FROM w) AS u ON s.id = u.id SET t.x = u.v WHERE t.id = s.id",
            ),
            (
                "UPDATE t SET x = u.v FROM s JOIN u ON s.id = u.id WHERE t.id = u.id",
                "UPDATE t JOIN s ON TRUE JOIN u ON s.id = u.id SET t.x = u.v WHERE t.id = u.id",
            ),
            (
                "UPDATE t SET x = u.v FROM s LEFT JOIN u ON s.id = u.id WHERE t.id = u.id",
                "UPDATE t JOIN s ON TRUE LEFT JOIN u ON s.id = u.id SET t.x = u.v WHERE t.id = u.id",
            ),
        ]

        for src_sql, expected in cases:
            for target in ("mysql", "singlestore"):
                with self.subTest(target=target, src_sql=src_sql):
                    out = sqlglot.transpile(src_sql, read="postgres", write=target)[0]
                    self.assertEqual(out, expected)
                    # Output must also round-trip cleanly in target dialect
                    self.assertEqual(sqlglot.parse_one(out, read=target).sql(target), expected)

        # T-SQL CROSS APPLY / OUTER APPLY transpiled to MySQL must not emit `JOIN INNER/LEFT JOIN LATERAL`
        # and must not break tighter-follower lookahead for a following RIGHT JOIN or unqualified column.
        tsql_cases = [
            (
                "UPDATE t SET x = w.v FROM s CROSS APPLY (SELECT s.id AS v) AS u RIGHT JOIN w ON u.v = w.id WHERE t.id = w.id",
                "UPDATE t, s INNER JOIN LATERAL (SELECT s.id AS v) AS u RIGHT JOIN w ON u.v = w.id SET t.x = w.v WHERE t.id = w.id",
            ),
            (
                "UPDATE t SET x = u.v FROM s CROSS APPLY (SELECT s.id + 100 AS v) AS u WHERE t.id = s.id",
                "UPDATE t JOIN s ON TRUE INNER JOIN LATERAL (SELECT s.id + 100 AS v) AS u SET t.x = u.v WHERE t.id = s.id",
            ),
            (
                "UPDATE t SET x = u.v FROM s OUTER APPLY (SELECT id + 100 AS v) AS u WHERE t.id = s.id",
                "UPDATE t, s LEFT JOIN LATERAL (SELECT id + 100 AS v) AS u SET t.x = u.v WHERE t.id = s.id",
            ),
        ]
        for src_sql, expected in tsql_cases:
            with self.subTest(src_sql=src_sql):
                out = sqlglot.transpile(src_sql, read="tsql", write="mysql")[0]
                self.assertEqual(out, expected)

    def test_update_from_joins_does_not_mutate_source_table_joins_under_copy_false(self) -> None:
        src = "UPDATE t SET x = u.v FROM s RIGHT JOIN u ON s.id = u.id WHERE t.id = u.id"
        tree = sqlglot.parse_one(src, read="postgres")
        from_table = tree.args["from_"].this
        self.assertEqual(len(from_table.args.get("joins") or []), 1)

        mysql_sql = sqlglot.Dialect.get_or_raise("mysql").generator().generate(tree, copy=False)
        self.assertEqual(
            mysql_sql,
            "UPDATE t, s RIGHT JOIN u ON s.id = u.id SET t.x = u.v WHERE t.id = u.id",
        )
        # Original FROM table's joins must remain intact
        self.assertEqual(len(from_table.args.get("joins") or []), 1)

    def test_ansi_join_precedence_live_duckdb_equivalence(self) -> None:
        con = duckdb.connect()
        try:
            con.execute(
                "CREATE TABLE t (id INT, x INT, tag INT);"
                "CREATE TABLE a (aid INT);"
                "CREATE TABLE s (id INT, tag INT);"
                "CREATE TABLE u (id INT, v INT, tag INT);"
                "INSERT INTO t VALUES (1, 0, 999);"
                "INSERT INTO a VALUES (1);"
                "INSERT INTO u VALUES (1, 42, 7);"
            )

            # 1. RIGHT JOIN with empty s: Postgres/DuckDB UPDATE updates t.x -> 42.
            pg_update = "UPDATE t SET x = u.v FROM s RIGHT JOIN u ON s.id = u.id WHERE t.id = u.id"
            con.execute(pg_update)
            self.assertEqual(con.execute("SELECT id, x FROM t").fetchall(), [(1, 42)])

            # Extract the emitted MySQL table-reference list and verify it yields the matched row
            # in ANSI join precedence (whereas the old `t JOIN s ON TRUE RIGHT JOIN u` yielded 0 rows).
            mysql_ast = sqlglot.parse_one(
                sqlglot.transpile(pg_update, read="postgres", write="mysql")[0], read="mysql"
            )
            self.assertIsInstance(mysql_ast, exp.Update)
            from_clause = mysql_ast.this.sql("duckdb")
            self.assertEqual(
                con.execute(f"SELECT t.id, u.v FROM {from_clause} WHERE t.id = u.id").fetchall(),
                [(1, 42)],
            )
            # Confirm old broken shape actually lost the row
            self.assertEqual(
                con.execute(
                    "SELECT t.id, u.v FROM t JOIN s ON TRUE RIGHT JOIN u ON s.id = u.id WHERE t.id = u.id"
                ).fetchall(),
                [],
            )

            # 2. NATURAL JOIN with colliding t.tag=999 vs s.tag=7, u.tag=7:
            con.execute("INSERT INTO s VALUES (1, 7);")
            nat_pg = "UPDATE t SET x = u.v FROM s NATURAL JOIN u WHERE t.id = u.id"
            nat_mysql_ast = sqlglot.parse_one(
                sqlglot.transpile(nat_pg, read="postgres", write="mysql")[0], read="mysql"
            )
            nat_from = nat_mysql_ast.this.sql("duckdb")
            self.assertEqual(
                con.execute(f"SELECT t.id, u.v FROM {nat_from} WHERE t.id = u.id").fetchall(),
                [(1, 42)],
            )
            # Confirm old broken shape leaked t.tag into NATURAL JOIN and crashed with ambiguity
            with self.assertRaises(duckdb.BinderException):
                con.execute(
                    "SELECT t.id, u.v FROM t JOIN s ON TRUE NATURAL JOIN u WHERE t.id = u.id"
                )

            # 3. Nested comma join followed by RIGHT JOIN:
            con.execute("DELETE FROM s;")
            nested_pg = (
                "UPDATE t SET x = u.v FROM a, s RIGHT JOIN u ON s.id = u.id WHERE t.id = u.id"
            )
            nested_mysql_ast = sqlglot.parse_one(
                sqlglot.transpile(nested_pg, read="postgres", write="mysql")[0], read="mysql"
            )
            nested_from = nested_mysql_ast.this.sql("duckdb")
            self.assertEqual(
                con.execute(f"SELECT t.id, u.v FROM {nested_from} WHERE t.id = u.id").fetchall(),
                [(1, 42)],
            )

            # 4. Unqualified correlated LATERAL with shared column `id` in both `t` and `s`:
            con.execute("INSERT INTO s VALUES (1, 7);")
            lat_pg = "UPDATE t SET x = u.v FROM s JOIN LATERAL (SELECT id + 100 AS v) AS u ON TRUE WHERE t.id = s.id"
            lat_mysql_ast = sqlglot.parse_one(
                sqlglot.transpile(lat_pg, read="postgres", write="mysql")[0], read="mysql"
            )
            lat_from = lat_mysql_ast.this.sql("duckdb")
            self.assertEqual(
                con.execute(f"SELECT t.id, u.v FROM {lat_from} WHERE t.id = s.id").fetchall(),
                [(1, 101)],
            )
            with self.assertRaises(duckdb.BinderException):
                con.execute(
                    "SELECT t.id, u.v FROM t JOIN s ON TRUE JOIN LATERAL (SELECT id + 100 AS v) AS u ON TRUE WHERE t.id = s.id"
                )
        finally:
            con.close()


if __name__ == "__main__":
    unittest.main()
