import sqlite3
import unittest

import duckdb

import sqlglot
from sqlglot import exp, optimizer, parse_one
from sqlglot.dialects.dialect import Dialect
from sqlglot.executor import execute
from sqlglot.executor.table import Table
from sqlglot.optimizer.qualify import qualify
from sqlglot.optimizer.unnest_subqueries import unnest_subqueries


def _assert_valid_tree(test: unittest.TestCase, root: exp.Expr) -> None:
    for node in root.walk():
        for arg_key, arg in node.args.items():
            for child in arg if isinstance(arg, list) else [arg]:
                if isinstance(child, exp.Expr):
                    test.assertEqual(child.arg_key, arg_key)
                    test.assertIs(child.parent, node)


class TestOptUnnest1AllAndDecorrelate(unittest.TestCase):
    maxDiff = None

    @classmethod
    def setUpClass(cls) -> None:
        cls.dcon = duckdb.connect()
        cls.scon = sqlite3.connect(":memory:")

        ddl = """
        CREATE TABLE a (x INT, y INT, z INT);
        CREATE TABLE b (x INT, y INT, z INT);
        CREATE TABLE c (x INT, y INT, z INT);
        INSERT INTO a VALUES (1, 10, 100), (2, 20, 200), (3, 30, 300), (4, NULL, 400);
        INSERT INTO b VALUES (1, 100, 1), (2, 200, 2), (3, 300, 3);
        INSERT INTO c VALUES (1, 10, 50), (2, 99, 150), (3, 30, 350), (4, NULL, 50);

        CREATE TABLE t (a INT, b INT, c INT);
        CREATE TABLE u (a INT, b INT, c INT);
        INSERT INTO t VALUES (1, 10, 100), (2, 20, 200), (3, 30, 300), (4, NULL, 400), (5, 50, NULL);
        INSERT INTO u VALUES
            (1, NULL, 50),
            (2, 5, 250),
            (2, 15, 150),
            (3, 30, 200),
            (3, NULL, 100),
            (4, 1, 10),
            (5, 60, 10);

        CREATE TABLE ax (x INT, y INT, _u_2 INT, z INT);
        INSERT INTO ax VALUES (1, 10, 5, 100), (2, 20, 50, 200);
        """
        cls.dcon.execute(ddl)
        cls.scon.executescript(ddl)

        cls.dcon.execute("""
        CREATE TABLE la (x INT, arr INT[]);
        INSERT INTO la VALUES (1, [10, 20]), (2, [30]), (3, [999]);

        CREATE TABLE typed_t (a INT, b INT, s VARCHAR, arr INT[]);
        INSERT INTO typed_t VALUES
            (1, 10, 'a', [1, 2]),
            (2, 20, 'b', [3]),
            (3, NULL, NULL, NULL),
            (4, 40, 'd', [4]),
            (5, 50, 'e', []);
        CREATE TABLE typed_u (a INT, b INT, s VARCHAR, arr INT[]);
        INSERT INTO typed_u VALUES
            (1, 5, 'a', [1, 2]),
            (1, NULL, NULL, NULL),
            (2, 10, 'a', [1]),
            (2, 15, 'a', [2]),
            (3, 1, 'x', [1]),
            (4, NULL, NULL, NULL),
            (5, 60, 'z', []);
        """)

        cls.schema: dict[str, dict[str, str]] = {
            "a": {"x": "INT", "y": "INT", "z": "INT"},
            "b": {"x": "INT", "y": "INT", "z": "INT"},
            "c": {"x": "INT", "y": "INT", "z": "INT"},
            "t": {"a": "INT", "b": "INT", "c": "INT"},
            "u": {"a": "INT", "b": "INT", "c": "INT"},
            "ax": {"x": "INT", "y": "INT", "_u_2": "INT", "z": "INT"},
            "la": {"x": "INT", "arr": "INT[]"},
            "typed_t": {"a": "INT", "b": "INT", "s": "VARCHAR", "arr": "INT[]"},
            "typed_u": {"a": "INT", "b": "INT", "s": "VARCHAR", "arr": "INT[]"},
        }

    @classmethod
    def tearDownClass(cls) -> None:
        cls.dcon.close()
        cls.scon.close()

    def _assert_duckdb_matches(self, sql: str, *, ordered: bool = False) -> exp.Expr:
        expected = self.dcon.execute(sql).fetchall()
        optimized = optimizer.optimize(sql, schema=self.schema, dialect="duckdb")
        _assert_valid_tree(self, optimized)
        actual = self.dcon.execute(optimized.sql("duckdb")).fetchall()
        if ordered:
            self.assertEqual(actual, expected, msg=optimized.sql("duckdb"))
        else:
            self.assertCountEqual(actual, expected, msg=optimized.sql("duckdb"))
        return optimized

    def _assert_sqlite_matches(self, sql: str, *, ordered: bool = False) -> exp.Expr:
        expected = self.scon.execute(sql).fetchall()
        optimized = optimizer.optimize(sql, schema=self.schema, dialect="sqlite")
        _assert_valid_tree(self, optimized)
        actual = self.scon.execute(optimized.sql("sqlite")).fetchall()
        if ordered:
            self.assertEqual(actual, expected, msg=optimized.sql("sqlite"))
        else:
            self.assertCountEqual(actual, expected, msg=optimized.sql("sqlite"))
        return optimized

    # ------------------------------------------------------------------
    # 1. AUD3-6(c): Grandparent, NO-FROM, FROM/JOIN TVF, SEMI/ANTI, LATERAL
    # ------------------------------------------------------------------

    def test_grandparent_correlation_not_hoisted_into_inner_left_join(self) -> None:
        queries = (
            "SELECT a.x FROM a WHERE EXISTS (SELECT 1 FROM b WHERE EXISTS (SELECT 1 FROM c WHERE c.x = b.x AND c.y = a.y))",
            "SELECT a.x FROM a WHERE EXISTS (SELECT 1 FROM b WHERE EXISTS (SELECT 1 FROM c WHERE c.y = a.y))",
            "SELECT a.x FROM a WHERE EXISTS (SELECT 1 FROM b WHERE (SELECT COUNT(*) FROM c WHERE c.x = b.x AND c.y = a.y) > 0)",
            "SELECT a.x FROM a WHERE EXISTS (SELECT 1 FROM b WHERE b.x IN (SELECT c.x FROM c WHERE c.y = a.y))",
            "SELECT a.x, (SELECT COUNT(*) FROM b WHERE EXISTS (SELECT 1 FROM c WHERE c.x = b.x AND c.y = a.y)) AS cnt FROM a ORDER BY a.x",
        )
        for sql in queries:
            ordered = "ORDER BY" in sql
            with self.subTest(sql=sql):
                opt_duck = self._assert_duckdb_matches(sql, ordered=ordered)
                self.assertNotIn("LEFT JOIN", opt_duck.sql("duckdb"))
                opt_sqlite = self._assert_sqlite_matches(sql, ordered=ordered)
                self.assertNotIn("LEFT JOIN", opt_sqlite.sql("sqlite"))

    def test_parent_without_from_and_lateral_without_from(self) -> None:
        sql_no_from = "SELECT a.x FROM a WHERE EXISTS (SELECT 1 WHERE EXISTS (SELECT 1 FROM c WHERE c.y = a.y))"
        opt_duck = self._assert_duckdb_matches(sql_no_from)
        self.assertNotIn("LEFT JOIN", opt_duck.sql("duckdb"))
        opt_sqlite = self._assert_sqlite_matches(sql_no_from)
        self.assertNotIn("LEFT JOIN", opt_sqlite.sql("sqlite"))

        sql_lateral_no_from = "SELECT a.x FROM a CROSS JOIN LATERAL (SELECT 1 AS k WHERE EXISTS (SELECT 1 FROM c WHERE c.x = a.x)) AS l"
        opt_lat = self._assert_duckdb_matches(sql_lateral_no_from)
        self.assertNotIn("LEFT JOIN", opt_lat.sql("duckdb"))

    def test_subqueries_inside_from_and_join_targets_not_hoisted(self) -> None:
        queries = (
            # decorrelate inside FROM TVF / UNNEST
            "SELECT a.x FROM a WHERE EXISTS (SELECT 1 FROM range(1, CASE WHEN EXISTS (SELECT 1 FROM c WHERE c.x = a.x) THEN 2 ELSE 1 END) AS g(i))",
            "SELECT a.x FROM a WHERE EXISTS (SELECT 1 FROM UNNEST([CASE WHEN EXISTS (SELECT 1 FROM c WHERE c.x = a.x) THEN 1 ELSE 0 END]) AS u(v) WHERE u.v = 1)",
            # unnest inside FROM TVF / UNNEST
            "SELECT g.i FROM range(1, (SELECT COUNT(*) FROM c) + 1) AS g(i)",
            "SELECT u.v FROM UNNEST([(SELECT COUNT(*) FROM c)]) AS u(v)",
            # decorrelate & unnest inside JOIN target (non-ON)
            "SELECT a.x, g.i FROM a JOIN range(1, CASE WHEN EXISTS (SELECT 1 FROM c WHERE c.x = a.x) THEN 2 ELSE 1 END) AS g(i) ON g.i = 1",
            "SELECT a.x, g.i FROM a CROSS JOIN range(1, (SELECT COUNT(*) FROM c) + 1) AS g(i)",
        )
        for sql in queries:
            with self.subTest(sql=sql):
                opt = self._assert_duckdb_matches(sql)
                self.assertNotIn("CROSS JOIN", opt.sql("duckdb").replace("CROSS JOIN RANGE", ""))
                self.assertNotIn("LEFT JOIN", opt.sql("duckdb"))

    def test_semi_anti_and_lateral_scoping_plus_positive_controls(self) -> None:
        # SEMI / ANTI join RHS cannot be hoisted into a trailing LEFT JOIN
        for sql in (
            "SELECT a.x FROM a SEMI JOIN b ON a.x = b.x AND EXISTS (SELECT 1 FROM c WHERE c.x = b.x)",
            "SELECT a.x FROM a ANTI JOIN b ON a.x = b.x AND EXISTS (SELECT 1 FROM c WHERE c.x = b.x)",
            # SEMI JOIN aliasing `a` inside `b` does not expose `a` to `b`'s WHERE, so c.y = a.y binds to grandparent `a`
            "SELECT a.x FROM a WHERE EXISTS (SELECT 1 FROM b SEMI JOIN c AS a ON b.x = a.x WHERE EXISTS (SELECT 1 FROM c AS c2 WHERE c2.y = a.y))",
        ):
            with self.subTest(sql=sql):
                opt = self._assert_duckdb_matches(sql)
                self.assertNotIn("LEFT JOIN", opt.sql("duckdb"))

        # Spark LATERAL VIEW (stored in parent_select.args["laterals"], emitted AFTER joins)
        spark_schema = {"la": {"x": "INT", "arr": "ARRAY<INT>"}, "c": {"x": "INT", "y": "INT"}}
        for spark_sql in (
            "SELECT la.x FROM la LATERAL VIEW EXPLODE(la.arr) t AS v WHERE EXISTS (SELECT 1 FROM c WHERE c.y = t.v)",
            "SELECT la.x FROM la LATERAL VIEW EXPLODE(la.arr) t AS v WHERE t.v IN (SELECT c.y FROM c)",
        ):
            with self.subTest(spark_sql=spark_sql):
                orig_duck = parse_one(spark_sql, read="spark").sql("duckdb")
                expected = self.dcon.execute(orig_duck).fetchall()
                opt = optimizer.optimize(spark_sql, schema=spark_schema, dialect="spark")
                _assert_valid_tree(self, opt)
                self.assertNotIn("LEFT JOIN", opt.sql("spark"))
                actual = self.dcon.execute(opt.sql("duckdb")).fetchall()
                self.assertCountEqual(actual, expected)

        # Positive controls: CROSS JOIN LATERAL in joins and INNER JOIN ON still decorrelate cleanly
        pos_lateral = (
            "SELECT a.x, l.y FROM a CROSS JOIN LATERAL (SELECT b.y FROM b WHERE b.x = a.x) AS l "
            "WHERE EXISTS (SELECT 1 FROM c WHERE c.x = a.x AND c.y = l.y)"
        )
        opt_pos_lat = self._assert_duckdb_matches(pos_lateral)
        self.assertIn("LEFT JOIN", opt_pos_lat.sql("duckdb"))

        pos_join_on = (
            "SELECT a.x FROM a JOIN b ON a.x = b.x AND EXISTS (SELECT 1 FROM c WHERE c.x = a.x)"
        )
        opt_pos_join = self._assert_duckdb_matches(pos_join_on)
        self.assertIn("LEFT JOIN", opt_pos_join.sql("duckdb"))

    def test_multi_column_correlated_in_not_corrupted(self) -> None:
        sql = "SELECT t.a, t.b FROM t WHERE (t.a, t.b) IN (SELECT u.a, u.b FROM u WHERE u.a = t.a)"
        opt_sqlite = self._assert_sqlite_matches(sql)
        self.assertNotIn("LEFT JOIN", opt_sqlite.sql("sqlite"))
        for dialect in ("postgres", "duckdb"):
            opt = optimizer.optimize(sql, schema=self.schema, dialect=dialect)
            _assert_valid_tree(self, opt)
            self.assertNotIn("LEFT JOIN", opt.sql(dialect))

    # ------------------------------------------------------------------
    # 2. T1-6: SQLite, DuckDB, Executor, and Multi-Dialect Array/Struct Safety
    # ------------------------------------------------------------------

    def test_sqlite_avoids_unsupported_array_ops_and_keeps_valid_decorrelations(self) -> None:
        # Must NOT emit ARRAY_AGG / ARRAY_ANY / ARRAY_ALL on SQLite
        for sql in (
            "SELECT t.a FROM t WHERE t.b IN (SELECT u.b FROM u WHERE u.a = t.a)",
            "SELECT t.a FROM t WHERE EXISTS (SELECT 1 FROM u WHERE u.a = t.a AND u.b > t.b)",
            "SELECT t.a FROM t WHERE EXISTS (SELECT 1 FROM u WHERE u.a = t.a AND u.b > t.b AND u.c < t.c)",
            "SELECT t.a FROM t WHERE EXISTS (SELECT 1 FROM u WHERE u.a = t.a AND u.b IS NOT DISTINCT FROM t.b)",
        ):
            with self.subTest(sql=sql):
                opt = self._assert_sqlite_matches(sql)
                opt_sql = opt.sql("sqlite")
                self.assertNotIn("ARRAY_AGG", opt_sql)
                self.assertNotIn("ARRAY_ANY", opt_sql)

        # Positive controls: EQ-only EXISTS, scalar COUNT, and IN with value in group_by still decorrelate on SQLite
        for sql in (
            "SELECT t.a FROM t WHERE EXISTS (SELECT 1 FROM u WHERE u.a = t.a)",
            "SELECT t.a FROM t WHERE (SELECT COUNT(*) FROM u WHERE u.a = t.a) > 0",
            "SELECT t.a FROM t WHERE t.a IN (SELECT u.a FROM u WHERE u.a = t.a)",
        ):
            with self.subTest(positive_control=sql):
                opt = self._assert_sqlite_matches(sql)
                self.assertIn("LEFT JOIN", opt.sql("sqlite"))

    def test_duckdb_all_in_exists_positive_controls_and_3vl(self) -> None:
        queries = (
            (
                "SELECT typed_t.a FROM typed_t WHERE typed_t.b > ALL (SELECT typed_u.b FROM typed_u WHERE typed_u.a = typed_t.a)",
                False,
            ),
            (
                "SELECT typed_t.a FROM typed_t WHERE typed_t.b = ALL (SELECT typed_u.b FROM typed_u WHERE typed_u.a = typed_t.a)",
                False,
            ),
            (
                "SELECT typed_t.a FROM typed_t WHERE typed_t.b != ALL (SELECT typed_u.b FROM typed_u WHERE typed_u.a = typed_t.a)",
                False,
            ),
            (
                "SELECT typed_t.a FROM typed_t WHERE NOT (typed_t.b > ALL (SELECT typed_u.b FROM typed_u WHERE typed_u.a = typed_t.a))",
                False,
            ),
            (
                "SELECT typed_t.a, (typed_t.b > ALL (SELECT typed_u.b FROM typed_u WHERE typed_u.a = typed_t.a)) AS r FROM typed_t ORDER BY typed_t.a",
                True,
            ),
            (
                "SELECT typed_t.a FROM typed_t WHERE (typed_t.b > ALL (SELECT typed_u.b FROM typed_u WHERE typed_u.a = typed_t.a)) IS NULL",
                False,
            ),
            (
                "SELECT typed_t.a, CASE WHEN typed_t.b > ALL (SELECT typed_u.b FROM typed_u WHERE typed_u.a = typed_t.a) THEN 1 ELSE 0 END AS r FROM typed_t ORDER BY typed_t.a",
                True,
            ),
            (
                "SELECT typed_t.a, (typed_t.b > ALL (SELECT typed_u.b FROM typed_u WHERE typed_u.a = typed_t.a AND typed_u.b > 999)) AS r FROM typed_t ORDER BY typed_t.a",
                True,
            ),
            (
                "SELECT typed_t.a, (typed_t.s > ALL (SELECT typed_u.s FROM typed_u WHERE typed_u.a = typed_t.a)) AS r FROM typed_t ORDER BY typed_t.a",
                True,
            ),
            (
                "SELECT typed_t.a, (typed_t.arr = ALL (SELECT typed_u.arr FROM typed_u WHERE typed_u.a = typed_t.a)) AS r FROM typed_t ORDER BY typed_t.a",
                True,
            ),
            ("SELECT t.a FROM t WHERE t.b IN (SELECT u.b FROM u WHERE u.a = t.a)", False),
            (
                "SELECT t.a FROM t WHERE EXISTS (SELECT 1 FROM u WHERE u.a = t.a AND u.b > t.b)",
                False,
            ),
            (
                "SELECT t.a FROM t WHERE EXISTS (SELECT 1 FROM u WHERE u.a = t.a AND u.b < t.b AND u.c > t.c)",
                False,
            ),
            (
                "SELECT t.a FROM t WHERE EXISTS (SELECT 1 FROM u WHERE u.a = t.a AND u.b IS NOT DISTINCT FROM t.b)",
                False,
            ),
        )
        for sql, ordered in queries:
            with self.subTest(sql=sql):
                opt = self._assert_duckdb_matches(sql, ordered=ordered)
                self.assertIn("LEFT JOIN", opt.sql("duckdb"))

    def test_executor_correlated_all_struct_exists_and_lambda_var_shadowing(self) -> None:
        tables = {
            "t": [
                {"a": 1, "b": 10, "c": 100},
                {"a": 2, "b": 20, "c": 200},
                {"a": 3, "b": 30, "c": 300},
                {"a": 4, "b": None, "c": 400},
                {"a": 5, "b": 50, "c": None},
            ],
            "u": [
                {"a": 1, "b": None, "c": 50},
                {"a": 2, "b": 5, "c": 250},
                {"a": 2, "b": 15, "c": 150},
                {"a": 3, "b": 30, "c": 200},
                {"a": 3, "b": None, "c": 100},
                {"a": 4, "b": 1, "c": 10},
                {"a": 5, "b": 60, "c": 10},
            ],
            "ax": [
                {"x": 1, "y": 10, "_u_2": 5, "z": 100},
                {"x": 2, "y": 20, "_u_2": 50, "z": 200},
            ],
            "c": [
                {"x": 1, "y": 10, "z": 50},
                {"x": 2, "y": 99, "z": 150},
                {"x": 3, "y": 30, "z": 350},
                {"x": 4, "y": None, "z": 50},
            ],
        }
        queries = (
            # Correlated ALL (previously crashed executor with KeyError: None from exp.column("_x"))
            ("SELECT t.a FROM t WHERE t.b > ALL (SELECT u.b FROM u WHERE u.a = t.a)", False),
            ("SELECT t.a FROM t WHERE t.b = ALL (SELECT u.b FROM u WHERE u.a = t.a)", False),
            ("SELECT t.a FROM t WHERE NOT (t.b > ALL (SELECT u.b FROM u WHERE u.a = t.a))", False),
            (
                "SELECT t.a, (t.b > ALL (SELECT u.b FROM u WHERE u.a = t.a)) AS r FROM t ORDER BY t.a",
                True,
            ),
            (
                "SELECT t.a FROM t WHERE t.b > ALL (SELECT u.b FROM u WHERE u.a = t.a AND u.b > 1000)",
                False,
            ),
            ("SELECT t.a FROM t WHERE t.b > ALL (SELECT u.a FROM u WHERE u.a = t.a)", False),
            # Multi-non-EQ EXISTS using STRUCT + exp.Dot (previously crashed executor with unhashable type: 'dict')
            (
                "SELECT t.a FROM t WHERE EXISTS (SELECT 1 FROM u WHERE u.a = t.a AND u.b < t.b AND u.c > t.c)",
                False,
            ),
            # Table alias `_x` collision across IN, ALL, single & multi non-EQ EXISTS
            # (multi-non-EQ with column `_u_2` also previously gave silent wrong result in DuckDB!)
            ("SELECT _x.x FROM ax AS _x WHERE _x.y IN (SELECT c.y FROM c WHERE c.x = _x.x)", False),
            (
                "SELECT _x.x FROM ax AS _x WHERE _x.y > ALL (SELECT c.y FROM c WHERE c.x = _x.x)",
                False,
            ),
            (
                "SELECT _x.x FROM ax AS _x WHERE EXISTS (SELECT 1 FROM c WHERE c.x = _x.x AND c.y > _x.y)",
                False,
            ),
            (
                "SELECT _x.x FROM ax AS _x WHERE EXISTS (SELECT 1 FROM c WHERE c.x = _x.x AND c.y > _x._u_2 AND c.z < _x.z)",
                False,
            ),
        )
        for sql, ordered in queries:
            with self.subTest(sql=sql):
                duck_rows = self.dcon.execute(sql).fetchall()
                self._assert_duckdb_matches(sql, ordered=ordered)
                exec_rows = execute(sql, schema=self.schema, tables=tables).rows
                if ordered:
                    self.assertEqual(exec_rows, duck_rows)
                else:
                    self.assertCountEqual(exec_rows, duck_rows)

    def test_multidialect_array_all_any_struct_and_null_safe_guards(self) -> None:
        all_sql = "SELECT t.a FROM t WHERE t.b > ALL (SELECT u.b FROM u WHERE u.a = t.a)"
        all_key_sql = "SELECT t.a FROM t WHERE t.b > ALL (SELECT u.a FROM u WHERE u.a = t.a)"
        in_sql = "SELECT t.a FROM t WHERE t.b IN (SELECT u.b FROM u WHERE u.a = t.a)"
        exists_1_sql = (
            "SELECT t.a FROM t WHERE EXISTS (SELECT 1 FROM u WHERE u.a = t.a AND u.b > t.b)"
        )
        exists_2_sql = "SELECT t.a FROM t WHERE EXISTS (SELECT 1 FROM u WHERE u.a = t.a AND u.b > t.b AND u.c < t.c)"
        exists_nseq_sql = "SELECT t.a FROM t WHERE EXISTS (SELECT 1 FROM u WHERE u.a = t.a AND u.b IS NOT DISTINCT FROM t.b)"

        # Across all checked dialects: zero unsupported warnings, zero leaked ARRAY_ALL/ARRAY_ANY
        dialects = (
            "sqlite",
            "postgres",
            "risingwave",
            "materialize",
            "mysql",
            "tsql",
            "oracle",
            "snowflake",
            "redshift",
            "hive",
            "spark",
            "databricks",
            "bigquery",
            "trino",
            "presto",
            "clickhouse",
            "teradata",
            "duckdb",
        )
        for dialect_name in dialects:
            dialect = Dialect.get_or_raise(dialect_name)
            gen = dialect.generator(unsupported_level=sqlglot.ErrorLevel.IGNORE)
            for label, sql in (
                ("ALL", all_sql),
                ("ALL_KEY", all_key_sql),
                ("IN", in_sql),
                ("EXISTS_1", exists_1_sql),
                ("EXISTS_2", exists_2_sql),
                ("EXISTS_NSEQ", exists_nseq_sql),
            ):
                with self.subTest(dialect=dialect_name, label=label):
                    opt = optimizer.optimize(sql, schema=self.schema, dialect=dialect_name)
                    _assert_valid_tree(self, opt)
                    gen.unsupported_messages = []
                    generated = gen.generate(opt)
                    self.assertEqual(gen.unsupported_messages, [], msg=generated)
                    self.assertNotIn("ARRAY_ALL", generated)
                    self.assertNotIn("ARRAY_ANY", generated)

                    # ALL with value.this in group_by doesn't need ARRAY_AGG/ARRAY_ALL -> unnests everywhere
                    if label == "ALL_KEY":
                        self.assertIn("LEFT JOIN", generated)

                    # ALL with value.this not in group_by only unnests on DuckDB (keeps correlated elsewhere)
                    if label == "ALL" and dialect_name != "duckdb":
                        self.assertIsNotNone(opt.find(exp.All), msg=generated)

                    # Postgres/RisingWave/Materialize/Teradata/ClickHouse/Presto-family lack
                    # untyped named STRUCT support
                    if label == "EXISTS_2" and dialect_name in (
                        "postgres",
                        "risingwave",
                        "materialize",
                        "teradata",
                        "clickhouse",
                        "presto",
                        "trino",
                        "athena",
                        "dune",
                    ):
                        self.assertNotIn("STRUCT(", generated)
                        self.assertIsNotNone(opt.find(exp.Exists), msg=generated)

                    # Teradata lacks ArrayFilter, ClickHouse skips NULLs in groupArray, and
                    # BigQuery crashes on NULL scalar elements in ARRAY_AGG
                    if label in ("IN", "EXISTS_1") and dialect_name in (
                        "teradata",
                        "clickhouse",
                        "bigquery",
                    ):
                        self.assertNotIn("LEFT JOIN", generated)

                    # Spark/Databricks COLLECT_LIST skips NULLs -> [] trips SIZE([]) = 0 on IN
                    if label == "IN" and dialect_name in ("spark", "databricks"):
                        self.assertIsNotNone(opt.find(exp.In), msg=generated)

                    # NULL-skipping ARRAY_AGG dialects (Spark/Databricks) must not drop NULLs for NullSafeEQ
                    if label == "EXISTS_NSEQ" and dialect_name in ("spark", "databricks"):
                        self.assertIsNotNone(opt.find(exp.Exists), msg=generated)

        # Presto / Trino / Athena / Dune without schema also emit 0 unsupported warnings on 2-key EXISTS
        for presto_dialect in ("presto", "trino", "athena", "dune"):
            gen = Dialect.get_or_raise(presto_dialect).generator(
                unsupported_level=sqlglot.ErrorLevel.IGNORE
            )
            opt_no_schema = optimizer.optimize(exists_2_sql, dialect=presto_dialect)
            _assert_valid_tree(self, opt_no_schema)
            gen.unsupported_messages = []
            gen.generate(opt_no_schema)
            self.assertEqual(gen.unsupported_messages, [])
            self.assertIsNotNone(opt_no_schema.find(exp.Exists))

        # Positive controls: Postgres single-key IN, Trino single-key EXISTS, BigQuery/Spark struct EXISTS, default dialect
        opt_pg_in = optimizer.optimize(in_sql, schema=self.schema, dialect="postgres")
        self.assertIn("UNNEST", opt_pg_in.sql("postgres"))

        opt_trino_1 = optimizer.optimize(exists_1_sql, schema=self.schema, dialect="trino")
        self.assertIn("ANY_MATCH", opt_trino_1.sql("trino"))

        opt_bq_2 = optimizer.optimize(exists_2_sql, schema=self.schema, dialect="bigquery")
        self.assertIn("STRUCT(", opt_bq_2.sql("bigquery"))

        opt_spark_1 = optimizer.optimize(exists_1_sql, schema=self.schema, dialect="spark")
        self.assertIn("COLLECT_LIST", opt_spark_1.sql("spark"))

        opt_spark_2 = optimizer.optimize(exists_2_sql, schema=self.schema, dialect="spark")
        self.assertIn("STRUCT(", opt_spark_2.sql("spark"))

        opt_default_all = optimizer.optimize(all_sql, schema=self.schema)
        self.assertIn("ARRAY_ALL", opt_default_all.sql())

    def test_quantified_op_preserves_negate_operator_and_guards_escape(self) -> None:
        con = duckdb.connect()
        self.addCleanup(con.close)
        con.execute("""
        CREATE TABLE ts (a INT, s VARCHAR);
        INSERT INTO ts VALUES (1, 'foo'), (2, 'bar'), (3, 'a_b'), (4, NULL);
        CREATE TABLE us (a INT, s VARCHAR);
        INSERT INTO us VALUES (1, 'f%'), (1, 'x%'), (2, 'z%'), (3, 'a\\_%');
        """)
        str_schema = {"ts": {"a": "INT", "s": "VARCHAR"}, "us": {"a": "INT", "s": "VARCHAR"}}

        # NOT LIKE ALL and NOT ILIKE ANY must preserve negate=True and match ground truth on DuckDB
        q_not_like_all = (
            "SELECT ts.a FROM ts WHERE ts.s NOT LIKE ALL (SELECT us.s FROM us WHERE us.a = ts.a)"
        )
        opt_nla = optimizer.optimize(q_not_like_all, schema=str_schema, dialect="duckdb")
        _assert_valid_tree(self, opt_nla)
        self.assertIn("NOT LIKE", opt_nla.sql("duckdb"))
        truth_nla = con.execute(
            "SELECT ts.a FROM ts WHERE NOT EXISTS (SELECT 1 FROM us WHERE us.a = ts.a AND NOT (ts.s NOT LIKE us.s)) "
            "AND (ts.s IS NOT NULL OR NOT EXISTS (SELECT 1 FROM us WHERE us.a = ts.a))"
        ).fetchall()
        self.assertCountEqual(con.execute(opt_nla.sql("duckdb")).fetchall(), truth_nla)

        q_not_ilike_any = (
            "SELECT ts.a FROM ts WHERE ts.s NOT ILIKE ANY (SELECT us.s FROM us WHERE us.a = ts.a)"
        )
        opt_nia = optimizer.optimize(q_not_ilike_any, schema=str_schema, dialect="duckdb")
        _assert_valid_tree(self, opt_nia)
        self.assertIn("NOT ILIKE", opt_nia.sql("duckdb"))
        truth_nia = con.execute(
            "SELECT ts.a FROM ts WHERE EXISTS (SELECT 1 FROM us WHERE us.a = ts.a AND ts.s NOT ILIKE us.s)"
        ).fetchall()
        self.assertCountEqual(con.execute(opt_nia.sql("duckdb")).fetchall(), truth_nia)

        # ESCAPE wrapper must prevent decorrelating ALL/ANY into invalid `(... OR ARRAY_ALL(...)) ESCAPE '\'`
        for esc_sql in (
            r"SELECT ts.a FROM ts WHERE ts.s LIKE ALL (SELECT us.s FROM us WHERE us.a = ts.a) ESCAPE '\'",
            r"SELECT ts.a FROM ts WHERE ts.s LIKE ANY (SELECT us.s FROM us WHERE us.a = ts.a) ESCAPE '\'",
        ):
            with self.subTest(esc_sql=esc_sql):
                opt_esc = optimizer.optimize(esc_sql, schema=str_schema, dialect="duckdb")
                _assert_valid_tree(self, opt_esc)
                self.assertIsNotNone(opt_esc.find(exp.All, exp.Any))
                self.assertNotIn("LEFT JOIN", opt_esc.sql("duckdb"))

        # Postgres OPERATOR(pg_catalog.>) ANY preserves operator=...
        pg_op_sql = "SELECT t.a FROM t WHERE t.b OPERATOR(pg_catalog.>) ANY (SELECT u.b FROM u WHERE u.a = t.a)"
        opt_pg_op = optimizer.optimize(pg_op_sql, schema=self.schema, dialect="postgres")
        _assert_valid_tree(self, opt_pg_op)
        self.assertIn("OPERATOR(pg_catalog.>)", opt_pg_op.sql("postgres"))
        self.assertIn("LEFT JOIN", opt_pg_op.sql("postgres"))

        # Programmatic exp.Is or LHS-positioned exp.All/exp.Any must bail out cleanly
        sub = parse_one("SELECT y.b AS b FROM y WHERE y.a = x.a")
        for bad_pred in (
            exp.Is(this=exp.column("b", "x"), expression=exp.All(this=sub.copy().subquery())),
            exp.EQ(this=exp.All(this=sub.copy().subquery()), expression=exp.column("b", "x")),
            exp.EQ(this=exp.Any(this=sub.copy().subquery()), expression=exp.column("b", "x")),
        ):
            query = exp.select("x.a").from_("x").where(bad_pred)
            self.assertEqual(unnest_subqueries(query.copy()), query)

    def test_locked_comma_join_scoping_in_decorrelate_and_unnest(self) -> None:
        con = duckdb.connect()
        self.addCleanup(con.close)
        con.execute("""
        CREATE TABLE a (x INT); INSERT INTO a VALUES (1), (2);
        CREATE TABLE b (x INT); INSERT INTO b VALUES (1);
        CREATE TABLE c (x INT); INSERT INTO c VALUES (1), (2);
        CREATE TABLE d (x INT); INSERT INTO d VALUES (1);
        CREATE TABLE e (x INT); INSERT INTO e VALUES (1), (2);
        """)
        schema = {tbl: {"x": "INT"} for tbl in ("a", "b", "c", "d", "e")}

        for sql, expect_left_join in (
            # Locked comma joins (`a, b RIGHT JOIN c` / `... RIGHT JOIN e`): `a` is before the boundary
            (
                "SELECT a.x FROM a, b RIGHT JOIN c ON b.x = c.x WHERE EXISTS (SELECT 1 FROM d WHERE d.x = a.x)",
                False,
            ),
            (
                "SELECT a.x FROM a, b RIGHT JOIN c ON b.x = c.x WHERE a.x IN (SELECT d.x FROM d)",
                False,
            ),
            (
                "SELECT a.x FROM a, b JOIN c ON b.x = c.x AND EXISTS (SELECT 1 FROM d WHERE d.x = a.x) RIGHT JOIN e ON c.x = e.x",
                False,
            ),
            # Positive controls: unlocked comma join and tables after the locked boundary still unnest
            ("SELECT a.x FROM a, b WHERE EXISTS (SELECT 1 FROM d WHERE d.x = a.x)", True),
            (
                "SELECT a.x FROM a, b RIGHT JOIN c ON b.x = c.x WHERE EXISTS (SELECT 1 FROM d WHERE d.x = c.x)",
                True,
            ),
        ):
            with self.subTest(sql=sql):
                expected = con.execute(sql).fetchall()
                opt = optimizer.optimize(sql, schema=schema, dialect="duckdb")
                _assert_valid_tree(self, opt)
                opt_sql = opt.sql("duckdb")
                self.assertEqual("LEFT JOIN" in opt_sql, expect_left_join, msg=opt_sql)
                self.assertCountEqual(con.execute(opt_sql).fetchall(), expected)

    def test_case_insensitive_lambda_var_avoidance(self) -> None:
        con = duckdb.connect()
        self.addCleanup(con.close)
        con.execute(
            'CREATE TABLE ax5 (x INT, y INT, "_X" INT, "_u_2" INT, z INT); '
            "INSERT INTO ax5 VALUES (1, 10, 10, 5, 100), (2, 20, 20, 50, 200);"
            "CREATE TABLE c5 (x INT, y INT, z INT); "
            "INSERT INTO c5 VALUES (1, 10, 50), (2, 99, 150);"
        )
        schema = {
            "ax5": {"x": "INT", "y": "INT", '"_X"': "INT", "_u_2": "INT", "z": "INT"},
            "c5": {"x": "INT", "y": "INT", "z": "INT"},
        }
        tables = {
            "ax5": Table(
                columns=("x", "y", "_X", "_u_2", "z"),
                rows=[(1, 10, 10, 5, 100), (2, 20, 20, 50, 200)],
            ),
            "c5": Table(columns=("x", "y", "z"), rows=[(1, 10, 50), (2, 99, 150)]),
        }
        for sql in (
            'SELECT "_X".x FROM ax5 AS "_X" WHERE "_X".y IN (SELECT c5.y FROM c5 WHERE c5.x = "_X".x)',
            'SELECT "_X".x FROM ax5 AS "_X" WHERE "_X".y > ALL (SELECT c5.y FROM c5 WHERE c5.x = "_X".x)',
            'SELECT "_X".x FROM ax5 AS "_X" WHERE EXISTS (SELECT 1 FROM c5 WHERE c5.x = "_X".x AND c5.y > "_X"."_u_2" AND c5.z < "_X".z)',
            'SELECT ax5.x FROM ax5 WHERE ax5."_X" IN (SELECT c5.y FROM c5 WHERE c5.x = ax5.x)',
        ):
            with self.subTest(sql=sql):
                expected = con.execute(sql).fetchall()
                opt = optimizer.optimize(sql, schema=schema, dialect="duckdb")
                _assert_valid_tree(self, opt)
                opt_sql = opt.sql("duckdb")
                self.assertIn("_x_2", opt_sql)
                self.assertCountEqual(con.execute(opt_sql).fetchall(), expected)
                self.assertCountEqual(execute(sql, schema=schema, tables=tables).rows, expected)

    def test_not_exists_and_select_exists_3vl_guard_for_non_eq_keys(self) -> None:
        con = duckdb.connect()
        self.addCleanup(con.close)
        con.execute(
            "CREATE TABLE t6 (a INT, b INT); INSERT INTO t6 VALUES (1, 10), (2, 20);"
            "CREATE TABLE u6 (a INT, b INT); INSERT INTO u6 VALUES (1, NULL), (2, 5);"
        )
        schema = {"t6": {"a": "INT", "b": "INT"}, "u6": {"a": "INT", "b": "INT"}}
        tables = {
            "t6": [{"a": 1, "b": 10}, {"a": 2, "b": 20}],
            "u6": [{"a": 1, "b": None}, {"a": 2, "b": 5}],
        }
        not_exists_non_eq = "SELECT t6.a FROM t6 WHERE NOT EXISTS (SELECT 1 FROM u6 WHERE u6.a = t6.a AND u6.b > t6.b)"
        select_exists_non_eq = (
            "SELECT t6.a, EXISTS (SELECT 1 FROM u6 WHERE u6.a = t6.a AND u6.b > t6.b) AS e "
            "FROM t6 ORDER BY t6.a"
        )
        select_not_exists_non_eq = (
            "SELECT t6.a, NOT EXISTS (SELECT 1 FROM u6 WHERE u6.a = t6.a AND u6.b > t6.b) AS e "
            "FROM t6 ORDER BY t6.a"
        )

        # Explicit dialects guard both NOT EXISTS and SELECT [NOT] EXISTS when array_keys is non-empty
        for dialect_name in ("duckdb", "trino", "presto", "postgres", "spark"):
            for sql in (not_exists_non_eq, select_exists_non_eq, select_not_exists_non_eq):
                with self.subTest(dialect=dialect_name, sql=sql):
                    opt = optimizer.optimize(sql, schema=schema, dialect=dialect_name)
                    _assert_valid_tree(self, opt)
                    self.assertNotIn("LEFT JOIN", opt.sql(dialect_name))

        # Live DuckDB & sqlglot.executor parity for SELECT [NOT] EXISTS (non-EQ) and equality-only cases
        for sql, ordered, expect_left_join, check_exec in (
            (not_exists_non_eq, False, False, False),
            (select_exists_non_eq, True, False, True),
            (select_not_exists_non_eq, True, False, True),
            # Positive controls: equality-only NOT EXISTS / SELECT EXISTS are pure 2VL and still unnest
            (
                "SELECT t6.a FROM t6 WHERE NOT EXISTS (SELECT 1 FROM u6 WHERE u6.a = t6.a)",
                False,
                True,
                True,
            ),
            (
                "SELECT t6.a, EXISTS (SELECT 1 FROM u6 WHERE u6.a = t6.a) AS e FROM t6 ORDER BY t6.a",
                True,
                True,
                True,
            ),
        ):
            with self.subTest(sql=sql):
                expected = con.execute(sql).fetchall()
                opt = optimizer.optimize(sql, schema=schema, dialect="duckdb")
                _assert_valid_tree(self, opt)
                opt_sql = opt.sql("duckdb")
                self.assertEqual("LEFT JOIN" in opt_sql, expect_left_join, msg=opt_sql)
                duck_rows = con.execute(opt_sql).fetchall()
                if ordered:
                    self.assertEqual(duck_rows, expected)
                else:
                    self.assertCountEqual(duck_rows, expected)
                if check_exec:
                    exec_rows = execute(sql, schema=schema, tables=tables).rows
                    if ordered:
                        self.assertEqual(exec_rows, expected)
                    else:
                        self.assertCountEqual(exec_rows, expected)

    def test_multi_external_column_predicate_deduplication_and_tree_integrity(self) -> None:
        con = duckdb.connect()
        self.addCleanup(con.close)
        con.execute(
            "CREATE TABLE t7 (a INT, b INT, c INT); INSERT INTO t7 VALUES (1, 10, 5), (2, 20, 30);"
            "CREATE TABLE u7 (a INT, b INT); INSERT INTO u7 VALUES (1, 20), (2, 10), (6, 99);"
        )
        schema = {
            "t7": {"a": "INT", "b": "INT", "c": "INT"},
            "u7": {"a": "INT", "b": "INT"},
        }
        tables = {
            "t7": [{"a": 1, "b": 10, "c": 5}, {"a": 2, "b": 20, "c": 30}],
            "u7": [{"a": 1, "b": 20}, {"a": 2, "b": 10}, {"a": 6, "b": 99}],
        }
        for sql in (
            "SELECT t7.a FROM t7 WHERE EXISTS (SELECT 1 FROM u7 WHERE u7.a = t7.a AND u7.b > t7.b + t7.c)",
            "SELECT t7.a FROM t7 WHERE EXISTS (SELECT 1 FROM u7 WHERE u7.a = t7.a + t7.c)",
            "SELECT t7.a FROM t7 WHERE t7.b IN (SELECT u7.a FROM u7 WHERE u7.a = t7.a AND u7.a = t7.c)",
        ):
            with self.subTest(sql=sql):
                # Direct unnest_subqueries (before simplify) must have zero duplicate/shared AST nodes
                direct = unnest_subqueries(qualify(parse_one(sql), schema=schema))
                _assert_valid_tree(self, direct)
                self.assertIn("LEFT JOIN", direct.sql())

                expected = con.execute(sql).fetchall()
                opt = optimizer.optimize(sql, schema=schema, dialect="duckdb")
                _assert_valid_tree(self, opt)
                self.assertCountEqual(con.execute(opt.sql("duckdb")).fetchall(), expected)
                self.assertCountEqual(execute(sql, schema=schema, tables=tables).rows, expected)

        # Outer columns on both sides of the same predicate must bail out cleanly
        mixed = qualify(
            parse_one(
                "SELECT t7.a FROM t7 WHERE EXISTS (SELECT 1 FROM u7 WHERE u7.a + t7.a = t7.c)"
            ),
            schema=schema,
        )
        self.assertEqual(unnest_subqueries(mixed.copy()), mixed)

    def test_direct_ast_build_for_dialect_operators_and_non_binary_guards(self) -> None:
        pg_schema = {
            "t": {"a": "INT", "j": "JSONB", "flag": "BOOLEAN"},
            "u": {"a": "INT", "flag": "BOOLEAN"},
        }
        # Previously raised ParseError because decorrelate() interpolated SQL strings into default dialect
        for sql in (
            "SELECT t.a FROM t WHERE (t.j @> '{\"a\":1}'::jsonb) = ANY (SELECT u.flag FROM u WHERE u.a = t.a)",
            "SELECT t.a FROM t WHERE (t.j @> '{\"a\":1}'::jsonb) IN (SELECT u.flag FROM u WHERE u.a = t.a)",
            "SELECT t.a FROM t WHERE (t.j @> '{\"a\":1}'::jsonb) IN (SELECT u.flag FROM u WHERE u.flag = t.flag)",
        ):
            with self.subTest(sql=sql):
                opt = optimizer.optimize(sql, schema=pg_schema, dialect="postgres")
                _assert_valid_tree(self, opt)
                self.assertIn("@>", opt.sql("postgres"))
                self.assertIn("LEFT JOIN", opt.sql("postgres"))

        # Programmatic exp.All / exp.Any without Binary parent must not raise AssertionError
        for cls in (exp.All, exp.Any):
            with self.subTest(cls=cls.__name__):
                sub = parse_one("SELECT y.b AS b FROM y WHERE y.a = x.a")
                query = exp.select("x.a").from_("x").where(exp.paren(cls(this=sub.subquery())))
                result = optimizer.unnest_subqueries.unnest_subqueries(query.copy())
                self.assertEqual(result, query)


if __name__ == "__main__":
    unittest.main()
