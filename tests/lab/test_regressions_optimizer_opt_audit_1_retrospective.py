import sqlite3
import unittest

import duckdb

from sqlglot import exp, parse_one
from sqlglot.errors import OptimizeError
from sqlglot.executor import execute
from sqlglot.optimizer import optimize
from sqlglot.optimizer.qualify import qualify
from sqlglot.optimizer.scope import build_scope
from sqlglot.optimizer.unnest_subqueries import unnest_subqueries


def _assert_tree_integrity(test_case: unittest.TestCase, root: exp.Expr) -> None:
    for node in root.walk():
        if node is root:
            continue
        test_case.assertIsNotNone(node.parent, f"Detached node {node!r}")
        test_case.assertIsNotNone(node.arg_key, f"Missing arg_key on {node!r}")
        assert node.parent is not None and node.arg_key is not None
        slot = node.parent.args.get(node.arg_key)
        if isinstance(slot, list):
            test_case.assertIn(node, slot, f"Node {node!r} missing from parent list {node.arg_key}")
        else:
            test_case.assertIs(slot, node, f"Node {node!r} mismatch in parent slot {node.arg_key}")


class TestOptAudit1Retrospective(unittest.TestCase):
    maxDiff = None

    @classmethod
    def setUpClass(cls) -> None:
        cls.dcon = duckdb.connect()
        cls.scon = sqlite3.connect(":memory:")

        common_ddl = """
        CREATE TABLE a (x INT, y INT);
        INSERT INTO a VALUES (1, 10), (2, 20), (3, 30);

        CREATE TABLE b (x INT, y INT);
        INSERT INTO b VALUES (1, 100), (2, 200);

        CREATE TABLE c (x INT, y INT);
        INSERT INTO c VALUES (1, 1000), (3, 3000);

        CREATE TABLE d (x INT, y INT);
        INSERT INTO d VALUES (1, 7), (2, 8);

        CREATE TABLE t (a INT, b INT);
        INSERT INTO t VALUES (1, 10), (2, 10), (3, NULL), (4, 10);

        CREATE TABLE u (a INT, b INT);
        INSERT INTO u VALUES (1, NULL), (2, 5), (2, 20), (3, 5), (4, 5);
        """
        cls.dcon.execute(common_ddl)
        cls.scon.executescript(common_ddl)

        cls.dcon.execute(
            """
            CREATE TABLE t0 (a INT, k INT, t3 INT, g INT);
            INSERT INTO t0 VALUES (1, 2, 1, 2), (2, 1, 2, 1);

            CREATE TABLE t1 (a INT, b VARCHAR, c INT, p INT, rec STRUCT(f INT));
            INSERT INTO t1 VALUES
                (1, 'hello', 10, 2, {'f': 42}),
                (2, 'world', 20, 1, {'f': 99});

            CREATE TABLE t2 (a INT, c VARCHAR, d INT, rec STRUCT(g VARCHAR));
            INSERT INTO t2 VALUES (1, 'bad', 77, {'g': 'bad'});

            CREATE TABLE u1 (y INT);
            INSERT INTO u1 VALUES (1);

            CREATE TABLE t3 (a INT, k INT);
            INSERT INTO t3 VALUES (0, 99), (1, 99), (2, 99);

            CREATE TABLE st (id INT, rec STRUCT(rec INT, g VARCHAR));
            INSERT INTO st VALUES (1, {'rec': 42, 'g': 'hi'}), (2, {'rec': 7, 'g': 'yo'});

            CREATE MACRO my_tvf(n) AS TABLE SELECT n AS range;
            """
        )

        cls.schema: dict[str, dict[str, str]] = {
            "a": {"x": "INT", "y": "INT"},
            "b": {"x": "INT", "y": "INT"},
            "c": {"x": "INT", "y": "INT"},
            "d": {"x": "INT", "y": "INT"},
            "t": {"a": "INT", "b": "INT"},
            "u": {"a": "INT", "b": "INT"},
            "t0": {"a": "INT", "k": "INT", "t3": "INT", "g": "INT"},
            "t1": {"a": "INT", "b": "VARCHAR", "c": "INT", "p": "INT", "rec": "STRUCT<f INT>"},
            "t2": {"a": "INT", "c": "VARCHAR", "d": "INT", "rec": "STRUCT<g VARCHAR>"},
            "u1": {"y": "INT"},
            "t3": {"a": "INT", "k": "INT"},
            "st": {
                "id": "INT",
                "rec": "STRUCT<rec INT, g VARCHAR>",
                "arr": "ARRAY<STRUCT<rec INT, g VARCHAR>>",
            },
        }

    @classmethod
    def tearDownClass(cls) -> None:
        cls.dcon.close()
        cls.scon.close()

    # ------------------------------------------------------------------
    # Item #1: LIMIT / OFFSET / FETCH / USING SAMPLE subquery blocking
    # ------------------------------------------------------------------

    def test_item1_limit_offset_subqueries_blocked_duckdb_and_sqlite(self) -> None:
        queries = [
            "SELECT a FROM t ORDER BY a LIMIT (SELECT MAX(a) FROM u) - 2",
            "SELECT a FROM t ORDER BY a LIMIT CASE WHEN (SELECT MAX(b) FROM u) > 0 THEN 2 ELSE 1 END",
            "SELECT a FROM t ORDER BY a LIMIT 2 OFFSET (SELECT MAX(a) FROM u) - 3",
            "SELECT a FROM t GROUP BY a ORDER BY a LIMIT (SELECT MAX(a) FROM u) - 2",
        ]
        for sql in queries:
            with self.subTest(sql=sql):
                for dialect, conn in (("duckdb", self.dcon), ("sqlite", self.scon)):
                    expected = conn.execute(sql).fetchall()
                    opt = optimize(sql, schema=self.schema, dialect=dialect)
                    _assert_tree_integrity(self, opt)
                    # Subquery must stay inside LIMIT/OFFSET rather than becoming CROSS JOIN _u_0.
                    self.assertNotIn("_u_0", opt.sql(dialect))
                    actual = conn.execute(opt.sql(dialect)).fetchall()
                    self.assertEqual(actual, expected)

        # Standalone OFFSET without LIMIT (valid in DuckDB/Postgres).
        offset_only = "SELECT a FROM t ORDER BY a OFFSET (SELECT MAX(a) FROM u) - 3"
        expected = self.dcon.execute(offset_only).fetchall()
        opt = optimize(offset_only, schema=self.schema, dialect="duckdb")
        _assert_tree_integrity(self, opt)
        self.assertNotIn("_u_0", opt.sql("duckdb"))
        self.assertEqual(self.dcon.execute(opt.sql("duckdb")).fetchall(), expected)

    def test_item1_fetch_top_sample_and_correlated_limit_blocked(self) -> None:
        # Postgres FETCH FIRST with scalar arithmetic subquery.
        pg_sql = "SELECT a FROM t FETCH FIRST ((SELECT MAX(b) FROM u) + 0) ROWS ONLY"
        pg_opt = optimize(pg_sql, schema=self.schema, dialect="postgres")
        _assert_tree_integrity(self, pg_opt)
        self.assertNotIn("_u_0", pg_opt.sql("postgres"))

        # T-SQL TOP with scalar arithmetic subquery.
        tsql = "SELECT TOP ((SELECT MAX(b) FROM u) + 0) a FROM t"
        tsql_opt = optimize(tsql, schema=self.schema, dialect="tsql")
        _assert_tree_integrity(self, tsql_opt)
        self.assertNotIn("_u_0", tsql_opt.sql("tsql"))

        # Correlated subquery inside LIMIT/OFFSET must not decorrelate.
        corr_sql = "SELECT a FROM t LIMIT 5 OFFSET (SELECT COUNT(*) FROM u WHERE u.a = t.a)"
        corr_opt = optimize(corr_sql, schema=self.schema, dialect="duckdb")
        _assert_tree_integrity(self, corr_opt)
        self.assertNotIn("_u_0", corr_opt.sql("duckdb"))

        # Subquery inside Select.args["sample"] (TableSample) must not unnest.
        sample_expr = parse_one("SELECT t.a AS a FROM t AS t", read="duckdb")
        sample_sub = parse_one("(SELECT MAX(u.b) AS m FROM u AS u) + 0", read="duckdb")
        sample_expr.set("sample", exp.TableSample(size=sample_sub))
        unnested_sample = unnest_subqueries(sample_expr, dialect="duckdb")
        _assert_tree_integrity(self, unnested_sample)
        self.assertNotIn("_u_0", unnested_sample.sql("duckdb"))

        # Positive control: scalar subquery in WHERE still unnests into CROSS JOIN.
        pos_sql = "SELECT a FROM t WHERE a = (SELECT MIN(a) FROM u) ORDER BY a"
        pos_opt = optimize(pos_sql, schema=self.schema, dialect="duckdb")
        _assert_tree_integrity(self, pos_opt)
        self.assertIn("_u_0", pos_opt.sql("duckdb"))
        self.assertEqual(
            self.dcon.execute(pos_opt.sql("duckdb")).fetchall(),
            self.dcon.execute(pos_sql).fetchall(),
        )

    # ------------------------------------------------------------------
    # Item #2: strict_exists_nulls in unnest_subqueries & executor
    # ------------------------------------------------------------------

    def test_item2_executor_not_exists_with_nulls_matches_duckdb_and_sqlite(self) -> None:
        tables = {
            "t": [
                {"a": 1, "b": 10},
                {"a": 2, "b": 10},
                {"a": 3, "b": None},
                {"a": 4, "b": 10},
            ],
            "u": [
                {"a": 1, "b": None},
                {"a": 2, "b": 5},
                {"a": 2, "b": 20},
                {"a": 3, "b": 5},
                {"a": 4, "b": 5},
            ],
        }
        sql = (
            "SELECT t.a FROM t "
            "WHERE NOT EXISTS (SELECT 1 FROM u WHERE u.a = t.a AND u.b > t.b) "
            "ORDER BY t.a"
        )
        duck_rows = self.dcon.execute(sql).fetchall()
        sqlite_rows = self.scon.execute(sql).fetchall()
        self.assertEqual(duck_rows, [(1,), (3,), (4,)])
        self.assertEqual(sqlite_rows, duck_rows)

        for dialect in (None, "duckdb"):
            with self.subTest(dialect=dialect):
                exec_rows = [tuple(r) for r in execute(sql, tables=tables, dialect=dialect).rows]
                self.assertEqual(exec_rows, duck_rows)

        # Default optimize(dialect=None) keeps TPC-H Q21 unnesting unless strict_exists_nulls=True.
        default_opt = optimize(sql, schema=self.schema)
        self.assertIn("ARRAY_ANY", default_opt.sql())
        strict_opt = optimize(sql, schema=self.schema, strict_exists_nulls=True)
        self.assertNotIn("ARRAY_ANY", strict_opt.sql())
        self.assertIn("NOT EXISTS", strict_opt.sql())

        # Explicit dialect still guards NOT EXISTS even when strict_exists_nulls=False.
        duck_opt = optimize(sql, schema=self.schema, dialect="duckdb")
        self.assertNotIn("ARRAY_ANY", duck_opt.sql("duckdb"))
        self.assertEqual(self.dcon.execute(duck_opt.sql("duckdb")).fetchall(), duck_rows)

        # Positive control: positive WHERE EXISTS still unnests on DuckDB and matches live results.
        pos_sql = (
            "SELECT t.a FROM t "
            "WHERE EXISTS (SELECT 1 FROM u WHERE u.a = t.a AND u.b > t.b) "
            "ORDER BY t.a"
        )
        pos_opt = optimize(pos_sql, schema=self.schema, dialect="duckdb")
        self.assertEqual(
            self.dcon.execute(pos_opt.sql("duckdb")).fetchall(),
            self.dcon.execute(pos_sql).fetchall(),
        )

    def test_item2_executor_tpch_q21_shape_with_nulls(self) -> None:
        q21 = """
        SELECT s_name, COUNT(*) AS numwait
        FROM supplier, lineitem l1, orders, nation
        WHERE
          s_suppkey = l1.l_suppkey
          AND o_orderkey = l1.l_orderkey
          AND o_orderstatus = 'F'
          AND l1.l_receiptdate > l1.l_commitdate
          AND EXISTS (
            SELECT 1 FROM lineitem l2
            WHERE l2.l_orderkey = l1.l_orderkey AND l2.l_suppkey <> l1.l_suppkey
          )
          AND NOT EXISTS (
            SELECT 1 FROM lineitem l3
            WHERE l3.l_orderkey = l1.l_orderkey
              AND l3.l_suppkey <> l1.l_suppkey
              AND l3.l_receiptdate > l3.l_commitdate
          )
          AND s_nationkey = n_nationkey
          AND n_name = 'SAUDI ARABIA'
        GROUP BY s_name
        ORDER BY numwait DESC, s_name
        """
        tables = {
            "supplier": [
                {"s_suppkey": 1, "s_name": "S1", "s_nationkey": 10},
                {"s_suppkey": 2, "s_name": "S2", "s_nationkey": 10},
                {"s_suppkey": 3, "s_name": "S3", "s_nationkey": 10},
            ],
            "nation": [{"n_nationkey": 10, "n_name": "SAUDI ARABIA"}],
            "orders": [
                {"o_orderkey": 100, "o_orderstatus": "F"},
                {"o_orderkey": 200, "o_orderstatus": "F"},
                {"o_orderkey": 300, "o_orderstatus": "F"},
            ],
            "lineitem": [
                # Order 100: S1 late, S2 on time -> S1 qualifies.
                {"l_orderkey": 100, "l_suppkey": 1, "l_receiptdate": 10, "l_commitdate": 5},
                {"l_orderkey": 100, "l_suppkey": 2, "l_receiptdate": 4, "l_commitdate": 5},
                # Order 200: S1 late, S2 also late -> neither qualifies.
                {"l_orderkey": 200, "l_suppkey": 1, "l_receiptdate": 10, "l_commitdate": 5},
                {"l_orderkey": 200, "l_suppkey": 2, "l_receiptdate": 10, "l_commitdate": 5},
                # Order 300: S3 late, S2 has NULL receiptdate -> S3 MUST qualify under 2VL NOT EXISTS.
                {"l_orderkey": 300, "l_suppkey": 3, "l_receiptdate": 10, "l_commitdate": 5},
                {"l_orderkey": 300, "l_suppkey": 2, "l_receiptdate": None, "l_commitdate": 5},
            ],
        }
        exec_rows = [tuple(r) for r in execute(q21, tables=tables).rows]
        self.assertEqual(exec_rows, [("S1", 1), ("S3", 1)])

    # ------------------------------------------------------------------
    # Item #3: _promote_preceding_comma_joins in standalone unnest_subqueries
    # ------------------------------------------------------------------

    def test_item3_standalone_unnest_promotes_comma_joins_live(self) -> None:
        duck_and_sqlite_cases = [
            (
                "decorrelate EXISTS across comma join",
                "SELECT a.x, b.x FROM a, b "
                "WHERE EXISTS (SELECT 1 FROM c WHERE c.x = a.x) ORDER BY a.x, b.x",
            ),
            (
                "unnest IN across comma join",
                "SELECT a.x, b.x FROM a, b WHERE a.x IN (SELECT c.x AS x FROM c) ORDER BY a.x, b.x",
            ),
            (
                "scalar CROSS JOIN across comma join",
                "SELECT a.x, b.x FROM a, b "
                "WHERE a.x = (SELECT MIN(c.x) AS m FROM c) ORDER BY a.x, b.x",
            ),
            (
                "scalar CROSS JOIN + IN across comma join",
                "SELECT a.x, b.x FROM a, b "
                "WHERE a.x = (SELECT MIN(c.x) AS m FROM c) "
                "AND a.x IN (SELECT c.x AS x FROM c) ORDER BY a.x, b.x",
            ),
            (
                "comma join before LEFT JOIN with correlated EXISTS",
                "SELECT a.x, b.x, c.x FROM a, b LEFT JOIN c ON c.x = b.x "
                "WHERE EXISTS (SELECT 1 FROM d WHERE d.x = a.x) ORDER BY a.x, b.x, c.x",
            ),
        ]
        for label, sql in duck_and_sqlite_cases:
            with self.subTest(label=label):
                for dialect, conn in (("duckdb", self.dcon), ("sqlite", self.scon)):
                    expected = conn.execute(sql).fetchall()
                    unnested = unnest_subqueries(parse_one(sql, read=dialect), dialect=dialect)
                    _assert_tree_integrity(self, unnested)
                    actual = conn.execute(unnested.sql(dialect)).fetchall()
                    self.assertEqual(actual, expected)

        # DuckDB-specific cases: = ANY, locked comma before RIGHT JOIN, and comma before LATERAL.
        duck_only_cases = [
            (
                "unnest = ANY across comma join",
                "SELECT a.x, b.x FROM a, b "
                "WHERE a.x = ANY (SELECT c.x AS x FROM c) ORDER BY a.x, b.x",
                True,
            ),
            (
                "locked comma before RIGHT JOIN keeps a un-unnested",
                "SELECT a.x, c.x FROM a, b RIGHT JOIN c ON b.x = c.x "
                "WHERE EXISTS (SELECT 1 FROM d WHERE d.x = a.x) ORDER BY a.x, c.x",
                False,
            ),
            (
                "locked comma before RIGHT JOIN still unnests visible c without promoting comma",
                "SELECT a.x, b.x, c.x FROM a, b RIGHT JOIN c ON b.x = c.x "
                "WHERE EXISTS (SELECT 1 FROM d WHERE d.x = c.x) ORDER BY a.x, b.x, c.x",
                True,
            ),
            (
                "locked comma before RIGHT JOIN + trailing comma join promotes only trailing comma",
                "SELECT a.x, b.x, c.x, d.x FROM a, b RIGHT JOIN c ON b.x = c.x, d "
                "WHERE EXISTS (SELECT 1 FROM d AS d2 WHERE d2.x = c.x) ORDER BY a.x, b.x, c.x, d.x",
                True,
            ),
            (
                "comma join before LATERAL with correlated EXISTS",
                "SELECT a.x, l.v FROM a, LATERAL (SELECT a.x + 1 AS v) AS l "
                "WHERE EXISTS (SELECT 1 FROM c WHERE c.x = a.x) ORDER BY a.x",
                True,
            ),
        ]
        for label, sql, expect_unnested in duck_only_cases:
            with self.subTest(label=label):
                expected = self.dcon.execute(sql).fetchall()
                unnested = unnest_subqueries(parse_one(sql, read="duckdb"), dialect="duckdb")
                _assert_tree_integrity(self, unnested)
                unnested_sql = unnested.sql("duckdb")
                if expect_unnested:
                    self.assertIn("_u_0", unnested_sql)
                else:
                    self.assertNotIn("_u_0", unnested_sql)
                if "RIGHT JOIN" in sql:
                    # Locked comma before RIGHT JOIN must never be promoted to CROSS JOIN b.
                    self.assertIn("FROM a, b RIGHT JOIN", unnested_sql)
                actual = self.dcon.execute(unnested_sql).fetchall()
                self.assertEqual(actual, expected)

        # ON-clause decorrelate stop_index promotes only joins before the ON-owning join.
        on_sql = (
            "SELECT a.x, b.x, c.x, d.x FROM a, b "
            "JOIN c ON c.x = b.x AND EXISTS (SELECT 1 FROM d AS d2 WHERE d2.x = a.x), d"
        )
        on_unnested = unnest_subqueries(parse_one(on_sql))
        _assert_tree_integrity(self, on_unnested)
        on_sql_out = on_unnested.sql()
        self.assertIn("FROM a CROSS JOIN b LEFT JOIN", on_sql_out)
        self.assertTrue(on_sql_out.endswith(", d"))

    # ------------------------------------------------------------------
    # Item #4: LATERAL preceded by same-aliased SEMI / ANTI JOIN
    # ------------------------------------------------------------------

    def test_item4_lateral_after_same_aliased_semi_or_anti_join(self) -> None:
        cases = [
            (
                "plain column only on outer table after SEMI JOIN",
                """
                SELECT x.a, (
                  SELECT v.z FROM t0 AS u
                  SEMI JOIN t2 AS x ON x.a = u.a
                  CROSS JOIN LATERAL (SELECT x.b AS z) AS v
                  LIMIT 1
                ) AS r FROM t1 AS x ORDER BY x.a
                """,
                "TEXT",
            ),
            (
                "same-named column with different type (outer INT vs semi VARCHAR)",
                """
                SELECT x.a, (
                  SELECT v.z FROM t0 AS u
                  SEMI JOIN t2 AS x ON x.a = u.a
                  CROSS JOIN LATERAL (SELECT x.c AS z) AS v
                  LIMIT 1
                ) AS r FROM t1 AS x ORDER BY x.a
                """,
                "INT",
            ),
            (
                "struct dot field only on outer table after SEMI JOIN",
                """
                SELECT x.a, (
                  SELECT v.z FROM t0 AS u
                  SEMI JOIN t2 AS x ON x.a = u.a
                  CROSS JOIN LATERAL (SELECT x.rec.f AS z) AS v
                  LIMIT 1
                ) AS r FROM t1 AS x ORDER BY x.a
                """,
                "INT",
            ),
            (
                "LATERAL UNNEST referencing outer table after SEMI JOIN",
                """
                SELECT x.a, (
                  SELECT v.z FROM t0 AS u
                  SEMI JOIN t2 AS x ON x.a = u.a
                  CROSS JOIN LATERAL UNNEST([x.b]) AS v(z)
                  LIMIT 1
                ) AS r FROM t1 AS x ORDER BY x.a
                """,
                "TEXT",
            ),
            (
                "plain column on outer table after ANTI JOIN",
                """
                SELECT x.a, (
                  SELECT v.z FROM t0 AS u
                  ANTI JOIN t2 AS x ON x.a = u.a
                  CROSS JOIN LATERAL (SELECT x.b AS z) AS v
                  LIMIT 1
                ) AS r FROM t1 AS x ORDER BY x.a
                """,
                "TEXT",
            ),
            (
                "SEMI JOIN derived table (hoisted to CTE) + LATERAL plain column",
                """
                SELECT x.a, (
                  SELECT v.z FROM t0 AS u
                  SEMI JOIN (SELECT a, c FROM t2) AS x ON x.a = u.a
                  CROSS JOIN LATERAL (SELECT x.b AS z) AS v
                  LIMIT 1
                ) AS r FROM t1 AS x ORDER BY x.a
                """,
                "TEXT",
            ),
            (
                "SEMI JOIN derived table (hoisted to CTE) + LATERAL struct dot",
                """
                SELECT x.a, (
                  SELECT v.z FROM t0 AS u
                  SEMI JOIN (SELECT a, c FROM t2) AS x ON x.a = u.a
                  CROSS JOIN LATERAL (SELECT x.rec.f AS z) AS v
                  LIMIT 1
                ) AS r FROM t1 AS x ORDER BY x.a
                """,
                "INT",
            ),
        ]
        for label, sql, expected_type in cases:
            with self.subTest(label=label):
                expected = self.dcon.execute(sql).fetchall()
                opt = optimize(sql, schema=self.schema, dialect="duckdb")
                _assert_tree_integrity(self, opt)
                self.assertEqual(str(opt.selects[1].type), expected_type)
                actual = self.dcon.execute(opt.sql("duckdb")).fetchall()
                self.assertEqual(actual, expected)

        # Negative controls: SEMI JOIN RHS fields/columns must not leak into LATERAL.
        dot_only_on_semi = """
        SELECT x.a, (
          SELECT v.z FROM t0 AS u
          SEMI JOIN t2 AS x ON x.a = u.a
          CROSS JOIN LATERAL (SELECT x.rec.g AS z) AS v
          LIMIT 1
        ) AS r FROM t1 AS x
        """
        dot_opt = optimize(dot_only_on_semi, schema=self.schema, dialect="duckdb")
        # Outer t1.rec is STRUCT<f INT> (no .g), so .g must stay UNKNOWN, never t2's TEXT.
        self.assertEqual(str(dot_opt.selects[1].type), "UNKNOWN")

        for invalid_sql in (
            """
            SELECT x.a, (
              SELECT v.z FROM t0 AS u
              SEMI JOIN t2 AS x ON x.a = u.a
              CROSS JOIN LATERAL (SELECT x.d AS z) AS v
              LIMIT 1
            ) AS r FROM t1 AS x
            """,
            """
            SELECT x.a, (
              SELECT v.z FROM t0 AS u
              SEMI JOIN t2 AS x ON x.a = u.a
              CROSS JOIN LATERAL (SELECT d AS z) AS v
              LIMIT 1
            ) AS r FROM t1 AS x
            """,
        ):
            with self.subTest(invalid_sql=invalid_sql.strip()):
                with self.assertRaises(OptimizeError):
                    optimize(invalid_sql, schema=self.schema, dialect="duckdb")

    # ------------------------------------------------------------------
    # Item #5: _enclosing_join_target & _is_in_from_target TVF scoping
    # ------------------------------------------------------------------

    def test_item5_tvf_join_and_from_targets_do_not_leak_self_or_later_joins(self) -> None:
        live_cases = [
            (
                "correlated CTE inside JOIN TVF resolves k to outer t0, not later t3",
                """
                SELECT t0.a, (
                  SELECT COUNT(*)
                  FROM t1
                  CROSS JOIN my_tvf((WITH c AS (SELECT k FROM u1) SELECT k FROM c LIMIT 1)) AS g(range)
                  JOIN t3 ON t3.a = g.range
                ) AS cnt
                FROM t0 ORDER BY t0.a
                """,
                '"t0"."k"',
            ),
            (
                "doubly-nested subquery inside JOIN TVF resolves k to outer t0, not later t3",
                """
                SELECT t0.a, (
                  SELECT COUNT(*)
                  FROM t1
                  CROSS JOIN my_tvf((SELECT (SELECT k FROM u1 LIMIT 1) FROM u1 LIMIT 1)) AS g(range)
                  JOIN t3 ON t3.a = g.range
                ) AS cnt
                FROM t0 ORDER BY t0.a
                """,
                '"t0"."k"',
            ),
            (
                "JOIN TVF CTE referencing g resolves to outer t0.g (not TableColumn g)",
                """
                SELECT t0.a, (
                  SELECT COUNT(*)
                  FROM t1
                  CROSS JOIN my_tvf((WITH c AS (SELECT g FROM u1) SELECT g FROM c LIMIT 1)) AS g(range)
                  JOIN t3 ON t3.a = g.range
                ) AS cnt
                FROM t0 ORDER BY t0.a
                """,
                '"t0"."g"',
            ),
            (
                "JOIN TVF subquery referencing t3 resolves to outer t0.t3 (not TableColumn t3)",
                """
                SELECT t0.a, (
                  SELECT COUNT(*)
                  FROM t1
                  CROSS JOIN my_tvf((SELECT t3 FROM u1 LIMIT 1)) AS g(range)
                  JOIN t3 ON t3.a = g.range
                ) AS cnt
                FROM t0 ORDER BY t0.a
                """,
                '"t0"."t3"',
            ),
            (
                "FROM TVF subquery referencing g resolves to outer t0.g",
                """
                SELECT t0.a, (
                  SELECT COUNT(*)
                  FROM my_tvf((SELECT g FROM u1 LIMIT 1)) AS g(range)
                  JOIN t3 ON t3.a = g.range
                ) AS cnt
                FROM t0 ORDER BY t0.a
                """,
                '"t0"."g"',
            ),
            (
                "FROM TVF subquery referencing t3 resolves to outer t0.t3",
                """
                SELECT t0.a, (
                  SELECT COUNT(*)
                  FROM my_tvf((SELECT t3 FROM u1 LIMIT 1)) AS g(range)
                  JOIN t3 ON t3.a = g.range
                ) AS cnt
                FROM t0 ORDER BY t0.a
                """,
                '"t0"."t3"',
            ),
            (
                "FROM TVF HAVING MAX(k + y) resolves k to outer t0.k, not later t3.k",
                """
                SELECT t0.a, (
                  SELECT COUNT(*)
                  FROM my_tvf((SELECT y AS k FROM u1 GROUP BY y HAVING MAX(k + y) > 0 LIMIT 1)) AS g(range)
                  JOIN t3 ON t3.a = g.range
                ) AS cnt
                FROM t0 ORDER BY t0.a
                """,
                '"t0"."k"',
            ),
            (
                "JOIN ON subquery referencing t3 resolves to outer t0.t3 without cycle error",
                """
                SELECT t0.a, (
                  SELECT COUNT(*)
                  FROM t1
                  JOIN t1 AS t2 ON t2.a = (SELECT t3 FROM u1 LIMIT 1)
                  JOIN t3 ON t3.a = t2.a
                ) AS cnt
                FROM t0 ORDER BY t0.a
                """,
                '"t0"."t3"',
            ),
            (
                "positive control: preceding source t1.p IS visible inside JOIN TVF CTE",
                """
                SELECT t0.a, (
                  SELECT COUNT(*)
                  FROM t1
                  CROSS JOIN my_tvf((WITH c AS (SELECT p FROM u1) SELECT p FROM c LIMIT 1)) AS g(range)
                  JOIN t3 ON t3.a = g.range
                ) AS cnt
                FROM t0 ORDER BY t0.a
                """,
                '"t1"."p"',
            ),
        ]
        for label, sql, must_contain in live_cases:
            with self.subTest(label=label):
                expected = self.dcon.execute(sql).fetchall()
                opt = optimize(sql, schema=self.schema, dialect="duckdb")
                _assert_tree_integrity(self, opt)
                opt_sql = opt.sql("duckdb")
                self.assertIn(must_contain, opt_sql)
                self.assertEqual(list(opt.find_all(exp.TableColumn)), [])
                actual = self.dcon.execute(opt_sql).fetchall()
                self.assertEqual(actual, expected)

        # Negative controls: TVF's own alias/column and later JOIN must not resolve when absent from outer scope.
        for bad_sql in (
            """
            SELECT COUNT(*)
            FROM t1
            CROSS JOIN my_tvf((WITH c AS (SELECT range FROM u1) SELECT range FROM c LIMIT 1)) AS g(range)
            JOIN t3 ON t3.a = g.range
            """,
            """
            SELECT COUNT(*)
            FROM t1
            CROSS JOIN my_tvf((WITH c AS (SELECT t3 FROM u1) SELECT t3 FROM c LIMIT 1)) AS g(range)
            JOIN t3 ON t3.a = g.range
            """,
            """
            SELECT COUNT(*)
            FROM my_tvf((WITH c AS (SELECT k FROM u1) SELECT k FROM c LIMIT 1)) AS g(range)
            JOIN t3 ON t3.a = g.range
            """,
        ):
            with self.subTest(bad_sql=bad_sql.strip()):
                with self.assertRaises(OptimizeError):
                    optimize(bad_sql, schema=self.schema, dialect="duckdb")

    # ------------------------------------------------------------------
    # Item #6: bare UNNEST([st.rec]) AS v(rec) over ARRAY<STRUCT<rec, g>>
    # ------------------------------------------------------------------

    def test_item6_bare_unnest_struct_alias_collision(self) -> None:
        duck_cases = [
            (
                "SELECT v.rec.rec, v.rec.g FROM st, UNNEST([st.rec]) AS v(rec) ORDER BY st.id",
                ["INT", "TEXT"],
            ),
            (
                "SELECT v.rec.rec, v.rec.g FROM st CROSS JOIN LATERAL UNNEST([st.rec]) AS v(rec) ORDER BY st.id",
                ["INT", "TEXT"],
            ),
            (
                "SELECT v.rec, v.g FROM st, UNNEST([st.rec]) AS v ORDER BY st.id",
                ["INT", "TEXT"],
            ),
            (
                "SELECT v.rec.rec, v.ord FROM st, UNNEST([st.rec]) WITH ORDINALITY AS v(rec, ord) ORDER BY st.id",
                ["INT", "BIGINT"],
            ),
        ]
        for sql, expected_types in duck_cases:
            with self.subTest(sql=sql):
                expected = self.dcon.execute(sql).fetchall()
                opt = optimize(sql, schema=self.schema, dialect="duckdb")
                _assert_tree_integrity(self, opt)
                self.assertEqual([str(s.type) for s in opt.selects], expected_types)
                actual = self.dcon.execute(opt.sql("duckdb")).fetchall()
                self.assertEqual(actual, expected)

        # Selecting the aliased struct column directly must have STRUCT type, not field type INT.
        struct_sel = optimize(
            "SELECT v.rec FROM st, UNNEST([st.rec]) AS v(rec)",
            schema=self.schema,
            dialect="duckdb",
        )
        self.assertTrue(struct_sel.selects[0].is_type(exp.DType.STRUCT))

        # Postgres and Trino explicit table+column alias AS v(rec).
        for dialect, sql in (
            ("postgres", "SELECT v.rec.rec, v.rec.g FROM st, UNNEST(st.arr) AS v(rec)"),
            ("trino", "SELECT v.rec.rec, v.rec.g FROM st CROSS JOIN UNNEST(st.arr) AS v(rec)"),
        ):
            with self.subTest(dialect=dialect):
                opt = optimize(sql, schema=self.schema, dialect=dialect)
                _assert_tree_integrity(self, opt)
                self.assertEqual([str(s.type) for s in opt.selects], ["INT", "VARCHAR"])

        # BigQuery tableless UNNEST(st.arr) AS rec keeps struct field lookup via setdefault.
        bq_fields = optimize(
            "SELECT rec.rec, rec.g FROM st, UNNEST(st.arr) AS rec",
            schema=self.schema,
            dialect="bigquery",
        )
        self.assertEqual([str(s.type) for s in bq_fields.selects], ["INT", "VARCHAR"])

        bq_whole = optimize(
            "SELECT rec FROM st, UNNEST(st.arr) AS rec",
            schema=self.schema,
            dialect="bigquery",
        )
        self.assertTrue(bq_whole.selects[0].is_type(exp.DType.STRUCT))

    # ------------------------------------------------------------------
    # Item #7: _expand_alias_refs lazy cache + Scope traversal invariants
    # ------------------------------------------------------------------

    def test_item7_expand_alias_refs_agg_window_guards_and_scope_guards(self) -> None:
        # Aggregate alias: expanded in HAVING and OVER(...), NOT in GROUP BY or nested SUM().
        agg_sql = (
            "SELECT a.x, SUM(a.y) AS s, SUM(s) OVER () AS ws "
            "FROM a GROUP BY a.x HAVING s > 0 AND s < 1000 ORDER BY a.x"
        )
        agg_expected = self.dcon.execute(agg_sql).fetchall()
        agg_opt = optimize(agg_sql, schema=self.schema, dialect="duckdb")
        _assert_tree_integrity(self, agg_opt)
        self.assertEqual(self.dcon.execute(agg_opt.sql("duckdb")).fetchall(), agg_expected)

        # Aggregate alias shadowing a table column in GROUP BY must resolve to the column, not SUM().
        gb_sql = "SELECT a.x, SUM(a.y) AS y FROM a GROUP BY a.x, y ORDER BY a.x, y"
        gb_expected = self.dcon.execute(gb_sql).fetchall()
        gb_opt = optimize(gb_sql, schema=self.schema, dialect="duckdb")
        _assert_tree_integrity(self, gb_opt)
        self.assertNotIn('GROUP BY "a"."x", SUM', gb_opt.sql("duckdb"))
        self.assertEqual(self.dcon.execute(gb_opt.sql("duckdb")).fetchall(), gb_expected)

        # Window alias: expanded in QUALIFY / outer expr, NOT in WHERE / GROUP BY / HAVING / nested OVER.
        win_sql = (
            "SELECT a.x, ROW_NUMBER() OVER (ORDER BY a.x) AS rn, rn + 1 AS rn2 "
            "FROM a QUALIFY rn >= 1 AND rn <= 3 ORDER BY a.x"
        )
        win_expected = self.dcon.execute(win_sql).fetchall()
        win_opt = optimize(win_sql, schema=self.schema, dialect="duckdb")
        _assert_tree_integrity(self, win_opt)
        self.assertEqual(self.dcon.execute(win_opt.sql("duckdb")).fetchall(), win_expected)

        # Window alias shadowing a table column inside another window / named WINDOW must resolve to the column, not nest OVER.
        win_guard_sql = (
            "SELECT a.x, SUM(a.y) OVER (ORDER BY a.x) AS y, "
            "SUM(y) OVER w_ref AS w2 "
            "FROM a WINDOW w_ref AS (ORDER BY a.x) ORDER BY a.x"
        )
        win_guard_expected = self.dcon.execute(win_guard_sql).fetchall()
        win_guard_opt = optimize(win_guard_sql, schema=self.schema, dialect="duckdb")
        _assert_tree_integrity(self, win_guard_opt)
        self.assertEqual(
            self.dcon.execute(win_guard_opt.sql("duckdb")).fetchall(), win_guard_expected
        )
        win_guard_qual = qualify(
            parse_one(win_guard_sql, read="duckdb"), schema=self.schema, dialect="duckdb"
        )
        self.assertIn('SUM("a"."y") OVER "w_ref"', win_guard_qual.sql("duckdb"))

        # Scope._traverse_tables & Scope.external_columns with empty vs populated cte/udtf/nested joins.
        simple_scope = build_scope(parse_one("SELECT a.x FROM a"))
        assert simple_scope is not None
        self.assertEqual(simple_scope.external_columns, [])

        nested_scope = build_scope(
            parse_one(
                "SELECT a.x, (WITH c AS (SELECT a.x AS v FROM b) "
                "SELECT l.z FROM (b JOIN d ON b.x = d.x) CROSS JOIN LATERAL (SELECT a.y AS z) AS l) "
                "FROM a"
            )
        )
        assert nested_scope is not None
        self.assertEqual(nested_scope.external_columns, [])
        sub_scope = nested_scope.subquery_scopes[0]
        ext_names = {(col.table, col.name) for col in sub_scope.external_columns}
        self.assertEqual(ext_names, {("a", "x"), ("a", "y")})


if __name__ == "__main__":
    unittest.main()
