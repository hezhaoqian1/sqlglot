from __future__ import annotations

import sqlite3
import unittest

import duckdb

from sqlglot import exp, parse_one
from sqlglot.executor import execute
from sqlglot.optimizer import optimize
from sqlglot.optimizer.annotate_types import annotate_types
from sqlglot.optimizer.simplify import Simplifier, simplify


class TestOptSimp1Simplify(unittest.TestCase):
    def setUp(self) -> None:
        self.duck = duckdb.connect()
        self.duck.execute(
            """
            CREATE TABLE nn (
                a INT NOT NULL,
                b INT NOT NULL,
                d DOUBLE NOT NULL,
                big_id BIGINT NOT NULL,
                max_i32 INT NOT NULL,
                s VARCHAR COLLATE NOCASE NOT NULL
            );
            INSERT INTO nn VALUES
                (1, 1, 1.0, 5, 2147483647, 'A'),
                (5, 5, 0.0, 5, 10, 'a'),
                (5, 2, CAST('-0.0' AS DOUBLE), 6, 10, 'B'),
                (2, 1, 9007199254740992.0, 7, 10, 'b');

            CREATE TABLE t (x INT, y INT, s VARCHAR, d DATE, ts TIMESTAMP, b BOOLEAN);
            INSERT INTO t VALUES
                (0, 1, 'a', DATE '2021-01-01', TIMESTAMP '2021-01-01 00:00:00', TRUE),
                (1, 2, 'A', DATE '2021-06-15', TIMESTAMP '2021-06-15 12:00:00', FALSE),
                (2, 0, 'b', DATE '2022-01-01', TIMESTAMP '2022-01-01 00:00:00', NULL),
                (10, 5, 'z', DATE '2023-01-01', TIMESTAMP '2023-01-01 00:00:00', TRUE),
                (NULL, NULL, NULL, NULL, NULL, NULL),
                (-2, 3, 'B', DATE '2020-12-31', TIMESTAMP '2020-12-31 23:59:59', TRUE);

            CREATE TABLE pts (ts TIMESTAMP);
            INSERT INTO pts VALUES
                ('2021-01-01 00:00:00.5'),
                ('2021-01-01 00:00:01.0'),
                ('2021-01-01 00:00:01.5'),
                ('2021-01-01 00:00:02.0');

            CREATE TABLE big2 (x BIGINT, y BIGINT);
            INSERT INTO big2 VALUES
                (9007199254740993, 0),
                (NULL, 9007199254740993),
                (NULL, NULL);
            """
        )
        self.duck_schema: dict[str, dict[str, str | exp.DataType]] = {
            "nn": {
                "a": exp.DataType.build("INT", nullable=False),
                "b": exp.DataType.build("INT", nullable=False),
                "d": exp.DataType.build("DOUBLE", nullable=False),
                "big_id": exp.DataType.build("BIGINT", nullable=False),
                "max_i32": exp.DataType.build("INT", nullable=False),
                "s": exp.DataType.build("VARCHAR", nullable=False),
            },
            "t": {
                "x": "INT",
                "y": "INT",
                "s": "VARCHAR",
                "d": "DATE",
                "ts": "TIMESTAMP",
                "b": "BOOLEAN",
            },
            "pts": {"ts": "TIMESTAMP"},
            "big2": {"x": "BIGINT", "y": "BIGINT"},
        }

        self.sqlite = sqlite3.connect(":memory:")
        self.sqlite.executescript(
            """
            CREATE TABLE nn (
                a INTEGER NOT NULL,
                b INTEGER NOT NULL,
                d REAL NOT NULL,
                s TEXT COLLATE NOCASE NOT NULL
            );
            INSERT INTO nn VALUES
                (1, 1, 1.0, 'A'),
                (5, 5, 0.0, 'a'),
                (5, 2, 0.0, 'B'),
                (2, 1, 9007199254740992.0, 'b');

            CREATE TABLE t (x INTEGER, y INTEGER, s TEXT, b INTEGER);
            INSERT INTO t VALUES
                (0, 1, 'a', 1),
                (1, 2, 'A', 0),
                (2, 0, '1', NULL),
                (10, 5, 'z', 1),
                (NULL, NULL, NULL, NULL),
                (-2, 3, 'B', 1);
            """
        )
        self.sqlite_schema: dict[str, dict[str, str | exp.DataType]] = {
            "nn": {
                "a": exp.DataType.build("INTEGER", nullable=False),
                "b": exp.DataType.build("INTEGER", nullable=False),
                "d": exp.DataType.build("REAL", nullable=False),
                "s": exp.DataType.build("TEXT", nullable=False),
            },
            "t": {"x": "INTEGER", "y": "INTEGER", "s": "TEXT", "b": "INTEGER"},
        }

    def tearDown(self) -> None:
        self.duck.close()
        self.sqlite.close()

    def _assert_tree_parent_integrity(self, root: exp.Expr) -> None:
        seen_ids: set[int] = set()
        for node in root.walk():
            node_id = id(node)
            self.assertNotIn(node_id, seen_ids, f"Shared AST node detected: {node.sql()!r}")
            seen_ids.add(node_id)
            for arg_key, arg in node.args.items():
                if isinstance(arg, exp.Expr):
                    self.assertIs(arg.parent, node, f"{arg!r} parent mismatch")
                    self.assertEqual(arg.arg_key, arg_key)
                    self.assertIsNone(arg.index)
                elif isinstance(arg, list):
                    for idx, child in enumerate(arg):
                        if isinstance(child, exp.Expr):
                            self.assertIs(child.parent, node, f"{child!r} list parent mismatch")
                            self.assertEqual(child.arg_key, arg_key)
                            self.assertEqual(child.index, idx)

    def _assert_duck_equiv(
        self,
        sql: str,
        *,
        constant_propagation: bool = False,
        coalesce_simplification: bool = False,
        check_optimize: bool = False,
    ) -> str:
        expected = self.duck.execute(sql).fetchall()
        ast = annotate_types(
            parse_one(sql, read="duckdb"), schema=self.duck_schema, dialect="duckdb"
        )
        simplified = simplify(
            ast,
            constant_propagation=constant_propagation,
            coalesce_simplification=coalesce_simplification,
            dialect="duckdb",
        )
        self._assert_tree_parent_integrity(simplified)
        simp_sql = simplified.sql("duckdb")
        actual = self.duck.execute(simp_sql).fetchall()
        self.assertEqual(actual, expected, f"ORIG: {sql}\nSIMP: {simp_sql}")

        if check_optimize:
            opt = optimize(parse_one(sql, read="duckdb"), schema=self.duck_schema, dialect="duckdb")
            opt_sql = opt.sql("duckdb")
            self.assertEqual(
                self.duck.execute(opt_sql).fetchall(),
                expected,
                f"ORIG: {sql}\nOPT:  {opt_sql}",
            )
        return simp_sql

    def _assert_sqlite_equiv(
        self,
        sql: str,
        *,
        constant_propagation: bool = False,
        coalesce_simplification: bool = False,
        check_optimize: bool = False,
    ) -> str:
        expected = self.sqlite.execute(sql).fetchall()
        ast = annotate_types(
            parse_one(sql, read="sqlite"), schema=self.sqlite_schema, dialect="sqlite"
        )
        simplified = simplify(
            ast,
            constant_propagation=constant_propagation,
            coalesce_simplification=coalesce_simplification,
            dialect="sqlite",
        )
        self._assert_tree_parent_integrity(simplified)
        simp_sql = simplified.sql("sqlite")
        actual = self.sqlite.execute(simp_sql).fetchall()
        self.assertEqual(actual, expected, f"ORIG: {sql}\nSIMP: {simp_sql}")

        if check_optimize:
            opt = optimize(
                parse_one(sql, read="sqlite"), schema=self.sqlite_schema, dialect="sqlite"
            )
            opt_sql = opt.sql("sqlite")
            self.assertEqual(
                self.sqlite.execute(opt_sql).fetchall(),
                expected,
                f"ORIG: {sql}\nOPT:  {opt_sql}",
            )
        return simp_sql

    def test_area1_simplify_concat_edge_cases_and_live_execution(self) -> None:
        # Empty CONCAT_WS() must not crash with IndexError; empty CONCAT() stays safe
        empty_ws = simplify(exp.ConcatWs(expressions=[]))
        self.assertIsInstance(empty_ws, exp.ConcatWs)
        empty_concat = simplify(exp.Concat(expressions=[]))
        self.assertIsInstance(empty_concat, exp.Concat)

        # Separator-only CONCAT_WS('-') must NOT evaluate to '-'
        sep_only = simplify(parse_one("CONCAT_WS('-')"))
        self.assertNotEqual(sep_only.sql(), "'-'")
        self.assertEqual(sep_only.sql(), "CONCAT_WS('-')")

        # Live sqlglot.executor proof: CONCAT_WS('-') must return '' (not '-')
        exec_table = execute(parse_one("SELECT CONCAT_WS('-') AS c"), tables={})
        self.assertEqual(exec_table.rows, [("",)])

        # Hive/Spark ConcatWs flatten=True argument must be preserved after merging literals
        hive_ws = parse_one("CONCAT_WS('-', a, 'b', 'c')", read="hive")
        self.assertTrue(hive_ws.args.get("flatten"))
        hive_simp = simplify(hive_ws, dialect="hive")
        self.assertEqual(hive_simp.sql("hive"), "CONCAT_WS('-', a, 'b-c')")
        self.assertTrue(hive_simp.args.get("flatten"))

        # Postgres ARRAY || elem || elem is NOT associative with string concatenation
        # (including Paren-wrapped Array and unannotated/Paren-wrapped Cast(... AS ARRAY))
        for pg_sql, expected_sql in (
            ("SELECT ARRAY['x'] || 'a' || 'b'", "SELECT ARRAY['x'] || 'a' || 'b'"),
            ("SELECT (ARRAY['x']) || 'a' || 'b'", "SELECT ARRAY['x'] || 'a' || 'b'"),
            (
                "SELECT CAST('{x}' AS TEXT[]) || 'a' || 'b'",
                "SELECT CAST('{x}' AS TEXT[]) || 'a' || 'b'",
            ),
            (
                "SELECT (CAST('{x}' AS TEXT[])) || 'a' || 'b'",
                "SELECT CAST('{x}' AS TEXT[]) || 'a' || 'b'",
            ),
        ):
            with self.subTest(pg_array_dpipe=pg_sql):
                self.assertEqual(
                    simplify(parse_one(pg_sql, read="postgres"), dialect="postgres").sql(
                        "postgres"
                    ),
                    expected_sql,
                )
        pg_arr_col = annotate_types(
            parse_one("SELECT t.arr || 'a' || 'b' FROM t", read="postgres"),
            schema={"t": {"arr": "ARRAY<TEXT>"}},
            dialect="postgres",
        )
        self.assertEqual(
            simplify(pg_arr_col, dialect="postgres").sql("postgres"),
            "SELECT t.arr || 'a' || 'b' FROM t",
        )

        # Positive controls: valid string concatenations still simplify and match live DuckDB
        self.assertEqual(self._assert_duck_equiv("SELECT CONCAT_WS('-', 'a', 'b')"), "SELECT 'a-b'")
        self.assertEqual(self._assert_duck_equiv("SELECT CONCAT_WS('-', 'a')"), "SELECT 'a'")
        self.assertEqual(
            self._assert_duck_equiv("SELECT CONCAT_WS('-', t.s, 'a', 'b') FROM t ORDER BY t.x"),
            "SELECT CONCAT_WS('-', t.s, 'a-b') FROM t ORDER BY t.x",
        )
        self.assertEqual(
            self._assert_duck_equiv("SELECT 'a' || 'b' || t.s FROM t ORDER BY t.x"),
            "SELECT 'ab' || t.s FROM t ORDER BY t.x",
        )
        self.assertEqual(self._assert_duck_equiv("SELECT CONCAT('a', 'b', 'c')"), "SELECT 'abc'")

    def test_area2_propagate_constants_nested_conjuncts_and_types_live(self) -> None:
        # Must NOT extract EQ from non-top-level conjuncts (NOT, = FALSE, IS FALSE, CASE, Func)
        nested_queries = [
            "SELECT nn.a, nn.b FROM nn WHERE NOT (nn.a = 5) AND nn.b = nn.a ORDER BY nn.a, nn.b",
            "SELECT nn.a, nn.b FROM nn WHERE (nn.a = 5) = FALSE AND nn.b = nn.a ORDER BY nn.a, nn.b",
            "SELECT nn.a, nn.b FROM nn WHERE (nn.a = 5) IS FALSE AND nn.b = nn.a ORDER BY nn.a, nn.b",
            "SELECT nn.a, nn.b FROM nn WHERE CASE nn.a = 5 WHEN FALSE THEN TRUE ELSE FALSE END AND nn.b = nn.a ORDER BY nn.a, nn.b",
            "SELECT nn.a, nn.b FROM nn WHERE CASE WHEN nn.b = 1 THEN TRUE ELSE nn.a = 5 END AND nn.b = nn.a ORDER BY nn.a, nn.b",
            "SELECT nn.a, nn.b FROM nn WHERE GREATEST(nn.a = 5, TRUE) AND nn.b = nn.a ORDER BY nn.a, nn.b",
            "SELECT nn.a, nn.b FROM nn WHERE COALESCE(NULLIF(nn.a = 5, FALSE), TRUE) AND nn.b = nn.a ORDER BY nn.a, nn.b",
        ]
        for sql in nested_queries:
            with self.subTest(duck_nested=sql):
                self._assert_duck_equiv(sql, constant_propagation=True)

        # Must NOT propagate across DOUBLE / precision / -0.0 / decimal / BIGINT / COLLATE
        duck_type_queries = [
            "SELECT nn.d FROM nn WHERE nn.d = 9007199254740993 AND nn.d = 9007199254740992",
            "SELECT nn.d FROM nn WHERE nn.d = 1 AND typeof(nn.d) = 'DOUBLE'",
            "SELECT nn.d FROM nn WHERE nn.d = 0 AND CAST(1.0 AS DOUBLE) / nn.d < 0",
            "SELECT nn.d FROM nn WHERE nn.d = 0 AND ATAN2(nn.d, CAST(-1.0 AS DOUBLE)) < 0",
            "SELECT nn.d FROM nn WHERE nn.d = 0 AND CAST(nn.d AS VARCHAR) = '-0.0'",
            "SELECT nn.a FROM nn WHERE nn.a = 1.0 AND typeof(nn.a) = 'INTEGER'",
            "SELECT nn.big_id FROM nn WHERE nn.big_id = 5 AND typeof(nn.big_id) = 'BIGINT'",
            "SELECT nn.big_id FROM nn WHERE nn.big_id = 5 AND nn.big_id + nn.max_i32 = 2147483652",
            "SELECT nn.s FROM nn WHERE nn.s = 'a' AND ASCII(nn.s) = 65",
        ]
        for sql in duck_type_queries:
            with self.subTest(duck_type=sql):
                self._assert_duck_equiv(sql, constant_propagation=True)

        # SQLite flexible typing & collation safety under constant_propagation=True
        sqlite_type_queries = [
            "SELECT nn.a FROM nn WHERE nn.a = 1.0 AND nn.a / 2 = 0",
            "SELECT nn.d FROM nn WHERE nn.d = 1 AND nn.d / 2 = 0.5",
            "SELECT nn.s FROM nn WHERE nn.s = 'a' AND nn.s = 'A' COLLATE BINARY",
        ]
        for sql in sqlite_type_queries:
            with self.subTest(sqlite_type=sql):
                self._assert_sqlite_equiv(sql, constant_propagation=True)

        # annotate_new_expressions=False folds `1 + 4` to unannotated Literal(5) (r.type is None):
        # must still respect BIGINT width and NOT propagate INT32 literal into BIGINT column
        big_unannot_sql = (
            "SELECT nn.big_id FROM nn WHERE nn.big_id = 1 + 4 AND typeof(nn.big_id) = 'BIGINT'"
        )
        big_unannot_ast = annotate_types(
            parse_one(big_unannot_sql, read="duckdb"),
            schema=self.duck_schema,
            dialect="duckdb",
        )
        big_unannot_simp = (
            Simplifier(dialect="duckdb", annotate_new_expressions=False)
            .simplify(big_unannot_ast, constant_propagation=True)
            .sql("duckdb")
        )
        self.assertEqual(
            self.duck.execute(big_unannot_simp).fetchall(),
            self.duck.execute(big_unannot_sql).fetchall(),
            f"ORIG: {big_unannot_sql}\nSIMP: {big_unannot_simp}",
        )

        # propagate_constants must NOT replace Lambda parameters or shadowed body Column refs
        for replace_param in (True, False):
            with self.subTest(lambda_replace_param=replace_param):
                lam_ast = parse_one(
                    "a = 5 AND LIST_TRANSFORM([1, 2], LAMBDA a : a + 1) = [2, 3]",
                    read="duckdb",
                )
                lam = lam_ast.find(exp.Lambda)
                assert lam is not None
                if replace_param:
                    lam.set("expressions", [exp.column("a")])
                lam.this.set("this", exp.column("a"))
                for col in lam_ast.find_all(exp.Column):
                    col.type = exp.DataType.build("INT", nullable=False)
                    col.meta["nonnull"] = True
                lam_simp = simplify(lam_ast, constant_propagation=True, dialect="duckdb").sql(
                    "duckdb"
                )
                self.assertIn("LAMBDA a : a + 1", lam_simp)

        # Positive controls: matching NOT NULL integer propagation still fires!
        pos1 = self._assert_duck_equiv(
            "SELECT nn.a = 5 AND nn.b = nn.a AS r FROM nn ORDER BY nn.a, nn.b",
            constant_propagation=True,
        )
        self.assertIn("nn.b = 5", pos1)
        pos2 = self._assert_duck_equiv(
            "SELECT nn.a = 5 AND nn.a + nn.b = 7 AS r FROM nn ORDER BY nn.a, nn.b",
            constant_propagation=True,
        )
        self.assertIn("nn.b = 2", pos2)

    def test_area3_collate_comparisons_absorb_ast_and_agg_connectors_live(self) -> None:
        # _simplify_comparison must NOT apply binary ASCII ordering to COLLATE expressions
        for sql in (
            "SELECT t.s FROM t WHERE CAST(t.s COLLATE NOCASE AS VARCHAR) = 'a' AND CAST(t.s COLLATE NOCASE AS VARCHAR) <> 'A' ORDER BY t.s",
            "SELECT t.s FROM t WHERE CAST(t.s COLLATE NOCASE AS VARCHAR) > 'B' AND CAST(t.s COLLATE NOCASE AS VARCHAR) > 'a' ORDER BY t.s",
        ):
            with self.subTest(duck_collate=sql):
                self._assert_duck_equiv(sql, check_optimize=True)

        for sql in (
            "SELECT t.s FROM t WHERE CAST(t.s COLLATE NOCASE AS TEXT) = 'a' AND CAST(t.s COLLATE NOCASE AS TEXT) <> 'A' ORDER BY t.s",
            "SELECT t.s FROM t WHERE CAST(t.s COLLATE NOCASE AS TEXT) > 'B' AND CAST(t.s COLLATE NOCASE AS TEXT) > 'a' ORDER BY t.s",
        ):
            with self.subTest(sqlite_collate=sql):
                self._assert_sqlite_equiv(sql, check_optimize=True)

        # Explicitly typed Collate node must also NOT simplify across case-sensitive inequality
        typed_collate = parse_one(
            "SELECT t.s FROM t WHERE t.s COLLATE NOCASE = 'a' AND t.s COLLATE NOCASE <> 'A'",
            read="duckdb",
        )
        for col_node in typed_collate.find_all(exp.Collate):
            col_node.type = exp.DataType.build("VARCHAR")
        typed_simp = simplify(typed_collate, dialect="duckdb").sql("duckdb")
        self.assertIn("<> 'A'", typed_simp)

        # absorb_and_eliminate must NOT share the same complement AST node across two replace() calls
        for expr_sql in (
            "(x IS NULL AND y IS NULL) OR (x IS NULL AND NOT y IS NULL) OR (y IS NULL AND NOT x IS NULL)",
            "((a = 1) AND x IS NULL) OR ((a = 1) AND NOT x IS NULL)",
        ):
            with self.subTest(absorb_ast=expr_sql):
                annotated = annotate_types(parse_one(expr_sql))
                eliminated = Simplifier().absorb_and_eliminate(annotated)
                self._assert_tree_parent_integrity(eliminated)

        # simplify_connectors, remove_complements, _simplify_comparison, and absorb_and_eliminate
        # must NOT drop in-scope AggFunc or set-returning functions (UDTF / UNNEST)
        for sql in (
            "SELECT TRUE OR MAX(t.x) > 0 FROM t",
            "SELECT FALSE AND MAX(t.x) > 0 FROM t",
            "SELECT TRUE OR MAX(t.x) > 0 FROM t WHERE FALSE",
            "SELECT FALSE AND MAX(t.x) > 0 FROM t WHERE FALSE",
            "SELECT TRUE OR UNNEST([TRUE, FALSE])",
            "SELECT FALSE AND UNNEST([TRUE, FALSE])",
            "SELECT (MAX(t.x) IS NULL) AND NOT (MAX(t.x) IS NULL) FROM t",
            "SELECT (MAX(t.x) IS NULL) OR NOT (MAX(t.x) IS NULL) FROM t WHERE FALSE",
            "SELECT (t.x > 0) AND ((t.x > 0) OR UNNEST([TRUE, FALSE])) FROM t",
            "SELECT (t.x = 1 AND UNNEST([TRUE, FALSE]) IS NULL) OR (t.x = 1 AND NOT (UNNEST([TRUE, FALSE]) IS NULL)) FROM t",
            "SELECT (MAX(t.x) > 0) AND ((MAX(t.x) > 0) OR UNNEST([TRUE, FALSE])) FROM t",
        ):
            with self.subTest(duck_conn_agg=sql):
                self._assert_duck_equiv(sql, check_optimize=True)

        # _simplify_comparison must NOT fold nonnull AggFunc contradictions to FALSE
        for count_sql in (
            "SELECT COUNT(t.x) > 1 AND COUNT(t.x) < 0 FROM t",
            "SELECT COUNT(t.x) > 1 AND COUNT(t.x) < 0 FROM t WHERE FALSE",
        ):
            with self.subTest(duck_nonnull_count_cmp=count_sql):
                cnt_ast = annotate_types(
                    parse_one(count_sql, read="duckdb"),
                    schema=self.duck_schema,
                    dialect="duckdb",
                )
                for cmp_node in cnt_ast.find_all((exp.GT, exp.LT)):
                    cmp_node.meta["nonnull"] = True
                cnt_simp = simplify(cnt_ast, dialect="duckdb").sql("duckdb")
                self.assertEqual(
                    self.duck.execute(cnt_simp).fetchall(),
                    self.duck.execute(count_sql).fetchall(),
                    f"ORIG: {count_sql}\nSIMP: {cnt_simp}",
                )

        # Window-wrapped AggFunc (including IgnoreNulls/Filter/Paren) is NOT a query-level agg
        win_sql = "SELECT TRUE OR ARRAY_AGG(t.x) IGNORE NULLS OVER () IS NULL FROM t"
        win_simp = simplify(
            annotate_types(
                parse_one(win_sql, read="duckdb"), schema=self.duck_schema, dialect="duckdb"
            ),
            dialect="duckdb",
        ).sql("duckdb")
        self.assertEqual(win_simp, "SELECT TRUE FROM t")

        for sql in (
            "SELECT TRUE OR MAX(t.x) > 0 FROM t",
            "SELECT FALSE AND MAX(t.x) > 0 FROM t",
            "SELECT TRUE OR MAX(t.x) > 0 FROM t WHERE FALSE",
            "SELECT (MAX(t.x) IS NULL) AND NOT (MAX(t.x) IS NULL) FROM t",
            "SELECT (MAX(t.x) IS NULL) OR NOT (MAX(t.x) IS NULL) FROM t WHERE FALSE",
        ):
            with self.subTest(sqlite_conn_agg=sql):
                self._assert_sqlite_equiv(sql, check_optimize=True)

        # Positive controls: plain uncollated string comparisons & non-agg connectors still simplify
        self.assertEqual(
            self._assert_duck_equiv("SELECT t.s FROM t WHERE t.s > 'a' AND t.s > 'b' ORDER BY t.s"),
            "SELECT t.s FROM t WHERE t.s > 'b' ORDER BY t.s",
        )
        self.assertEqual(
            self._assert_duck_equiv("SELECT TRUE OR t.x > 0 FROM t"),
            "SELECT TRUE FROM t",
        )
        self.assertEqual(
            self._assert_duck_equiv("SELECT TRUE OR (SELECT MAX(t2.x) FROM t AS t2) > 0 FROM t"),
            "SELECT TRUE FROM t",
        )

    def test_area4_between_datetrunc_not_and_parens_precedence_live(self) -> None:
        # rewrite_between precedence under IS NULL / IS FALSE / IS NOT TRUE / IS NOT NULL / = FALSE
        duck_prec_queries = [
            "SELECT t.x, t.x BETWEEN 1 AND 5 IS NULL FROM t ORDER BY t.x",
            "SELECT t.x, t.x BETWEEN 1 AND 5 IS FALSE FROM t ORDER BY t.x",
            "SELECT t.x, t.x BETWEEN 1 AND 5 IS NOT TRUE FROM t ORDER BY t.x",
            "SELECT t.x, t.x BETWEEN 1 AND 5 IS NOT NULL FROM t ORDER BY t.x",
            "SELECT t.x, t.x BETWEEN 1 AND 5 = FALSE FROM t ORDER BY t.x",
            "SELECT t.x, t.x BETWEEN 1 AND 5 <> TRUE FROM t ORDER BY t.x",
            # _parenthesize_nested_connector under DATE_TRUNC IN + IS / =
            "SELECT t.d, DATE_TRUNC('year', t.d) IN (DATE '2021-01-01', DATE '2023-01-01') IS NULL FROM t ORDER BY t.d",
            "SELECT t.d, DATE_TRUNC('year', t.d) IN (DATE '2021-01-01', DATE '2023-01-01') IS FALSE FROM t ORDER BY t.d",
            "SELECT t.d, DATE_TRUNC('year', t.d) IN (DATE '2021-01-01', DATE '2023-01-01') = FALSE FROM t ORDER BY t.d",
            # NOT NULL inside comparison / arithmetic
            "SELECT t.b = NOT NULL FROM t ORDER BY t.x",
            "SELECT 1 - CAST(NOT NULL AS INT)",
        ]
        for sql in duck_prec_queries:
            with self.subTest(duck_prec=sql):
                self._assert_duck_equiv(sql, check_optimize=True)

        # Live SQLite precedence for BETWEEN under IS NULL / = / <> / IS
        sqlite_prec_queries = [
            "SELECT t.x, t.x BETWEEN 1 AND 5 IS NULL FROM t ORDER BY t.x",
            "SELECT t.x, t.x BETWEEN 1 AND 5 = 0 FROM t ORDER BY t.x",
            "SELECT t.x, t.x BETWEEN 1 AND 5 <> 1 FROM t ORDER BY t.x",
            "SELECT t.x, t.x BETWEEN 1 AND 5 IS 0 FROM t ORDER BY t.x",
            "SELECT 1 - NOT NULL",
        ]
        for sql in sqlite_prec_queries:
            with self.subTest(sqlite_prec=sql):
                self._assert_sqlite_equiv(sql, check_optimize=True)

        # MySQL XOR and chained-comparison precedence for rewrite_between & simplify_datetrunc
        mysql_xor = simplify(
            parse_one("x BETWEEN 1 AND 5 XOR y = 1", read="mysql"), dialect="mysql"
        )
        self.assertEqual(mysql_xor.sql("mysql"), "(x <= 5 AND x >= 1) XOR y = 1")
        self.assertEqual(
            simplify(parse_one("DATE_TRUNC('year', d) = DATE '2021-01-01' = FALSE")).sql(),
            "(d < CAST('2022-01-01' AS DATE) AND d >= CAST('2021-01-01' AS DATE)) = FALSE",
        )
        self.assertEqual(
            simplify(parse_one("DATE_TRUNC('year', d) <> DATE '2021-01-01' = TRUE")).sql(),
            "(d < CAST('2021-01-01' AS DATE) OR d >= CAST('2022-01-01' AS DATE)) = TRUE",
        )

        # NOT NULL under EQ / Sub must parenthesize the resulting NULL AND TRUE connector
        self.assertEqual(simplify(parse_one("c = NOT NULL")).sql(), "c = (NULL AND TRUE)")
        self.assertEqual(simplify(parse_one("1 - NOT NULL")).sql(), "1 - (NULL AND TRUE)")

        # simplify_parens must preserve parens for Unary under Dot and Binary/Predicate under AtTimeZone
        self.assertEqual(
            simplify(parse_one("SELECT (-a).x", read="duckdb"), dialect="duckdb").sql("duckdb"),
            "SELECT (-a).x",
        )
        atz_bin = simplify(
            parse_one("SELECT (ts + INTERVAL '1' HOUR) AT TIME ZONE 'UTC' FROM t", read="postgres"),
            dialect="postgres",
        )
        self.assertIsInstance(atz_bin.find(exp.AtTimeZone).this, exp.Paren)
        atz_pred = simplify(
            parse_one("SELECT (a = b) AT TIME ZONE 'UTC'", read="postgres"),
            dialect="postgres",
        )
        self.assertIsInstance(atz_pred.find(exp.AtTimeZone).this, exp.Paren)

        # Positive controls: BETWEEN inside AND/OR/NOT still simplifies cleanly without extra parens
        self.assertEqual(
            simplify(parse_one("x BETWEEN 1 AND 5 AND y = 1")).sql(),
            "x <= 5 AND x >= 1 AND y = 1",
        )
        self.assertEqual(
            simplify(parse_one("x BETWEEN 1 AND 5 OR y = 1")).sql(),
            "x <= 5 AND x >= 1 OR y = 1",
        )
        self.assertEqual(
            simplify(parse_one("NOT x BETWEEN 0 AND 1")).sql(),
            "x < 0 OR x > 1",
        )

    def test_area5_datetrunc_coalesce_conditionals_live(self) -> None:
        # 5a. simplify_datetrunc crashes (mixed DATE/TIMESTAMP IN, year-9999 overflow) & precision cast
        for sql in (
            "SELECT t.d FROM t WHERE DATE_TRUNC('year', t.d) IN (CAST('2021-01-01' AS DATE), CAST('2022-01-01 00:00:00' AS TIMESTAMP)) ORDER BY t.d",
            "SELECT t.d FROM t WHERE DATE_TRUNC('year', t.d) = DATE '9999-01-01' ORDER BY t.d",
            "SELECT t.d FROM t WHERE DATE_TRUNC('year', t.d) <> DATE '9999-01-01' ORDER BY t.d",
            "SELECT t.d FROM t WHERE DATE_TRUNC('year', t.d) > DATE '9999-06-01' ORDER BY t.d",
            "SELECT t.d FROM t WHERE DATE_TRUNC('year', t.d) <= DATE '9999-01-01' ORDER BY t.d",
            "SELECT t.d FROM t WHERE DATE_TRUNC('year', t.d) < DATE '9999-06-01' ORDER BY t.d",
            "SELECT t.d FROM t WHERE DATE_TRUNC('year', t.d) >= DATE '9999-06-01' ORDER BY t.d",
            "SELECT t.d FROM t WHERE DATE_TRUNC('year', t.d) IN (DATE '9999-01-01') ORDER BY t.d",
            "SELECT DATE_TRUNC('second', CAST('2021-01-01 00:00:00.9' AS TIMESTAMP(0)))",
            "SELECT pts.ts FROM pts WHERE DATE_TRUNC('second', pts.ts) <= CAST('2021-01-01 00:00:00.9' AS TIMESTAMP(0)) ORDER BY pts.ts",
        ):
            with self.subTest(duck_datetrunc=sql):
                self._assert_duck_equiv(sql, check_optimize=True)

        # 5b. simplify_datetrunc must NOT duplicate nondeterministic arg in =, <>, IN
        for sql, expected_count in (
            (
                "SELECT COUNT(*) FROM range(200) WHERE DATE_TRUNC('day', DATE '2024-01-01' + CAST(FLOOR(RANDOM() * 2) AS INT) * 2) = DATE '2024-01-02'",
                0,
            ),
            (
                "SELECT COUNT(*) FROM range(200) WHERE DATE_TRUNC('day', DATE '2024-01-01' + CAST(FLOOR(RANDOM() * 2) AS INT) * 2) <> DATE '2024-01-02'",
                200,
            ),
            (
                "SELECT COUNT(*) FROM range(200) WHERE DATE_TRUNC('day', DATE '2024-01-01' + CAST(FLOOR(RANDOM() * 2) AS INT) * 2) IN (DATE '2024-01-01', DATE '2024-01-03')",
                200,
            ),
        ):
            with self.subTest(duck_datetrunc_nondet=sql):
                simplified = simplify(parse_one(sql, read="duckdb"), dialect="duckdb")
                self.assertEqual(
                    len(list(simplified.find_all(exp.Rand))), 1, simplified.sql("duckdb")
                )
                self.assertEqual(self.duck.execute(sql).fetchall(), [(expected_count,)])
                self.assertEqual(
                    self.duck.execute(simplified.sql("duckdb")).fetchall(), [(expected_count,)]
                )

        # 5c. simplify_coalesce must NOT duplicate nondeterministic expressions
        coal_nondet = (
            "SELECT COUNT(*) FROM range(200) "
            "WHERE COALESCE(CASE WHEN RANDOM() < 0.5 THEN NULL ELSE 1 END, 1) = 1"
        )
        coal_simp = simplify(
            parse_one(coal_nondet, read="duckdb"),
            coalesce_simplification=True,
            dialect="duckdb",
        )
        self.assertEqual(len(list(coal_simp.find_all(exp.Rand))), 1, coal_simp.sql("duckdb"))
        self.assertEqual(self.duck.execute(coal_nondet).fetchall(), [(200,)])
        self.assertEqual(self.duck.execute(coal_simp.sql("duckdb")).fetchall(), [(200,)])

        # 5d. simplify_coalesce SQLite column affinity, DuckDB type promotion, and AggFunc/UNNEST
        for sql in (
            "SELECT t.x, COALESCE(t.x, '1') = '1' FROM t ORDER BY t.x",
            "SELECT t.s, COALESCE(t.s, 1) = 1 FROM t ORDER BY t.x",
            "SELECT COALESCE(1, MAX(t.x)) FROM t",
            "SELECT COALESCE(1, MAX(t.x)) FROM t WHERE FALSE",
        ):
            with self.subTest(sqlite_coalesce=sql):
                self._assert_sqlite_equiv(sql, coalesce_simplification=True)

        for sql in (
            "SELECT typeof(COALESCE(1, 1.5))",
            "SELECT typeof(COALESCE(1, CAST(1.5 AS DOUBLE)))",
            "SELECT COALESCE(1, MAX(t.x)) FROM t",
            "SELECT COALESCE(1, MAX(t.x)) FROM t WHERE FALSE",
            "SELECT COALESCE(1, UNNEST([2, 3, 4]))",
            "SELECT COALESCE(MAX(t.x), 1, MAX(t.y)) = 1 FROM t",
            "SELECT COALESCE(1, 2, MAX(t.x)) = 1 FROM t",
            "SELECT big2.x, COALESCE(big2.x, big2.y, 1e0) = 9007199254740992 FROM big2 ORDER BY big2.x",
        ):
            with self.subTest(duck_coalesce=sql):
                self._assert_duck_equiv(sql, coalesce_simplification=True)

        # Multi-arg COALESCE dropping a type-promoting constant (Spark INT+INT+VARCHAR -> VARCHAR)
        spark_coal = simplify(
            annotate_types(
                parse_one("SELECT t.x, COALESCE(t.x, t.y, '01') = '01' FROM t", read="spark"),
                schema={"t": {"x": "INT", "y": "INT"}},
                dialect="spark",
            ),
            coalesce_simplification=True,
            dialect="spark",
        ).sql("spark")
        self.assertEqual(spark_coal, "SELECT t.x, COALESCE(t.x, t.y, '01') = '01' FROM t")

        # simplify_coalesce must NOT duplicate in-scope SRFs (e.g. UNNEST/Explode) 3x in comparisons
        coal_srf = simplify(
            annotate_types(
                parse_one("SELECT COALESCE(UNNEST([1, NULL]), 1) = 1", read="duckdb"),
                dialect="duckdb",
            ),
            coalesce_simplification=True,
            dialect="duckdb",
        )
        self.assertEqual(len(list(coal_srf.find_all(exp.UDTF))), 1, coal_srf.sql("duckdb"))

        # 5e. simplify_conditionals must NOT drop in-scope AggFunc or set-returning UNNEST
        for sql in (
            "SELECT CASE WHEN FALSE THEN COUNT(t.x) ELSE CAST(1 AS BIGINT) END FROM t",
            "SELECT CASE WHEN TRUE THEN CAST(1 AS BIGINT) ELSE COUNT(t.x) END FROM t",
            "SELECT CASE WHEN FALSE THEN COUNT(t.x) ELSE CAST(1 AS BIGINT) END FROM t WHERE FALSE",
            "SELECT CASE WHEN FALSE THEN UNNEST([1, 2, 3]) ELSE 1 END",
            "SELECT CASE WHEN TRUE THEN 1 ELSE UNNEST([1, 2, 3]) END",
        ):
            with self.subTest(duck_cond=sql):
                self._assert_duck_equiv(sql, check_optimize=True)

        # Positive controls: valid datetrunc / coalesce / conditional simplifications still fire
        dt_pos = self._assert_duck_equiv(
            "SELECT t.d FROM t WHERE DATE_TRUNC('year', t.d) = DATE '2021-01-01' ORDER BY t.d"
        )
        self.assertNotIn("DATE_TRUNC", dt_pos)
        coal_pos = self._assert_duck_equiv(
            "SELECT t.x FROM t WHERE COALESCE(t.x, 1) = 2 ORDER BY t.x",
            coalesce_simplification=True,
        )
        self.assertNotIn("COALESCE", coal_pos)
        self.assertEqual(
            self._assert_duck_equiv("SELECT COALESCE(1, 2)", coalesce_simplification=True),
            "SELECT 1",
        )
        self.assertEqual(
            self._assert_duck_equiv("SELECT CASE WHEN FALSE THEN 1 ELSE 2 END"),
            "SELECT 2",
        )

    def test_perf9_fast_vs_slow_dispatch_parity_on_all_new_cases(self) -> None:
        class SlowSimplifier(Simplifier):
            """Forces slow_dispatch=True while inheriting exact Simplifier rules."""

        cases = [
            "SELECT CONCAT_WS('-')",
            "SELECT CONCAT_WS('-', t.s, 'a', 'b') FROM t",
            "SELECT nn.a, nn.b FROM nn WHERE NOT (nn.a = 5) AND nn.b = nn.a",
            "SELECT nn.a, nn.b FROM nn WHERE nn.a = 5 AND nn.b = nn.a",
            "SELECT nn.d FROM nn WHERE nn.d = 1 AND typeof(nn.d) = 'DOUBLE'",
            "SELECT t.s FROM t WHERE CAST(t.s COLLATE NOCASE AS VARCHAR) = 'a' AND CAST(t.s COLLATE NOCASE AS VARCHAR) <> 'A'",
            "SELECT TRUE OR MAX(t.x) > 0 FROM t",
            "SELECT t.x BETWEEN 1 AND 5 IS NULL FROM t",
            "SELECT t.x BETWEEN 1 AND 5 = FALSE FROM t",
            "SELECT DATE_TRUNC('year', t.d) IN (DATE '2021-01-01', DATE '2023-01-01') IS NULL FROM t",
            "SELECT DATE_TRUNC('year', t.d) = DATE '9999-01-01' FROM t",
            "SELECT DATE_TRUNC('second', CAST('2021-01-01 00:00:00.9' AS TIMESTAMP(0)))",
            "SELECT COALESCE(CASE WHEN RANDOM() < 0.5 THEN NULL ELSE 1 END, 1) = 1",
            "SELECT COALESCE(1, MAX(t.x)) FROM t",
            "SELECT CASE WHEN FALSE THEN COUNT(t.x) ELSE CAST(1 AS BIGINT) END FROM t",
            "SELECT CASE WHEN FALSE THEN UNNEST([1, 2, 3]) ELSE 1 END",
            "SELECT (MAX(t.x) IS NULL) AND NOT (MAX(t.x) IS NULL) FROM t",
            "SELECT (t.x > 0) AND ((t.x > 0) OR UNNEST([TRUE, FALSE])) FROM t",
            "SELECT big2.x, COALESCE(big2.x, big2.y, 1e0) = 9007199254740992 FROM big2",
            "SELECT COALESCE(UNNEST([1, NULL]), 1) = 1",
        ]

        fast = Simplifier(dialect="duckdb")
        slow = SlowSimplifier(dialect="duckdb")
        for sql in cases:
            base = annotate_types(
                parse_one(sql, read="duckdb"), schema=self.duck_schema, dialect="duckdb"
            )
            for cp, cs in ((False, False), (True, True)):
                with self.subTest(sql=sql, cp=cp, cs=cs):
                    f_res = fast.simplify(
                        base.copy(), constant_propagation=cp, coalesce_simplification=cs
                    )
                    s_res = slow.simplify(
                        base.copy(), constant_propagation=cp, coalesce_simplification=cs
                    )
                    self.assertEqual(f_res.sql("duckdb"), s_res.sql("duckdb"))
                    self.assertEqual(repr(f_res), repr(s_res))
                    self._assert_tree_parent_integrity(f_res)


if __name__ == "__main__":
    unittest.main()
