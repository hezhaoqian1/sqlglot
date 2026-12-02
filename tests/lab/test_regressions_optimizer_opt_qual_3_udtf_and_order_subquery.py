import sqlite3
import unittest

import duckdb

from sqlglot import exp, parse_one
from sqlglot.errors import OptimizeError
from sqlglot.optimizer import optimize
from sqlglot.optimizer.annotate_types import annotate_types
from sqlglot.optimizer.qualify import qualify
from sqlglot.optimizer.qualify_tables import qualify_tables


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


class TestOptQual3UdtfAndOrderSubquery(unittest.TestCase):
    def setUp(self) -> None:
        self.con = duckdb.connect()
        self.con.execute(
            """
            CREATE TABLE t (a INT, b INT, c VARCHAR);
            INSERT INTO t VALUES (1, 5, 'p'), (2, 10, 'q'), (3, 15, 'r'), (3, 20, 's');

            CREATE TABLE u (a INT, b INT, x INT);
            INSERT INTO u VALUES (2, 200, 10), (3, 300, 5), (4, 400, 1);

            CREATE TABLE v (a INT, b INT);
            INSERT INTO v VALUES (1, 100), (2, 200), (3, 300), (3, 350);

            CREATE TABLE outer_t (a INT, x INT);
            INSERT INTO outer_t VALUES (1, 100), (2, -100);

            CREATE TABLE _0 (a INT);
            INSERT INTO _0 VALUES (10), (20);

            CREATE TABLE w (a INT, b INT);
            INSERT INTO w VALUES (1, 10), (2, 20), (4, 40);

            CREATE TABLE t_skew (a INT, b INT);
            INSERT INTO t_skew VALUES (1, 30), (2, 10), (3, 20);
            """
        )
        self.scon = sqlite3.connect(":memory:")
        self.scon.executescript(
            """
            CREATE TABLE t (a INT, b INT, c TEXT);
            INSERT INTO t VALUES (1, 5, 'p'), (2, 10, 'q'), (3, 15, 'r'), (3, 20, 's');

            CREATE TABLE u (a INT, b INT, x INT);
            INSERT INTO u VALUES (2, 200, 10), (3, 300, 5), (4, 400, 1);

            CREATE TABLE v (a INT, b INT);
            INSERT INTO v VALUES (1, 100), (2, 200), (3, 300), (3, 350);

            CREATE TABLE outer_t (a INT, x INT);
            INSERT INTO outer_t VALUES (1, 100), (2, -100);
            """
        )
        self.schema: dict[str, dict[str, str]] = {
            "t": {"a": "INT", "b": "INT", "c": "VARCHAR"},
            "u": {"a": "INT", "b": "INT", "x": "INT"},
            "v": {"a": "INT", "b": "INT"},
            "outer_t": {"a": "INT", "x": "INT"},
            "_0": {"a": "INT"},
            "w": {"a": "INT", "b": "INT"},
            "t_skew": {"a": "INT", "b": "INT"},
        }

    def tearDown(self) -> None:
        self.con.close()
        self.scon.close()

    def _assert_duckdb_equiv(
        self,
        sql: str,
        *,
        ordered: bool = False,
        check_sqlite: bool = False,
    ) -> tuple[exp.Expr, exp.Expr]:
        raw_d = self.con.execute(sql).fetchall()
        if not ordered:
            raw_d = sorted(raw_d, key=str)

        qual_d = qualify(parse_one(sql, read="duckdb"), schema=self.schema, dialect="duckdb")
        _assert_tree_integrity(self, qual_d)
        qual_d_sql = qual_d.sql("duckdb")
        got_qual_d = self.con.execute(qual_d_sql).fetchall()
        if not ordered:
            got_qual_d = sorted(got_qual_d, key=str)
        self.assertEqual(raw_d, got_qual_d, msg=f"DuckDB QUAL mismatch:\n  SQL: {qual_d_sql}")

        parsed_d = parse_one(sql, read="duckdb")
        before_sql = parsed_d.sql("duckdb")
        opt_d = optimize(parsed_d, schema=self.schema, dialect="duckdb")
        self.assertEqual(parsed_d.sql("duckdb"), before_sql)
        _assert_tree_integrity(self, opt_d)
        opt_d_sql = opt_d.sql("duckdb")
        got_opt_d = self.con.execute(opt_d_sql).fetchall()
        if not ordered:
            got_opt_d = sorted(got_opt_d, key=str)
        self.assertEqual(raw_d, got_opt_d, msg=f"DuckDB OPT mismatch:\n  SQL: {opt_d_sql}")

        if check_sqlite:
            raw_s = self.scon.execute(sql).fetchall()
            if not ordered:
                raw_s = sorted(raw_s, key=str)

            qual_s = qualify(parse_one(sql, read="sqlite"), schema=self.schema, dialect="sqlite")
            _assert_tree_integrity(self, qual_s)
            qual_s_sql = qual_s.sql("sqlite")
            got_qual_s = self.scon.execute(qual_s_sql).fetchall()
            if not ordered:
                got_qual_s = sorted(got_qual_s, key=str)
            self.assertEqual(raw_s, got_qual_s, msg=f"SQLite QUAL mismatch:\n  SQL: {qual_s_sql}")

            opt_s = optimize(parse_one(sql, read="sqlite"), schema=self.schema, dialect="sqlite")
            _assert_tree_integrity(self, opt_s)
            opt_s_sql = opt_s.sql("sqlite")
            got_opt_s = self.scon.execute(opt_s_sql).fetchall()
            if not ordered:
                got_opt_s = sorted(got_opt_s, key=str)
            self.assertEqual(raw_s, got_opt_s, msg=f"SQLite OPT mismatch:\n  SQL: {opt_s_sql}")

        return qual_d, opt_d

    def test_duckdb_live_aud3_7a_multiple_unaliased_udtfs_and_alias_collisions(self) -> None:
        cases = [
            (
                "2 unaliased LATERAL subqueries",
                "SELECT * FROM t, LATERAL (SELECT t.a + 1), LATERAL (SELECT t.a + 2)",
            ),
            (
                "3 unaliased LATERAL subqueries",
                "SELECT * FROM t, LATERAL (SELECT t.a + 1), LATERAL (SELECT t.a + 2), LATERAL (SELECT t.a + 3)",
            ),
            (
                "unaliased LATERAL followed by unaliased derived table",
                "SELECT * FROM t, LATERAL (SELECT t.a + 1), (SELECT 2 AS b)",
            ),
            (
                "existing _0 + unaliased derived table",
                "SELECT * FROM (SELECT 1 AS a) AS _0 JOIN (SELECT 2 AS b) ON TRUE",
            ),
            (
                "existing _0 + unaliased VALUES",
                "SELECT * FROM (SELECT 1 AS a) AS _0, (VALUES (2))",
            ),
            (
                "existing _0 + unaliased LATERAL",
                "SELECT * FROM t AS _0, LATERAL (SELECT _0.a + 1)",
            ),
            (
                "existing table _0 + unaliased derived table",
                "SELECT * FROM _0, (SELECT 2 AS b)",
            ),
            (
                "CTE _0 + unaliased derived table",
                "WITH _0 AS (SELECT 1 AS a) SELECT * FROM _0, (SELECT 2 AS b)",
            ),
            (
                "existing _0 and _1 + unaliased derived table",
                "SELECT * FROM (SELECT 1 AS a) AS _0, (SELECT 2 AS b) AS _1, (SELECT 3 AS c)",
            ),
            (
                "join construct with _0 and _1 + unaliased derived table",
                "SELECT * FROM (t AS _0 JOIN (SELECT a AS va, b AS vb FROM v) AS _1 ON _0.a = _1.va) AS j, (SELECT 3 AS c2)",
            ),
            (
                "2 unaliased VALUES",
                "SELECT * FROM (VALUES (1, 2)), (VALUES (3, 4))",
            ),
        ]

        for name, sql in cases:
            with self.subTest(case=name):
                self._assert_duckdb_equiv(sql, ordered=False)

        # canonicalize_table_aliases=True with multiple unaliased LATERALs rewrites t -> _0 inside both
        sql_canon = "SELECT * FROM t, LATERAL (SELECT t.a + 1), LATERAL (SELECT t.a + 2)"
        qt_canon = qualify_tables(
            parse_one(sql_canon, read="duckdb"),
            dialect="duckdb",
            canonicalize_table_aliases=True,
        )
        self.assertEqual(
            qt_canon.sql("duckdb"),
            "SELECT * FROM t AS _0, LATERAL (SELECT _0.a + 1) AS _1, LATERAL (SELECT _0.a + 2) AS _2",
        )
        self.assertEqual(
            sorted(self.con.execute(qt_canon.sql("duckdb")).fetchall(), key=str),
            sorted(self.con.execute(sql_canon).fetchall(), key=str),
        )

        # Existing _0 + PIVOT skips _0 for pivot alias
        qt_pivot = qualify_tables(
            parse_one("SELECT * FROM t AS _0 PIVOT (SUM(b) FOR c IN ('p', 'q'))", read="duckdb"),
            dialect="duckdb",
        )
        self.assertIn("AS _1", qt_pivot.sql("duckdb"))

        # Cross-dialect UDTF/TVF aliasing and collision avoidance
        sf_lat = qualify_tables(
            parse_one(
                "SELECT * FROM t AS _0, LATERAL SPLIT_TO_TABLE(_0.c, '.'), LATERAL SPLIT_TO_TABLE(_0.c, ',')",
                read="snowflake",
            ),
            dialect="snowflake",
        ).sql("snowflake")
        self.assertEqual(
            sf_lat,
            "SELECT * FROM t AS _0, LATERAL SPLIT_TO_TABLE(_0.c, '.') AS _1(SEQ, INDEX, VALUE), LATERAL SPLIT_TO_TABLE(_0.c, ',') AS _2(SEQ, INDEX, VALUE)",
        )

        pg_gs = qualify_tables(
            parse_one(
                "SELECT * FROM (SELECT 1 AS a) AS _0, GENERATE_SERIES(1, 2), GENERATE_SERIES(1, 3)",
                read="postgres",
            ),
            dialect="postgres",
        ).sql("postgres")
        self.assertEqual(
            pg_gs,
            "SELECT * FROM (SELECT 1 AS a) AS _0, GENERATE_SERIES(1, 2) AS _1(generate_series), GENERATE_SERIES(1, 3) AS _2(generate_series)",
        )

        bq_unnest = qualify_tables(
            parse_one("SELECT * FROM UNNEST([1, 2]), UNNEST([3, 4])", read="bigquery"),
            dialect="bigquery",
        )
        bq_aliases = [u.alias for u in bq_unnest.find_all(exp.Unnest)]
        self.assertEqual(bq_aliases, ["_0", "_1"])

        # BigQuery column-only UNNEST alias `_0` must be reserved so synthetic aliases skip `_0`
        bq_col_only = qualify(
            parse_one(
                "SELECT a.x, _0.x FROM UNNEST([STRUCT(1 AS x)]) AS a, UNNEST([STRUCT(2 AS x)]) AS _0",
                read="bigquery",
            ),
            schema={},
            dialect="bigquery",
        )
        self.assertEqual(
            bq_col_only.sql("bigquery"),
            "SELECT `a`.`x` AS `x`, `_0`.`x` AS `x` FROM UNNEST([STRUCT(1 AS `x`)]) AS `a` CROSS JOIN UNNEST([STRUCT(2 AS `x`)]) AS `_0`",
        )

        bq_col_only_2 = qualify_tables(
            parse_one(
                "SELECT a.a, _0.b FROM (SELECT 1 AS a) AS a, UNNEST([STRUCT(2 AS b)]) AS _0",
                read="bigquery",
            ),
            dialect="bigquery",
        )
        self.assertEqual([u.alias for u in bq_col_only_2.find_all(exp.Unnest)], ["_1"])

        # DML target table `_0` must be reserved so FROM-clause derived tables skip `_0`
        dml_sql = "UPDATE _0 SET a = x FROM t, (SELECT 2 AS x)"
        dml_qt = qualify_tables(parse_one(dml_sql, read="duckdb"), dialect="duckdb").sql("duckdb")
        self.assertEqual(dml_qt, "UPDATE _0 SET a = x FROM t AS t, (SELECT 2 AS x) AS _1")
        dml_con = duckdb.connect()
        try:
            dml_con.execute(
                "CREATE TABLE _0 (a INT); INSERT INTO _0 VALUES (1); CREATE TABLE t (a INT); INSERT INTO t VALUES (1);"
            )
            dml_con.execute(dml_qt)
            self.assertEqual(dml_con.execute("SELECT a FROM _0").fetchall(), [(2,)])
        finally:
            dml_con.close()

    def test_duckdb_and_sqlite_live_w4_11_order_by_subquery_aliases(self) -> None:
        cases: list[tuple[str, str, bool]] = [
            (
                "ORDER BY (SELECT alias)",
                "SELECT a + 1 AS x FROM t ORDER BY (SELECT x), a, b",
                True,
            ),
            (
                "ORDER BY (SELECT _col_0) avoids self-alias collision",
                "SELECT a + 1 AS _col_0 FROM t ORDER BY (SELECT _col_0), a, b",
                True,
            ),
            (
                "ORDER BY (SELECT ((x))) parenthesized bare alias",
                "SELECT a + 1 AS x FROM t ORDER BY (SELECT ((x))), a, b",
                True,
            ),
            (
                "ORDER BY (SELECT d.x FROM (SELECT x) AS d) keeps derived col name without self-alias",
                "SELECT a + 1 AS x FROM t ORDER BY (SELECT d.x FROM (SELECT x) AS d), a, b",
                False,
            ),
            (
                "ORDER BY (SELECT -alias)",
                "SELECT a + 1 AS x, b FROM t ORDER BY (SELECT -x), a, b",
                True,
            ),
            (
                "ORDER BY (SELECT -x + v.b FROM v WHERE v.a = t.a LIMIT 1)",
                "SELECT a + 1 AS x, b FROM t ORDER BY (SELECT -x + v.b FROM v WHERE v.a = t.a ORDER BY v.b LIMIT 1), a, b",
                True,
            ),
            (
                "ORDER BY CASE WHEN EXISTS (SELECT 1 FROM v WHERE v.a = x)",
                "SELECT a + 1 AS x, b FROM t ORDER BY CASE WHEN EXISTS (SELECT 1 FROM v WHERE v.a = x) THEN 0 ELSE 1 END, a, b",
                True,
            ),
            (
                "ORDER BY (SELECT MAX(v.b) FROM v WHERE v.a = x)",
                "SELECT a + 1 AS x, b FROM t ORDER BY (SELECT MAX(v.b) FROM v WHERE v.a = x) NULLS LAST, a, b",
                False,
            ),
            (
                "ORDER BY (SELECT x FROM v ORDER BY x LIMIT 1)",
                "SELECT a + 1 AS x FROM t ORDER BY (SELECT x FROM v ORDER BY x LIMIT 1), a, b",
                True,
            ),
            (
                "precedence: source column t.a wins over projection alias -a AS a",
                "SELECT -a AS a, b FROM t ORDER BY (SELECT a), b",
                True,
            ),
            (
                "precedence: local subquery column u.x wins over outer projection alias x",
                "SELECT -a AS x, b FROM t ORDER BY (SELECT MIN(x) FROM u WHERE u.a = t.a) NULLS LAST, a, b",
                False,
            ),
            (
                "GROUP BY + ORDER BY (SELECT -cnt) for COUNT(*) alias",
                "SELECT a, COUNT(*) AS cnt FROM t GROUP BY a ORDER BY (SELECT -cnt), a",
                True,
            ),
            (
                "GROUP BY + ORDER BY (SELECT -s) for SUM(b) alias",
                "SELECT a, SUM(b) AS s FROM t GROUP BY a ORDER BY (SELECT -s), a",
                True,
            ),
            (
                "GROUP BY + ORDER BY EXISTS (SELECT 1 FROM v WHERE v.a = s - 32)",
                "SELECT a, SUM(b) AS s FROM t GROUP BY a ORDER BY CASE WHEN EXISTS (SELECT 1 FROM v WHERE v.a = s - 32) THEN 0 ELSE 1 END, a",
                True,
            ),
            (
                "ORDER BY subquery shadowing outer table alias t (FROM v AS t)",
                "SELECT a + 1 AS x, b FROM t ORDER BY (SELECT -x + t.b FROM v AS t WHERE t.a = 2 LIMIT 1), a, b",
                True,
            ),
            (
                "nested ORDER BY (SELECT (SELECT -x))",
                "SELECT a + 1 AS x, b FROM t ORDER BY (SELECT (SELECT -x)), a, b",
                True,
            ),
            (
                "nested ORDER BY (SELECT (SELECT x))",
                "SELECT a + 1 AS x, b FROM t ORDER BY (SELECT (SELECT x)), a, b",
                True,
            ),
            (
                "CTE inside ORDER BY subquery referencing outer alias",
                "SELECT a + 1 AS x, b FROM t ORDER BY (WITH c AS (SELECT -x AS val) SELECT val FROM c), a, b",
                True,
            ),
            (
                "DISTINCT ON + ORDER BY (SELECT -x)",
                "SELECT DISTINCT ON (a) a + 1 AS x, b FROM t ORDER BY a, (SELECT -x), b",
                False,
            ),
            (
                "derived table ORDER BY (SELECT -x) LIMIT 2 keeps x under pushdown_projections",
                "SELECT d.b FROM (SELECT a + 1 AS x, b FROM t ORDER BY (SELECT -x), b LIMIT 2) AS d",
                True,
            ),
            (
                "derived table ORDER BY (SELECT -x) without LIMIT preserves order under merge_subqueries",
                "SELECT d.b FROM (SELECT a + 1 AS x, b FROM t ORDER BY (SELECT -x), b) AS d",
                True,
            ),
            (
                "derived table outer column alias list d(y, z) renames ORDER BY (SELECT -x) -> -y",
                "SELECT d.z FROM (SELECT a + 1 AS x, b FROM t ORDER BY (SELECT -x), b LIMIT 2) AS d(y, z)",
                False,
            ),
            (
                "wrapped subquery ORDER BY (SELECT -x)",
                "SELECT * FROM ((SELECT a + 1 AS x FROM t) ORDER BY (SELECT -x)) AS d",
                False,
            ),
            (
                "UNION ALL + ORDER BY (SELECT -x)",
                "SELECT a + 1 AS x FROM t UNION ALL SELECT b AS x FROM v ORDER BY (SELECT -x)",
                False,
            ),
            (
                "UNION ALL in derived table ORDER BY (SELECT -x) LIMIT 2 keeps x under pushdown_projections",
                "SELECT d.b FROM (SELECT a + 1 AS x, b FROM t UNION ALL SELECT b AS x, a AS b FROM v ORDER BY (SELECT -x), b LIMIT 2) AS d",
                False,
            ),
            (
                "UNION ALL in derived table ORDER BY FROM w keeps x under pushdown_projections",
                "SELECT d.b FROM (SELECT a + 1 AS x, b FROM t_skew UNION ALL SELECT b AS x, a AS b FROM v ORDER BY (SELECT -x + w.a FROM w WHERE w.a = 1 LIMIT 1), b LIMIT 2) AS d",
                False,
            ),
            (
                "UNION ALL in derived table ORDER BY EXISTS w keeps x under pushdown_projections",
                "SELECT d.b FROM (SELECT a + 1 AS x, b FROM t_skew UNION ALL SELECT b AS x, a AS b FROM v ORDER BY CASE WHEN EXISTS (SELECT 1 FROM w WHERE w.a = x) THEN 0 ELSE 1 END, b LIMIT 2) AS d",
                False,
            ),
            (
                "UNION ALL in derived table ORDER BY CTE keeps x under pushdown_projections",
                "SELECT d.b FROM (SELECT a + 1 AS x, b FROM t_skew UNION ALL SELECT b AS x, a AS b FROM v ORDER BY (WITH c AS (SELECT -x AS k) SELECT k FROM c), b LIMIT 2) AS d",
                False,
            ),
            (
                "UNION ALL in derived table with outer column alias list AS d(y, z) and AS d(b, z)",
                "SELECT d.z FROM (SELECT a + 1 AS x, b FROM t_skew UNION ALL SELECT b AS x, a AS b FROM v ORDER BY (SELECT -x), b LIMIT 2) AS d(b, z)",
                False,
            ),
            (
                "circular alias avoidance: AS d(_col_0, z) with ORDER BY (SELECT x)",
                "SELECT d.z FROM (SELECT a + 1 AS x, b FROM t_skew ORDER BY (SELECT x), b LIMIT 2) AS d(_col_0, z)",
                False,
            ),
            (
                "circular alias avoidance: AS d(y, z) with ORDER BY (SELECT x AS y)",
                "SELECT d.z FROM (SELECT a + 1 AS x, b FROM t_skew ORDER BY (SELECT x AS y), b LIMIT 2) AS d(y, z)",
                False,
            ),
            (
                "circular alias avoidance: derived table (SELECT x AS y) AS d(x) inside ORDER BY",
                "SELECT a + 1 AS x FROM t_skew ORDER BY (SELECT d.x FROM (SELECT x AS y) AS d(x)), a, b",
                False,
            ),
            (
                "outer column alias AS d(b, z) shadowing source t_skew.b preserves AS d(b, z)",
                "SELECT d.z FROM (SELECT a + 1 AS x, b FROM t_skew ORDER BY (SELECT -x), b LIMIT 2) AS d(b, z)",
                False,
            ),
            (
                "outer column alias AS d(x, z) shadowing inner u.x preserves AS d(x, z)",
                "SELECT d.z FROM (SELECT a + 1 AS y, b FROM t_skew ORDER BY (SELECT -y + u.a FROM u WHERE u.a = t_skew.a LIMIT 1), b LIMIT 2) AS d(x, z)",
                False,
            ),
            (
                "outer column alias AS d(a, z) ambiguous across t_skew JOIN v preserves AS d(a, z)",
                "SELECT d.z FROM (SELECT t_skew.a + 1 AS x, t_skew.b FROM t_skew JOIN v ON t_skew.a = v.a ORDER BY (SELECT -x), t_skew.b LIMIT 2) AS d(a, z)",
                False,
            ),
            (
                "CTE column alias list c(b, z) shadowing source t_skew.b preserves c(b, z)",
                "WITH c(b, z) AS (SELECT a + 1 AS x, b FROM t_skew ORDER BY (SELECT -x), b LIMIT 2) SELECT c.z FROM c",
                False,
            ),
            (
                "inner ORDER BY alias x wins over outer_t.x",
                "SELECT outer_t.a, (SELECT t.a + 1 AS x FROM t ORDER BY (SELECT CASE WHEN x > 0 THEN -t.a ELSE t.a END), t.b LIMIT 1) AS top_x FROM outer_t ORDER BY outer_t.a",
                True,
            ),
            (
                "outer_t.x still resolves when inner query has no alias x",
                "SELECT outer_t.a, (SELECT t.a + 1 AS y FROM t ORDER BY (SELECT CASE WHEN x > 0 THEN -t.a ELSE t.a END), t.b LIMIT 1) AS top_y FROM outer_t ORDER BY outer_t.a",
                True,
            ),
        ]

        for name, sql, check_sqlite in cases:
            with self.subTest(case=name):
                self._assert_duckdb_equiv(sql, ordered=True, check_sqlite=check_sqlite)

        # Verify case-sensitive Postgres preserves distinct-case AS "X" for bare ORDER BY alias "x"
        pg_case = qualify(
            parse_one(
                'SELECT a + 1 AS "x" FROM t ORDER BY (SELECT d."X" FROM (SELECT "x") AS d("X"))',
                read="postgres",
            ),
            schema=self.schema,
            dialect="postgres",
        )
        self.assertIn('"x" AS "X"', pg_case.sql("postgres"))

        # Verify source-column precedence actually qualified `a` to `"t"."a"`
        qual_prec, _ = self._assert_duckdb_equiv(
            "SELECT -a AS a, b FROM t ORDER BY (SELECT a), b",
            ordered=True,
            check_sqlite=True,
        )
        self.assertIn('(SELECT "t"."a"', qual_prec.sql("duckdb"))

        # Verify annotate_types infers INT for the ORDER BY subquery alias reference
        qual_typed = qualify(
            parse_one("SELECT a + 1 AS x FROM t ORDER BY (SELECT -x)", read="duckdb"),
            schema=self.schema,
            dialect="duckdb",
        )
        ann = annotate_types(qual_typed, schema=self.schema, dialect="duckdb")
        order_cols = list(ann.args["order"].find_all(exp.Column))
        self.assertEqual(len(order_cols), 1)
        self.assertIsNotNone(order_cols[0].type)
        assert order_cols[0].type is not None
        self.assertEqual(order_cols[0].type.sql("duckdb"), "INT")

    def test_negative_controls_invalid_and_ambiguous_order_by_subquery_columns(self) -> None:
        bad_cases = [
            (
                "nonexistent column in ORDER BY subquery",
                "SELECT a + 1 AS x FROM t ORDER BY (SELECT nope)",
            ),
            (
                "ambiguous source column + alias in ORDER BY subquery",
                "SELECT -t.a AS a FROM t JOIN v ON t.a = v.a ORDER BY (SELECT a)",
            ),
            (
                "ambiguous inner join column matching outer alias in ORDER BY subquery",
                "SELECT b AS a FROM t ORDER BY (SELECT 1 FROM t JOIN v ON TRUE WHERE a = 1 LIMIT 1)",
            ),
            (
                "WHERE subquery referencing outer projection alias",
                "SELECT a + 1 AS x FROM t WHERE EXISTS (SELECT 1 WHERE x > 1)",
            ),
            (
                "ORDER BY inside WHERE EXISTS does not see outer projection alias",
                "SELECT a + 1 AS x FROM t WHERE EXISTS (SELECT b AS y FROM v ORDER BY (SELECT x))",
            ),
            (
                "Window OVER (ORDER BY (SELECT x)) is not query ORDER BY",
                "SELECT a + 1 AS x, ROW_NUMBER() OVER (ORDER BY (SELECT x)) FROM t",
            ),
        ]

        for name, sql in bad_cases:
            with self.subTest(bad_case=name):
                with self.assertRaises(OptimizeError):
                    qualify(
                        parse_one(sql, read="duckdb"),
                        schema=self.schema,
                        dialect="duckdb",
                    )

    def test_round2_lateral_join_on_setop_table_alias_cte_and_synthetic_collisions(self) -> None:
        # 1. LATERAL and JOIN ON inside ORDER BY subqueries must check ambiguity ONLY against
        #    sources actually visible at the column's position (not later comma/JOIN siblings).
        self._assert_duckdb_equiv(
            """
            SELECT t.a + 1 AS x, t.b
            FROM t
            ORDER BY (
                SELECT lat.val
                FROM v, LATERAL (SELECT x AS val) AS lat, u
                LIMIT 1
            ), t.a, t.b
            """,
            ordered=True,
        )
        self._assert_duckdb_equiv(
            """
            SELECT t.a + 1 AS x, t.b
            FROM t
            ORDER BY (
                SELECT 1
                FROM v
                JOIN w ON v.a = x
                JOIN u AS u1 ON u1.a = v.a
                JOIN u AS u2 ON u2.a = v.a
                LIMIT 1
            ), t.a, t.b
            """,
            ordered=True,
        )

        # Negative control: genuinely ambiguous column among visible JOIN ON sources still raises.
        with self.assertRaises(OptimizeError):
            qualify(
                parse_one(
                    """
                    SELECT t.a + 1 AS x, t.b
                    FROM t
                    ORDER BY (
                        SELECT 1
                        FROM u AS u1
                        JOIN u AS u2 ON u1.a = x
                        LIMIT 1
                    )
                    """,
                    read="duckdb",
                ),
                schema=self.schema,
                dialect="duckdb",
            )

        # 2. SetOperation + outer_columns with ORDER BY EXISTS, SELECT *, and UNION ALL BY NAME.
        self._assert_duckdb_equiv(
            """
            SELECT d.z FROM (
                SELECT a + 1 AS x, b FROM t_skew
                UNION ALL
                SELECT b AS x, a AS b FROM v
                ORDER BY CASE WHEN EXISTS (SELECT 1 FROM w WHERE w.a = x) THEN 0 ELSE 1 END, b
                LIMIT 2
            ) AS d(y, z)
            """,
            ordered=True,
        )
        self._assert_duckdb_equiv(
            """
            SELECT d.z FROM (
                SELECT * FROM t_skew
                UNION ALL
                SELECT b, a FROM v
                ORDER BY (SELECT -a), b
                LIMIT 2
            ) AS d(y, z)
            """,
            ordered=True,
        )
        self._assert_duckdb_equiv(
            """
            SELECT d.z FROM (
                SELECT a, b FROM t_skew
                UNION ALL BY NAME
                SELECT b, a FROM v
                ORDER BY (SELECT -a), b
                LIMIT 2
            ) AS d(y, z)
            """,
            ordered=True,
        )

        # 3. outer_columns renaming an ORDER BY subquery alias to an outer or inner table alias
        #    must preserve outer_columns on dialects with TABLES_REFERENCEABLE_AS_COLUMNS.
        self._assert_duckdb_equiv(
            """
            SELECT d.z FROM (
                SELECT a + 1 AS x, b FROM t_skew ORDER BY (SELECT -x), b LIMIT 2
            ) AS d(t_skew, z)
            """,
            ordered=True,
        )
        self._assert_duckdb_equiv(
            """
            SELECT d.z FROM (
                SELECT -a AS x, b FROM t_skew ORDER BY (SELECT x FROM v LIMIT 1), b LIMIT 2
            ) AS d(v, z)
            """,
            ordered=True,
        )

        # 4. Wrapped CTE / SetOp CTE and partial table-alias overrides with preserved alias_column_names.
        self._assert_duckdb_equiv(
            """
            WITH c(b, z) AS ((SELECT a + 1 AS x, b FROM t_skew) ORDER BY (SELECT -x), b LIMIT 2)
            SELECT c.z FROM c
            """,
            ordered=True,
        )
        self._assert_duckdb_equiv(
            """
            WITH c(b, z) AS (SELECT a + 1 AS x, b FROM t_skew ORDER BY (SELECT -x), b LIMIT 2)
            SELECT c2.p, c2.z FROM c AS c2(p)
            """,
            ordered=True,
        )
        self._assert_duckdb_equiv(
            """
            WITH c(b, z) AS (
                (SELECT a + 1 AS x, b FROM t_skew UNION ALL SELECT b AS x, a AS b FROM v)
                ORDER BY (SELECT -x), b LIMIT 2
            )
            SELECT c2.p, c2.z FROM c AS c2(p)
            """,
            ordered=True,
        )

        # 5. Synthetic _col_0 alias must not shadow another outer ORDER BY alias (_col_0)
        #    referenced in the same subquery (bare column, multi-column, or expression),
        #    and (x) AS y -> d(x) strips redundant parens cleanly in DuckDB & SQLite.
        self._assert_duckdb_equiv(
            "SELECT a + 1 AS _col_0, b + 1 AS x FROM t ORDER BY (SELECT x WHERE _col_0 = 2), a, b",
            ordered=True,
            check_sqlite=True,
        )
        self._assert_duckdb_equiv(
            "SELECT a + 1 AS _col_0, b + 1 AS x FROM t ORDER BY (SELECT x + 1 WHERE _col_0 = 4), a, b",
            ordered=True,
            check_sqlite=True,
        )
        self._assert_duckdb_equiv(
            "SELECT a + 1 AS _col_0, b + 1 AS x FROM t "
            "ORDER BY CASE WHEN EXISTS (SELECT x, _col_0 WHERE _col_0 = 4) THEN 0 ELSE 1 END, a, b",
            ordered=True,
            check_sqlite=True,
        )
        in_tuple_sql = (
            "SELECT a + 1 AS _col_0, b + 1 AS x FROM t "
            "ORDER BY CASE WHEN (21, 4) IN (SELECT x, _col_0) THEN 0 ELSE 1 END, a, b"
        )
        in_tuple_qual = qualify(
            parse_one(in_tuple_sql, read="sqlite"), schema=self.schema, dialect="sqlite"
        )
        _assert_tree_integrity(self, in_tuple_qual)
        self.assertIn('SELECT "x" AS "_col_1", "_col_0" AS "_col_2"', in_tuple_qual.sql("sqlite"))
        self.assertEqual(
            self.scon.execute(in_tuple_qual.sql("sqlite")).fetchall(),
            self.scon.execute(in_tuple_sql).fetchall(),
        )

        paren_duck = self._assert_duckdb_equiv(
            "SELECT a + 1 AS x, b FROM t ORDER BY (SELECT d.x FROM (SELECT (x) AS y) AS d(x)), a, b",
            ordered=True,
        )[0]
        self.assertIn('(SELECT "x") AS "d"', paren_duck.sql("duckdb"))

        paren_sqlite_sql = (
            "SELECT a + 1 AS x, b FROM t "
            "ORDER BY (WITH d(x) AS (SELECT (x) AS y) SELECT d.x FROM d), a, b"
        )
        paren_sqlite_opt = optimize(paren_sqlite_sql, schema=self.schema, dialect="sqlite")
        _assert_tree_integrity(self, paren_sqlite_opt)
        self.assertIn('WITH "d" AS (SELECT "x")', paren_sqlite_opt.sql("sqlite"))
        self.assertEqual(
            self.scon.execute(paren_sqlite_opt.sql("sqlite")).fetchall(),
            self.scon.execute(paren_sqlite_sql).fetchall(),
        )

        # 6. Modifier-wrapped derived tables/CTEs with direct wrapper ORDER BY (and window ORDER BY
        #    inside an ORDER BY subquery) rename wrapper ORDER BY columns cleanly.
        self._assert_duckdb_equiv(
            "SELECT * FROM ((SELECT -t_skew.a AS a FROM t_skew) ORDER BY a DESC LIMIT 1) AS s(k)",
            ordered=True,
        )
        self._assert_duckdb_equiv(
            "WITH c(k) AS ((SELECT -t_skew.a AS a FROM t_skew) ORDER BY a DESC LIMIT 1) SELECT * FROM c",
            ordered=True,
        )
        self._assert_duckdb_equiv(
            "SELECT d.z FROM (SELECT a + 1 AS x, b FROM t_skew ORDER BY (SELECT ROW_NUMBER() OVER (ORDER BY x)), b LIMIT 2) AS d(b, z)",
            ordered=True,
        )


if __name__ == "__main__":
    unittest.main()
