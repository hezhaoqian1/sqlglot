import unittest

import duckdb

from sqlglot import exp, parse_one
from sqlglot.errors import OptimizeError
from sqlglot.optimizer import optimize
from sqlglot.optimizer.annotate_types import annotate_types
from sqlglot.optimizer.qualify import qualify
from sqlglot.optimizer.qualify_columns import qualify_columns
from sqlglot.optimizer.scope import build_scope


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


class TestOptQual2LateralCteWindow(unittest.TestCase):
    def setUp(self) -> None:
        self.con = duckdb.connect()
        self.con.execute(
            """
            CREATE TABLE t (a INT, b INT, c VARCHAR);
            INSERT INTO t VALUES (1, 10, 'p'), (2, 20, 'q'), (3, 30, 'r');

            CREATE TABLE raw_t (a INT, b INT);
            INSERT INTO raw_t VALUES (1, 10), (2, 20), (3, 30);

            CREATE TABLE loc (id INT, b VARCHAR);
            INSERT INTO loc VALUES (10, 'x'), (11, 'y'), (30, 'z'), (31, 'w');

            CREATE TABLE loc_no_b (id INT, val VARCHAR);
            INSERT INTO loc_no_b VALUES (10, 'x'), (11, 'y'), (21, 'u'), (30, 'z'), (31, 'w'), (110, 'v');

            CREATE MACRO my_tvf(n) AS TABLE SELECT n AS k;

            CREATE TABLE s (id INT, x INT);
            INSERT INTO s VALUES (1, 100), (2, 200);

            CREATE TABLE st (a INT, rec STRUCT(f INT, g VARCHAR));
            INSERT INTO st VALUES (1, {'f': 11, 'g': 'hi'}), (2, {'f': 22, 'g': 'yo'});

            CREATE TABLE t1 (a INT);
            INSERT INTO t1 VALUES (1), (2);

            CREATE TABLE t2 (a INT, k INT);
            INSERT INTO t2 VALUES (1, 10), (2, 20);

            CREATE TABLE t3 (a INT, k INT);
            INSERT INTO t3 VALUES (1, 99), (2, 88);
            """
        )
        self.schema: dict[str, dict[str, str]] = {
            "t": {"a": "INT", "b": "INT", "c": "VARCHAR"},
            "raw_t": {"a": "INT", "b": "INT"},
            "loc": {"id": "INT", "b": "VARCHAR"},
            "loc_no_b": {"id": "INT", "val": "VARCHAR"},
            "s": {"id": "INT", "x": "INT"},
            "st": {"a": "INT", "rec": "STRUCT<f INT, g VARCHAR>"},
            "t1": {"a": "INT"},
            "t2": {"a": "INT", "k": "INT"},
            "t3": {"a": "INT", "k": "INT"},
        }

    def tearDown(self) -> None:
        self.con.close()

    def _assert_duckdb_equiv(
        self,
        sql: str,
        *,
        expected_types: list[str] | None = None,
        check_optimize: bool = True,
    ) -> tuple[exp.Expr, exp.Expr | None]:
        raw = sorted(self.con.execute(sql).fetchall(), key=str)

        qual = qualify(
            parse_one(sql, read="duckdb"),
            schema=self.schema,
            dialect="duckdb",
            isolate_tables=False,
        )
        _assert_tree_integrity(self, qual)

        qual_sql = qual.sql("duckdb")
        qual_rows = sorted(self.con.execute(qual_sql).fetchall(), key=str)
        self.assertEqual(raw, qual_rows, msg=f"QUAL mismatch:\n  SQL: {qual_sql}")

        if expected_types is not None:
            ann = annotate_types(qual.copy(), schema=self.schema, dialect="duckdb")
            self.assertIsInstance(ann, exp.Select)
            assert isinstance(ann, exp.Select)
            got_types = [s.type.sql("duckdb") if s.type else "" for s in ann.selects]
            self.assertEqual(
                expected_types,
                got_types,
                msg=f"Type annotation mismatch:\n  QUAL: {qual_sql}",
            )

        opt: exp.Expr | None = None
        if check_optimize:
            parsed = parse_one(sql, read="duckdb")
            before_sql = parsed.sql("duckdb")
            opt = optimize(parsed, schema=self.schema, dialect="duckdb")
            # Ensure default copy=True did not mutate the input AST
            self.assertEqual(parsed.sql("duckdb"), before_sql)
            _assert_tree_integrity(self, opt)
            opt_sql = opt.sql("duckdb")
            opt_rows = sorted(self.con.execute(opt_sql).fetchall(), key=str)
            self.assertEqual(raw, opt_rows, msg=f"OPT mismatch:\n  SQL: {opt_sql}")

        return qual, opt

    def test_duckdb_live_opt_qual_2_lateral_column_aliases_and_types(self) -> None:
        cases: list[tuple[str, str, list[str]]] = [
            (
                "base table alias cols unqualified",
                "SELECT u.x, l.z FROM t AS u(x, y, w), LATERAL (SELECT x + y AS z) AS l",
                ["INT", "INT"],
            ),
            (
                "base table alias cols qualified",
                "SELECT u.x, l.z FROM t AS u(x, y, w), LATERAL (SELECT u.x + u.y AS z) AS l",
                ["INT", "INT"],
            ),
            (
                "partial base table alias cols",
                "SELECT u.x, l.z FROM t AS u(x), LATERAL (SELECT x + b AS z) AS l",
                ["INT", "INT"],
            ),
            (
                "derived table alias cols",
                "SELECT u.x, l.z FROM (SELECT a, b FROM t) AS u(x, y), LATERAL (SELECT x + y AS z) AS l",
                ["INT", "INT"],
            ),
            (
                "CTE alias cols",
                "WITH c(x, y) AS (SELECT a, b FROM t) SELECT c.x, l.z FROM c, LATERAL (SELECT x + y AS z) AS l",
                ["INT", "INT"],
            ),
            (
                "CTE ref alias cols c AS d(x, y)",
                "WITH c AS (SELECT a, b FROM t) SELECT d.x, l.z FROM c AS d(x, y), LATERAL (SELECT x + y AS z) AS l",
                ["INT", "INT"],
            ),
            (
                "CTE double alias c(x, y) AS d(p, q)",
                "WITH c(x, y) AS (SELECT a, b FROM t) SELECT d.p, l.z FROM c AS d(p, q), LATERAL (SELECT p + q AS z) AS l",
                ["INT", "INT"],
            ),
            (
                "CTE partial ref alias c(x, y) AS d(p)",
                "WITH c(x, y) AS (SELECT a, b FROM t) SELECT d.p, l.z FROM c AS d(p), LATERAL (SELECT p + y AS z) AS l",
                ["INT", "INT"],
            ),
            (
                "multi-level LATERAL l1(p) -> l2",
                "SELECT u.x, l2.q FROM t AS u(x, y, w), LATERAL (SELECT x + 1) AS l1(p), LATERAL (SELECT p + y AS q) AS l2",
                ["INT", "INT"],
            ),
            (
                "LATERAL SELECT star",
                "SELECT u.x, l.z FROM t AS u(x, y, w), LATERAL (SELECT * FROM (SELECT x + y AS z)) AS l",
                ["INT", "INT"],
            ),
            (
                "LATERAL SELECT u.*",
                "SELECT l.x, l.y FROM t AS u(x, y, w), LATERAL (SELECT u.*) AS l",
                ["INT", "INT"],
            ),
            (
                "LATERAL UNION ALL with alias cols",
                "SELECT u.x, l.p FROM t AS u(x, y, w), LATERAL (SELECT x AS z UNION ALL SELECT y AS z) AS l(p)",
                ["INT", "INT"],
            ),
            (
                "LATERAL UNION ALL referenced by second LATERAL",
                "SELECT l1.p, l2.z FROM t AS u(x, y, w), LATERAL (SELECT u.x AS a1, u.y AS b1 UNION ALL SELECT u.y, u.x) AS l1(p, q), LATERAL (SELECT l1.p + l1.q AS z) AS l2",
                ["INT", "INT"],
            ),
            (
                "LATERAL partial alias cols l(p)",
                "SELECT l.p, l.b1, l2.z FROM t AS u(x, y, w), LATERAL (SELECT u.x AS a1, u.y AS b1) AS l(p), LATERAL (SELECT p + b1 AS z) AS l2",
                ["INT", "INT", "INT"],
            ),
            (
                "LATERAL TVF UNNEST",
                "SELECT u.x, v.val FROM t AS u(x, y, w), LATERAL UNNEST([x, y]) AS v(val)",
                ["INT", "INT"],
            ),
            (
                "LEFT JOIN LATERAL with ON",
                "SELECT u.x, l.p FROM t AS u(x, y, w) LEFT JOIN LATERAL (SELECT u.x + 1 AS p) AS l ON u.y > l.p",
                ["INT", "INT"],
            ),
            (
                "SEMI JOIN before LATERAL does not shadow preceding alias col",
                "SELECT u.x, l.z FROM t AS u(x, y, w) SEMI JOIN s ON u.x = s.id, LATERAL (SELECT x + y AS z) AS l",
                ["INT", "INT"],
            ),
            (
                "parenthesized join before LATERAL",
                "SELECT u.x, l.z FROM (t AS u(x, y, w) JOIN s AS v(id, val) ON u.x = v.id), LATERAL (SELECT x + val AS z) AS l",
                ["INT", "INT"],
            ),
            (
                "nested LATERAL inside LATERAL (unqualified outer alias cols)",
                "SELECT u.x, l1.z FROM t AS u(x, y, w), LATERAL (SELECT l2.q AS z FROM s AS v(p, r), LATERAL (SELECT x + y + p AS q) AS l2) AS l1",
                ["INT", "INT"],
            ),
            (
                "LATERAL with CTE inside referencing u alias cols",
                "SELECT u.x, l.z FROM t AS u(x, y, w), LATERAL (WITH c AS (SELECT x + y AS v) SELECT c.v AS z FROM c) AS l",
                ["INT", "INT"],
            ),
            (
                "LATERAL with CTE inside referencing CTE ref alias cols",
                "WITH c AS (SELECT a, b FROM t) SELECT d.p, l.z FROM c AS d(p, q), LATERAL (WITH ic AS (SELECT p + q AS v) SELECT ic.v AS z FROM ic) AS l",
                ["INT", "INT"],
            ),
            (
                "LATERAL struct dot access via alias col",
                "SELECT u.a, l.f FROM st AS u(a, payload), LATERAL (SELECT u.payload.f AS f) AS l",
                ["INT", "INT"],
            ),
            (
                "LATERAL unqualified struct dot access via alias col",
                "SELECT u.a, l.f FROM st AS u(a, payload), LATERAL (SELECT payload.f AS f) AS l",
                ["INT", "INT"],
            ),
            (
                "LATERAL unqualified outer struct dot access with later shadow sibling",
                "SELECT st.a FROM (SELECT a, rec FROM st LIMIT 10) AS st WHERE EXISTS (SELECT 1 FROM t AS u(x, y, w), LATERAL (SELECT rec.f AS f) AS l, loc_no_b AS st WHERE l.f = st.id)",
                ["INT"],
            ),
            (
                "LATERAL inside EXISTS with non-mergeable outer derived table + later shadow sibling (qualified)",
                "SELECT raw_t.a FROM (SELECT a, b FROM raw_t LIMIT 10) AS raw_t WHERE EXISTS (SELECT 1 FROM t AS u(x, y, w), LATERAL (SELECT u.x + raw_t.b AS z) AS l, loc_no_b AS raw_t WHERE l.z = raw_t.id)",
                ["INT"],
            ),
            (
                "LATERAL inside EXISTS with non-mergeable outer derived table + later shadow sibling (unqualified)",
                "SELECT raw_t.a FROM (SELECT a, b FROM raw_t LIMIT 10) AS raw_t WHERE EXISTS (SELECT 1 FROM t AS u(x, y, w), LATERAL (SELECT x + b AS z) AS l, loc_no_b AS raw_t WHERE l.z = raw_t.id)",
                ["INT"],
            ),
            (
                "nested LATERAL with later shadow sibling on non-mergeable outer derived table",
                "SELECT u.x, l1.z FROM (SELECT a, b FROM t LIMIT 10) AS u(x, y), LATERAL (SELECT l2.q AS z FROM s AS v(p, r), LATERAL (SELECT u.x + u.y + v.p AS q) AS l2, loc_no_b AS u WHERE l2.q > u.id) AS l1",
                ["INT", "INT"],
            ),
        ]

        for name, sql, expected_types in cases:
            with self.subTest(case=name):
                self._assert_duckdb_equiv(sql, expected_types=expected_types)

        # Verify SEMI JOIN preceding LATERAL actually qualified `x` to `"u"."x"`
        semi_qual, _ = self._assert_duckdb_equiv(
            "SELECT u.x, l.z FROM t AS u(x, y, w) SEMI JOIN s ON u.x = s.id, LATERAL (SELECT x + y AS z) AS l"
        )
        self.assertIn('"u"."x" + "u"."y"', semi_qual.sql("duckdb"))

        # Multi-expression, WITH ORDINALITY, STRUCT, offset=True, and unmatched column typing on LATERAL/bare UNNEST
        unnest_type_cases = [
            (
                "multi-expression LATERAL UNNEST",
                "SELECT v.c1, v.c2 FROM t, LATERAL UNNEST([t.a], [t.c]) AS v(c1, c2)",
                ["INT", "TEXT"],
            ),
            (
                "LATERAL UNNEST WITH ORDINALITY",
                "SELECT v.val, v.ord FROM t, LATERAL UNNEST([t.c]) WITH ORDINALITY AS v(val, ord)",
                ["TEXT", "BIGINT"],
            ),
            (
                "LATERAL UNNEST STRUCT WITH ORDINALITY",
                "SELECT v.rec, v.ord FROM st, LATERAL UNNEST([st.rec]) WITH ORDINALITY AS v(rec, ord)",
                ["STRUCT(f INT, g TEXT)", "BIGINT"],
            ),
            (
                "bare multi-expression UNNEST",
                "SELECT v.c1, v.c2 FROM t, UNNEST([t.a], [t.c]) AS v(c1, c2)",
                ["INT", "TEXT"],
            ),
            (
                "unmatched named column on LATERAL UNNEST stays UNKNOWN",
                "SELECT v.val, v.missing FROM t, LATERAL UNNEST([t.a]) AS v(val)",
                ["INT", "UNKNOWN"],
            ),
            (
                "unmatched named column on bare UNNEST stays UNKNOWN",
                "SELECT v.val, v.missing FROM t, UNNEST([t.a]) AS v(val)",
                ["INT", "UNKNOWN"],
            ),
        ]
        for name, sql, expected_types in unnest_type_cases:
            with self.subTest(unnest_case=name):
                ann = annotate_types(
                    parse_one(sql, read="duckdb"), schema=self.schema, dialect="duckdb"
                )
                self.assertIsInstance(ann, exp.Select)
                assert isinstance(ann, exp.Select)
                got_types = [s.type.sql("duckdb") if s.type else "" for s in ann.selects]
                self.assertEqual(expected_types, got_types)

        # Programmatic offset=True on LATERAL UNNEST(ARRAY<STRUCT>) maps alias[0]=STRUCT and alias[1]=BIGINT
        offset_true_ast = parse_one(
            "SELECT v.rec, v.ord FROM st, LATERAL UNNEST([st.rec]) AS v(rec, ord)",
            read="duckdb",
        )
        unnest_node = offset_true_ast.find(exp.Unnest)
        assert unnest_node is not None
        unnest_node.set("offset", True)
        ann_offset_true = annotate_types(offset_true_ast, schema=self.schema, dialect="duckdb")
        self.assertIsInstance(ann_offset_true, exp.Select)
        assert isinstance(ann_offset_true, exp.Select)
        self.assertEqual(
            [s.type.sql("duckdb") if s.type else "" for s in ann_offset_true.selects],
            ["STRUCT(f INT, g TEXT)", "BIGINT"],
        )

    def test_duckdb_live_aud3_6a_d_correlated_cte_propagation_and_isolation(self) -> None:
        cases: list[tuple[str, str, list[str]]] = [
            (
                "CTE in EXISTS unqualified outer col",
                "SELECT a FROM raw_t WHERE EXISTS (WITH cte AS (SELECT b AS v) SELECT 1 FROM cte WHERE cte.v > 15)",
                ["INT"],
            ),
            (
                "CTE in EXISTS outer base table alias cols",
                "SELECT u.x FROM t AS u(x, y, w) WHERE EXISTS (WITH cte AS (SELECT y AS v) SELECT 1 FROM cte WHERE cte.v > 15)",
                ["INT"],
            ),
            (
                "CTE in EXISTS qualified outer col + local shadow with different type",
                "SELECT raw_t.a FROM raw_t WHERE EXISTS (WITH cte AS (SELECT raw_t.b AS v) SELECT 1 FROM cte JOIN loc AS raw_t ON raw_t.id = cte.v)",
                ["INT"],
            ),
            (
                "CTE in EXISTS unqualified outer col + local shadow with different type",
                "SELECT raw_t.a FROM raw_t WHERE EXISTS (WITH cte AS (SELECT b AS v) SELECT 1 FROM cte JOIN loc AS raw_t ON raw_t.id = cte.v)",
                ["INT"],
            ),
            (
                "CTE in EXISTS preserves outer non-mergeable derived table col under pushdown_projections + local shadow",
                "SELECT raw_t.a FROM (SELECT a, b FROM raw_t LIMIT 10) AS raw_t WHERE EXISTS (WITH cte AS (SELECT raw_t.b AS v) SELECT 1 FROM cte JOIN loc_no_b AS raw_t ON raw_t.id = cte.v + 1)",
                ["INT"],
            ),
            (
                "CTE in EXISTS preserves outer LEFT JOIN under eliminate_joins",
                "SELECT t.a FROM t LEFT JOIN s ON t.a = s.id WHERE EXISTS (WITH cte AS (SELECT s.x AS v) SELECT 1 FROM cte WHERE cte.v = 200)",
                ["INT"],
            ),
            (
                "CTE in scalar subquery",
                "SELECT raw_t.a, (WITH cte AS (SELECT raw_t.b + 1 AS v) SELECT cte.v FROM cte) AS res FROM raw_t",
                ["INT", "INT"],
            ),
            (
                "CTE in scalar subquery with local shadow of VARCHAR b preserves outer INT type",
                "SELECT raw_t.a, (WITH cte AS (SELECT raw_t.b AS v) SELECT cte.v FROM cte JOIN loc AS raw_t ON raw_t.id = cte.v) AS res FROM raw_t",
                ["INT", "INT"],
            ),
            (
                "CTE in IN subquery",
                "SELECT raw_t.a FROM raw_t WHERE raw_t.b IN (WITH cte AS (SELECT raw_t.b AS v) SELECT cte.v FROM cte WHERE cte.v >= 20)",
                ["INT"],
            ),
            (
                "chained CTEs in EXISTS",
                "SELECT raw_t.a FROM raw_t WHERE EXISTS (WITH c1 AS (SELECT raw_t.b AS v), c2 AS (SELECT c1.v + 1 AS w FROM c1) SELECT 1 FROM c2 WHERE c2.w > 20)",
                ["INT"],
            ),
            (
                "nested CTE inside CTE in EXISTS with local shadow",
                "SELECT raw_t.a FROM raw_t WHERE EXISTS (WITH oc AS (WITH ic AS (SELECT raw_t.b AS v) SELECT ic.v FROM ic JOIN loc AS raw_t ON raw_t.id = ic.v) SELECT 1 FROM oc)",
                ["INT"],
            ),
            (
                "CTE attached to SetOperation in EXISTS",
                "SELECT raw_t.a FROM raw_t WHERE EXISTS (WITH cte AS (SELECT raw_t.b AS v) SELECT cte.v FROM cte WHERE cte.v = 10 UNION ALL SELECT cte.v FROM cte WHERE cte.v = 30)",
                ["INT"],
            ),
            (
                "CTE with UNION body in EXISTS + local shadow",
                "SELECT raw_t.a FROM raw_t WHERE EXISTS (WITH cte AS (SELECT raw_t.b AS v UNION ALL SELECT raw_t.b + 1 AS v) SELECT 1 FROM cte JOIN loc_no_b AS raw_t ON raw_t.id = cte.v)",
                ["INT"],
            ),
            (
                "recursive correlated CTE in EXISTS on non-mergeable outer derived table",
                "SELECT raw_t.a FROM (SELECT a, b FROM raw_t LIMIT 10) AS raw_t WHERE EXISTS (WITH RECURSIVE r AS (SELECT raw_t.a AS n UNION ALL SELECT r.n + 1 FROM r WHERE r.n < 3) SELECT 1 FROM r WHERE r.n = 2)",
                ["INT"],
            ),
            (
                "CTE in JOIN ON disambiguates against later JOIN",
                "SELECT t1.a, t2.k, t3.k AS k3 FROM t1 JOIN t2 ON t1.a = t2.a AND EXISTS (WITH cte AS (SELECT k AS v) SELECT 1 FROM cte WHERE cte.v = 10) JOIN t3 ON t2.a = t3.a",
                ["INT", "INT", "INT"],
            ),
            (
                "correlated col inside inner JOIN ON inside outer JOIN ON disambiguates against later JOIN",
                "SELECT t1.a, t2.k, t3.k AS k3 FROM t1 JOIN t2 ON t1.a = t2.a AND EXISTS (SELECT 1 FROM s JOIN t1 AS s2 ON s.id = s2.a AND k = 10) JOIN t3 ON t2.a = t3.a",
                ["INT", "INT", "INT"],
            ),
            (
                "correlated col inside inner JOIN ON reusing outer table alias does not leak inner join",
                "SELECT t1.a, t2.k, t3.k AS k3 FROM t1 JOIN t2 ON t1.a = t2.a AND EXISTS (SELECT 1 FROM s JOIN t1 ON s.id = t1.a AND k = 10) JOIN t3 ON t2.a = t3.a",
                ["INT", "INT", "INT"],
            ),
            (
                "subquery inside TVF join.this does not see TVF itself",
                "SELECT t1.a, g.k FROM t1 JOIN my_tvf((SELECT t2.k FROM t2 WHERE t2.a = t1.a)) AS g ON TRUE",
                ["INT", "UNKNOWN"],
            ),
            (
                "LATERAL inside CTE with shadowed alias in CTE owner qualifies outer col",
                "SELECT raw_t.a FROM raw_t WHERE EXISTS (WITH cte AS (SELECT l.z FROM s AS v(p, r), LATERAL (SELECT b + v.p AS z) AS l) SELECT 1 FROM cte JOIN loc_no_b AS raw_t ON raw_t.id = cte.z)",
                ["INT"],
            ),
            (
                "SEMI JOIN with shadowed alias before LATERAL qualifies outer col",
                "SELECT raw_t.a FROM raw_t WHERE EXISTS (SELECT 1 FROM s SEMI JOIN loc_no_b AS raw_t ON s.id = raw_t.id - 10, LATERAL (SELECT b + s.x AS z) AS l WHERE l.z = 110)",
                ["INT"],
            ),
            (
                "CTE inside doubly-nested EXISTS with intermediate scope shadowing outer alias",
                "SELECT raw_t.a FROM raw_t WHERE EXISTS (SELECT 1 FROM loc_no_b AS raw_t WHERE EXISTS (WITH c AS (SELECT b AS v) SELECT 1 FROM c WHERE c.v = 10))",
                ["INT"],
            ),
            (
                "CTE struct dot access in EXISTS with local shadow",
                "SELECT st.a FROM st WHERE EXISTS (WITH cte AS (SELECT st.rec.f AS v) SELECT 1 FROM cte JOIN loc_no_b AS st ON st.id = cte.v)",
                ["INT"],
            ),
            (
                "CTE whole-row TableColumn in EXISTS on non-mergeable derived table + local shadow",
                "SELECT raw_t.a FROM (SELECT a, b FROM raw_t LIMIT 10) AS raw_t WHERE EXISTS (WITH cte AS (SELECT CAST(to_json(raw_t) AS VARCHAR) AS j) SELECT 1 FROM cte JOIN loc_no_b AS raw_t ON raw_t.id = 10 WHERE cte.j LIKE '%20%')",
                ["INT"],
            ),
        ]

        for name, sql, expected_types in cases:
            with self.subTest(case=name):
                self._assert_duckdb_equiv(sql, expected_types=expected_types)

        # Verify scope.external_columns propagates correlated CTE external columns to the EXISTS scope
        qual_expr = qualify(
            parse_one(
                "SELECT raw_t.a FROM raw_t WHERE EXISTS (WITH cte AS (SELECT raw_t.b AS v) SELECT 1 FROM cte JOIN loc AS raw_t ON raw_t.id = cte.v)",
                read="duckdb",
            ),
            schema=self.schema,
            dialect="duckdb",
            isolate_tables=False,
        )
        root = build_scope(qual_expr)
        assert root is not None
        self.assertEqual(len(root.subquery_scopes), 1)
        exists_scope = root.subquery_scopes[0]
        self.assertTrue(exists_scope.is_correlated_subquery)
        self.assertEqual(
            [(c.table, c.name) for c in exists_scope.external_columns], [("raw_t", "b")]
        )

        # Negative validation controls: invalid references must still raise OptimizeError
        for bad_sql in (
            "SELECT a FROM raw_t WHERE EXISTS (WITH c AS (SELECT nope.x) SELECT 1 FROM c)",
            "SELECT u.x, l.z FROM t AS u(x, y, w), LATERAL (SELECT v.id AS z) AS l, loc AS v",
        ):
            with self.subTest(invalid_sql=bad_sql):
                with self.assertRaises(OptimizeError):
                    qualify(
                        parse_one(bad_sql, read="duckdb"),
                        schema=self.schema,
                        dialect="duckdb",
                        isolate_tables=False,
                    )

    def test_duckdb_live_aud3_6b_named_window_alias_and_guards(self) -> None:
        cases: list[tuple[str, str]] = [
            (
                "named WINDOW proj alias in PARTITION BY",
                "SELECT a + 1 AS x, SUM(b) OVER w AS s FROM t WINDOW w AS (PARTITION BY x ORDER BY b)",
            ),
            (
                "named WINDOW chained proj alias",
                "SELECT a + 1 AS x, x * 2 AS y, SUM(b) OVER w AS s FROM t WINDOW w AS (PARTITION BY y ORDER BY b)",
            ),
            (
                "named WINDOW aggregate alias in ORDER BY",
                "SELECT a, SUM(b) AS sb, ROW_NUMBER() OVER w AS rn FROM t GROUP BY a WINDOW w AS (ORDER BY sb)",
            ),
            (
                "named WINDOW shadowed source col keeps source binding",
                "SELECT a % 2 AS a, SUM(b) OVER w AS s FROM t WINDOW w AS (PARTITION BY a ORDER BY b)",
            ),
            (
                "named WINDOW literal alias in PARTITION BY",
                "SELECT 1 AS k, b, SUM(b) OVER w AS s FROM t WINDOW w AS (PARTITION BY k ORDER BY b)",
            ),
            (
                "named WINDOW + QUALIFY",
                "SELECT a + 1 AS x, b FROM t WINDOW w AS (PARTITION BY x ORDER BY b) QUALIFY ROW_NUMBER() OVER w = 1",
            ),
            (
                "chained named WINDOW w2(w1) with proj alias",
                "SELECT a + 1 AS x, SUM(b) OVER w2 AS s FROM t WINDOW w1 AS (PARTITION BY x), w2 AS (w1 ORDER BY b)",
            ),
            (
                "correlated outer col in named WINDOW inside EXISTS on non-mergeable derived table",
                "SELECT raw_t.a FROM (SELECT a, b FROM raw_t LIMIT 10) AS raw_t WHERE EXISTS (SELECT SUM(t.b) OVER w AS s FROM t WINDOW w AS (PARTITION BY raw_t.b ORDER BY t.a))",
            ),
            (
                "positive control: QUALIFY ref to window projection alias still expands",
                "SELECT a, ROW_NUMBER() OVER (ORDER BY a) AS rn FROM t QUALIFY rn <= 2",
            ),
        ]

        for name, sql in cases:
            with self.subTest(case=name):
                self._assert_duckdb_equiv(sql)

        # Positive control: verify QUALIFY actually expanded rn -> ROW_NUMBER() OVER (...)
        qual_pos = qualify(
            parse_one(
                "SELECT a, ROW_NUMBER() OVER (ORDER BY a) AS rn FROM t QUALIFY rn <= 2",
                read="duckdb",
            ),
            schema=self.schema,
            dialect="duckdb",
            isolate_tables=False,
        )
        self.assertIsNotNone(qual_pos.args["qualify"].find(exp.Window))

        # Guard controls: window projection alias must NOT expand into named WINDOW, nested OVER, or FILTER
        guard_cases = [
            (
                "window alias in named WINDOW",
                "SELECT ROW_NUMBER() OVER (ORDER BY a) AS rn, SUM(b) OVER w AS s FROM t WINDOW w AS (ORDER BY rn)",
                lambda tree: tree.args["windows"][0].args["order"],
            ),
            (
                "window alias inside nested OVER in QUALIFY",
                "SELECT ROW_NUMBER() OVER (ORDER BY a) AS rn FROM t QUALIFY SUM(rn) OVER () > 1",
                lambda tree: tree.args["qualify"].find(exp.Window).this,
            ),
            (
                "window alias inside aggregate FILTER",
                "SELECT ROW_NUMBER() OVER (ORDER BY a) AS rn, COUNT(*) FILTER (WHERE rn > 1) AS c FROM t GROUP BY a",
                lambda tree: tree.find(exp.Filter),
            ),
        ]
        for name, sql, target_getter in guard_cases:
            with self.subTest(guard=name):
                tree = qualify(
                    parse_one(sql, read="duckdb"),
                    schema=self.schema,
                    dialect="duckdb",
                    isolate_tables=False,
                    validate_qualify_columns=False,
                )
                target = target_getter(tree)
                self.assertIsNotNone(target)
                self.assertIsNone(
                    target.find(exp.Window),
                    msg=f"Window illegally expanded into {name}: {tree.sql('duckdb')}",
                )

    def test_cross_dialect_lateral_and_window_alias_guards(self) -> None:
        # Standalone qualify_columns on BigQuery column-only UNNEST alias (TableAlias.this is None)
        bq_unnest = qualify_columns(
            parse_one("SELECT val FROM UNNEST([1, 2]) AS val", read="bigquery"),
            schema={},
            dialect="bigquery",
        )
        bq_col = bq_unnest.find(exp.Column)
        self.assertIsNotNone(bq_col)
        assert bq_col is not None
        self.assertEqual(bq_col.table, "val")
        self.assertEqual(
            bq_unnest.sql("bigquery"), "SELECT val.val AS val FROM UNNEST([1, 2]) AS val"
        )

        # Verify LATERAL in CTE and SEMI JOIN before LATERAL both qualify outer `raw_t.b` (not left bare)
        for sql in (
            "SELECT raw_t.a FROM raw_t WHERE EXISTS (WITH cte AS (SELECT l.z FROM s AS v(p, r), LATERAL (SELECT b + v.p AS z) AS l) SELECT 1 FROM cte JOIN loc_no_b AS raw_t ON raw_t.id = cte.z)",
            "SELECT raw_t.a FROM raw_t WHERE EXISTS (SELECT 1 FROM s SEMI JOIN loc_no_b AS raw_t ON s.id = raw_t.id - 10, LATERAL (SELECT b + s.x AS z) AS l WHERE l.z = 110)",
        ):
            q = qualify(
                parse_one(sql, read="duckdb"),
                schema=self.schema,
                dialect="duckdb",
                isolate_tables=False,
            )
            self.assertIn('"raw_t"."b"', q.sql("duckdb"))

        # Postgres: quoted LATERAL source alias preserves identifier quoting
        pg = qualify(
            parse_one(
                'SELECT "U"."X", l.z FROM t AS "U"("X", "Y", "W"), LATERAL (SELECT "X" + "Y" AS z) AS l',
                read="postgres",
            ),
            schema=self.schema,
            dialect="postgres",
            isolate_tables=False,
        )
        _assert_tree_integrity(self, pg)
        self.assertIn('"U"."X" + "U"."Y"', pg.sql("postgres"))

        # BigQuery: window projection alias must not expand into GROUP BY, HAVING, or WHERE
        bq_group = qualify(
            parse_one(
                "SELECT a, ROW_NUMBER() OVER (ORDER BY a) AS a FROM t GROUP BY a",
                read="bigquery",
            ),
            schema=self.schema,
            dialect="bigquery",
        )
        self.assertIsNone(bq_group.args["group"].find(exp.Window))
        self.assertEqual(bq_group.args["group"].sql("bigquery"), "GROUP BY `t`.`a`")

        bq_having = qualify(
            parse_one(
                "SELECT a, ROW_NUMBER() OVER (ORDER BY a) AS a FROM t GROUP BY a HAVING a > 1",
                read="bigquery",
            ),
            schema=self.schema,
            dialect="bigquery",
        )
        self.assertIsNone(bq_having.args["having"].find(exp.Window))
        self.assertEqual(bq_having.args["having"].sql("bigquery"), "HAVING `t`.`a` > 1")

        bq_where = qualify(
            parse_one(
                "SELECT a, ROW_NUMBER() OVER (ORDER BY a) AS a FROM t WHERE a > 1",
                read="bigquery",
            ),
            schema=self.schema,
            dialect="bigquery",
        )
        self.assertIsNone(bq_where.args["where"].find(exp.Window))
        self.assertEqual(bq_where.args["where"].sql("bigquery"), "WHERE `t`.`a` > 1")

        # ClickHouse: window projection alias must not expand into GROUP BY
        ch_group = qualify(
            parse_one(
                "SELECT a, ROW_NUMBER() OVER (ORDER BY a) AS a FROM t GROUP BY a",
                read="clickhouse",
            ),
            schema=self.schema,
            dialect="clickhouse",
        )
        self.assertIsNone(ch_group.args["group"].find(exp.Window))
        self.assertEqual(ch_group.args["group"].sql("clickhouse"), 'GROUP BY "t"."a"')

        # Snowflake: QUALIFY expands top-level window alias, does not nest window inside window
        sf_ok = qualify(
            parse_one(
                "SELECT a, ROW_NUMBER() OVER (ORDER BY a) AS rn FROM t QUALIFY rn = 1",
                read="snowflake",
            ),
            schema=self.schema,
            dialect="snowflake",
        )
        self.assertIsNotNone(sf_ok.args["qualify"].find(exp.Window))

        sf_nested = qualify(
            parse_one(
                "SELECT a, ROW_NUMBER() OVER (ORDER BY a) AS rn FROM t QUALIFY SUM(rn) OVER () = 1",
                read="snowflake",
            ),
            schema=self.schema,
            dialect="snowflake",
            validate_qualify_columns=False,
        )
        sf_win = sf_nested.args["qualify"].find(exp.Window)
        self.assertIsNotNone(sf_win)
        assert sf_win is not None
        self.assertIsNone(sf_win.this.find(exp.Window))


if __name__ == "__main__":
    unittest.main()
