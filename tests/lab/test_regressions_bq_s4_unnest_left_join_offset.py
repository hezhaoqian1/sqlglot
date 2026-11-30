import unittest

import duckdb

from sqlglot import ErrorLevel, UnsupportedError, parse_one


class TestBQS4UnnestLeftJoinAndOffset(unittest.TestCase):
    def test_spark_hive_left_join_unnest_preserves_outer_and_guards_on(self):
        # LEFT JOIN UNNEST -> LATERAL VIEW OUTER EXPLODE (preserves empty/NULL array rows)
        tree = parse_one("SELECT t.id, x FROM t LEFT JOIN UNNEST(t.arr) AS x", read="bigquery")
        for target in ("spark", "spark2", "hive"):
            with self.subTest(target=target):
                self.assertEqual(
                    tree.copy().sql(target),
                    "SELECT t.id, x FROM t LATERAL VIEW OUTER EXPLODE(t.arr) AS x",
                )

        # LEFT JOIN UNNEST WITH OFFSET -> LATERAL VIEW OUTER POSEXPLODE
        offset_tree = parse_one(
            "SELECT t.id, x, pos FROM t LEFT JOIN UNNEST(t.arr) AS x WITH OFFSET AS pos",
            read="bigquery",
        )
        for target in ("spark", "spark2", "hive"):
            with self.subTest(target=target):
                self.assertEqual(
                    offset_tree.copy().sql(target),
                    "SELECT t.id, x, pos FROM t LATERAL VIEW OUTER POSEXPLODE(t.arr) AS pos, x",
                )

        # LEFT JOIN UNNEST ... ON TRUE and ON (TRUE) -> LATERAL VIEW OUTER EXPLODE
        for on_sql in (
            "SELECT t.id, u.x FROM t LEFT JOIN UNNEST(t.arr) AS u(x) ON TRUE",
            "SELECT t.id, u.x FROM t LEFT JOIN UNNEST(t.arr) AS u(x) ON (TRUE)",
        ):
            with self.subTest(on_sql=on_sql):
                self.assertEqual(
                    parse_one(on_sql, read="trino").sql("spark"),
                    "SELECT t.id, u.x FROM t LATERAL VIEW OUTER EXPLODE(t.arr) u AS x",
                )

        # Non-trivial ON predicate and unsupported join kinds/methods must NOT silently drop semantics
        for bad_sql, read_dialect in (
            ("SELECT t.id, x FROM t LEFT JOIN UNNEST(t.arr) AS x ON x > 1", "bigquery"),
            ("SELECT t.id, x FROM t RIGHT JOIN UNNEST(t.arr) AS x", "bigquery"),
            ("SELECT t.id, x FROM t FULL OUTER JOIN UNNEST(t.arr) AS x", "bigquery"),
            ("SELECT t.id, x FROM t LEFT SEMI JOIN UNNEST(t.arr) AS x", "spark"),
            ("SELECT t.id, x FROM t LEFT ANTI JOIN UNNEST(t.arr) AS x", "spark"),
            ("SELECT t.id, x FROM t NATURAL LEFT JOIN UNNEST(t.arr) AS x", "postgres"),
        ):
            bad_tree = parse_one(bad_sql, read=read_dialect)
            for target in ("spark", "spark2", "hive"):
                with self.subTest(bad_sql=bad_sql, target=target):
                    with self.assertRaises(UnsupportedError):
                        bad_tree.copy().sql(target, unsupported_level=ErrorLevel.RAISE)

        # Positive control: CROSS JOIN UNNEST stays non-OUTER LATERAL VIEW EXPLODE
        cross_tree = parse_one(
            "SELECT t.id, x FROM t CROSS JOIN UNNEST(t.arr) AS x", read="bigquery"
        )
        self.assertEqual(
            cross_tree.sql("spark"),
            "SELECT t.id, x FROM t LATERAL VIEW EXPLODE(t.arr) AS x",
        )

    def test_presto_athena_unnest_with_offset_is_zero_based(self):
        # Standalone FROM UNNEST(...) WITH OFFSET -> 0-based (_ordinality - 1)
        tree = parse_one(
            "SELECT x, pos FROM UNNEST([10, 20, 30]) AS x WITH OFFSET AS pos",
            read="bigquery",
        )
        expected = (
            "SELECT x, pos FROM (SELECT _value AS x, _ordinality - 1 AS pos "
            "FROM UNNEST(ARRAY[10, 20, 30]) WITH ORDINALITY AS _u(_value, _ordinality))"
        )
        for target in ("presto", "trino", "athena"):
            with self.subTest(target=target):
                self.assertEqual(tree.copy().sql(target), expected)

        # CROSS JOIN UNNEST(...) WITH OFFSET -> CROSS JOIN LATERAL (... _ordinality - 1 ...)
        join_tree = parse_one(
            "SELECT t.id, x, pos FROM t CROSS JOIN UNNEST(t.arr) AS x WITH OFFSET AS pos",
            read="bigquery",
        )
        expected_join = (
            "SELECT t.id, x, pos FROM t CROSS JOIN LATERAL "
            "(SELECT _value AS x, _ordinality - 1 AS pos "
            "FROM UNNEST(t.arr) WITH ORDINALITY AS _u(_value, _ordinality))"
        )
        for target in ("presto", "trino", "athena"):
            with self.subTest(target=target):
                self.assertEqual(join_tree.copy().sql(target), expected_join)

    def test_left_join_unnest_emits_on_true_in_postgres_trino_databricks(self):
        tree = parse_one("SELECT t.id, x FROM t LEFT JOIN UNNEST(t.arr) AS x", read="bigquery")
        self.assertEqual(
            tree.copy().sql("postgres"),
            "SELECT t.id, x FROM t LEFT JOIN UNNEST(t.arr) AS _t0(x) ON TRUE",
        )
        self.assertEqual(
            tree.copy().sql("trino"),
            "SELECT t.id, x FROM t LEFT JOIN UNNEST(t.arr) AS _t0(x) ON TRUE",
        )
        self.assertEqual(
            tree.copy().sql("athena"),
            "SELECT t.id, x FROM t LEFT JOIN UNNEST(t.arr) AS _t0(x) ON TRUE",
        )
        self.assertEqual(
            tree.copy().sql("databricks"),
            "SELECT t.id, x FROM t LEFT JOIN LATERAL EXPLODE(t.arr) AS _t0(x) ON TRUE",
        )

        # LEFT JOIN UNNEST WITH OFFSET also emits ON TRUE in Postgres, Trino, and Databricks
        off_tree = parse_one(
            "SELECT t.id, x, pos FROM t LEFT JOIN UNNEST(t.arr) AS x WITH OFFSET AS pos",
            read="bigquery",
        )
        self.assertEqual(
            off_tree.copy().sql("postgres"),
            "SELECT t.id, x, pos FROM t LEFT JOIN LATERAL "
            "(SELECT unnest AS x, ordinality - 1 AS pos FROM UNNEST(t.arr) WITH ORDINALITY) AS x ON TRUE",
        )
        self.assertEqual(
            off_tree.copy().sql("trino"),
            "SELECT t.id, x, pos FROM t LEFT JOIN LATERAL "
            "(SELECT _value AS x, _ordinality - 1 AS pos "
            "FROM UNNEST(t.arr) WITH ORDINALITY AS _u(_value, _ordinality)) ON TRUE",
        )
        self.assertEqual(
            off_tree.copy().sql("databricks"),
            "SELECT t.id, x, pos FROM t LEFT JOIN LATERAL "
            "(SELECT * EXCEPT (pos), pos AS pos FROM POSEXPLODE(t.arr)) AS _t0(x, pos) ON TRUE",
        )

        # Explicit ON predicate is preserved untouched
        pred_tree = parse_one(
            "SELECT t.id, x FROM t LEFT JOIN UNNEST(t.arr) AS x ON x > 1", read="bigquery"
        )
        self.assertEqual(
            pred_tree.copy().sql("postgres"),
            "SELECT t.id, x FROM t LEFT JOIN UNNEST(t.arr) AS _t0(x) ON x > 1",
        )
        self.assertEqual(
            pred_tree.copy().sql("trino"),
            "SELECT t.id, x FROM t LEFT JOIN UNNEST(t.arr) AS _t0(x) ON x > 1",
        )
        self.assertEqual(
            pred_tree.copy().sql("databricks"),
            "SELECT t.id, x FROM t LEFT JOIN LATERAL EXPLODE(t.arr) AS _t0(x) ON x > 1",
        )

    def test_left_join_unnest_with_offset_duckdb_live(self):
        con = duckdb.connect()
        try:
            con.execute(
                "CREATE TABLE t AS SELECT * FROM "
                "(VALUES (1, [10, 20]), (2, CAST([] AS INT[])), (3, CAST(NULL AS INT[]))) AS v(id, arr)"
            )
            duck_sql = parse_one(
                "SELECT t.id, x, pos FROM t LEFT JOIN UNNEST(t.arr) AS x WITH OFFSET AS pos ORDER BY t.id, pos",
                read="bigquery",
            ).sql("duckdb", unsupported_level=ErrorLevel.RAISE)
            self.assertEqual(
                con.execute(duck_sql).fetchall(),
                [(1, 10, 0), (1, 20, 1), (2, None, None), (3, None, None)],
                msg=duck_sql,
            )
        finally:
            con.close()

    def test_unnest_with_offset_copy_false_idempotent(self):
        queries = [
            "SELECT x, pos FROM UNNEST([10, 20, 30]) AS x WITH OFFSET AS pos",
            "SELECT t.id, x, pos FROM t CROSS JOIN UNNEST(t.arr) AS x WITH OFFSET AS pos",
            "SELECT t.id, x, pos FROM t LEFT JOIN UNNEST(t.arr) AS x WITH OFFSET AS pos",
        ]
        for sql in queries:
            for target in ("presto", "trino", "athena", "postgres", "duckdb", "databricks"):
                with self.subTest(sql=sql, target=target):
                    tree = parse_one(sql, read="bigquery")
                    before_repr = repr(tree)
                    first = tree.sql(target, copy=False)
                    second = tree.sql(target, copy=False)
                    self.assertEqual(first, second)
                    self.assertEqual(repr(tree), before_repr)
                    for node in tree.walk():
                        for child in node.iter_expressions():
                            self.assertIs(child.parent, node)

        # Databricks LATERAL UNNEST with alias on Lateral must also be copy=False idempotent
        lat_tree = parse_one(
            "SELECT t.id, u.x FROM t LEFT JOIN LATERAL UNNEST(t.arr) AS u(x)", read="postgres"
        )
        before_lat = repr(lat_tree)
        first_lat = lat_tree.sql("databricks", copy=False)
        second_lat = lat_tree.sql("databricks", copy=False)
        self.assertEqual(first_lat, second_lat)
        self.assertEqual(repr(lat_tree), before_lat)
        for node in lat_tree.walk():
            for child in node.iter_expressions():
                self.assertIs(child.parent, node)
