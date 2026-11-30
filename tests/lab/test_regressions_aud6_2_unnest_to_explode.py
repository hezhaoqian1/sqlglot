import unittest

from sqlglot import ErrorLevel, UnsupportedError, parse_one
from sqlglot.generator import logger as generator_logger


class TestAUD62UnnestToExplode(unittest.TestCase):
    def test_unsupported_join_unnest_does_not_silently_delete_join(self):
        cases = [
            ("postgres", "spark", "SELECT a.id, x FROM a LEFT JOIN UNNEST(a.arr) AS x ON TRUE"),
            ("postgres", "hive", "SELECT a.id, x FROM a LEFT JOIN UNNEST(a.arr) AS x ON TRUE"),
            ("postgres", "spark", "SELECT a.id, x FROM a CROSS JOIN UNNEST(a.arr) AS x"),
            ("presto", "spark", "SELECT a.id, x FROM a CROSS JOIN UNNEST(a.arr) AS t(x, y, z)"),
            # Multi-expr UNNEST with zero column aliases previously deleted the join with 0 warnings!
            ("presto", "spark", "SELECT a.id, x FROM a CROSS JOIN UNNEST(a.arr1, a.arr2) AS t"),
            ("presto", "hive", "SELECT a.id, x FROM a CROSS JOIN UNNEST(a.arr1, a.arr2) AS t"),
        ]
        for read_dialect, write_dialect, sql in cases:
            with self.subTest(read=read_dialect, write=write_dialect, sql=sql):
                tree = parse_one(sql, read=read_dialect)
                before_ast = tree.copy()

                with self.assertRaises(UnsupportedError):
                    tree.sql(write_dialect, unsupported_level=ErrorLevel.RAISE, copy=False)
                # Failure under copy=False must leave the original AST completely intact
                self.assertEqual(tree, before_ast)

                with self.assertLogs(generator_logger, level="WARNING") as logs:
                    out = tree.sql(write_dialect, unsupported_level=ErrorLevel.WARN)
                self.assertTrue(logs.output)
                self.assertIn("JOIN", out)
                self.assertNotEqual(out, "SELECT a.id, x FROM a")

    def test_multi_unnest_atomic_on_error(self):
        cases = [
            (
                "presto",
                "spark",
                "SELECT a.id, x, y FROM a CROSS JOIN UNNEST(a.arr1) AS t1(x) LEFT JOIN UNNEST(a.arr2) AS t2 ON TRUE",
                2,
            ),
            (
                "presto",
                "spark",
                "SELECT * FROM UNNEST(ARRAY[1, 2]) AS t1(x) LEFT JOIN UNNEST(ARRAY[3, 4]) AS t2 ON TRUE",
                1,
            ),
            (
                "presto",
                "hive",
                "SELECT a.id, x, y FROM a CROSS JOIN UNNEST(a.arr1) AS t1(x) CROSS JOIN UNNEST(a.arr2, a.arr3) AS t2(y, z)",
                2,
            ),
        ]
        for read_dialect, write_dialect, sql, expected_joins in cases:
            with self.subTest(read=read_dialect, write=write_dialect, sql=sql):
                tree = parse_one(sql, read=read_dialect)
                before_ast = tree.copy()

                with self.assertRaises(UnsupportedError):
                    tree.sql(write_dialect, unsupported_level=ErrorLevel.RAISE, copy=False)
                # Neither FROM UNNEST nor earlier valid JOIN UNNESTs may be mutated on failure
                self.assertEqual(tree, before_ast)

                with self.assertLogs(generator_logger, level="WARNING"):
                    out = tree.sql(write_dialect, unsupported_level=ErrorLevel.WARN)
                self.assertEqual(out.count("JOIN"), expected_joins)
                self.assertNotIn("LATERAL VIEW", out)

    def test_empty_unnest_raises_unsupported_not_value_error(self):
        for sql in (
            "SELECT * FROM UNNEST()",
            "SELECT * FROM a CROSS JOIN UNNEST() AS t(x)",
        ):
            with self.subTest(sql=sql):
                tree = parse_one(sql, read="presto", error_level=ErrorLevel.IGNORE)
                before_ast = tree.copy()
                with self.assertRaises(UnsupportedError):
                    tree.sql("spark", unsupported_level=ErrorLevel.RAISE, copy=False)
                self.assertEqual(tree, before_ast)

    def test_valid_unnest_to_explode_preserved(self):
        self.assertEqual(
            parse_one(
                "SELECT a.id, x FROM a LEFT JOIN UNNEST(a.arr) AS t(x) ON TRUE", read="postgres"
            ).sql("spark", unsupported_level=ErrorLevel.RAISE),
            "SELECT a.id, x FROM a LATERAL VIEW OUTER EXPLODE(a.arr) t AS x",
        )
        self.assertEqual(
            parse_one(
                "SELECT a.id, x, y FROM a CROSS JOIN UNNEST(a.arr1, a.arr2) AS t(x, y)",
                read="presto",
            ).sql("spark", unsupported_level=ErrorLevel.RAISE),
            "SELECT a.id, x, y FROM a LATERAL VIEW INLINE(ARRAYS_ZIP(a.arr1, a.arr2)) t AS x, y",
        )
        self.assertEqual(
            parse_one(
                "SELECT a.id, x, pos FROM a CROSS JOIN UNNEST(a.arr) WITH ORDINALITY AS t(x, pos)",
                read="presto",
            ).sql("spark", unsupported_level=ErrorLevel.RAISE),
            "SELECT a.id, x, pos FROM a LATERAL VIEW POSEXPLODE(a.arr) t AS pos, x",
        )
        self.assertEqual(
            parse_one(
                "SELECT * FROM UNNEST(ARRAY[1, 2]) AS t(x)",
                read="presto",
            ).sql("spark", unsupported_level=ErrorLevel.RAISE),
            "SELECT * FROM EXPLODE(ARRAY(1, 2)) AS t(x)",
        )


if __name__ == "__main__":
    unittest.main()
