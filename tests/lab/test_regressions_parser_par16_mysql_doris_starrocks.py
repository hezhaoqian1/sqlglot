import unittest

from sqlglot import ErrorLevel, exp, parse_one
from sqlglot.errors import ParseError


class TestParserPar16MysqlDorisStarrocks(unittest.TestCase):
    def test_timestampadd_empty_or_sql_tsi_prefix_only_unit_no_value_error(self) -> None:
        for dialect in ("mysql", "doris", "starrocks"):
            for sql in (
                "SELECT TIMESTAMPADD('', 1, x)",
                "SELECT TIMESTAMPADD(SQL_TSI_, 1, x)",
                "SELECT TIMESTAMPADD(sql_tsi_, 1, x)",
            ):
                with self.subTest(dialect=dialect, sql=sql):
                    for level in (ErrorLevel.IGNORE, ErrorLevel.RAISE):
                        parsed = parse_one(sql, read=dialect, error_level=level)
                        self.assertIsInstance(parsed.expressions[0], exp.TimestampAdd)
                        self.assertTrue(parsed.sql(dialect))

            # Valid SQL_TSI_ stripping and regular units remain unchanged
            tsi = parse_one("SELECT TIMESTAMPADD(SQL_TSI_MINUTE, 1, x)", read=dialect)
            self.assertEqual(tsi.sql(dialect), "SELECT DATE_ADD(x, INTERVAL 1 MINUTE)")
            regular = parse_one("SELECT TIMESTAMPADD(DAY, 2, x)", read=dialect)
            self.assertEqual(regular.sql(dialect), "SELECT DATE_ADD(x, INTERVAL 2 DAY)")

    def test_mysql_date_functions_zero_args_do_not_bypass_raise(self) -> None:
        date_funcs = (
            ("DAY", exp.Day),
            ("DAYOFMONTH", exp.DayOfMonth),
            ("DAYOFWEEK", exp.DayOfWeek),
            ("DAYOFYEAR", exp.DayOfYear),
            ("MONTH", exp.Month),
            ("MONTHNAME", exp.TimeToStr),
            ("TO_DAYS", exp.ToDays),
            ("WEEK", exp.Week),
            ("WEEKOFYEAR", exp.WeekOfYear),
            ("YEAR", exp.Year),
            ("DATE_FORMAT", exp.TimeToStr),
        )
        for dialect in ("mysql", "doris", "starrocks"):
            for fn, cls in date_funcs:
                sql = f"SELECT {fn}()"
                with self.subTest(dialect=dialect, fn=fn):
                    with self.assertRaises(ParseError):
                        parse_one(sql, read=dialect, error_level=ErrorLevel.RAISE)
                    ignored = parse_one(sql, read=dialect, error_level=ErrorLevel.IGNORE)
                    self.assertIsInstance(ignored.expressions[0], cls)
                    self.assertIsNone(ignored.expressions[0].this)
                    self.assertTrue(ignored.sql(dialect))

        # Valid 1-arg calls preserve exact ASTs & SQL
        self.assertEqual(
            parse_one("SELECT MONTHNAME(x)", read="mysql").sql("mysql"),
            "SELECT DATE_FORMAT(x, '%M')",
        )
        self.assertEqual(
            parse_one("SELECT TO_DAYS(x)", read="mysql").sql("mysql"),
            "SELECT (DATEDIFF(x, '0000-01-01') + 1)",
        )
        self.assertEqual(
            parse_one("SELECT DATE_FORMAT(x, '%Y-%m-%d')", read="mysql").sql("mysql"),
            "SELECT DATE_FORMAT(x, '%Y-%m-%d')",
        )
        self.assertEqual(
            parse_one("SELECT WEEK(x, 1)", read="mysql").sql("mysql"),
            "SELECT WEEK(x, 1)",
        )

    def test_starrocks_pivot_missing_fields_no_index_error(self) -> None:
        for sql in (
            "SELECT * FROM t PIVOT (SUM(x))",
            "SELECT * FROM t PIVOT ()",
            "SELECT * FROM t PIVOT (SUM(x) AS s, COUNT(y) AS c)",
        ):
            with self.subTest(sql=sql):
                with self.assertRaises(ParseError):
                    parse_one(sql, read="starrocks", error_level=ErrorLevel.RAISE)
                ignored = parse_one(sql, read="starrocks", error_level=ErrorLevel.IGNORE)
                self.assertIsInstance(ignored, exp.Select)
                self.assertTrue(ignored.sql("starrocks"))

        # Valid StarRocks PIVOT remains unchanged
        valid = parse_one("SELECT * FROM t PIVOT (SUM(x) FOR a IN (1, 2))", read="starrocks")
        self.assertEqual(valid.sql("starrocks"), "SELECT * FROM t PIVOT(SUM(x) FOR a IN (1, 2))")

    def test_mysql_doris_starrocks_generator_malformed_ast_safety(self) -> None:
        # Missing cast target under IGNORE must not crash MySQLGenerator.cast_sql
        for dialect in ("mysql", "doris", "starrocks"):
            with self.subTest(dialect=dialect):
                ignored = parse_one(
                    "SELECT CAST(x AS )", read=dialect, error_level=ErrorLevel.IGNORE
                )
                self.assertTrue(ignored.sql(dialect))

        # GENERATED ALWAYS AS () STORED/VIRTUAL under IGNORE must not crash computedcolumnconstraint_sql
        for sql in (
            "CREATE TABLE t (a INT GENERATED ALWAYS AS () STORED)",
            "CREATE TABLE t (a INT GENERATED ALWAYS AS () VIRTUAL)",
        ):
            with self.subTest(sql=sql):
                ignored = parse_one(sql, read="mysql", error_level=ErrorLevel.IGNORE)
                self.assertEqual(ignored.sql("mysql"), sql)

        # MakeInterval with empty/None Kwarg fields must not crash MySQLGenerator.makeinterval_sql
        for expr in (
            exp.MakeInterval(day=exp.Kwarg(this=exp.var("days"), expression=None)),
            exp.MakeInterval(
                day=exp.Kwarg(this=exp.Literal.string(""), expression=exp.Literal.number(1))
            ),
            exp.MakeInterval(day=exp.Kwarg(this=None, expression=exp.Literal.number(1))),
        ):
            with self.subTest(expr=repr(expr)):
                self.assertTrue(expr.sql("mysql"))

        # Doris UniqueKeyProperty under Create without properties arg must not crash with KeyError
        doris_create = exp.Create(
            this=exp.table_("t"),
            kind="TABLE",
            expression=exp.UniqueKeyProperty(expressions=[exp.column("a")]),
        )
        self.assertTrue(doris_create.sql("doris"))

        # StarRocks DELETE with malformed BETWEEN (this=None or missing low/high) must not crash
        for sql in (
            "DELETE FROM t WHERE BETWEEN 1 AND 2",
            "DELETE FROM t WHERE x BETWEEN 1",
        ):
            with self.subTest(sql=sql):
                ignored = parse_one(sql, read="starrocks", error_level=ErrorLevel.IGNORE)
                self.assertTrue(ignored.sql("starrocks"))

        # Valid StarRocks DELETE ... BETWEEN rewrite unchanged
        valid_del = parse_one("DELETE FROM t WHERE x BETWEEN 1 AND 10", read="starrocks")
        self.assertEqual(valid_del.sql("starrocks"), "DELETE FROM t WHERE x >= 1 AND x <= 10")


if __name__ == "__main__":
    unittest.main()
