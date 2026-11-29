import unittest

import sqlglot
from sqlglot import Dialect, exp
from sqlglot.errors import ErrorLevel
from sqlglot.tokens import TokenType

DIGIT_IDENT_DIALECTS = (
    "mysql",
    "spark",
    "spark2",
    "databricks",
    "hive",
    "clickhouse",
    "doris",
    "starrocks",
)


class TestAud411DigitIdentNumber(unittest.TestCase):
    def test_decimal_and_signed_scientific_do_not_swallow_following_keyword_or_alias(self) -> None:
        cases = [
            ("SELECT 1.5FROM t", "1.5", TokenType.FROM, "FROM"),
            ("SELECT 1.FROM t", "1.", TokenType.FROM, "FROM"),
            ("SELECT 1e+2FROM t", "1e+2", TokenType.FROM, "FROM"),
            ("SELECT 1e-2FROM t", "1e-2", TokenType.FROM, "FROM"),
            ("SELECT 1.5e2FROM t", "1.5e2", TokenType.FROM, "FROM"),
            ("SELECT 1.5e+2FROM t", "1.5e+2", TokenType.FROM, "FROM"),
            ("SELECT 1.5e-2FROM t", "1.5e-2", TokenType.FROM, "FROM"),
            ("SELECT 1.5a FROM t", "1.5", TokenType.VAR, "a"),
            ("SELECT 1e+2a FROM t", "1e+2", TokenType.VAR, "a"),
            ("SELECT 1e-2a FROM t", "1e-2", TokenType.VAR, "a"),
            ("SELECT 1.5_foo FROM t", "1.5", TokenType.VAR, "_foo"),
            ("SELECT 1e+2_foo FROM t", "1e+2", TokenType.VAR, "_foo"),
        ]

        for dialect in DIGIT_IDENT_DIALECTS:
            d = Dialect.get_or_raise(dialect)
            for sql, expected_num, expected_next_type, expected_next_text in cases:
                with self.subTest(dialect=dialect, sql=sql):
                    tokens = d.tokenize(sql)
                    self.assertEqual(tokens[1].token_type, TokenType.NUMBER)
                    self.assertEqual(tokens[1].text, expected_num)
                    self.assertEqual(tokens[2].token_type, expected_next_type)
                    self.assertEqual(tokens[2].text, expected_next_text)
                    self.assertEqual(sql[tokens[1].start : tokens[1].end + 1], expected_num)
                    self.assertEqual(sql[tokens[2].start : tokens[2].end + 1], expected_next_text)

                    parsed = sqlglot.parse_one(sql, read=dialect, error_level=ErrorLevel.RAISE)
                    from_ = parsed.args.get("from_")
                    self.assertIsInstance(from_, exp.From)
                    self.assertEqual(from_.this.name, "t")

    def test_valid_digit_starting_identifiers_and_numeric_suffixes_preserved(self) -> None:
        ident_cases = [
            ("SELECT 1a FROM t", "1a"),
            ("SELECT 1email FROM t", "1email"),
            ("SELECT 1e2abc FROM t", "1e2abc"),
            ("SELECT 1_000a FROM t", "1_000a"),
        ]

        for dialect in DIGIT_IDENT_DIALECTS:
            d = Dialect.get_or_raise(dialect)
            for sql, expected_ident in ident_cases:
                with self.subTest(dialect=dialect, sql=sql):
                    tokens = d.tokenize(sql)
                    self.assertEqual(tokens[1].token_type, TokenType.VAR)
                    self.assertEqual(tokens[1].text, expected_ident)
                    self.assertEqual(tokens[2].token_type, TokenType.FROM)

        for dialect in ("spark", "spark2", "databricks", "hive"):
            d = Dialect.get_or_raise(dialect)
            for sql, expected_num, expected_type in (
                ("SELECT 1.5d FROM t", "1.5", TokenType.DOUBLE),
                ("SELECT 1e+2d FROM t", "1e+2", TokenType.DOUBLE),
                ("SELECT 1.5bd FROM t", "1.5", TokenType.DECIMAL),
                ("SELECT 123L FROM t", "123", TokenType.BIGINT),
            ):
                with self.subTest(dialect=dialect, sql=sql):
                    tokens = d.tokenize(sql)
                    self.assertEqual(
                        [(t.token_type, t.text) for t in tokens[:5]],
                        [
                            (TokenType.SELECT, "SELECT"),
                            (TokenType.NUMBER, expected_num),
                            (TokenType.DCOLON, "::"),
                            (expected_type, tokens[3].text),
                            (TokenType.FROM, "FROM"),
                        ],
                    )


if __name__ == "__main__":
    unittest.main()
