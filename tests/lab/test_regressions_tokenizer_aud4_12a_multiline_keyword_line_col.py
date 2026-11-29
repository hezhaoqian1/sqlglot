import unittest

import sqlglot
from sqlglot.errors import ParseError
from sqlglot.tokens import TokenType


class TestRegressionsTokenizerAud412aMultilineKeywordLineCol(unittest.TestCase):
    def test_multiline_keyword_lf_crlf_cr_line_col(self):
        cases = [
            ("SELECT a FROM t GROUP\nBY a", TokenType.GROUP_BY, (2, 2), (2, 4)),
            ("SELECT a FROM t ORDER\r\nBY a", TokenType.ORDER_BY, (2, 2), (2, 4)),
            ("SELECT a FROM t GROUP\rBY a", TokenType.GROUP_BY, (2, 2), (2, 4)),
            ("SELECT a FROM t\nGROUP\n\n   BY a", TokenType.GROUP_BY, (4, 5), (4, 7)),
            ("SELECT a FROM t GROUP\r\n  BY a", TokenType.GROUP_BY, (2, 4), (2, 6)),
            ("SELECT a FROM t GROUP\n\rBY a", TokenType.GROUP_BY, (3, 2), (3, 4)),
            ("SELECT a FROM t GROUP\r\n\rBY a", TokenType.GROUP_BY, (3, 2), (3, 4)),
        ]
        for sql, expected_type, kw_pos, next_pos in cases:
            with self.subTest(sql=sql):
                tokens = sqlglot.tokenize(sql)
                kw_tok, next_tok = tokens[-2], tokens[-1]
                self.assertEqual(kw_tok.token_type, expected_type)
                self.assertEqual((kw_tok.line, kw_tok.col), kw_pos)
                self.assertEqual(next_tok.text, "a")
                self.assertEqual((next_tok.line, next_tok.col), next_pos)

    def test_three_word_multiline_keyword_oracle(self):
        sql = "SELECT x BULK\nCOLLECT\r\n  INTO y FROM t"
        tokens = sqlglot.tokenize(sql, read="oracle")
        kw = next(t for t in tokens if t.text == "BULK COLLECT INTO")
        y_tok = next(t for t in tokens if t.text == "y")
        self.assertEqual((kw.line, kw.col), (3, 6))
        self.assertEqual((y_tok.line, y_tok.col), (3, 8))

    def test_multiline_keyword_at_eof_and_trailing_newline(self):
        eof_tokens = sqlglot.tokenize("GROUP\nBY")
        self.assertEqual(len(eof_tokens), 1)
        self.assertEqual(eof_tokens[0].token_type, TokenType.GROUP_BY)
        self.assertEqual((eof_tokens[0].line, eof_tokens[0].col), (2, 2))
        self.assertEqual((eof_tokens[0].start, eof_tokens[0].end), (0, 7))

        nl_tokens = sqlglot.tokenize("GROUP\nBY\na")
        self.assertEqual((nl_tokens[0].line, nl_tokens[0].col), (2, 2))
        self.assertEqual((nl_tokens[1].line, nl_tokens[1].col), (3, 1))

    def test_comments_after_multiline_keyword(self):
        trailing = sqlglot.tokenize("SELECT a FROM t GROUP\nBY -- trailing\na")
        self.assertEqual(trailing[-2].token_type, TokenType.GROUP_BY)
        self.assertEqual(trailing[-2].comments, [" trailing"])
        self.assertEqual(trailing[-1].comments, [])
        self.assertEqual((trailing[-1].line, trailing[-1].col), (3, 1))

        leading = sqlglot.tokenize("SELECT a FROM t GROUP\nBY\n-- leading\na")
        self.assertEqual(leading[-2].token_type, TokenType.GROUP_BY)
        self.assertEqual(leading[-2].comments, [])
        self.assertEqual(leading[-1].comments, [" leading"])
        self.assertEqual((leading[-1].line, leading[-1].col), (4, 1))

    def test_parse_error_location_after_multiline_keyword(self):
        with self.assertRaises(ParseError) as ctx:
            sqlglot.parse_one("SELECT a FROM t GROUP\nBY )")
        self.assertIn("Line 2, Col: 4", str(ctx.exception))

    def test_single_line_collapsed_whitespace_keyword(self):
        for sql, expected_kw_col, expected_a_col in [
            ("GROUP   BY a", 10, 12),
            ("GROUP\tBY a", 8, 10),
        ]:
            with self.subTest(sql=sql):
                tokens = sqlglot.tokenize(sql)
                self.assertEqual((tokens[0].line, tokens[0].col), (1, expected_kw_col))
                self.assertEqual((tokens[1].line, tokens[1].col), (1, expected_a_col))


if __name__ == "__main__":
    unittest.main()
