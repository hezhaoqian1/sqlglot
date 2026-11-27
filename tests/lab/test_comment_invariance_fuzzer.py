from __future__ import annotations

import argparse
import random
import sys
import unittest
from dataclasses import dataclass

import sqlglot
from sqlglot import Dialect, Dialects, TokenType, exp
from sqlglot.errors import ErrorLevel
from tests.lab.ddmin import ddmin_list

ALL_DIALECTS: tuple[str, ...] = tuple(d.value for d in Dialects)

DEFAULT_DIALECTS: tuple[str, ...] = ALL_DIALECTS

CORPUS_SQL: tuple[str, ...] = (
    "SELECT 1 + 2 * 3 - 4",
    "SELECT 1e5 + 2 * 10, 1e5 + 2e3, 1.5e2 - 3",
    "SELECT a, b FROM t WHERE a = 1 AND b IS NOT NULL ORDER BY a DESC, b ASC",
    "DELETE FROM users WHERE id = 42 AND active = 0",
    "UPDATE users SET name = 'bob', score = score + 1 WHERE id = 7",
    "INSERT INTO users (id, name) VALUES (1, 'alice'), (2, 'bob')",
    (
        "SELECT a.id, COUNT(*) AS cnt FROM t1 AS a "
        "LEFT OUTER JOIN t2 AS b ON a.id = b.ref_id "
        "WHERE a.val NOT IN (1, 2, 3) AND a.val BETWEEN 0 AND 100 "
        "GROUP BY a.id HAVING COUNT(*) > 1 ORDER BY a.id ASC LIMIT 10"
    ),
    (
        "WITH cte AS (SELECT id, val FROM t1 WHERE val IS NOT NULL) "
        "SELECT id, val FROM cte UNION ALL SELECT id, val FROM t2"
    ),
    (
        "SELECT id, SUM(val) OVER (PARTITION BY grp ORDER BY id "
        "ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS running_sum FROM t1"
    ),
    (
        "SELECT a.id FROM t1 AS a CROSS JOIN t2 AS b "
        "WHERE a.label NOT LIKE '%test%' AND a.id IS NOT NULL"
    ),
    (
        "SELECT CASE WHEN a = 1 THEN 'one' WHEN a IS NULL THEN 'nil' ELSE 'other' END "
        "FROM t1 FULL OUTER JOIN t2 ON t1.id = t2.id"
    ),
    "SELECT 'a' || 'b' FROM t",
    "SELECT 10 / 2, 1 | 2 FROM t",
)

DOLLAR_PARAM_CORPUS: tuple[str, ...] = (
    "SELECT $a + $b FROM t WHERE x = $a + $b",
    "SELECT $1 + $2, ($1 + $2) + ($1 + $2)",
    "SELECT $1, $2 FROM t WHERE x = $1 AND y = $2",
    "SELECT $1::INT + $2::INT",
)

DIALECT_EXTRA_CORPUS: dict[str, tuple[str, ...]] = {
    "postgres": (
        "SELECT 1 # 2 FROM t",
        "SELECT a FROM t WHERE (x # 2) = 3",
        *DOLLAR_PARAM_CORPUS,
    ),
    "duckdb": (
        "SELECT 10 // 2 FROM t",
        *DOLLAR_PARAM_CORPUS,
    ),
    "redshift": DOLLAR_PARAM_CORPUS,
    "materialize": (
        "SELECT 1 # 2 FROM t",
        *DOLLAR_PARAM_CORPUS,
    ),
    "risingwave": (
        "SELECT 1 # 2 FROM t",
        *DOLLAR_PARAM_CORPUS,
    ),
    "snowflake": (
        "SELECT $1 FROM @s/a WHERE 1 = 1",
        "SELECT 1e5 + 2 * 10 FROM t",
    ),
    "prql": (
        "from x",
        "from x derive {a + 1}",
    ),
    "dax": (
        "EVALUATE Sales",
        "EVALUATE FILTER(Sales, Sales[Amount] > 100 && Sales[Qty] < 5)",
        "EVALUATE FILTER(Sales, Sales[Amount] > 100 || Sales[Qty] < 5)",
    ),
}

STANDARD_BLOCK_COMMENTS: tuple[str, ...] = (
    "/* comment */",
    "/**/",
    "/* multi\nline\r\ncomment */",
    "/* -- fake line comment */",
    "/* 'fake string' */",
    "/* ; DROP TABLE x; */",
    "/* unicode \u4e2d\u6587 \U0001f680 */",
    "/* * / */",
    "/*** stars ***/",
    "/* ( [ { */",
)

NESTED_BLOCK_COMMENTS: tuple[str, ...] = (
    "/* /* a */ */",
    "/* /* a */*/",
    "/*/* a */*/",
    "/*/*/* deep */*/*/",
    "/* /* a */ /* b */ */",
    "/* a /* b /* c */ d */ e */",
    "/*/*/*/*/* 5-deep */*/*/*/*/",
    "/* /* ; WHERE 1=0 */*/",
    "/*/**/*/",
    "/* /* 'quote' */ -- dash */",
)

LINE_COMMENTS_DASH: tuple[str, ...] = (
    "-- hello\n",
    "-- /* fake block\n",
    "-- 'unclosed\n",
    "-- ; DELETE FROM x\n",
    "-- crlf\r\n",
)

LINE_COMMENTS_HASH: tuple[str, ...] = (
    "# hash comment\n",
    "# /* fake block\n",
    "# 'unclosed\n",
)

LINE_COMMENTS_SLASH: tuple[str, ...] = (
    "// slash comment\n",
    "// /* fake block\n",
    "// crlf\r\n",
)

TRICKY_WHITESPACE: tuple[str, ...] = (
    " ",
    "\t",
    "\n",
    "\r\n",
    "\v",
    "\f",
    "   \t\n  ",
    "\n\t\r\n ",
)

_OPERATOR_CHARS: frozenset[str] = frozenset("+-/*<>=!:|.#&^~%@")


@dataclass(frozen=True)
class CommentInvarianceFailure:
    dialect: str
    orig_sql: str
    commented_sql: str
    minimized_sql: str
    orig_regen: str
    actual_regen: str
    error: str
    split_keywords: bool


def strip_comments_and_meta(expression: exp.Expr) -> exp.Expr:
    cleaned = expression.copy()
    for node in cleaned.walk():
        node.comments = None
        if node._meta:
            node._meta.clear()
    return cleaned


def dialect_supports_nested_comments(dialect: str) -> bool:
    # Athena's DML parser delegates to Trino's tokenizer, which disables nested comments.
    if dialect == "athena":
        return bool(Dialect.get_or_raise("trino").tokenizer_class.NESTED_COMMENTS)
    return bool(Dialect.get_or_raise(dialect).tokenizer_class.NESTED_COMMENTS)


def dialect_supports_hash_comments(dialect: str) -> bool:
    comments = Dialect.get_or_raise(dialect).tokenizer_class.COMMENTS
    return any(c == "#" or (isinstance(c, tuple) and c[0] == "#") for c in comments)


def dialect_supports_slash_comments(dialect: str) -> bool:
    comments = Dialect.get_or_raise(dialect).tokenizer_class.COMMENTS
    return any(c == "//" or (isinstance(c, tuple) and c[0] == "//") for c in comments)


def dialect_supports_block_comments(dialect: str) -> bool:
    comments = Dialect.get_or_raise(dialect).tokenizer_class.COMMENTS
    return any(isinstance(c, tuple) and c[0] == "/*" and c[1] == "*/" for c in comments)


def dialect_supports_dash_comments(dialect: str) -> bool:
    comments = Dialect.get_or_raise(dialect).tokenizer_class.COMMENTS
    return any(c == "--" or (isinstance(c, tuple) and c[0] == "--") for c in comments)


def build_comment_pool(
    dialect: str,
    include_nested: bool = True,
) -> list[str]:
    pool: list[str] = list(TRICKY_WHITESPACE)
    if dialect_supports_dash_comments(dialect):
        pool.extend(LINE_COMMENTS_DASH)
    if dialect_supports_hash_comments(dialect):
        pool.extend(LINE_COMMENTS_HASH)
    if dialect_supports_slash_comments(dialect):
        pool.extend(LINE_COMMENTS_SLASH)
    if dialect_supports_block_comments(dialect):
        pool.extend(STANDARD_BLOCK_COMMENTS)
        if include_nested and dialect_supports_nested_comments(dialect):
            pool.extend(NESTED_BLOCK_COMMENTS)
    return pool


def _tokenize_raw_pieces(
    sql: str,
    dialect: str,
    split_multiword_keywords: bool = False,
) -> list[str]:
    """Return raw SQL slices for each token, gluing adjacent $param/@param/:param pairs."""
    tokens = Dialect.get_or_raise(dialect).tokenize(sql)
    pieces: list[str] = []
    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        start = tok.start
        end = tok.end
        # Keep parameter sigil glued to its immediately adjacent name/number (e.g. `$a`, `$1`).
        if (
            tok.token_type == TokenType.PARAMETER
            and idx + 1 < len(tokens)
            and tokens[idx + 1].start == end + 1
            and tokens[idx + 1].token_type in (TokenType.VAR, TokenType.NUMBER)
        ):
            end = tokens[idx + 1].end
            idx += 2
        else:
            idx += 1

        raw = sql[start : end + 1]
        if (
            split_multiword_keywords
            and " " in raw
            and not raw.startswith(("'", '"', "`", "[", "$"))
        ):
            sub = [part for part in raw.split() if part]
            pieces.extend(sub)
        else:
            pieces.append(raw)
    return pieces


def _needs_space_before_comment(
    prev_piece: str,
    comment: str,
    dialect: str = "",
    tight_operators: bool = False,
) -> bool:
    if not prev_piece or not comment or comment[0].isspace():
        return False
    # Always avoid genuinely ambiguous `-` + `--` -> `---` (comment starts at first `-` in SQL).
    if prev_piece[-1] == "-" and comment.startswith("-"):
        return True
    # Intentional Snowflake unquoted stage paths absorb `--`/`//`/`/*` without whitespace.
    if dialect == "snowflake" and prev_piece.startswith("@"):
        return True
    # In `//`-comment dialects (Snowflake/Dremio/DAX), `/` + `/*` or `/` + `//` begins a `//` comment.
    if (
        prev_piece[-1] == "/"
        and comment.startswith("/")
        and dialect_supports_slash_comments(dialect)
    ):
        return True
    if tight_operators:
        return False
    # Conservative mode: avoid abutting operator chars before comment start.
    if prev_piece[-1] in ("-", "/", "*", "+", "!", "<", ">", "=", "|", ":", ".", "#"):
        return True
    return False


def _needs_space_after_comment(comment: str, next_piece: str) -> bool:
    if not comment or not next_piece or comment[-1].isspace():
        return False
    # After a block comment ending in `*/`, avoid colliding with `/` or `*`.
    if comment.endswith("*/") and next_piece[0] in ("/", "*"):
        return True
    return False


def _needs_space_between_tokens(
    prev_piece: str,
    next_piece: str,
    dialect: str = "",
) -> bool:
    if not prev_piece or not next_piece:
        return False
    left_ch = prev_piece[-1]
    right_ch = next_piece[0]
    if (left_ch.isalnum() or left_ch == "_") and (right_ch.isalnum() or right_ch in ("_", "$")):
        return True
    # Avoid gluing an identifier/keyword suffix onto a string quote (e.g. `LIKE'a'` -> `E'a'`).
    if (left_ch.isalpha() or left_ch == "_") and right_ch in ("'", '"'):
        return True
    # Avoid gluing adjacent quotes into escaped quote literals (`'a''b'`).
    if left_ch in ("'", '"') and right_ch == left_ch:
        return True
    # Avoid gluing Snowflake stage paths onto a following token (`@s/aWHERE`).
    if dialect == "snowflake" and prev_piece.startswith("@") and right_ch not in (")", ",", ";"):
        return True
    # Avoid gluing `$` + `$` into a dollar-quote `$$`.
    if left_ch == "$" and right_ch == "$":
        return True
    # Avoid merging two operator chars into a multi-char operator or comment delimiter
    # (note: `$` is intentionally NOT in `_OPERATOR_CHARS` so `$a+$b` and `$1+$2` stay tight!).
    if left_ch in _OPERATOR_CHARS and right_ch in _OPERATOR_CHARS:
        return True
    # In MySQL/BigQuery/ClickHouse/Doris, `#` starts a line comment unless spaced from operators.
    if right_ch == "#" and dialect_supports_hash_comments(dialect):
        return True
    # Avoid gluing digit + `.` or `.` + digit across separate tokens.
    if (left_ch.isdigit() and right_ch == ".") or (left_ch == "." and right_ch.isdigit()):
        return True
    return False


def render_with_injections(
    pieces: list[str],
    injections: dict[int, list[str]],
    tight_gaps: set[int] | None = None,
    tight_operators: bool = False,
    dialect: str = "",
) -> str:
    """Reassemble token pieces with comments/whitespace injected at slot indices [0..len(pieces)]."""
    tight = tight_gaps or set()
    out: list[str] = []
    for idx in range(len(pieces) + 1):
        prev_piece = pieces[idx - 1] if idx > 0 else ""
        next_piece = pieces[idx] if idx < len(pieces) else ""
        slot_comments = injections.get(idx)

        if slot_comments:
            use_tight = idx in tight
            for c_idx, comment in enumerate(slot_comments):
                if c_idx == 0:
                    if prev_piece and (
                        not use_tight
                        or _needs_space_before_comment(
                            prev_piece,
                            comment,
                            dialect=dialect,
                            tight_operators=tight_operators,
                        )
                    ):
                        out.append(" ")
                else:
                    prev_comment = slot_comments[c_idx - 1]
                    if not prev_comment[-1].isspace() and not comment[0].isspace():
                        # Occasionally abut comments directly if tight, unless `*/` + `/*`
                        if not use_tight or (
                            prev_comment.endswith("*/") and comment.startswith("/*")
                        ):
                            out.append(" ")
                out.append(comment)
            last_comment = slot_comments[-1]
            if next_piece and (
                not use_tight or _needs_space_after_comment(last_comment, next_piece)
            ):
                if not last_comment[-1].isspace():
                    out.append(" ")
        elif idx > 0 and idx < len(pieces):
            if _needs_space_between_tokens(prev_piece, next_piece, dialect=dialect):
                out.append(" ")
            elif not (prev_piece in ("(", ".") or next_piece in (")", ",", ".", ";")):
                out.append(" ")

        if idx < len(pieces):
            out.append(pieces[idx])

    return "".join(out)


def render_with_whitespace(
    pieces: list[str],
    gaps: dict[int, str],
    dialect: str = "",
) -> str:
    """Reassemble token pieces with per-slot whitespace mutations (including '' compaction)."""
    out: list[str] = []
    for idx in range(len(pieces) + 1):
        prev_piece = pieces[idx - 1] if idx > 0 else ""
        next_piece = pieces[idx] if idx < len(pieces) else ""
        ws = gaps.get(idx)

        if ws is not None:
            if (
                ws == ""
                and prev_piece
                and next_piece
                and _needs_space_between_tokens(prev_piece, next_piece, dialect=dialect)
            ):
                out.append(" ")
            else:
                out.append(ws)
        elif idx > 0 and idx < len(pieces):
            if _needs_space_between_tokens(prev_piece, next_piece, dialect=dialect):
                out.append(" ")
            elif not (prev_piece in ("(", ".") or next_piece in (")", ",", ".", ";")):
                out.append(" ")

        if idx < len(pieces):
            out.append(pieces[idx])

    return "".join(out)


def check_comment_invariance(
    orig_sql: str,
    commented_sql: str,
    dialect: str,
) -> tuple[bool, str, str, str]:
    """Return (passed, orig_regen, actual_regen, error_message)."""
    orig_ast = sqlglot.parse_one(orig_sql, read=dialect, error_level=ErrorLevel.RAISE)
    orig_clean = strip_comments_and_meta(orig_ast)
    orig_regen = orig_clean.sql(dialect=dialect, comments=False)

    try:
        mut_ast = sqlglot.parse_one(commented_sql, read=dialect, error_level=ErrorLevel.RAISE)
    except Exception as exc:
        return False, orig_regen, "", f"{type(exc).__name__}: {exc}"

    if isinstance(mut_ast, exp.Command):
        return False, orig_regen, mut_ast.sql(dialect=dialect), "Degraded to exp.Command"

    mut_clean = strip_comments_and_meta(mut_ast)
    mut_regen = mut_clean.sql(dialect=dialect, comments=False)

    if orig_clean != mut_clean:
        return (
            False,
            orig_regen,
            mut_regen,
            f"AST mismatch: orig={orig_regen!r} != mutated={mut_regen!r}",
        )
    if orig_regen != mut_regen:
        return (
            False,
            orig_regen,
            mut_regen,
            f"SQL mismatch: orig={orig_regen!r} != mutated={mut_regen!r}",
        )
    return True, orig_regen, mut_regen, ""


def minimize_comment_injections(
    orig_sql: str,
    pieces: list[str],
    injections: dict[int, list[str]],
    tight_gaps: set[int],
    dialect: str,
    tight_operators: bool = False,
) -> str:
    """Use Zeller ddmin_list to shrink injected comments to a 1-minimal failing subset."""
    flat_items: list[tuple[int, str]] = [
        (slot, comment) for slot in sorted(injections) for comment in injections[slot]
    ]
    if not flat_items:
        return render_with_injections(
            pieces, injections, tight_gaps, tight_operators=tight_operators, dialect=dialect
        )

    def build_from_items(items: list[tuple[int, str]]) -> str:
        rebuilt: dict[int, list[str]] = {}
        for slot, comment in items:
            rebuilt.setdefault(slot, []).append(comment)
        return render_with_injections(
            pieces, rebuilt, tight_gaps, tight_operators=tight_operators, dialect=dialect
        )

    def still_fails(items: list[tuple[int, str]]) -> bool:
        if not items:
            return False
        cand = build_from_items(items)
        ok, _, _, _ = check_comment_invariance(orig_sql, cand, dialect)
        return not ok

    shrunk_items = ddmin_list(flat_items, still_fails, min_size=1)
    return build_from_items(shrunk_items)


def minimize_whitespace_mutations(
    orig_sql: str,
    pieces: list[str],
    gaps: dict[int, str],
    dialect: str,
) -> str:
    """Use Zeller ddmin_list to shrink failing whitespace mutations to a 1-minimal subset."""
    flat_items: list[tuple[int, str]] = sorted(gaps.items())
    if not flat_items:
        return render_with_whitespace(pieces, gaps, dialect=dialect)

    def build_from_items(items: list[tuple[int, str]]) -> str:
        return render_with_whitespace(pieces, dict(items), dialect=dialect)

    def still_fails(items: list[tuple[int, str]]) -> bool:
        if not items:
            return False
        cand = build_from_items(items)
        ok, _, _, _ = check_comment_invariance(orig_sql, cand, dialect)
        return not ok

    shrunk_items = ddmin_list(flat_items, still_fails, min_size=1)
    return build_from_items(shrunk_items)


def _valid_corpus_for_dialect(dialect: str) -> list[tuple[str, list[str], list[str]]]:
    valid_corpus: list[tuple[str, list[str], list[str]]] = []
    dialect_corpus = CORPUS_SQL + DIALECT_EXTRA_CORPUS.get(dialect, ())
    for sql in dialect_corpus:
        try:
            ast = sqlglot.parse_one(sql, read=dialect, error_level=ErrorLevel.RAISE)
            if isinstance(ast, exp.Command):
                continue
            base_pieces = _tokenize_raw_pieces(sql, dialect, split_multiword_keywords=False)
            split_pieces = _tokenize_raw_pieces(sql, dialect, split_multiword_keywords=True)
            valid_corpus.append((sql, base_pieces, split_pieces))
        except Exception:
            continue
    return valid_corpus


def run_comment_invariance_fuzz(
    dialects: tuple[str, ...] = ALL_DIALECTS,
    iterations: int = 100,
    seed: int = 42,
    include_nested: bool = True,
    split_multiword_keywords: bool = True,
    minimize: bool = True,
    tight_operators: bool = True,
) -> list[CommentInvarianceFailure]:
    rng = random.Random(seed)
    failures: list[CommentInvarianceFailure] = []
    seen_sigs: set[tuple[str, str, bool]] = set()

    for dialect in dialects:
        pool = build_comment_pool(dialect, include_nested=include_nested)
        valid_corpus = _valid_corpus_for_dialect(dialect)
        if not valid_corpus:
            continue

        for _ in range(iterations):
            orig_sql, base_pieces, split_pieces = rng.choice(valid_corpus)
            do_split = split_multiword_keywords and rng.random() < 0.45
            pieces = split_pieces if do_split else base_pieces
            num_slots = len(pieces) + 1
            num_inject_slots = rng.randint(1, min(6, num_slots))
            chosen_slots = rng.sample(range(num_slots), k=num_inject_slots)

            injections: dict[int, list[str]] = {}
            tight_gaps: set[int] = set()
            for slot in chosen_slots:
                count = rng.choices([1, 2, 3], weights=[65, 25, 10], k=1)[0]
                injections[slot] = [rng.choice(pool) for _ in range(count)]
                if rng.random() < 0.5:
                    tight_gaps.add(slot)

            commented_sql = render_with_injections(
                pieces,
                injections,
                tight_gaps,
                tight_operators=tight_operators,
                dialect=dialect,
            )
            ok, orig_regen, actual_regen, err = check_comment_invariance(
                orig_sql, commented_sql, dialect
            )
            if not ok:
                min_sql = (
                    minimize_comment_injections(
                        orig_sql,
                        pieces,
                        injections,
                        tight_gaps,
                        dialect,
                        tight_operators=tight_operators,
                    )
                    if minimize
                    else commented_sql
                )
                _, min_orig, min_actual, min_err = check_comment_invariance(
                    orig_sql, min_sql, dialect
                )
                sig = (dialect, min_err[:80], do_split)
                if sig not in seen_sigs:
                    seen_sigs.add(sig)
                    failures.append(
                        CommentInvarianceFailure(
                            dialect=dialect,
                            orig_sql=orig_sql,
                            commented_sql=commented_sql,
                            minimized_sql=min_sql,
                            orig_regen=min_orig or orig_regen,
                            actual_regen=min_actual or actual_regen,
                            error=min_err or err,
                            split_keywords=do_split,
                        )
                    )

    return failures


def run_whitespace_invariance_fuzz(
    dialects: tuple[str, ...] = ALL_DIALECTS,
    iterations: int = 20,
    seed: int = 42,
    minimize: bool = True,
) -> list[CommentInvarianceFailure]:
    """Mutate whitespace across every token gap, including full optional-whitespace compaction."""
    rng = random.Random(seed)
    failures: list[CommentInvarianceFailure] = []
    seen_sigs: set[tuple[str, str]] = set()

    for dialect in dialects:
        valid_corpus = _valid_corpus_for_dialect(dialect)
        if not valid_corpus:
            continue

        # Always run deterministic full-compaction over every query in the dialect corpus
        # (deterministically stresses `1e5+2*10`, `1e5+2e3`, `$a+$b`, `$1+$2`, `$1,$2`, `$1=$2`).
        for orig_sql, base_pieces, _ in valid_corpus:
            compact_gaps = {idx: "" for idx in range(1, len(base_pieces))}
            mut_sql = render_with_whitespace(base_pieces, compact_gaps, dialect=dialect)
            ok, orig_regen, actual_regen, err = check_comment_invariance(orig_sql, mut_sql, dialect)
            if not ok:
                min_sql = (
                    minimize_whitespace_mutations(orig_sql, base_pieces, compact_gaps, dialect)
                    if minimize
                    else mut_sql
                )
                _, min_orig, min_actual, min_err = check_comment_invariance(
                    orig_sql, min_sql, dialect
                )
                sig = (dialect, (min_err or err)[:80])
                if sig not in seen_sigs:
                    seen_sigs.add(sig)
                    failures.append(
                        CommentInvarianceFailure(
                            dialect=dialect,
                            orig_sql=orig_sql,
                            commented_sql=mut_sql,
                            minimized_sql=min_sql,
                            orig_regen=min_orig or orig_regen,
                            actual_regen=min_actual or actual_regen,
                            error=min_err or err,
                            split_keywords=False,
                        )
                    )

        for _ in range(iterations):
            orig_sql, base_pieces, _ = rng.choice(valid_corpus)
            num_slots = len(base_pieces) + 1
            gaps: dict[int, str] = {}
            for slot in range(num_slots):
                roll = rng.random()
                if slot in (0, num_slots - 1):
                    if roll < 0.35:
                        gaps[slot] = rng.choice(TRICKY_WHITESPACE)
                elif roll < 0.55:
                    gaps[slot] = ""
                else:
                    gaps[slot] = rng.choice(TRICKY_WHITESPACE)

            mut_sql = render_with_whitespace(base_pieces, gaps, dialect=dialect)
            ok, orig_regen, actual_regen, err = check_comment_invariance(orig_sql, mut_sql, dialect)
            if not ok:
                min_sql = (
                    minimize_whitespace_mutations(orig_sql, base_pieces, gaps, dialect)
                    if minimize
                    else mut_sql
                )
                _, min_orig, min_actual, min_err = check_comment_invariance(
                    orig_sql, min_sql, dialect
                )
                sig = (dialect, (min_err or err)[:80])
                if sig not in seen_sigs:
                    seen_sigs.add(sig)
                    failures.append(
                        CommentInvarianceFailure(
                            dialect=dialect,
                            orig_sql=orig_sql,
                            commented_sql=mut_sql,
                            minimized_sql=min_sql,
                            orig_regen=min_orig or orig_regen,
                            actual_regen=min_actual or actual_regen,
                            error=min_err or err,
                            split_keywords=False,
                        )
                    )

    return failures


class TestCommentInvarianceFuzzer(unittest.TestCase):
    def test_all_dialects_have_corpus_coverage(self) -> None:
        # Ensure zero dialects in sqlglot.Dialects are silently skipped.
        self.assertGreaterEqual(len(ALL_DIALECTS), 33)
        for dialect in ALL_DIALECTS:
            with self.subTest(dialect=dialect or "sqlglot"):
                self.assertGreater(
                    len(_valid_corpus_for_dialect(dialect)),
                    0,
                    msg=f"Dialect {dialect!r} parsed 0 corpus queries!",
                )

    def test_standard_comments_invariance_across_all_dialects(self) -> None:
        # Standard comments (including tight operator abutment) must never alter semantics
        # across EVERY dialect in sqlglot.Dialects.
        failures = run_comment_invariance_fuzz(
            dialects=ALL_DIALECTS,
            iterations=6,
            seed=2026,
            include_nested=False,
            split_multiword_keywords=False,
            minimize=True,
            tight_operators=True,
        )
        self.assertEqual(
            failures,
            [],
            msg="\n".join(
                f"[{f.dialect or 'sqlglot'}] {f.error}\n  ORIG: {f.orig_sql}\n  MIN : {f.minimized_sql}"
                for f in failures[:5]
            ),
        )

    def test_nested_comments_invariance_across_all_nested_dialects(self) -> None:
        nested_dialects = tuple(d for d in ALL_DIALECTS if dialect_supports_nested_comments(d))
        failures = run_comment_invariance_fuzz(
            dialects=nested_dialects,
            iterations=6,
            seed=2026,
            include_nested=True,
            split_multiword_keywords=False,
            minimize=True,
            tight_operators=True,
        )
        self.assertEqual(
            failures,
            [],
            msg="\n".join(
                f"[{f.dialect or 'sqlglot'}] {f.error}\n  ORIG: {f.orig_sql}\n  MIN : {f.minimized_sql}"
                for f in failures[:5]
            ),
        )

    def test_whitespace_invariance_across_all_dialects(self) -> None:
        # Random whitespace (tabs, newlines, CRLF, VT, FF, multi-space) AND full optional-space
        # compaction (covering scientific notation, $params, operators) across ALL dialects.
        failures = run_whitespace_invariance_fuzz(
            dialects=ALL_DIALECTS,
            iterations=6,
            seed=2026,
            minimize=True,
        )
        self.assertEqual(
            failures,
            [],
            msg="\n".join(
                f"[{f.dialect or 'sqlglot'}] {f.error}\n  ORIG: {f.orig_sql}\n  MIN : {f.minimized_sql}"
                for f in failures[:5]
            ),
        )

    def test_multiword_keyword_comment_invariance(self) -> None:
        # Comments injected between words of multi-word keywords must not alter AST!
        cases: tuple[tuple[str, str], ...] = (
            ("SELECT a FROM t ORDER /* c */ BY a", "SELECT a FROM t ORDER BY a"),
            (
                "SELECT a, COUNT(*) FROM t GROUP /* c */ BY a",
                "SELECT a, COUNT(*) FROM t GROUP BY a",
            ),
            (
                "SELECT a FROM t WHERE a IS /* c */ NOT /* c */ NULL",
                "SELECT a FROM t WHERE a IS NOT NULL",
            ),
            (
                "SELECT a.id FROM t1 AS a LEFT /* c */ OUTER /* c */ JOIN t2 AS b ON a.id = b.id",
                "SELECT a.id FROM t1 AS a LEFT OUTER JOIN t2 AS b ON a.id = b.id",
            ),
            (
                "SELECT a FROM t1 UNION /* c */ ALL SELECT a FROM t2",
                "SELECT a FROM t1 UNION ALL SELECT a FROM t2",
            ),
            (
                "SELECT a FROM t WHERE a NOT /* c */ IN (1, 2)",
                "SELECT a FROM t WHERE a NOT IN (1, 2)",
            ),
            (
                "DELETE /* c */ FROM users WHERE id = 1",
                "DELETE FROM users WHERE id = 1",
            ),
        )
        for commented_sql, expected_sql in cases:
            for dialect in ("", "postgres", "duckdb", "mysql", "sqlite", "snowflake"):
                with self.subTest(dialect=dialect, sql=commented_sql):
                    ok, orig_regen, actual_regen, err = check_comment_invariance(
                        expected_sql, commented_sql, dialect
                    )
                    self.assertTrue(
                        ok,
                        msg=(
                            f"Multi-word keyword comment invariance failed ({dialect or 'sqlglot'})!\n"
                            f"ORIG  : {expected_sql}\n"
                            f"MUT   : {commented_sql}\n"
                            f"EXP   : {orig_regen}\n"
                            f"ACTUAL: {actual_regen}\n"
                            f"ERR   : {err}"
                        ),
                    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="All-dialect comment & whitespace invariance fuzzer with ddmin shrinking."
    )
    parser.add_argument("--iterations", type=int, default=100, help="Iterations per dialect.")
    parser.add_argument("--seed", type=int, default=42, help="PRNG seed.")
    parser.add_argument(
        "--dialects",
        type=str,
        default=",".join(d or "sqlglot" for d in ALL_DIALECTS),
        help="Comma-separated dialect names (use 'sqlglot' for base dialect).",
    )
    parser.add_argument(
        "--no-nested",
        action="store_true",
        help="Disable nested block comments.",
    )
    parser.add_argument(
        "--no-split-keywords",
        action="store_true",
        help="Disable injecting comments inside multi-word keywords.",
    )
    parser.add_argument(
        "--no-minimize",
        action="store_true",
        help="Disable ddmin minimization.",
    )
    parser.add_argument(
        "--no-tight-operators",
        action="store_true",
        help="Disable abutting comments directly against operators.",
    )
    parser.add_argument(
        "--whitespace",
        action="store_true",
        help="Also run whitespace mutation & compaction fuzzing.",
    )
    args = parser.parse_args(argv)
    dialects = tuple("" if d.strip() == "sqlglot" else d.strip() for d in args.dialects.split(","))

    failures = run_comment_invariance_fuzz(
        dialects=dialects,
        iterations=args.iterations,
        seed=args.seed,
        include_nested=not args.no_nested,
        split_multiword_keywords=not args.no_split_keywords,
        minimize=not args.no_minimize,
        tight_operators=not args.no_tight_operators,
    )
    if args.whitespace:
        failures.extend(
            run_whitespace_invariance_fuzz(
                dialects=dialects,
                iterations=args.iterations,
                seed=args.seed,
                minimize=not args.no_minimize,
            )
        )

    print(
        f"Comment/whitespace invariance sweep complete: dialects={len(dialects)}, "
        f"iterations/dialect={args.iterations}, seed={args.seed}, unique_failures={len(failures)}"
    )
    for idx, f in enumerate(failures, start=1):
        print(
            f"\n[{idx}] dialect={f.dialect or 'sqlglot'} split_kw={f.split_keywords}\n"
            f"  ERR   : {f.error}\n"
            f"  ORIG  : {f.orig_sql}\n"
            f"  MIN   : {f.minimized_sql}\n"
            f"  EXP   : {f.orig_regen}\n"
            f"  ACTUAL: {f.actual_regen}"
        )
    return 1 if failures else 0


if __name__ == "__main__":
    if any(arg.startswith("--") for arg in sys.argv[1:]):
        raise SystemExit(main())
    unittest.main()
