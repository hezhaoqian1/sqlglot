import datetime
from decimal import Decimal
import inspect
import math
import re
import statistics
import typing as t
from functools import wraps

from sqlglot import exp
from sqlglot.generator import Generator
from sqlglot.helper import PYTHON_VERSION, is_int, seq_get


_UNSET = object()
_NAN_KEY = object()


def _is_nan(value: t.Any) -> bool:
    if isinstance(value, float):
        return math.isnan(value)
    if isinstance(value, Decimal):
        return value.is_nan()
    if isinstance(value, (int, str, bytes, list, tuple, dict, set, frozenset, bytearray)):
        return False
    return value is not None and bool(value != value)


def null_safe_eq(this: t.Any, other: t.Any) -> bool:
    if this is None or other is None:
        return this is None and other is None
    if _is_nan(this) or _is_nan(other):
        return _is_nan(this) and _is_nan(other)
    if isinstance(this, list) and isinstance(other, list):
        return len(this) == len(other) and all(null_safe_eq(a, b) for a, b in zip(this, other))
    if isinstance(this, tuple) and isinstance(other, tuple):
        return len(this) == len(other) and all(null_safe_eq(a, b) for a, b in zip(this, other))
    if isinstance(this, dict) and isinstance(other, dict):
        if len(this) != len(other):
            return False
        fast_miss = False
        for k, v in this.items():
            if k not in other:
                fast_miss = True
                break
            if not null_safe_eq(v, other[k]):
                if distinct_key(k) is k:
                    return False
                fast_miss = True
                break
        if not fast_miss:
            return True
        this_buckets: dict[t.Any, list[t.Any]] = {}
        for k, v in this.items():
            this_buckets.setdefault(distinct_key(k), []).append(v)
        other_buckets: dict[t.Any, list[t.Any]] = {}
        for k, v in other.items():
            other_buckets.setdefault(distinct_key(k), []).append(v)
        if this_buckets.keys() != other_buckets.keys():
            return False
        for dk, vals in this_buckets.items():
            other_vals = other_buckets[dk]
            if len(vals) != len(other_vals):
                return False
            for v in vals:
                match_idx = next(
                    (i for i, ov in enumerate(other_vals) if null_safe_eq(v, ov)), None
                )
                if match_idx is None:
                    return False
                other_vals.pop(match_idx)
        return True
    return bool(this == other)


def sql_is_bool(this: t.Any, other: t.Any) -> bool:
    if other is None:
        return this is None
    return this is not None and bool(this) is bool(other)


def sql_coalesce(*args: t.Any) -> t.Any:
    for arg in args:
        value = arg() if callable(arg) else arg
        if value is not None:
            return value
    return None


def sql_if(predicate: t.Any, true: t.Any, false: t.Any = None) -> t.Any:
    branch = true if predicate else false
    return branch() if callable(branch) else branch


def distinct_key(value: t.Any) -> t.Any:
    if value is None:
        return None
    if isinstance(value, (int, str, bytes)):
        return value
    if _is_nan(value):
        return _NAN_KEY
    if isinstance(value, (float, Decimal)):
        return value
    if isinstance(value, list):
        return (list, tuple(distinct_key(item) for item in value))
    if isinstance(value, tuple):
        return (tuple, tuple(distinct_key(item) for item in value))
    if isinstance(value, dict):
        return (dict, frozenset((distinct_key(k), distinct_key(v)) for k, v in value.items()))
    if isinstance(value, (set, frozenset)):
        return (set, frozenset(distinct_key(item) for item in value))
    if isinstance(value, bytearray):
        return bytes(value)
    return value


def sql_distinct(values: t.Iterable[t.Any]) -> list[t.Any]:
    seen: set[t.Any] = set()
    result: list[t.Any] = []
    for value in values:
        key = distinct_key(value)
        if key not in seen:
            seen.add(key)
            result.append(value)
    return result


def _contains_nan(value: t.Any) -> bool:
    if _is_nan(value):
        return True
    if isinstance(value, (tuple, frozenset)):
        return any(_contains_nan(item) for item in value)
    return False


def sql_array_unique_agg(values: t.Iterable[t.Any]) -> list[t.Any]:
    items = list(values)
    if any(_contains_nan(v) for v in items):
        return sql_distinct(items)
    try:
        return list(set(items))
    except TypeError:
        return sql_distinct(items)


def filter_agg(values: t.Iterable[t.Any] | None, mask: t.Iterable[t.Any]) -> t.Iterator[t.Any]:
    if values is None:
        return (1 for keep in mask if keep)
    return (v for v, keep in zip(values, mask) if keep)


def sql_not(value):
    return None if value is None else not bool(value)


def sql_and(left, right):
    left = left()
    left = None if left is None else bool(left)

    if left is False:
        return False

    right = right()
    right = None if right is None else bool(right)
    if right is False:
        return False

    return None if left is None or right is None else True


def sql_or(left, right):
    left = left()
    left = None if left is None else bool(left)

    if left is True:
        return True

    right = right()
    right = None if right is None else bool(right)
    if right is True:
        return True

    return None if left is None or right is None else False


def _between_asymmetric(this, low, high):
    if this is None:
        return None
    ge_low = None if low is None else bool(this >= low)
    if ge_low is False:
        return False
    le_high = None if high is None else bool(this <= high)
    if le_high is False:
        return False
    return None if ge_low is None or le_high is None else True


def sql_between(this, low, high, symmetric=False):
    if not symmetric:
        return _between_asymmetric(this, low, high)
    forward = _between_asymmetric(this, low, high)
    if forward is True:
        return True
    reverse = _between_asymmetric(this, high, low)
    if reverse is True:
        return True
    return None if forward is None or reverse is None else False


def sql_case(this, ifs, default):
    if this is not None:
        for cond, true in ifs:
            cond_val = cond()
            if cond_val is not None and bool(this == cond_val):
                return true()
    return default()


def sql_in(value, *candidates):
    if value is None:
        return None

    has_null = False
    for candidate in candidates:
        if candidate is None:
            has_null = True
        elif bool(value == candidate):
            return True

    return None if has_null else False


class reverse_key:
    def __init__(self, obj):
        self.obj = obj

    def __eq__(self, other):
        return other.obj == self.obj

    def __lt__(self, other):
        return other.obj < self.obj


def filter_nulls(func, empty_null=True):
    @wraps(func)
    def _func(values):
        filtered = tuple(v for v in values if v is not None)
        if not filtered and empty_null:
            return None
        return func(filtered)

    return _func


def null_if_any(*required):
    """
    Decorator that makes a function return `None` if any of the `required` arguments are `None`.

    This also supports decoration with no arguments, e.g.:

        @null_if_any
        def foo(a, b): ...

    In which case all arguments are required.
    """
    f = None
    if len(required) == 1 and callable(required[0]):
        f = required[0]
        required = ()

    def decorator(func):
        if required:
            required_indices = [
                i for i, param in enumerate(inspect.signature(func).parameters) if param in required
            ]

            def predicate(*args):
                return any(args[i] is None for i in required_indices)

        else:

            def predicate(*args):
                return any(a is None for a in args)

        @wraps(func)
        def _func(*args):
            if predicate(*args):
                return None
            return func(*args)

        return _func

    if f:
        return decorator(f)

    return decorator


@null_if_any("this", "substr")
def str_position(this, substr, position=None):
    position = position - 1 if position is not None else position
    return this.find(substr, position) + 1


@null_if_any("this")
def substring(this, start=None, length=None):
    if start is None:
        return this
    elif start == 0:
        return ""
    elif start < 0:
        start = len(this) + start
    else:
        start -= 1

    end = None if length is None else start + length

    return this[start:end]


@null_if_any
def cast(this, to):
    if to in (exp.DType.DATE, exp.DType.DATE32):
        if isinstance(this, datetime.datetime):
            return this.date()
        if isinstance(this, datetime.date):
            return this
        if isinstance(this, str):
            try:
                return datetime.date.fromisoformat(this)
            except ValueError:
                return datetime.datetime.fromisoformat(this).date()
    if to in (exp.DType.TIME, exp.DType.TIMETZ):
        if isinstance(this, datetime.datetime):
            return this.time()
        if isinstance(this, datetime.time):
            return this
        if isinstance(this, str):
            return datetime.time.fromisoformat(this)
    if to in exp.DataType.TEMPORAL_TYPES:
        if isinstance(this, datetime.datetime):
            return this
        if isinstance(this, datetime.date):
            return datetime.datetime(this.year, this.month, this.day)
        if isinstance(this, str):
            return datetime.datetime.fromisoformat(this)
    if to == exp.DType.BOOLEAN:
        if isinstance(this, bool):
            return this
        if isinstance(this, str):
            normalized = this.strip().lower()
            if normalized in ("true", "t", "1", "yes", "y", "on"):
                return True
            if normalized in ("false", "f", "0", "no", "n", "off"):
                return False
            raise ValueError(f"Cannot cast '{this}' to BOOLEAN")
        return bool(this)
    if to in exp.DataType.TEXT_TYPES:
        return str(this)
    if to in exp.DataType.REAL_TYPES:
        return float(this)
    if to in exp.DataType.NUMERIC_TYPES:
        return int(this)
    raise NotImplementedError(f"Casting {this} to '{to}' not implemented.")


FIRST = 0
LAST = 1
NULL_PLACEHOLDER = 0


class _OrderedKey:
    __slots__ = ("rank", "key")

    def __init__(self, rank: int, key: t.Any) -> None:
        self.rank = rank
        self.key = key

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, _OrderedKey):
            return NotImplemented
        return self.rank == other.rank and self.key == other.key

    def __lt__(self, other: "_OrderedKey") -> bool:
        if self.rank != other.rank:
            return self.rank < other.rank
        return self.key < other.key


def sortable(value: t.Any) -> t.Any:
    if value is None:
        return (1,)
    if isinstance(value, _OrderedKey):
        return value
    if _is_nan(value):
        return (0, 1)
    if isinstance(value, (list, tuple)):
        return (0, 0, tuple(sortable(item) for item in value))
    if isinstance(value, dict):
        return (0, 0, tuple(sorted((sortable(k), sortable(v)) for k, v in value.items())))
    return (0, 0, value)


def ordered(this, desc, nulls_first):
    if this is None:
        return _OrderedKey(FIRST if nulls_first else LAST, NULL_PLACEHOLDER)
    key = sortable(this)
    return _OrderedKey(LAST if nulls_first else FIRST, reverse_key(key) if desc else key)


def _like(this, e, flags=0, escape=_UNSET):
    if this is None or e is None or escape is None:
        return None
    if escape is _UNSET or escape == "":
        return bool(
            re.fullmatch(re.escape(e).replace("_", ".").replace("%", ".*"), this, re.DOTALL | flags)
        )
    if not isinstance(escape, str) or len(escape) > 1:
        raise ValueError("Invalid escape string: must be empty or a single character")

    parts = []
    i = 0
    n = len(e)
    while i < n:
        ch = e[i]
        if ch == escape:
            if i + 1 >= n:
                raise ValueError("LIKE pattern must not end with escape character")
            parts.append(re.escape(e[i + 1]))
            i += 2
        elif ch == "%":
            parts.append(".*")
            i += 1
        elif ch == "_":
            parts.append(".")
            i += 1
        else:
            parts.append(re.escape(ch))
            i += 1

    return bool(re.fullmatch("".join(parts), this, re.DOTALL | flags))


@null_if_any
def intdiv(this, e):
    if not isinstance(this, int) or not isinstance(e, int):
        return int(this / e)

    quotient = abs(this) // abs(e)
    return quotient if (this < 0) == (e < 0) else -quotient


@null_if_any
def interval(this, unit):
    plural = unit + "S"
    if plural in Generator.TIME_PART_SINGULARS:
        unit = plural
    return datetime.timedelta(**{unit.lower(): float(this)})


def zip_not_null(*args):
    return (row for row in zip(*args) if all(v is not None for v in row))


@null_if_any("arr", "func")
def array_any(arr, func):
    has_null = False
    for elem in arr:
        result = func(elem)
        if result is None:
            has_null = True
        elif bool(result):
            return True
    return None if has_null else False


@null_if_any("arr", "func")
def array_all(arr, func):
    has_null = False
    for elem in arr:
        result = func(elem)
        if result is None:
            has_null = True
        elif not bool(result):
            return False
    return None if has_null else True


@null_if_any("this")
def concat_ws(this, *args):
    return str(this).join(str(a) for a in args if a is not None)


_DATEDIFF_UNITS = {
    "YEAR": "YEAR",
    "YEARS": "YEAR",
    "YY": "YEAR",
    "YYYY": "YEAR",
    "QUARTER": "QUARTER",
    "QUARTERS": "QUARTER",
    "QQ": "QUARTER",
    "Q": "QUARTER",
    "MONTH": "MONTH",
    "MONTHS": "MONTH",
    "MM": "MONTH",
    "M": "MONTH",
    "WEEK": "WEEK",
    "WEEKS": "WEEK",
    "WK": "WEEK",
    "WW": "WEEK",
    "W": "WEEK",
    "DAY": "DAY",
    "DAYS": "DAY",
    "DD": "DAY",
    "D": "DAY",
    "HOUR": "HOUR",
    "HOURS": "HOUR",
    "HH": "HOUR",
    "MINUTE": "MINUTE",
    "MINUTES": "MINUTE",
    "MI": "MINUTE",
    "N": "MINUTE",
    "SECOND": "SECOND",
    "SECONDS": "SECOND",
    "SS": "SECOND",
    "S": "SECOND",
    "MILLISECOND": "MILLISECOND",
    "MILLISECONDS": "MILLISECOND",
    "MS": "MILLISECOND",
    "MICROSECOND": "MICROSECOND",
    "MICROSECONDS": "MICROSECOND",
    "US": "MICROSECOND",
    "MCS": "MICROSECOND",
}


_WEEK_START_DOW = {
    "MONDAY": 0,
    "TUESDAY": 1,
    "WEDNESDAY": 2,
    "THURSDAY": 3,
    "FRIDAY": 4,
    "SATURDAY": 5,
    "SUNDAY": 6,
}


def _parse_datediff_unit(unit):
    if not isinstance(unit, str):
        return None, 0
    upper = unit.strip().upper()
    if upper.startswith("WEEK(") and upper.endswith(")"):
        day_name = upper[5:-1].strip()
        if day_name in _WEEK_START_DOW:
            return "WEEK", _WEEK_START_DOW[day_name]
        return None, 0
    return _DATEDIFF_UNITS.get(upper), 0


def _to_datetime(value):
    if isinstance(value, datetime.datetime):
        return value
    if isinstance(value, datetime.date):
        return datetime.datetime(value.year, value.month, value.day)
    if isinstance(value, str):
        return datetime.datetime.fromisoformat(value)
    return value


@null_if_any("this", "expression")
def datediff(this, expression, unit="DAY", date_part_boundary=None):
    if unit is None:
        return None
    unit_key, week_dow = _parse_datediff_unit(unit)
    if unit_key is None:
        raise NotImplementedError(f"DATEDIFF unit '{unit}' not implemented.")

    end = _to_datetime(this)
    start = _to_datetime(expression)
    end_date = end.date()
    start_date = start.date()
    day_diff = (end_date - start_date).days
    td = end - start
    total_us = td.days * 86_400_000_000 + td.seconds * 1_000_000 + td.microseconds

    if unit_key == "DAY":
        if date_part_boundary is False:
            return intdiv(total_us, 86_400_000_000)
        return day_diff

    if unit_key == "WEEK":
        if date_part_boundary is True:
            return ((end_date.toordinal() - 1 - week_dow) // 7) - (
                (start_date.toordinal() - 1 - week_dow) // 7
            )
        if date_part_boundary is False:
            return intdiv(total_us, 7 * 86_400_000_000)
        return intdiv(day_diff, 7)

    if unit_key == "YEAR":
        diff = end.year - start.year
        if not date_part_boundary:
            end_rem = (end.month, end.day, end.hour, end.minute, end.second, end.microsecond)
            start_rem = (
                start.month,
                start.day,
                start.hour,
                start.minute,
                start.second,
                start.microsecond,
            )
            if diff > 0 and end_rem < start_rem:
                diff -= 1
            elif diff < 0 and end_rem > start_rem:
                diff += 1
        return diff

    if unit_key in ("MONTH", "QUARTER"):
        months = (end.year * 12 + end.month) - (start.year * 12 + start.month)
        if date_part_boundary:
            if unit_key == "QUARTER":
                return (end.year * 4 + (end.month - 1) // 3) - (
                    start.year * 4 + (start.month - 1) // 3
                )
            return months
        end_rem_m = (end.day, end.hour, end.minute, end.second, end.microsecond)
        start_rem_m = (start.day, start.hour, start.minute, start.second, start.microsecond)
        if months > 0 and end_rem_m < start_rem_m:
            months -= 1
        elif months < 0 and end_rem_m > start_rem_m:
            months += 1
        return intdiv(months, 3) if unit_key == "QUARTER" else months

    if unit_key == "MICROSECOND":
        return total_us

    if not date_part_boundary:
        if unit_key == "MILLISECOND":
            return intdiv(total_us, 1_000)
        if unit_key == "SECOND":
            return intdiv(total_us, 1_000_000)
        if unit_key == "MINUTE":
            return intdiv(total_us, 60_000_000)
        if unit_key == "HOUR":
            return intdiv(total_us, 3_600_000_000)

    end_hours = end_date.toordinal() * 24 + end.hour
    start_hours = start_date.toordinal() * 24 + start.hour
    if unit_key == "HOUR":
        return end_hours - start_hours

    end_minutes = end_hours * 60 + end.minute
    start_minutes = start_hours * 60 + start.minute
    if unit_key == "MINUTE":
        return end_minutes - start_minutes

    end_seconds = end_minutes * 60 + end.second
    start_seconds = start_minutes * 60 + start.second
    if unit_key == "SECOND":
        return end_seconds - start_seconds

    return (end_seconds * 1_000 + end.microsecond // 1_000) - (
        start_seconds * 1_000 + start.microsecond // 1_000
    )


@null_if_any
def arrayconcat(*args):
    result = []
    for arg in args:
        result.extend(arg if isinstance(arg, list) else [arg])
    return result


@null_if_any("this", "expression")
def arraytostring(this, expression, null=None):
    return expression.join(x for x in (x if x is not None else null for x in this) if x is not None)


@null_if_any("this", "expression")
def jsonextract(this, expression):
    for path_segment in expression:
        if isinstance(this, dict):
            this = this.get(path_segment)
        elif isinstance(this, list) and is_int(path_segment):
            this = seq_get(this, int(path_segment))
        else:
            raise NotImplementedError(f"Unable to extract value for {this} at {path_segment}.")

        if this is None:
            break

    return this


ENV = {
    "exp": exp,
    "AND": sql_and,
    # aggs
    "ARRAYAGG": list,
    "ARRAYUNIQUEAGG": filter_nulls(sql_array_unique_agg),
    "AVG": filter_nulls(statistics.fmean if PYTHON_VERSION >= (3, 8) else statistics.mean),  # type: ignore
    "COUNT": filter_nulls(lambda acc: sum(1 for _ in acc), False),
    "DISTINCT": sql_distinct,
    "FILTERAGG": filter_agg,
    "FIRST": lambda acc: next(iter(acc), None),
    "MAX": filter_nulls(lambda acc: max(acc, key=sortable)),
    "MIN": filter_nulls(lambda acc: min(acc, key=sortable)),
    "SUM": filter_nulls(sum),
    # scalar functions
    "ABS": null_if_any(lambda this: abs(this)),
    "ADD": null_if_any(lambda e, this: e + this),
    "ARRAYALL": array_all,
    "ARRAYANY": array_any,
    "ARRAYCONCAT": arrayconcat,
    "ARRAYTOSTRING": arraytostring,
    "BETWEEN": sql_between,
    "BITWISEAND": null_if_any(lambda this, e: this & e),
    "BITWISELEFTSHIFT": null_if_any(lambda this, e: this << e),
    "BITWISENOT": null_if_any(lambda this: ~this),
    "BITWISEOR": null_if_any(lambda this, e: this | e),
    "BITWISERIGHTSHIFT": null_if_any(lambda this, e: this >> e),
    "BITWISEXOR": null_if_any(lambda this, e: this ^ e),
    "CASE": sql_case,
    "CAST": cast,
    "COALESCE": sql_coalesce,
    "CONCAT": null_if_any(lambda *args: "".join(args)),
    "SAFECONCAT": null_if_any(lambda *args: "".join(str(arg) for arg in args)),
    "CONCATWS": concat_ws,
    "DATEDIFF": datediff,
    "DATESTRTODATE": null_if_any(lambda arg: datetime.date.fromisoformat(arg)),
    "DIV": null_if_any(lambda e, this: e / this),
    "DOT": null_if_any(lambda e, this: e[this]),
    "EQ": null_if_any(lambda this, e: bool(this == e)),
    "EXTRACT": null_if_any(lambda this, e: getattr(e, this)),
    "GT": null_if_any(lambda this, e: bool(this > e)),
    "GTE": null_if_any(lambda this, e: bool(this >= e)),
    "IF": sql_if,
    "IN": sql_in,
    "INT": null_if_any(int),
    "INTDIV": intdiv,
    "INTERVAL": interval,
    "ISBOOL": sql_is_bool,
    "JSONEXTRACT": jsonextract,
    "LEFT": null_if_any(lambda this, e: this[:e]),
    "LENGTH": null_if_any(len),
    "LIKE": lambda this, e, escape=_UNSET: _like(this, e, escape=escape),
    "ILIKE": lambda this, e, escape=_UNSET: _like(this, e, re.IGNORECASE, escape=escape),
    "LOWER": null_if_any(lambda arg: arg.lower()),
    "LT": null_if_any(lambda this, e: bool(this < e)),
    "LTE": null_if_any(lambda this, e: bool(this <= e)),
    "MAP": null_if_any(lambda *args: dict(zip(*args))),  # type: ignore
    "MOD": null_if_any(lambda e, this: e % this),
    "MUL": null_if_any(lambda e, this: e * this),
    "NEG": null_if_any(lambda this: -this),
    "NEQ": null_if_any(lambda this, e: bool(this != e)),
    "NULLSAFEEQ": null_safe_eq,
    "NULLSAFENEQ": lambda this, e: not null_safe_eq(this, e),
    "ORD": null_if_any(ord),
    "NOT": sql_not,
    "OR": sql_or,
    "ORDERED": ordered,
    "POS": null_if_any(lambda this: +this),
    "POW": null_if_any(pow),
    "REVERSE": null_if_any(lambda this: this[::-1]),
    "RIGHT": null_if_any(lambda this, e: "" if e == 0 else this[-e:]),
    "ROUND": null_if_any(lambda this, decimals=None, truncate=None: round(this, ndigits=decimals)),
    "STRPOSITION": str_position,
    "SUB": null_if_any(lambda e, this: e - this),
    "SUBSTRING": substring,
    "TIMESTRTOTIME": null_if_any(_to_datetime),
    "UPPER": null_if_any(lambda arg: arg.upper()),
    "ZIPNOTNULL": zip_not_null,
    "YEAR": null_if_any(lambda arg: arg.year),
    "MONTH": null_if_any(lambda arg: arg.month),
    "DAY": null_if_any(lambda arg: arg.day),
    "CURRENTDATETIME": datetime.datetime.now,
    "CURRENTTIMESTAMP": datetime.datetime.now,
    "CURRENTTIME": datetime.datetime.now,
    "CURRENTDATE": datetime.date.today,
    "STRFTIME": null_if_any(lambda fmt, arg: datetime.datetime.fromisoformat(arg).strftime(fmt)),
    "STRTOTIME": null_if_any(lambda arg, format: datetime.datetime.strptime(arg, format)),
    "TRIM": null_if_any(lambda this, e=None: this.strip(e)),
    "STRUCT": lambda *args: {
        args[x]: args[x + 1] for x in range(0, len(args), 2) if args[x] is not None
    },
    "UNIXTOTIME": null_if_any(
        lambda arg: datetime.datetime.fromtimestamp(arg, datetime.timezone.utc)
    ),
}
