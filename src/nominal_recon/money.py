"""Fixed-point money for Project 17029.

Specification section 9 and 18: *"Use fixed-point decimal amounts with
original precision retained; never use binary floating point for accounting
decisions."*  Nothing in this module, or in any accounting path that uses it,
converts an amount through ``float``.

Representation
--------------
Amounts are parsed from source **text** straight into :class:`decimal.Decimal`
and held internally as integers scaled by a declared power of ten.  Scaled
integer arithmetic is exact fixed point, so sums and comparisons are exact and
fast enough for millions of rows; :class:`~decimal.Decimal` is used at the
parsing and presentation boundaries and for rate multiplication.

Two scales are in use:

``SCALE_SOURCE``  source/transaction amounts, which keep the precision the
                  source supplied (section 13: *"preserve the raw amount and
                  source precision"*).
``SCALE_AED``     the reportable AED accounting basis.

Missing is not zero
-------------------
A blank amount parses to ``None``, never ``0``.  Section 13: *"Do not classify
a missing numeric value as zero."*  Callers must decide what a missing amount
means and record a reason code for it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, localcontext
from decimal import ROUND_HALF_DOWN, ROUND_HALF_EVEN, ROUND_HALF_UP
from typing import Any, Iterable, Sequence

__all__ = [
    "AmountError",
    "NumberFormat",
    "SCALE_AED",
    "SCALE_SOURCE",
    "ROUNDING_MODES",
    "parse_decimal",
    "parse_amount_column",
    "to_scaled",
    "from_scaled",
    "scale_decimals",
    "unscale_to_decimals",
    "rescale",
    "quantize",
    "multiply_rate",
    "format_amount",
    "sum_scaled",
]

#: Scale of the reportable AED accounting basis.
SCALE_AED = 2

#: Scale retained for source/transaction amounts.
SCALE_SOURCE = 6

#: Rounding modes Finance may select; section 11.1 leaves the choice open, so
#: it is configuration, and the chosen mode is stamped on every run.
ROUNDING_MODES = {
    "half_up": ROUND_HALF_UP,
    "half_even": ROUND_HALF_EVEN,
    "half_down": ROUND_HALF_DOWN,
}

DEFAULT_ROUNDING = "half_up"


class AmountError(ValueError):
    """A monetary value could not be interpreted under the declared format."""

    def __init__(self, value: Any, reason: str) -> None:
        self.value = value
        self.reason = reason
        super().__init__(f"{reason}: {value!r}")


# --------------------------------------------------------------------------
# Source number formats
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class NumberFormat:
    """How one source writes its numbers.

    Section 13 requires a *validated source format* rather than guessing the
    locale, so each parser declares its own instead of sniffing.
    """

    decimal_sep: str = "."
    thousands_sep: str | None = ","
    allow_parentheses: bool = True
    allow_trailing_sign: bool = True
    blank_tokens: tuple[str, ...] = ("", "-", "NULL", "N/A", "NA", "NIL", "None")

    def is_blank(self, token: str) -> bool:
        return token.strip().upper() in {t.upper() for t in self.blank_tokens}


PLAIN = NumberFormat()


_ALLOWED = re.compile(r"^[+-]?\d*(?:\.\d*)?$")


def _canonicalise(token: str, fmt: NumberFormat) -> str:
    """Validate separator placement, then return the token with a "." point.

    Stripping a thousands separator wherever it appears is how ``1,23`` quietly
    becomes ``123`` - a hundredfold error on an accounting figure, from a
    source that writes a decimal comma.  Section 13 says not to guess the
    locale, so a separator that is not where the declared format puts it is a
    rejection, not something to remove.
    """
    sign = ""
    if token[:1] in "+-":
        sign, token = token[0], token[1:]

    decimal_sep = fmt.decimal_sep
    thousands_sep = fmt.thousands_sep

    if token.count(decimal_sep) > 1:
        raise ValueError(f"more than one decimal separator {decimal_sep!r}")
    whole, _, fraction = token.partition(decimal_sep)

    if thousands_sep:
        if thousands_sep in fraction:
            raise ValueError(
                f"a thousands separator {thousands_sep!r} after the decimal separator"
            )
        if thousands_sep in whole:
            groups = whole.split(thousands_sep)
            head, rest = groups[0], groups[1:]
            if not (1 <= len(head) <= 3) or any(len(g) != 3 for g in rest):
                raise ValueError(
                    f"thousands separator {thousands_sep!r} is not in a group of three; "
                    f"if {decimal_sep!r} is not this source's decimal separator, declare "
                    "the format it uses"
                )
            whole = "".join(groups)

    if not whole.isdigit() and whole != "":
        raise ValueError("not a valid fixed-point amount")
    if not fraction.isdigit() and fraction != "":
        raise ValueError("not a valid fixed-point amount")

    joined = whole if fraction == "" and decimal_sep not in token else f"{whole}.{fraction}"
    return f"{sign}{joined}"


def parse_decimal(
    value: Any,
    fmt: NumberFormat = PLAIN,
    *,
    field: str | None = None,
) -> Decimal | None:
    """Parse one source cell into an exact :class:`Decimal`.

    Returns ``None`` for a blank cell.  Raises :class:`AmountError` for
    anything that is present but not a number under ``fmt`` - the caller turns
    that into an ``INVALID_AMOUNT`` reason code rather than a zero.
    """
    if value is None:
        return None
    if isinstance(value, Decimal):
        return value
    if isinstance(value, bool):
        raise AmountError(value, "boolean is not a monetary value")
    if isinstance(value, int):
        return Decimal(value)
    if isinstance(value, float):
        # A float has already lost exactness; refuse rather than launder it.
        raise AmountError(
            value,
            "binary float is not accepted as a monetary value; supply text or Decimal",
        )

    token = str(value).strip()
    if fmt.is_blank(token):
        return None

    negative = False
    if fmt.allow_parentheses and token.startswith("(") and token.endswith(")"):
        negative = True
        token = token[1:-1].strip()
    if fmt.allow_trailing_sign and token.endswith(("-", "+")):
        negative = negative or token.endswith("-")
        token = token[:-1].strip()

    token = token.replace(" ", "")
    try:
        token = _canonicalise(token, fmt)
    except ValueError as exc:
        where = f" in {field}" if field else ""
        raise AmountError(value, f"{exc}{where}") from None

    if not token or not _ALLOWED.match(token) or token in {"+", "-", ".", "+.", "-."}:
        where = f" in {field}" if field else ""
        raise AmountError(value, f"not a valid fixed-point amount{where}")

    try:
        parsed = Decimal(token)
    except InvalidOperation as exc:  # pragma: no cover - guarded by the regex
        raise AmountError(value, "not a valid fixed-point amount") from exc

    return -parsed if negative else parsed


# --------------------------------------------------------------------------
# Scaled integer arithmetic
# --------------------------------------------------------------------------


def to_scaled(value: Decimal | None, scale: int, *, rounding: str = DEFAULT_ROUNDING) -> int | None:
    """Convert a :class:`Decimal` to an integer scaled by ``10**scale``."""
    if value is None:
        return None
    mode = ROUNDING_MODES[rounding]
    with localcontext() as ctx:
        ctx.prec = 60
        shifted = value.scaleb(scale)
        return int(shifted.to_integral_value(rounding=mode))


def from_scaled(value: int | None, scale: int) -> Decimal | None:
    """Convert a scaled integer back to an exact :class:`Decimal`."""
    if value is None:
        return None
    with localcontext() as ctx:
        ctx.prec = 60
        return Decimal(int(value)).scaleb(-scale)


def rescale(value: int | None, from_scale: int, to_scale: int, *, rounding: str = DEFAULT_ROUNDING) -> int | None:
    """Move a scaled integer between scales, rounding only when narrowing."""
    if value is None:
        return None
    if to_scale >= from_scale:
        return int(value) * 10 ** (to_scale - from_scale)
    return to_scaled(from_scaled(value, from_scale), to_scale, rounding=rounding)


def quantize(value: Decimal, scale: int = SCALE_AED, *, rounding: str = DEFAULT_ROUNDING) -> Decimal:
    """Round a :class:`Decimal` to ``scale`` places under the chosen mode."""
    exponent = Decimal(1).scaleb(-scale)
    return value.quantize(exponent, rounding=ROUNDING_MODES[rounding])


def multiply_rate(
    amount_scaled: int | None,
    amount_scale: int,
    rate: Decimal,
    *,
    result_scale: int = SCALE_AED,
    rounding: str = DEFAULT_ROUNDING,
) -> int | None:
    """Value a scaled amount at an FX rate, exactly.

    Section 4.6: AED is the signed billed amount times the consolidated rate.
    The multiplication happens in :class:`Decimal` at high precision and is
    rounded once, at the end, to ``result_scale``.
    """
    if amount_scaled is None or rate is None:
        return None
    with localcontext() as ctx:
        ctx.prec = 60
        product = from_scaled(amount_scaled, amount_scale) * rate
    return to_scaled(product, result_scale, rounding=rounding)


def sum_scaled(values: Iterable[int | None]) -> int:
    """Exact sum of scaled integers, skipping missing values."""
    return sum(int(v) for v in values if v is not None)


# --------------------------------------------------------------------------
# Column helpers
# --------------------------------------------------------------------------


def parse_amount_column(
    values: Sequence[Any],
    fmt: NumberFormat = PLAIN,
    *,
    scale: int = SCALE_SOURCE,
    field: str | None = None,
) -> tuple[list[int | None], list[tuple[int, Any, str]]]:
    """Parse a whole column into scaled integers.

    Returns ``(scaled, failures)`` where ``failures`` is a list of
    ``(row_index, raw_value, reason)``.  Nothing is coerced to zero and
    nothing is dropped silently: the caller rejects those rows with an
    ``INVALID_AMOUNT`` reason code.
    """
    scaled: list[int | None] = []
    failures: list[tuple[int, Any, str]] = []
    for index, raw in enumerate(values):
        try:
            parsed = parse_decimal(raw, fmt, field=field)
        except AmountError as exc:
            scaled.append(None)
            failures.append((index, raw, exc.reason))
            continue
        scaled.append(to_scaled(parsed, scale))
    return scaled, failures


def scale_decimals(values: Iterable[Decimal | None], scale: int) -> list[int | None]:
    return [to_scaled(v, scale) for v in values]


def unscale_to_decimals(values: Iterable[int | None], scale: int) -> list[Decimal | None]:
    return [from_scaled(v, scale) for v in values]


def format_amount(value: int | None, scale: int = SCALE_AED, *, missing: str = "Not supplied") -> str:
    """Render a scaled amount for display.

    Section 17 requires a missing control to read ``Not supplied`` rather than
    ``AED 0.00``, so the distinction survives all the way to the screen.
    """
    if value is None:
        return missing
    decimal_value = from_scaled(value, scale)
    assert decimal_value is not None
    return f"{decimal_value:,.{scale}f}"
