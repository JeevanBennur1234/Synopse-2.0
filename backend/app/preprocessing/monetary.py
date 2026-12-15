"""Strict parsing for monetary text extracted from documents."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from itertools import product
import re
from typing import Any


_CURRENCY_PREFIX = re.compile(r"^(?:INR|Rs\.?|\u20b9)\s*", re.IGNORECASE)
_CURRENCY_SUFFIX = re.compile(r"\s*(?:INR|Rs\.?|\u20b9)$", re.IGNORECASE)
_OCR_DIGITS = {"O": "0", "I": "1", "S": "5", "B": "8", "Z": "2", "G": "6"}


@dataclass(frozen=True)
class MonetaryParseResult:
    raw_value: str | None
    normalized_value: Decimal | None
    status: str
    alternatives: tuple[str, ...] = ()
    warning: str | None = None


def _strip_currency(raw: str) -> tuple[str, bool]:
    text = raw.strip()
    sign = ""
    if text.startswith(("-", "+")):
        sign, text = text[0], text[1:].lstrip()
    text = _CURRENCY_PREFIX.sub("", text, count=1)
    text = _CURRENCY_SUFFIX.sub("", text, count=1)
    return sign + text.strip(), bool(text.strip())


def _valid_grouping(integer: str) -> bool:
    if re.fullmatch(r"\d+", integer):
        return True
    return bool(
        re.fullmatch(r"\d{1,3}(?:,\d{3})+", integer)
        or re.fullmatch(r"\d{1,2}(?:,\d{2})+,\d{3}", integer)
    )


def _parse_number(number: str) -> Decimal | None:
    if number.count(".") > 1:
        return None
    integer, separator, fraction = number.partition(".")
    if not _valid_grouping(integer):
        return None
    if separator and not re.fullmatch(r"\d{1,2}", fraction):
        return None
    normalized = integer.replace(",", "") + (("." + fraction) if separator else "")
    try:
        value = Decimal(normalized)
    except InvalidOperation:
        return None
    return value if value.is_finite() else None


def _ocr_alternatives(number: str) -> tuple[str, ...]:
    positions = [index for index, char in enumerate(number.upper()) if char in _OCR_DIGITS]
    if not positions or len(positions) > 4:
        return ()
    if any(char.upper() not in _OCR_DIGITS and char not in "0123456789,.-" for char in number):
        return ()

    alternatives = []
    for replacements in product((False, True), repeat=len(positions)):
        if not any(replacements):
            continue
        candidate = list(number.upper())
        for index, replace in zip(positions, replacements):
            if replace:
                candidate[index] = _OCR_DIGITS[candidate[index]]
        parsed = _parse_number("".join(candidate))
        if parsed is not None:
            formatted = format(parsed, "f")
            if formatted not in alternatives:
                alternatives.append(formatted)
        if len(alternatives) == 8:
            break
    return tuple(alternatives)


def parse_monetary_value(raw: Any) -> MonetaryParseResult:
    """Parse only well-formed monetary text; never silently repair OCR characters."""
    if raw is None:
        return MonetaryParseResult(None, None, "missing")

    raw_text = str(raw)
    if not raw_text.strip():
        return MonetaryParseResult(raw_text, None, "missing")

    number, has_content = _strip_currency(raw_text)
    if not has_content:
        return MonetaryParseResult(raw_text, None, "invalid", warning="No numeric amount found")

    sign = ""
    if number.startswith(("-", "+")):
        sign, number = number[0], number[1:]
    value = _parse_number(number)
    if value is not None:
        if sign == "-":
            value = -value
        return MonetaryParseResult(raw_text, value, "resolved")

    alternatives = _ocr_alternatives(number)
    if alternatives:
        return MonetaryParseResult(
            raw_text,
            None,
            "ambiguous",
            alternatives,
            "OCR letters may represent digits; manual verification is required",
        )

    if not sign and re.fullmatch(r"\d+,\d{1,2}", number):
        decimal_alternative = number.replace(",", ".")
        try:
            Decimal(decimal_alternative)
        except InvalidOperation:
            pass
        else:
            return MonetaryParseResult(
                raw_text,
                None,
                "ambiguous",
                (decimal_alternative,),
                "Ambiguous decimal separator",
            )

    return MonetaryParseResult(raw_text, None, "invalid", warning="Invalid monetary format or digit grouping")
