"""Vendor-neutral security identifier labels.

These helpers treat ISIN, FIGI, CUSIP, SEDOL, and ticker as labels only.
They check format and, where the scheme defines one, the check digit.
They do not look up, download, or redistribute identifier master data.

Identifier master data, including CUSIP and SEDOL, is licensed. Obtaining,
storing, and using that data is the caller's own licensing responsibility.
QuantPlex does not ship identifier master data and does not claim
compatibility with any vendor feed.

Examples and tests in this package use synthetic labels with valid check
digits. They are not real securities.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum

from quantplex.risk.schema.errors import CheckDigitError, IdentifierError

_ISIN_BODY = re.compile(r"^[A-Z]{2}[A-Z0-9]{9}$")
_CUSIP_BODY = re.compile(r"^[A-Z0-9*@#]{8}$")
_SEDOL_BODY = re.compile(r"^[B-DF-HJ-NP-TV-Z0-9]{6}$")
_FIGI_BODY = re.compile(r"^[B-DF-HJ-NP-TV-Z]{2}G[B-DF-HJ-NP-TV-Z0-9]{8}$")
_TICKER = re.compile(r"^[A-Z0-9][A-Z0-9./-]{0,31}$")
_SEDOL_WEIGHTS = (1, 3, 1, 7, 3, 9)
# ISO country prefixes reserved by the OpenFIGI allocation rules.
_FIGI_RESERVED_PREFIXES = frozenset({"BS", "BM", "GG", "GB", "GH", "KY", "VG"})


class IdentifierKind(StrEnum):
    """Kind of a vendor-neutral security identifier label."""

    ISIN = "ISIN"
    FIGI = "FIGI"
    CUSIP = "CUSIP"
    SEDOL = "SEDOL"
    TICKER = "TICKER"


@dataclass(frozen=True)
class Identifier:
    """A validated security identifier label.

    Parameters
    ----------
    kind :
        Label scheme.
    value :
        Label text. Stored in uppercase.
    """

    kind: IdentifierKind | str
    value: str

    def __post_init__(self) -> None:
        scheme = _kind(self.kind)
        label = _normalise_label(self.value, scheme)
        _check_label(label, scheme)
        object.__setattr__(self, "kind", scheme)
        object.__setattr__(self, "value", label)


def validate_identifier(value: object, kind: IdentifierKind | str) -> Identifier:
    """Return a validated identifier label.

    Parameters
    ----------
    value :
        Candidate label.
    kind :
        Label scheme.

    Returns
    -------
    Identifier
        The normalised label.

    Raises
    ------
    IdentifierError
        ``value`` is not a string, or the format is wrong.
    CheckDigitError
        The scheme has a check digit and it does not match.

    Notes
    -----
    This checks the label only. Identifier master data is the caller's
    licensing responsibility.
    """
    if not isinstance(value, str):
        scheme = _kind(kind)
        raise IdentifierError(f"{scheme} identifier must be a string")
    return Identifier(kind=kind, value=value)


def _kind(kind: object) -> IdentifierKind:
    if isinstance(kind, IdentifierKind):
        return kind
    if not isinstance(kind, str):
        raise IdentifierError("identifier kind must be a string")
    if not kind.isascii():
        raise IdentifierError("identifier kind must be ASCII")
    try:
        return IdentifierKind(kind.strip().upper())
    except ValueError as exc:
        raise IdentifierError(f"unknown identifier kind {kind!r}") from exc


def _normalise_label(value: object, scheme: IdentifierKind) -> str:
    if not isinstance(value, str):
        raise IdentifierError(f"{scheme} identifier must be a string")
    if not value.isascii():
        raise IdentifierError(f"{scheme} identifier must be ASCII")
    label = value.strip().upper()
    if not label:
        raise IdentifierError(f"{scheme} identifier must be non-empty")
    return label


def _check_label(label: str, scheme: IdentifierKind) -> None:
    if scheme is IdentifierKind.ISIN:
        _validate_isin(label)
    elif scheme is IdentifierKind.CUSIP:
        _validate_cusip(label)
    elif scheme is IdentifierKind.SEDOL:
        _validate_sedol(label)
    elif scheme is IdentifierKind.FIGI:
        _validate_figi(label)
    else:
        _validate_ticker(label)


def _validate_isin(label: str) -> None:
    if len(label) != 12 or _ISIN_BODY.fullmatch(label[:11]) is None or not label[-1].isdigit():
        raise IdentifierError(
            "ISIN must be 12 characters: two letters, nine alphanumerics, one digit"
        )
    expected = _isin_check_digit(label[:11])
    if label[-1] != expected:
        raise CheckDigitError(f"ISIN check digit must be {expected}")


def _validate_cusip(label: str) -> None:
    if len(label) != 9 or _CUSIP_BODY.fullmatch(label[:8]) is None or not label[-1].isdigit():
        raise IdentifierError("CUSIP must be 9 characters with a trailing check digit")
    expected = _cusip_check_digit(label[:8])
    if label[-1] != expected:
        raise CheckDigitError(f"CUSIP check digit must be {expected}")


def _validate_sedol(label: str) -> None:
    if len(label) != 7 or _SEDOL_BODY.fullmatch(label[:6]) is None or not label[-1].isdigit():
        raise IdentifierError(
            "SEDOL must be 7 characters with no vowels and a trailing check digit"
        )
    expected = _sedol_check_digit(label[:6])
    if label[-1] != expected:
        raise CheckDigitError(f"SEDOL check digit must be {expected}")


def _validate_figi(label: str) -> None:
    if len(label) != 12 or _FIGI_BODY.fullmatch(label[:11]) is None or not label[-1].isdigit():
        raise IdentifierError(
            "FIGI must be 12 characters: two consonants, 'G', eight consonants or digits, one digit"
        )
    if label[:2] in _FIGI_RESERVED_PREFIXES:
        raise IdentifierError(f"FIGI prefix {label[:2]!r} is reserved")
    expected = _cusip_check_digit(label[:11])
    if label[-1] != expected:
        raise CheckDigitError(f"FIGI check digit must be {expected}")


def _validate_ticker(label: str) -> None:
    if _TICKER.fullmatch(label) is None:
        raise IdentifierError(
            "TICKER must be 1 to 32 characters of letters, digits, '.', '/', or '-'"
        )


def _isin_check_digit(body: str) -> str:
    expanded: list[str] = []
    for char in body:
        if char.isdigit():
            expanded.append(char)
        else:
            expanded.append(str(ord(char) - 55))
    return _luhn_check_digit("".join(expanded))


def _luhn_check_digit(digits: str) -> str:
    total = 0
    for index, char in enumerate(reversed(digits)):
        number = int(char)
        if index % 2 == 0:
            number *= 2
            if number > 9:
                number -= 9
        total += number
    return str((10 - (total % 10)) % 10)


def _cusip_value(char: str) -> int:
    if char.isdigit():
        return int(char)
    if "A" <= char <= "Z":
        return ord(char) - 55
    mapping = {"*": 36, "@": 37, "#": 38}
    if char not in mapping:
        raise IdentifierError(f"invalid CUSIP character {char!r}")
    return mapping[char]


def _cusip_check_digit(body: str) -> str:
    total = 0
    for index, char in enumerate(body):
        value = _cusip_value(char)
        if index % 2 == 1:
            value *= 2
        total += value // 10 + value % 10
    return str((10 - (total % 10)) % 10)


def _sedol_check_digit(body: str) -> str:
    total = 0
    for char, weight in zip(body, _SEDOL_WEIGHTS, strict=True):
        value = int(char) if char.isdigit() else ord(char) - 55
        total += value * weight
    return str((10 - (total % 10)) % 10)
