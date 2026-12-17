"""Reject installed distributions that are under a copyleft licence.

The audit reads ``License-Expression``, then licence classifiers, then the
``License`` field, via :mod:`importlib.metadata`. When those are absent it
reads ``License-File`` entries under the distribution's ``dist-info``
directory. It fails when GPL, LGPL, AGPL, or MPL is unavoidable.

An SPDX ``OR`` expression is accepted when at least one side is a known
permissive licence, because that side can be selected on its own. An ``AND``
expression fails when any side is copyleft. A missing or unrecognised
licence also fails.

``pathspec`` is the one recorded allowance. mypy is MIT and requires
``pathspec``, which is published only as MPL-2.0. The allowance matches that
distribution name together with a single MPL identifier. Any other MPL
package, and any other copyleft licence under the name ``pathspec``, still
fails.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import re
import sys
from dataclasses import dataclass
from pathlib import Path

COPYLEFT_FAMILIES = ("AGPL", "LGPL", "GPL", "MPL")

# SPDX identifiers treated as permissive. Copyleft families are matched
# separately and are never members of this set.
PERMISSIVE_IDS = frozenset(
    {
        "0BSD",
        "AFL-2.1",
        "AFL-3.0",
        "APACHE-1.1",
        "APACHE-2.0",
        "BLUEOAK-1.0.0",
        "BSD-1-CLAUSE",
        "BSD-2-CLAUSE",
        "BSD-3-CLAUSE",
        "BSD-4-CLAUSE",
        "BSL-1.0",
        "CC0-1.0",
        "CNRI-PYTHON",
        "HPND",
        "ISC",
        "MIT",
        "MIT-0",
        "NCSA",
        "PSF-2.0",
        "PYTHON-2.0",
        "TCL",
        "UNICODE-3.0",
        "UNICODE-DFS-2016",
        "UNLICENSE",
        "WTFPL",
        "X11",
        "ZLIB",
        "ZPL-2.1",
    }
)

_FIELD_ALIASES = {
    "2-clause bsd": "BSD-2-Clause",
    "3-clause bsd": "BSD-3-Clause",
    "apache 2.0": "Apache-2.0",
    "apache license 2.0": "Apache-2.0",
    "apache license, version 2.0": "Apache-2.0",
    "apache-2.0": "Apache-2.0",
    "bsd": "BSD-3-Clause",
    "bsd license": "BSD-3-Clause",
    "bsd-2-clause": "BSD-2-Clause",
    "bsd-3-clause": "BSD-3-Clause",
    "isc": "ISC",
    "mit": "MIT",
    "mpl-2.0": "MPL-2.0",
    "ncsa": "NCSA",
    "psf": "PSF-2.0",
    "psf-2.0": "PSF-2.0",
}

_COPYLEFT_PROSE = (
    ("gnu affero general public license", "AGPL"),
    ("gnu lesser general public license", "LGPL"),
    ("gnu library general public license", "LGPL"),
    ("gnu general public license", "GPL"),
    ("mozilla public license", "MPL"),
)
_PERMISSIVE_PROSE = (
    "permission is hereby granted",
    "apache license, version 2.0",
    "apache license version 2.0",
    "redistribution and use in source and binary forms, with or without",
)
_SPDX_IN_PROSE = re.compile(r"\b(AGPL|LGPL|GPL|MPL)-\d", re.IGNORECASE)


@dataclass(frozen=True)
class LicenseNode:
    license_id: str
    exception_id: str | None = None


@dataclass(frozen=True)
class AndNode:
    terms: tuple[LicenseNode | AndNode | OrNode, ...]


@dataclass(frozen=True)
class OrNode:
    terms: tuple[LicenseNode | AndNode | OrNode, ...]


Node = LicenseNode | AndNode | OrNode


@dataclass(frozen=True)
class Assessment:
    status: str
    families: frozenset[str]


@dataclass(frozen=True)
class Verdict:
    name: str
    version: str
    expression: str
    source: str
    status: str
    detail: str

    @property
    def rejected(self) -> bool:
        return self.status == "reject"


def copyleft_family(license_id: str) -> str | None:
    """Return ``GPL``, ``LGPL``, ``AGPL``, or ``MPL`` when ``license_id`` is one of them."""
    token = license_id.strip().upper()
    for family in COPYLEFT_FAMILIES:
        if token == family or token.startswith(family + "-") or token.startswith(family + "."):
            return family
    return None


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    index = 0
    while index < len(text):
        char = text[index]
        if char.isspace():
            index += 1
            continue
        if char in "()":
            tokens.append(char)
            index += 1
            continue
        if char.isalnum() or char in ".+-_":
            start = index
            index += 1
            while index < len(text) and (text[index].isalnum() or text[index] in ".+-_"):
                index += 1
            word = text[start:index]
            upper = word.upper()
            tokens.append(upper if upper in {"AND", "OR", "WITH"} else word)
            continue
        raise ValueError(f"unexpected character {char!r} in licence expression")
    return tokens


class _Parser:
    def __init__(self, tokens: list[str]) -> None:
        self.tokens = tokens
        self.index = 0

    def parse(self) -> Node:
        node = self._parse_or()
        if self.index != len(self.tokens):
            raise ValueError("trailing tokens in licence expression")
        return node

    def _peek(self) -> str | None:
        if self.index >= len(self.tokens):
            return None
        return self.tokens[self.index]

    def _pop(self) -> str:
        token = self._peek()
        if token is None:
            raise ValueError("unexpected end of licence expression")
        self.index += 1
        return token

    def _parse_or(self) -> Node:
        nodes = [self._parse_and()]
        while self._peek() == "OR":
            self._pop()
            nodes.append(self._parse_and())
        if len(nodes) == 1:
            return nodes[0]
        return OrNode(tuple(nodes))

    def _parse_and(self) -> Node:
        nodes = [self._parse_primary()]
        while self._peek() == "AND":
            self._pop()
            nodes.append(self._parse_primary())
        if len(nodes) == 1:
            return nodes[0]
        return AndNode(tuple(nodes))

    def _parse_primary(self) -> Node:
        token = self._pop()
        if token == "(":
            node = self._parse_or()
            if self._pop() != ")":
                raise ValueError("missing closing parenthesis")
            return node
        if token in {")", "AND", "OR", "WITH"}:
            raise ValueError(f"unexpected token {token}")
        exception_id = None
        if self._peek() == "WITH":
            self._pop()
            exception_id = self._pop()
            if exception_id in {")", "AND", "OR", "WITH", "("}:
                raise ValueError("invalid licence exception")
        return LicenseNode(token, exception_id)


def parse_expression(text: str) -> Node:
    """Parse a SPDX licence expression. ``WITH`` does not remove copyleft."""
    return _Parser(_tokenize(text)).parse()


def assess_node(node: Node) -> Assessment:
    """Classify a parsed expression.

    ``OR`` is permissive when any branch is a known permissive licence.
    ``AND`` is copyleft when any branch is copyleft.
    """
    if isinstance(node, LicenseNode):
        family = copyleft_family(node.license_id)
        if family is not None:
            return Assessment("copyleft", frozenset({family}))
        if node.license_id.upper() in PERMISSIVE_IDS:
            return Assessment("permissive", frozenset())
        return Assessment("unknown", frozenset())
    parts = [assess_node(term) for term in node.terms]
    if isinstance(node, AndNode):
        families: frozenset[str] = frozenset().union(*(part.families for part in parts))
        if any(part.status == "copyleft" for part in parts):
            return Assessment("copyleft", families)
        if any(part.status == "unknown" for part in parts):
            return Assessment("unknown", families)
        return Assessment("permissive", frozenset())
    if any(part.status == "permissive" for part in parts):
        return Assessment("permissive", frozenset())
    families = frozenset().union(*(part.families for part in parts))
    if any(part.status == "copyleft" for part in parts):
        return Assessment("copyleft", families)
    return Assessment("unknown", families)


def _map_classifier(classifier: str) -> str | None:
    text = classifier.lower()
    rules = (
        ("affero", "AGPL-3.0-only"),
        ("lesser general public", "LGPL-3.0-or-later"),
        ("library or lesser", "LGPL-2.1-or-later"),
        ("general public license", "GPL-3.0-or-later"),
        ("mozilla public", "MPL-2.0"),
        ("mit license", "MIT"),
        ("apache", "Apache-2.0"),
        ("bsd", "BSD-3-Clause"),
        ("python software foundation", "PSF-2.0"),
        ("isc license", "ISC"),
        ("academic free", "AFL-3.0"),
        ("zlib", "Zlib"),
        ("boost software", "BSL-1.0"),
        ("historical permission", "HPND"),
        ("unlicense", "Unlicense"),
        ("public domain", "CC0-1.0"),
        ("ncsa", "NCSA"),
        ("university of illinois", "NCSA"),
        ("cc0", "CC0-1.0"),
    )
    for needle, spdx in rules:
        if needle in text:
            return spdx
    return None


def expression_from_classifiers(classifiers: list[str]) -> str | None:
    """Join licence classifiers with ``OR``. Several classifiers mean a choice of licence."""
    identifiers: list[str] = []
    for classifier in classifiers:
        if not classifier.startswith("License ::"):
            continue
        mapped = _map_classifier(classifier)
        identifiers.append(mapped if mapped is not None else "LicenseRef-Unknown")
    if not identifiers:
        return None
    return " OR ".join(identifiers)


def _is_prose(text: str) -> bool:
    return len(text) > 180 or text.count("\n") >= 2


def assess_prose(text: str) -> Assessment:
    """Classify a pasted licence or notice when no structured field is usable."""
    lowered = text.lower()
    families = {family for marker, family in _COPYLEFT_PROSE if marker in lowered}
    families.update(match.group(1).upper() for match in _SPDX_IN_PROSE.finditer(text))
    if families:
        return Assessment("copyleft", frozenset(families))
    if any(marker in lowered for marker in _PERMISSIVE_PROSE):
        return Assessment("permissive", frozenset())
    return Assessment("unknown", frozenset())


def assess_expression_text(expression: str, *, prose_fallback: bool) -> Assessment:
    collapsed = " ".join(expression.split())
    alias = _FIELD_ALIASES.get(collapsed.lower().rstrip("."))
    candidate = alias if alias is not None else expression.strip()
    if prose_fallback and alias is None and _is_prose(candidate):
        return assess_prose(candidate)
    try:
        node = parse_expression(candidate)
    except ValueError:
        if prose_fallback:
            return assess_prose(candidate)
        return Assessment("unknown", frozenset())
    return assess_node(node)


def _declared_licence(
    metadata: importlib.metadata.PackageMetadata,
) -> tuple[str | None, str]:
    expression = (metadata.get("License-Expression") or "").strip()
    if expression:
        return expression, "license-expression"
    classifiers = list(metadata.get_all("Classifier") or [])
    from_classifiers = expression_from_classifiers(classifiers)
    if from_classifiers:
        return from_classifiers, "classifier"
    field = (metadata.get("License") or "").strip()
    if field:
        return field, "license-field"
    return None, "missing"


def _dist_info_dir(distribution: importlib.metadata.Distribution) -> Path | None:
    raw = getattr(distribution, "_path", None)
    if raw is None:
        return None
    path = Path(raw)
    return path if path.is_dir() else None


def _safe_license_path(dist_info: Path, name: str) -> Path | None:
    relative = Path(name)
    if relative.is_absolute() or any(part == ".." for part in relative.parts):
        return None
    return dist_info / "licenses" / relative


def license_file_texts(distribution: importlib.metadata.Distribution) -> list[tuple[str, str]]:
    """Return ``(filename, text)`` for licence files stored in the dist-info."""
    dist_info = _dist_info_dir(distribution)
    if dist_info is None:
        return []
    names = [
        name.strip()
        for name in (distribution.metadata.get_all("License-File") or [])
        if name.strip()
    ]
    if not names:
        licenses_dir = dist_info / "licenses"
        if licenses_dir.is_dir():
            names = [
                path.relative_to(licenses_dir).as_posix()
                for path in sorted(licenses_dir.rglob("*"))
                if path.is_file()
            ]
    found: list[tuple[str, str]] = []
    seen: set[Path] = set()
    root = dist_info.resolve()
    for name in names:
        candidate = _safe_license_path(dist_info, name)
        if candidate is None or not candidate.is_file():
            continue
        resolved = candidate.resolve()
        try:
            resolved.relative_to(root)
        except ValueError:
            continue
        if resolved in seen:
            continue
        seen.add(resolved)
        found.append((name, candidate.read_text(encoding="utf-8", errors="replace")))
    return found


def assess_license_files(texts: list[str]) -> Assessment | None:
    """Classify bundled licence files. Any copyleft file fails the set."""
    if not texts:
        return None
    parts = [assess_prose(text) for text in texts]
    families: frozenset[str] = frozenset().union(*(part.families for part in parts))
    if any(part.status == "copyleft" for part in parts):
        return Assessment("copyleft", families)
    if any(part.status == "unknown" for part in parts):
        return Assessment("unknown", families)
    return Assessment("permissive", frozenset())


def _normalize_name(name: str) -> str:
    return name.lower().replace("-", "_").replace(".", "_")


def pathspec_mpl_allowance(name: str, expression: str) -> bool:
    """True only for the MPL-2.0 ``pathspec`` package mypy depends on."""
    if _normalize_name(name) != "pathspec":
        return False
    token = " ".join(expression.split())
    return " " not in token and copyleft_family(token) == "MPL"


def verdict_for(distribution: importlib.metadata.Distribution) -> Verdict:
    """Classify one installed distribution."""
    metadata = distribution.metadata
    name = metadata["Name"] or distribution.name
    version = distribution.version
    expression, source = _declared_licence(metadata)
    if expression is None:
        files = license_file_texts(distribution)
        file_assessment = assess_license_files([text for _, text in files])
        if file_assessment is None:
            return Verdict(name, version, "", source, "reject", "no licence metadata")
        expression = ", ".join(filename for filename, _ in files)
        source = "license-file"
        assessment = file_assessment
    else:
        prose_fallback = source == "license-field"
        assessment = assess_expression_text(expression, prose_fallback=prose_fallback)
    if assessment.status == "permissive":
        return Verdict(name, version, expression, source, "ok", "")
    if assessment.status == "copyleft" and pathspec_mpl_allowance(name, expression):
        return Verdict(
            name,
            version,
            expression,
            source,
            "allowance",
            "mypy requires pathspec, which is MPL-2.0",
        )
    if assessment.status == "copyleft":
        families = ", ".join(sorted(assessment.families)) or "copyleft"
        return Verdict(name, version, expression, source, "reject", f"copyleft ({families})")
    return Verdict(name, version, expression, source, "reject", "unrecognised licence")


def audit(
    distributions: list[importlib.metadata.Distribution] | None = None,
) -> list[Verdict]:
    """Return a verdict for every distribution, sorted by name."""
    if distributions is None:
        distributions = list(importlib.metadata.distributions())
    verdicts = [verdict_for(distribution) for distribution in distributions]
    verdicts.sort(key=lambda item: (item.name.lower(), item.version))
    return verdicts


def _print_verdict(verdict: Verdict) -> None:
    line = f"{verdict.status} {verdict.name} {verdict.version} {verdict.expression}".rstrip()
    if verdict.detail:
        line = f"{line} — {verdict.detail}"
    stream = sys.stderr if verdict.rejected else sys.stdout
    print(line, file=stream)


def main(argv: list[str] | None = None) -> int:
    """Audit the active environment. Return 0 when every distribution is allowed."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)
    verdicts = audit()
    for verdict in verdicts:
        _print_verdict(verdict)
    rejected = [verdict for verdict in verdicts if verdict.rejected]
    if rejected:
        print(f"{len(rejected)} disallowed licence(s)", file=sys.stderr)
        return 1
    print(f"{len(verdicts)} distributions, no disallowed licences")
    return 0


if __name__ == "__main__":
    sys.exit(main())
