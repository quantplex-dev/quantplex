"""Reject copyleft licences in the ``quantplex[risk]`` runtime tree.

Every installed distribution in that tree is inspected through all of these,
when present:

* PEP 639 ``License-Expression``
* ``License`` classifiers and the ``License`` field
* ``License-File`` text under the distribution's ``dist-info`` directory

GPL, LGPL, AGPL, and MPL fail the audit when they are unavoidable. An SPDX
``OR`` expression passes when one side is a known permissive licence. An
``AND`` expression fails when any side is copyleft. MPL-2.0 is rejected for
every package; there is no per-package allowance. Dev-only distributions such
as ``pathspec`` (pulled in by mypy), ``certifi``, and ``docutils`` are outside
this runtime tree and are not part of the gate.

One bundled-notice allowance is explicit. NumPy and SciPy wheels link the GCC
runtime and reproduce its licence text. ``libgfortran`` is
``GPL-3.0-or-later WITH GCC-exception-3.1`` (the GCC Runtime Library
Exception). Some builds also list ``libquadmath`` as ``LGPL-2.1-or-later``.
Those two component notices, including the GPL text reproduced for the
exception, are not the project licence. Any other GPL, LGPL, AGPL, or MPL
grant still fails.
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
    "permission is granted to anyone",
    "apache license, version 2.0",
    "apache license version 2.0",
    "redistribution and use in source and binary forms, with or without",
    "zlib license",
    "public domain",
)
_GCC_EXCEPTION = re.compile(
    r"GPL-[0-9.]+(?:-only|-or-later)?\s+WITH\s+GCC-exception-3\.[01]",
    re.IGNORECASE,
)
_NAME_LINE = re.compile(r"^\s*Name:\s*(.*?)\s*$", re.IGNORECASE)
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
    """Parse a SPDX licence expression.

    ``WITH`` does not remove copyleft, except ``GPL … WITH GCC-exception-3.1``
    (and 3.0), which is the GCC Runtime Library Exception used by libgfortran.
    """
    return _Parser(_tokenize(text)).parse()


def assess_node(node: Node) -> Assessment:
    """Classify a parsed expression.

    ``OR`` is permissive when any branch is a known permissive licence.
    ``AND`` is copyleft when any branch is copyleft.
    """
    if isinstance(node, LicenseNode):
        family = copyleft_family(node.license_id)
        exception = (node.exception_id or "").upper()
        if family == "GPL" and exception in {"GCC-EXCEPTION-3.1", "GCC-EXCEPTION-3.0"}:
            return Assessment("permissive", frozenset())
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
    """Classify a pasted licence or notice when no structured field is usable.

    The Python and CNRI licence texts mention the GPL only to record that
    some historical derivative works were previously under it, and to say
    that the Python licence is not itself the GPL. Those sentences are not
    a GPL grant.
    """
    scrubbed = _GCC_EXCEPTION.sub(" ", text)
    lowered = scrubbed.lower()
    lowered = lowered.replace(
        "previously distributed under the gnu general public license (gpl)",
        " ",
    )
    lowered = lowered.replace("previously distributed under the gnu general public license", " ")
    scrubbed = lowered
    families = {family for marker, family in _COPYLEFT_PROSE if marker in lowered}
    families.update(match.group(1).upper() for match in _SPDX_IN_PROSE.finditer(scrubbed))
    if families:
        return Assessment("copyleft", frozenset(families))
    if any(marker in lowered for marker in _PERMISSIVE_PROSE):
        return Assessment("permissive", frozenset())
    return Assessment("unknown", frozenset())


def _license_line(block: str) -> str:
    for line in block.splitlines():
        stripped = line.strip()
        if stripped.lower().startswith("license:"):
            return stripped.split(":", 1)[1].strip()
    return ""


def _component_blocks(text: str) -> list[tuple[str, str]]:
    blocks: list[tuple[str, list[str]]] = [("", [])]
    for line in text.splitlines(keepends=True):
        match = _NAME_LINE.match(line)
        if match and blocks[-1][1]:
            blocks.append((match.group(1), [line]))
        elif match and not blocks[-1][1]:
            blocks[-1] = (match.group(1), [line])
        else:
            blocks[-1][1].append(line)
    return [(name, "".join(lines)) for name, lines in blocks if "".join(lines).strip()]


def _is_gcc_runtime_component(name: str, block: str) -> bool:
    """True for libgfortran's GCC exception and the libquadmath notice beside it."""
    lowered = name.lower()
    license_line = _license_line(block)
    if _GCC_EXCEPTION.search(license_line):
        return True
    if "libgfortran" in lowered or lowered.startswith("gcc runtime"):
        return _GCC_EXCEPTION.search(block) is not None
    if "libquadmath" in lowered and re.search(r"LGPL-2\.1", license_line, re.IGNORECASE):
        return True
    return False


def assess_component(name: str, block: str) -> Assessment:
    """Classify one third-party notice inside a licence file or ``License`` field."""
    if _is_gcc_runtime_component(name, block):
        return Assessment("permissive", frozenset())
    license_line = _license_line(block)
    if license_line:
        parsed = assess_expression_text(license_line, prose_fallback=True)
        if parsed.status == "copyleft":
            return parsed
    return assess_prose(block)


def assess_notice(text: str) -> Assessment:
    """Classify a ``License`` field or licence file, including bundled notices."""
    if not _is_prose(text):
        return assess_expression_text(text, prose_fallback=True)
    blocks = _component_blocks(text)
    if not blocks:
        return Assessment("unknown", frozenset())
    parts = [assess_component(name, block) for name, block in blocks]
    families: frozenset[str] = frozenset().union(*(part.families for part in parts))
    if any(part.status == "copyleft" for part in parts):
        return Assessment("copyleft", families)
    if any(part.status == "permissive" for part in parts):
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


def normalize_distribution_name(name: str) -> str:
    """PEP 503 name, without version markers or environment markers."""
    base = name.split(";", 1)[0].strip()
    base = re.split(r"[<>=!~\s\[]", base, maxsplit=1)[0]
    return re.sub(r"[-_.]+", "-", base).lower()


def _signals(
    distribution: importlib.metadata.Distribution,
) -> list[tuple[str, str, Assessment]]:
    """Read expression, classifiers, the License field, and licence files."""
    metadata = distribution.metadata
    signals: list[tuple[str, str, Assessment]] = []
    expression = (metadata.get("License-Expression") or "").strip()
    if expression:
        signals.append(
            (
                "license-expression",
                expression,
                assess_expression_text(expression, prose_fallback=False),
            )
        )
    classifiers = expression_from_classifiers(list(metadata.get_all("Classifier") or []))
    if classifiers:
        signals.append(
            (
                "classifier",
                classifiers,
                assess_expression_text(classifiers, prose_fallback=False),
            )
        )
    field = (metadata.get("License") or "").strip()
    if field:
        label = field if len(field) <= 120 else "License"
        signals.append(("license-field", label, assess_notice(field)))
    for filename, text in license_file_texts(distribution):
        signals.append(("license-file", filename, assess_notice(text)))
    return signals


def verdict_for(distribution: importlib.metadata.Distribution) -> Verdict:
    """Classify one distribution from every licence signal it publishes."""
    metadata = distribution.metadata
    name = metadata["Name"] or distribution.name
    version = distribution.version
    signals = _signals(distribution)
    if not signals:
        return Verdict(name, version, "", "missing", "reject", "no licence metadata")
    families: set[str] = set()
    permissive = False
    for _source, _label, assessment in signals:
        if assessment.status == "copyleft":
            families.update(assessment.families)
        elif assessment.status == "permissive":
            permissive = True
    shown = signals[0][1]
    if families:
        detail = ", ".join(sorted(families)) or "copyleft"
        return Verdict(name, version, shown, signals[0][0], "reject", f"copyleft ({detail})")
    if permissive:
        return Verdict(name, version, shown, signals[0][0], "ok", "")
    return Verdict(name, version, shown, signals[0][0], "reject", "unrecognised licence")


def runtime_closure(extras: list[str]) -> set[str] | None:
    """Names reachable from the named extras, ignoring optional extras of dependencies.

    Returns ``None`` when ``quantplex`` itself is not installed.
    """
    try:
        requires = importlib.metadata.requires("quantplex") or []
    except importlib.metadata.PackageNotFoundError:
        return None
    stack: list[str] = []
    for requirement in requires:
        for extra in extras:
            marker = f'extra == "{extra}"'
            marker_alt = f"extra == '{extra}'"
            if marker in requirement or marker_alt in requirement:
                stack.append(normalize_distribution_name(requirement))
                break
    closure: set[str] = set()
    while stack:
        name = stack.pop()
        if name in closure:
            continue
        closure.add(name)
        try:
            dependency_requires = importlib.metadata.requires(name) or []
        except importlib.metadata.PackageNotFoundError:
            continue
        for requirement in dependency_requires:
            if "extra ==" in requirement:
                continue
            stack.append(normalize_distribution_name(requirement))
    closure.add("quantplex")
    return closure


def audit(
    distributions: list[importlib.metadata.Distribution] | None = None,
    *,
    extras: list[str] | None = None,
) -> list[Verdict]:
    """Return verdicts for the runtime closure, or for ``distributions`` when given."""
    if distributions is None:
        distributions = list(importlib.metadata.distributions())
        names = runtime_closure(extras or ["risk"])
        if names is not None:
            distributions = [
                distribution
                for distribution in distributions
                if normalize_distribution_name(distribution.metadata["Name"] or "") in names
            ]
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
    """Audit the ``quantplex[risk]`` runtime tree. Return 0 when every distribution is allowed."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--extras",
        default="risk",
        help="Comma-separated extras whose dependency closures are audited (default: risk).",
    )
    args = parser.parse_args(argv)
    extras = [part.strip() for part in args.extras.split(",") if part.strip()]
    verdicts = audit(extras=extras)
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
