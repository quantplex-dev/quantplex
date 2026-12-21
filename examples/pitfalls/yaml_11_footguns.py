"""YAML 1.1 footguns in default PyYAML versus the strict policy loader.

PyYAML implements YAML 1.1. Unquoted ``1e-2`` becomes a string, ``NO``
becomes false, ``1:30`` becomes the integer 90, and duplicate keys keep
the last value. ``quantplex.risk.policy`` rejects those forms.

    python examples/pitfalls/yaml_11_footguns.py

The figures are the ones quoted in docs/chapters/policy.md.
"""

from __future__ import annotations

import importlib.util

import yaml

FOOTGUNS = {
    "sci": "1e-2",
    "bool": "NO",
    "sexagesimal": "1:30",
    "percent": "5%",
    "duplicate": "a: 1\na: 2\n",
}

TEXTBOOK = """\
schema_version: 1
policy_version: textbook
effective_date: 2026-01-15
limits:
  - name: single_name_cap
    metric: single_name_weight
    value: 0.10
    unit: decimal
"""


def _risk_extra() -> bool:
    try:
        return importlib.util.find_spec("quantplex.risk.policy") is not None and all(
            importlib.util.find_spec(name) is not None for name in ("yaml", "jsonschema", "pandas")
        )
    except (ImportError, ValueError):
        return False


def naive_results() -> dict[str, object]:
    """Return default PyYAML readings and the strict-loader outcomes."""
    results: dict[str, object] = {
        "pyyaml_sci": yaml.safe_load(FOOTGUNS["sci"]),
        "pyyaml_bool": yaml.safe_load(FOOTGUNS["bool"]),
        "pyyaml_sexagesimal": yaml.safe_load(FOOTGUNS["sexagesimal"]),
        "pyyaml_percent": yaml.safe_load(FOOTGUNS["percent"]),
        "pyyaml_duplicate": yaml.safe_load(FOOTGUNS["duplicate"]),
        "risk_extra": _risk_extra(),
    }
    if not results["risk_extra"]:
        return results
    from quantplex.risk.policy import PolicyError, load_policy_yaml

    rejected: dict[str, str] = {}
    samples = {
        "sci": TEXTBOOK.replace("value: 0.10", "value: 1e-2"),
        "bool": TEXTBOOK.replace("value: 0.10", "value: NO"),
        "sexagesimal": TEXTBOOK.replace("value: 0.10", "value: 1:30"),
        "percent": TEXTBOOK.replace("value: 0.10", "value: 5%"),
        "duplicate": TEXTBOOK.replace(
            "policy_version: textbook\n", "policy_version: textbook\npolicy_version: other\n"
        ),
    }
    for name, text in samples.items():
        try:
            load_policy_yaml(text)
        except PolicyError as exc:
            rejected[name] = str(exc)
        else:
            rejected[name] = ""
    results["strict_rejected"] = rejected
    return results


def main() -> None:
    results = naive_results()
    print(f"PyYAML safe_load('1e-2') -> {results['pyyaml_sci']!r}")
    print(f"PyYAML safe_load('NO') -> {results['pyyaml_bool']!r}")
    print(f"PyYAML safe_load('1:30') -> {results['pyyaml_sexagesimal']!r}")
    print(f"PyYAML safe_load('5%') -> {results['pyyaml_percent']!r}")
    print(f"PyYAML duplicate keys -> {results['pyyaml_duplicate']!r}")
    rejected = results.get("strict_rejected")
    if isinstance(rejected, dict):
        for name, message in rejected.items():
            print(f"strict loader rejects {name}: {message}")


if __name__ == "__main__":
    main()
