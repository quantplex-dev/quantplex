"""YAML policy schema, strict loading, checksums, and diffs."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest

from policy_fixtures import TEXTBOOK_POLICY, TEXTBOOK_POLICY_REORDERED, TEXTBOOK_POLICY_TIGHTER_CAP
from quantplex.risk._optional import risk_extra_installed
from schema_fixtures import PARAMETERS, TIMESTAMP, positions_frame

ROOT = Path(__file__).resolve().parents[1]
SCHEMA_PATH = ROOT / "src" / "quantplex" / "risk" / "resources" / "policy.schema.json"

pytestmark = pytest.mark.skipif(
    not risk_extra_installed(),
    reason="quantplex[risk] is not installed",
)


def _policy():
    import quantplex.risk.policy as policy

    return policy


def _schema():
    import quantplex.risk.schema as schema

    return schema


def test_packaged_schema_is_the_json_schema_source_of_truth() -> None:
    schema = _schema()
    loaded = schema.load_policy_schema()
    on_disk = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    assert loaded == on_disk
    assert loaded["$schema"].endswith("draft/2020-12/schema")
    assert SCHEMA_PATH.is_file()


def test_valid_policy_round_trips_and_checksum_ignores_layout() -> None:
    policy = _policy()
    loaded = policy.load_policy_yaml(TEXTBOOK_POLICY)
    assert loaded.schema_version == 1
    assert loaded.policy_version == "2026-01-15"
    assert loaded.effective_date == date(2026, 1, 15)
    assert [limit.name for limit in loaded.limits] == [
        "drawdown_soft",
        "drawdown_hard",
        "single_name_cap",
    ]
    assert loaded.limits[0].tier == 1
    assert loaded.limits[2].metric == "single_name_weight"
    dumped = policy.dump_policy(loaded)
    again = policy.load_policy_yaml(dumped)
    assert again.checksum == loaded.checksum
    assert again.to_mapping() == loaded.to_mapping()
    reordered = policy.load_policy_yaml(TEXTBOOK_POLICY_REORDERED)
    assert reordered.checksum == loaded.checksum
    assert policy.policy_checksum(loaded) == loaded.checksum


def test_run_record_stores_and_verifies_the_policy_checksum() -> None:
    policy = _policy()
    schema = _schema()
    loaded = policy.load_policy_yaml(TEXTBOOK_POLICY)
    record = schema.RunRecord.build(
        positions_frame(),
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
        policy_checksum=loaded.checksum,
    )
    assert record.policy_checksum == loaded.checksum
    assert record.input_hashes["policy"] == loaded.checksum
    schema.verify_policy_checksum(record, loaded.checksum)
    other = policy.load_policy_yaml(TEXTBOOK_POLICY_TIGHTER_CAP)
    with pytest.raises(schema.ProvenanceError, match="policy checksum"):
        schema.verify_policy_checksum(record, other.checksum)


def test_diff_policies_is_deterministic() -> None:
    policy = _policy()
    left = policy.load_policy_yaml(TEXTBOOK_POLICY)
    right = policy.load_policy_yaml(TEXTBOOK_POLICY_TIGHTER_CAP)
    first = policy.diff_policies(left, right)
    second = policy.diff_policies(left, right)
    assert first == second
    paths = [change.path for change in first]
    assert paths == sorted(paths)
    changed = {change.path: change for change in first}
    assert changed["policy_version"].kind == "changed"
    assert changed["effective_date"].after == "2026-02-01"
    assert changed["limits[2].value"].before == 0.1
    assert changed["limits[2].value"].after == 0.08
    assert policy.diff_policies(left, left) == ()


@pytest.mark.parametrize(
    ("snippet", "needle"),
    [
        ("value: 1e-2", "1e-2"),
        ("value: 5%", "5%"),
        ("value: NO", "NO"),
        ("value: off", "off"),
        ("value: yes", "yes"),
        ("value: on", "on"),
        ("value: y", "'y'"),
        ("value: n", "'n'"),
        ("value: 1:30", "1:30"),
    ],
)
def test_yaml_11_footguns_fail_with_line_numbers(snippet: str, needle: str) -> None:
    policy = _policy()
    text = (
        "schema_version: 1\n"
        "policy_version: textbook\n"
        "effective_date: 2026-01-15\n"
        "limits:\n"
        "  - name: single_name_cap\n"
        "    metric: single_name_weight\n"
        f"    {snippet}\n"
        "    unit: decimal\n"
    )
    with pytest.raises(policy.PolicyError) as caught:
        policy.load_policy_yaml(text)
    error = caught.value
    assert error.line == 7
    assert needle in str(error)
    assert "line 7" in str(error)


def test_duplicate_keys_are_rejected_with_line_numbers() -> None:
    policy = _policy()
    text = (
        "schema_version: 1\n"
        "policy_version: textbook\n"
        "policy_version: other\n"
        "effective_date: 2026-01-15\n"
        "limits:\n"
        "  - name: single_name_cap\n"
        "    metric: single_name_weight\n"
        "    value: 0.10\n"
        "    unit: decimal\n"
    )
    with pytest.raises(policy.PolicyError, match="duplicate key") as caught:
        policy.load_policy_yaml(text)
    assert caught.value.line == 3
    assert "line 3" in str(caught.value)


def test_schema_violations_report_line_and_path() -> None:
    policy = _policy()
    missing_unit = (
        "schema_version: 1\n"
        "policy_version: textbook\n"
        "effective_date: 2026-01-15\n"
        "limits:\n"
        "  - name: single_name_cap\n"
        "    metric: single_name_weight\n"
        "    value: 0.10\n"
    )
    with pytest.raises(policy.PolicyError) as caught:
        policy.load_policy_yaml(missing_unit)
    error = caught.value
    assert error.line == 5
    assert "limits[0]" in (error.path or "")
    assert "line 5" in str(error)

    bad_unit = missing_unit + "    unit: ratio\n"
    with pytest.raises(policy.PolicyError) as caught_unit:
        policy.load_policy_yaml(bad_unit)
    assert caught_unit.value.line == 8
    assert caught_unit.value.path == "limits[0].unit"
    assert "line 8" in str(caught_unit.value)


def test_pyyaml_default_loader_still_exhibits_the_blocked_footguns() -> None:
    yaml = pytest.importorskip("yaml")
    assert yaml.safe_load("1e-2") == "1e-2"
    assert yaml.safe_load("NO") is False
    assert yaml.safe_load("1:30") == 90
    assert yaml.safe_load("a: 1\na: 2\n") == {"a": 2}


def test_quoted_footgun_spellings_stay_strings_and_fail_numeric_schema() -> None:
    policy = _policy()
    text = (
        "schema_version: 1\n"
        "policy_version: textbook\n"
        "effective_date: 2026-01-15\n"
        "limits:\n"
        "  - name: single_name_cap\n"
        "    metric: single_name_weight\n"
        '    value: "1e-2"\n'
        "    unit: decimal\n"
    )
    with pytest.raises(policy.PolicyError) as caught:
        policy.load_policy_yaml(text)
    assert caught.value.line == 7
    assert caught.value.path == "limits[0].value"


def test_plain_scientific_notation_with_a_decimal_point_is_accepted() -> None:
    policy = _policy()
    text = TEXTBOOK_POLICY.replace("value: 0.05", "value: 5.0e-2")
    loaded = policy.load_policy_yaml(text)
    assert loaded.limits[0].value == pytest.approx(0.05)


def test_policy_public_names_stay_read_only() -> None:
    policy = _policy()
    blocked = ("optimize", "rebalance", "allocate", "build_portfolio", "target_weight")
    for name in policy.__all__:
        lowered = name.lower()
        assert not any(token in lowered for token in blocked), name
        assert lowered not in {"order", "orders"}
