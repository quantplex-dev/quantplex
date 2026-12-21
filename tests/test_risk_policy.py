"""YAML policy schema, strict loading, checksums, and diffs."""

from __future__ import annotations

import dataclasses
import json
import math
from datetime import UTC, date, datetime, timedelta, timezone
from pathlib import Path

import pytest

pytest.importorskip("pandas")

from policy_fixtures import TEXTBOOK_POLICY, TEXTBOOK_POLICY_REORDERED, TEXTBOOK_POLICY_TIGHTER_CAP
from quantplex.risk._optional import risk_extra_installed
from schema_fixtures import PARAMETERS, TIMESTAMP, positions_frame

ROOT = Path(__file__).resolve().parents[1]
SCHEMA_PATH = ROOT / "src" / "quantplex" / "risk" / "resources" / "policy.schema.json"

pytestmark = pytest.mark.skipif(
    not risk_extra_installed(),
    reason="quantplex[risk] is not installed",
)

REJECTED_TOKENS = (
    "1e-2",
    "1e3",
    "5%",
    "y",
    "N",
    "1:30",
    "yes",
    "NO",
    "on",
    "off",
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
    assert "days" in loaded["$defs"]["unit"]["enum"]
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
    loaded.verify()
    dumped = policy.dump_policy(loaded)
    again = policy.load_policy_yaml(dumped)
    assert again.checksum == loaded.checksum
    assert again.to_mapping() == loaded.to_mapping()
    reordered = policy.load_policy_yaml(TEXTBOOK_POLICY_REORDERED)
    assert reordered.checksum == loaded.checksum
    assert policy.policy_checksum(loaded) == loaded.checksum


def test_load_policy_reads_paths_and_load_policy_yaml_reads_text(tmp_path: Path) -> None:
    policy = _policy()
    path = tmp_path / "policy.yaml"
    path.write_text(TEXTBOOK_POLICY, encoding="utf-8")
    from_path = policy.load_policy(path)
    from_str = policy.load_policy(str(path))
    from_text = policy.load_policy_yaml(TEXTBOOK_POLICY)
    assert from_path.checksum == from_str.checksum == from_text.checksum
    with pytest.raises(policy.PolicyError, match="not found"):
        policy.load_policy(tmp_path / "missing.yaml")
    bad = tmp_path / "latin1.yaml"
    bad.write_bytes(b"\xff\xfe not utf-8")
    with pytest.raises(policy.PolicyError, match="UTF-8"):
        policy.load_policy(bad)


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
    schema.verify_policy_checksum(record, loaded)
    schema.verify_policy_checksum(record, loaded.checksum)
    other = policy.load_policy_yaml(TEXTBOOK_POLICY_TIGHTER_CAP)
    with pytest.raises(schema.ProvenanceError, match="policy checksum"):
        schema.verify_policy_checksum(record, other)
    plain = schema.RunRecord.build(
        positions_frame(),
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
    )
    tagged = schema.RunRecord.build(
        positions_frame(),
        timestamp=TIMESTAMP,
        parameters=PARAMETERS,
        policy_checksum=loaded.checksum,
    )
    assert plain.policy_checksum is None
    assert plain.record_hash != tagged.record_hash
    assert "policy_checksum" in tagged.to_dict()
    assert loaded.checksum in tagged.to_json()


def test_tampered_policy_and_malformed_checksums_are_rejected() -> None:
    policy = _policy()
    schema = _schema()
    loaded = policy.load_policy_yaml(TEXTBOOK_POLICY)
    with pytest.raises(policy.PolicyError, match="checksum"):
        dataclasses.replace(loaded, checksum="0" * 64)
    coerced = dataclasses.replace(loaded, limits=list(loaded.limits), checksum="")
    assert isinstance(coerced.limits, tuple)
    assert coerced.checksum == loaded.checksum
    with pytest.raises(schema.ProvenanceError, match="SHA-256"):
        schema.RunRecord.build(
            positions_frame(),
            timestamp=TIMESTAMP,
            parameters=PARAMETERS,
            policy_checksum="x",
        )
    with pytest.raises(schema.ProvenanceError, match="SHA-256"):
        schema.RunRecord.build(
            positions_frame(),
            timestamp=TIMESTAMP,
            parameters=PARAMETERS,
            policy_checksum="Z" * 64,
        )
    with pytest.raises(schema.ProvenanceError, match="conflicts"):
        schema.RunRecord.build(
            positions_frame(),
            timestamp=TIMESTAMP,
            parameters=PARAMETERS,
            input_hashes={"policy": "a" * 64},
            policy_checksum=loaded.checksum,
        )


def test_diff_policies_matches_limits_by_name() -> None:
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
    assert changed["limits[single_name_cap].value"].before == 0.1
    assert changed["limits[single_name_cap].value"].after == 0.08
    assert not isinstance(changed["limits[single_name_cap].value"].before, dict)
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

    extra = TEXTBOOK_POLICY + "note: extra\n"
    with pytest.raises(policy.PolicyError) as caught_extra:
        policy.load_policy_yaml(extra)
    assert caught_extra.value.path == "note"
    assert caught_extra.value.line is not None


def test_anchors_aliases_merge_keys_and_explicit_tags_are_rejected() -> None:
    policy = _policy()
    bomb = "a: &a [1, 1]\n" + "\n".join(
        f"{chr(98 + index)}: &{chr(98 + index)} [*{chr(97 + index)}, *{chr(97 + index)}]"
        for index in range(7)
    )
    with pytest.raises(policy.PolicyError, match="anchor|alias"):
        policy.load_policy_yaml(bomb)
    with pytest.raises(policy.PolicyError, match="anchor|alias"):
        policy.load_policy_yaml("a: &x [*x]\n")
    with pytest.raises(policy.PolicyError, match="merge"):
        policy.load_policy_yaml("copy:\n  <<: {x: 1}\n")
    for tagged in ("!!str textbook", "!!python/object:os.system {}", "!!set {a: null}", "!local x"):
        text = TEXTBOOK_POLICY.replace('policy_version: "2026-01-15"', f"policy_version: {tagged}")
        with pytest.raises(policy.PolicyError, match="tag"):
            policy.load_policy_yaml(text)


def test_nonfinite_values_are_rejected() -> None:
    policy = _policy()
    schema = _schema()
    base = {
        "schema_version": 1,
        "policy_version": "textbook",
        "effective_date": "2026-01-15",
        "limits": [
            {
                "name": "single_name_cap",
                "metric": "single_name_weight",
                "value": 0.10,
                "unit": "decimal",
            }
        ],
    }
    for bad in (math.nan, math.inf, -math.inf, 10**400):
        payload = json.loads(json.dumps(base))
        payload["limits"][0]["value"] = bad
        with pytest.raises(policy.PolicyError):
            schema.parse_policy(payload)
    for spelling in (".nan", ".inf", "+.inf", "-.inf"):
        text = TEXTBOOK_POLICY.replace("value: 0.10", f"value: {spelling}", 1)
        with pytest.raises(policy.PolicyError, match="non-finite|line"):
            policy.load_policy_yaml(text)
    huge = TEXTBOOK_POLICY.replace("value: 0.10", "value: " + ("1" * 400), 1)
    with pytest.raises(policy.PolicyError):
        policy.load_policy_yaml(huge)


def test_effective_date_normalises_to_utc_and_rejects_non_rfc3339() -> None:
    policy = _policy()
    left = policy.load_policy_yaml(
        TEXTBOOK_POLICY.replace(
            "effective_date: 2026-01-15", "effective_date: 2026-12-21T10:00:00+01:00"
        )
    )
    right = policy.load_policy_yaml(
        TEXTBOOK_POLICY.replace(
            "effective_date: 2026-01-15", "effective_date: 2026-12-21t09:00:00z"
        )
    )
    assert left.effective_date == datetime(2026, 12, 21, 9, 0, tzinfo=UTC)
    assert right.effective_date == left.effective_date
    assert left.checksum == right.checksum
    assert policy.diff_policies(left, right) == ()
    with pytest.raises(policy.PolicyError, match="RFC 3339|calendar"):
        policy.load_policy_yaml(
            TEXTBOOK_POLICY.replace("effective_date: 2026-01-15", 'effective_date: "2026-W51-1"')
        )
    with pytest.raises(policy.PolicyError, match="RFC 3339|calendar"):
        policy.load_policy_yaml(
            TEXTBOOK_POLICY.replace(
                "effective_date: 2026-01-15", 'effective_date: "20261221T000000+0000"'
            )
        )
    with pytest.raises(policy.PolicyError, match="nanosecond|RFC 3339"):
        policy.load_policy_yaml(
            TEXTBOOK_POLICY.replace(
                "effective_date: 2026-01-15",
                "effective_date: 2026-12-21T09:00:00.1234567Z",
            )
        )


def test_schema_version_labels_and_phase2_fields() -> None:
    policy = _policy()
    with pytest.raises(policy.PolicyError, match="integer|schema_version"):
        policy.load_policy_yaml(TEXTBOOK_POLICY.replace("schema_version: 1", "schema_version: 1.0"))
    with pytest.raises(policy.PolicyError, match="blank|control|pattern|does not match"):
        policy.load_policy_yaml(
            TEXTBOOK_POLICY.replace('policy_version: "2026-01-15"', 'policy_version: "   "')
        )
    with pytest.raises(policy.PolicyError, match="control|format"):
        policy.load_policy_yaml(
            TEXTBOOK_POLICY.replace("name: drawdown_soft", 'name: "drawdown\\u200bsoft"')
        )
    phase2 = TEXTBOOK_POLICY + "models:\n  note: textbook\n"
    phase2 = phase2.replace(
        "    unit: decimal\n    tier: 1\n",
        "    unit: days\n    tier: 1\n    direction: upper\n",
    )
    loaded = policy.load_policy_yaml(phase2)
    assert loaded.limits[0].unit == "days"
    assert loaded.limits[0].direction == "upper"
    assert loaded.models == {"note": "textbook"}
    baseline = policy.load_policy_yaml(TEXTBOOK_POLICY)
    assert baseline.models is None


@pytest.mark.parametrize("token", REJECTED_TOKENS)
def test_dump_policy_quotes_footgun_tokens(token: str) -> None:
    policy = _policy()
    loaded = policy.load_policy_yaml(TEXTBOOK_POLICY)
    renamed = dataclasses.replace(loaded, policy_version=token, checksum="")
    dumped = policy.dump_policy(renamed)
    again = policy.load_policy_yaml(dumped)
    assert again.policy_version == token
    assert again.checksum == renamed.checksum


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


def test_aware_offset_datetime_is_utc() -> None:
    schema = _schema()
    stamp = datetime(2026, 12, 21, 10, 0, tzinfo=timezone(timedelta(hours=1)))
    loaded = schema.parse_policy(
        {
            "schema_version": 1,
            "policy_version": "textbook",
            "effective_date": stamp,
            "limits": [
                {
                    "name": "single_name_cap",
                    "metric": "single_name_weight",
                    "value": 0.10,
                    "unit": "decimal",
                }
            ],
        }
    )
    assert loaded.effective_date == datetime(2026, 12, 21, 9, 0, tzinfo=UTC)
