"""The version switcher lists dev, latest, and released versions."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import quantplex as qpx

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / ".github" / "scripts" / "publish_gh_pages.py"
SWITCHER = ROOT / "docs" / "_static" / "switcher.json"


def _load_publisher():
    spec = importlib.util.spec_from_file_location("publish_gh_pages", SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_package_version_is_the_placeholder() -> None:
    assert qpx.__version__ == "0.0.1"


def test_repo_switcher_lists_dev_latest_and_release() -> None:
    entries = json.loads(SWITCHER.read_text(encoding="utf-8"))
    versions = [entry["version"] for entry in entries]
    assert "dev" in versions
    assert "latest" in versions
    assert "0.0.1" in versions
    assert all({"name", "version", "url"} <= set(entry) for entry in entries)
    preferred = [entry for entry in entries if entry.get("preferred")]
    assert len(preferred) == 1
    assert preferred[0]["version"] == "latest"


def test_regenerated_switcher_keeps_dev_latest_and_versions(tmp_path: Path) -> None:
    publisher = _load_publisher()
    (tmp_path / "dev").mkdir()
    (tmp_path / "latest").mkdir()
    (tmp_path / "0.0.1").mkdir()
    (tmp_path / "0.2.0").mkdir()
    (tmp_path / "0.1.0").mkdir()
    (tmp_path / "_static").mkdir()
    entries = publisher.switcher_entries(tmp_path)
    assert [entry["version"] for entry in entries] == [
        "dev",
        "latest",
        "0.2.0",
        "0.1.0",
        "0.0.1",
    ]
    assert entries[1]["preferred"] is True
    assert entries[1]["url"] == "https://docs.quantplex.org/latest/"
    assert entries[-1]["url"] == "https://docs.quantplex.org/0.0.1/"
    publisher.write_root_files(tmp_path)
    assert (tmp_path / "CNAME").read_text(encoding="utf-8") == "docs.quantplex.org\n"
    assert (tmp_path / ".nojekyll").is_file()
    assert "latest/" in (tmp_path / "index.html").read_text(encoding="utf-8")
    written = json.loads((tmp_path / "switcher.json").read_text(encoding="utf-8"))
    assert [entry["version"] for entry in written] == [
        "dev",
        "latest",
        "0.2.0",
        "0.1.0",
        "0.0.1",
    ]
