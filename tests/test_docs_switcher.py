"""The version switcher lists dev, latest, and released versions."""

from __future__ import annotations

import base64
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
    assert qpx.__version__ == "0.0.2"


def test_git_auth_header_is_basic_x_access_token() -> None:
    publisher = _load_publisher()
    token = "ghs_example"
    header = publisher.basic_authorization_header(token)
    encoded = base64.b64encode(b"x-access-token:" + token.encode()).decode("ascii")
    assert header == f"AUTHORIZATION: basic {encoded}"
    assert "bearer" not in header.lower()
    assert token not in header
    argv = publisher.git_argv(
        ["ls-remote", "--exit-code", "https://github.com/example/quantplex.git"], token
    )
    assert argv[0] == "git"
    assert argv[1] == "-c"
    assert argv[2] == f"http.extraheader={header}"
    assert token not in " ".join(argv[3:])
    leaked = f"auth failed {header} token {token}"
    cleaned = publisher.redact_secrets(leaked, token)
    assert token not in cleaned
    assert header not in cleaned
    assert "bearer" not in " ".join(argv).lower()


def test_ls_remote_exit_2_is_missing_and_128_is_an_error() -> None:
    publisher = _load_publisher()
    assert publisher.classify_ls_remote(0) == "present"
    assert publisher.classify_ls_remote(2) == "missing"
    assert publisher.classify_ls_remote(128) == "error"
    assert publisher.classify_ls_remote(1) == "error"


def test_repo_switcher_lists_dev_latest_and_release() -> None:
    entries = json.loads(SWITCHER.read_text(encoding="utf-8"))
    versions = [entry["version"] for entry in entries]
    assert "dev" in versions
    assert "latest" in versions
    assert "0.0.2" in versions
    assert "0.0.1" in versions
    assert versions.index("0.0.2") < versions.index("0.0.1")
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
