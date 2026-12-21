"""Core install stays dependency-free, and the risk extras name their packages."""

from __future__ import annotations

import importlib.metadata
import subprocess
import sys
import tarfile
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _project() -> dict:
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]


def _names(specs: list[str]) -> set[str]:
    names: set[str] = set()
    for spec in specs:
        name = spec.split("[", 1)[0].strip()
        for separator in (">", "<", "=", "!", "~", " "):
            name = name.split(separator, 1)[0]
        names.add(name.lower().replace("_", "-"))
    return names


def test_version_and_core_dependencies() -> None:
    project = _project()
    assert project["version"] == "0.0.2"
    assert project["dependencies"] == []
    assert project["requires-python"] == ">=3.11"


def test_py_typed_marker_is_in_the_package() -> None:
    assert (ROOT / "src" / "quantplex" / "py.typed").is_file()


def test_docs_extra_does_not_pin_numpy_or_pandas() -> None:
    specs = _project()["optional-dependencies"]["docs"]
    assert not any("==" in spec for spec in specs)
    assert "numpy" in _names(specs)
    assert "pandas" in _names(specs)


def test_risk_extras_name_their_packages() -> None:
    extras = _project()["optional-dependencies"]
    assert _names(extras["risk"]) == {
        "numpy",
        "pandas",
        "scipy",
        "pyyaml",
        "jsonschema",
        "arch",
        "statsmodels",
    }
    assert _names(extras["risk-dev"]) == {
        "pytest",
        "pytest-cov",
        "ruff",
        "mypy",
        "pyright",
        "pandas-stubs",
        "types-pyyaml",
    }
    assert _names(extras["risk-xcheck"]) == {"quantlib", "vollib"}
    assert any(spec.startswith("pandas>=") and "2.2.2" in spec for spec in extras["risk"])
    assert any(spec.startswith("arch>=") for spec in extras["risk"])


def test_installed_core_requires_nothing() -> None:
    requires = importlib.metadata.requires("quantplex") or []
    core = [item for item in requires if "extra ==" not in item]
    assert core == []


def test_policy_schema_json_is_in_the_wheel_and_sdist(tmp_path: Path) -> None:
    wheel_dir = tmp_path / "wheel"
    sdist_dir = tmp_path / "sdist"
    wheel_dir.mkdir()
    sdist_dir.mkdir()
    wheel = subprocess.run(
        [sys.executable, "-m", "pip", "wheel", "--no-deps", "-w", str(wheel_dir), str(ROOT)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert wheel.returncode == 0, wheel.stderr
    wheels = list(wheel_dir.glob("quantplex-*.whl"))
    assert wheels, wheel.stdout
    with zipfile.ZipFile(wheels[0]) as archive:
        assert "quantplex/risk/resources/policy.schema.json" in archive.namelist()

    _ensure_hatchling()
    sdist = subprocess.run(
        [
            sys.executable,
            "-c",
            f"from hatchling.build import build_sdist; print(build_sdist({str(sdist_dir)!r}))",
        ],
        check=False,
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    assert sdist.returncode == 0, sdist.stderr
    archives = list(sdist_dir.glob("quantplex-*.tar.gz"))
    assert archives, sdist.stdout
    with tarfile.open(archives[0], "r:gz") as archive:
        names = archive.getnames()
    assert any(name.endswith("quantplex/risk/resources/policy.schema.json") for name in names)


def _ensure_hatchling() -> None:
    try:
        import hatchling  # noqa: F401
    except ImportError:
        installed = subprocess.run(
            [sys.executable, "-m", "pip", "install", "hatchling"],
            check=False,
            capture_output=True,
            text=True,
        )
        assert installed.returncode == 0, installed.stderr
