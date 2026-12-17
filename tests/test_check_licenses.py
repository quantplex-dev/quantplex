"""The licence audit rejects a mock GPL distribution and other copyleft licences."""

from __future__ import annotations

import importlib.metadata
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / ".github" / "scripts" / "check_licenses.py"


def _load():
    spec = importlib.util.spec_from_file_location("check_licenses", SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    # dataclasses look the module up in sys.modules while the class is created.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _distribution(directory: Path, name: str, version: str, extra_metadata: str):
    dist_info = directory / f"{name.replace('-', '_')}-{version}.dist-info"
    dist_info.mkdir()
    text = f"Metadata-Version: 2.4\nName: {name}\nVersion: {version}\n{extra_metadata.rstrip()}\n"
    (dist_info / "METADATA").write_text(text, encoding="utf-8")
    return importlib.metadata.Distribution.at(dist_info)


def test_checker_rejects_mock_gpl_distribution(tmp_path: Path) -> None:
    checker = _load()
    distribution = _distribution(
        tmp_path,
        "evil",
        "1.0.0",
        "License-Expression: GPL-3.0-only\n",
    )
    verdict = checker.verdict_for(distribution)
    assert verdict.rejected
    assert verdict.status == "reject"
    assert "GPL" in verdict.detail
    audited = checker.audit([distribution])
    assert len(audited) == 1
    assert audited[0].rejected


def test_checker_rejects_lgpl_agpl_and_mpl(tmp_path: Path) -> None:
    checker = _load()
    cases = {
        "lgpl-demo": "License-Expression: LGPL-2.1-or-later\n",
        "agpl-demo": "License-Expression: AGPL-3.0-only\n",
        "mpl-demo": "License-Expression: MPL-2.0\n",
        "classpath-demo": "License-Expression: GPL-2.0-only WITH Classpath-exception-2.0\n",
        "hypothesis": "Classifier: License :: OSI Approved :: Mozilla Public License 2.0 (MPL 2.0)\n",
    }
    for name, metadata in cases.items():
        verdict = checker.verdict_for(_distribution(tmp_path, name, "1.0.0", metadata))
        assert verdict.rejected, name


def test_checker_accepts_permissive_licences(tmp_path: Path) -> None:
    checker = _load()
    cases = {
        "mit-demo": "License-Expression: MIT\n",
        "apache-demo": "License-Expression: Apache-2.0\n",
        "bsd-demo": "License-Expression: BSD-3-Clause\n",
        "ncsa-demo": "License-Expression: NCSA\n",
        "psf-demo": "License-Expression: PSF-2.0\n",
        "numpy-demo": "License-Expression: BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0\n",
        "dual-demo": "License-Expression: Apache-2.0 OR BSD-2-Clause\n",
        "choice-demo": "License-Expression: MIT OR GPL-3.0-only\n",
        "field-demo": "License: MIT\n",
        "alias-demo": "License: 2-clause BSD\n",
    }
    for name, metadata in cases.items():
        verdict = checker.verdict_for(_distribution(tmp_path, name, "1.0.0", metadata))
        assert verdict.status == "ok", (name, verdict)


def test_and_with_mpl_is_rejected(tmp_path: Path) -> None:
    checker = _load()
    verdict = checker.verdict_for(
        _distribution(tmp_path, "both", "1.0.0", "License-Expression: MIT AND MPL-2.0\n")
    )
    assert verdict.rejected


def test_bsd_classifier_ignores_gpl_text_in_a_notice(tmp_path: Path) -> None:
    checker = _load()
    metadata = "\n".join(
        [
            "Classifier: License :: OSI Approved :: BSD License",
            "License: Copyright (c) Example. All rights reserved.",
            "        Redistribution and use in source and binary forms, with or without",
            "        modification, are permitted.",
            "        Name: GCC runtime library",
            "        License: GPL-3.0-or-later WITH GCC-exception-3.1",
            "        under the terms of the GNU General Public License.",
        ]
    )
    verdict = checker.verdict_for(_distribution(tmp_path, "scipy-like", "1.0.0", metadata))
    assert verdict.status == "ok"
    assert verdict.source == "classifier"


def test_pathspec_mpl_is_the_only_allowance(tmp_path: Path) -> None:
    checker = _load()
    allowed = checker.verdict_for(
        _distribution(
            tmp_path,
            "pathspec",
            "1.1.1",
            "Classifier: License :: OSI Approved :: Mozilla Public License 2.0 (MPL 2.0)\n",
        )
    )
    assert allowed.status == "allowance"
    assert not allowed.rejected
    gpl_named_pathspec = checker.verdict_for(
        _distribution(tmp_path, "pathspec", "9.9.9", "License-Expression: GPL-3.0-only\n")
    )
    assert gpl_named_pathspec.rejected
    other_mpl = checker.verdict_for(
        _distribution(tmp_path, "not-pathspec", "1.0.0", "License-Expression: MPL-2.0\n")
    )
    assert other_mpl.rejected


def test_missing_licence_metadata_is_rejected(tmp_path: Path) -> None:
    checker = _load()
    verdict = checker.verdict_for(_distribution(tmp_path, "mystery", "0.1.0", ""))
    assert verdict.rejected
    assert "no licence metadata" in verdict.detail


def _license_file_distribution(directory: Path, name: str, body: str):
    dist_info = directory / f"{name}-1.0.0.dist-info"
    licenses = dist_info / "licenses"
    licenses.mkdir(parents=True)
    (dist_info / "METADATA").write_text(
        f"Metadata-Version: 2.4\nName: {name}\nVersion: 1.0.0\nLicense-File: LICENSE\n",
        encoding="utf-8",
    )
    (licenses / "LICENSE").write_text(body, encoding="utf-8")
    return importlib.metadata.Distribution.at(dist_info)


def test_licence_file_with_mit_text_is_accepted(tmp_path: Path) -> None:
    checker = _load()
    verdict = checker.verdict_for(
        _license_file_distribution(
            tmp_path,
            "setuptools-like",
            "Permission is hereby granted, free of charge, to any person obtaining a copy.\n",
        )
    )
    assert verdict.status == "ok"
    assert verdict.source == "license-file"


def test_licence_file_with_gpl_text_is_rejected(tmp_path: Path) -> None:
    checker = _load()
    verdict = checker.verdict_for(
        _license_file_distribution(
            tmp_path,
            "copyleft-file",
            "GNU GENERAL PUBLIC LICENSE\nVersion 3, 29 June 2007\n",
        )
    )
    assert verdict.rejected
    assert "GPL" in verdict.detail
