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


def test_bsd_classifier_does_not_hide_a_gpl_field(tmp_path: Path) -> None:
    checker = _load()
    verdict = checker.verdict_for(
        _distribution(
            tmp_path,
            "mixed",
            "1.0.0",
            "Classifier: License :: OSI Approved :: BSD License\nLicense: GPL-3.0-only\n",
        )
    )
    assert verdict.rejected
    assert "GPL" in verdict.detail


def test_gcc_runtime_exception_is_allowed(tmp_path: Path) -> None:
    checker = _load()
    expression = checker.verdict_for(
        _distribution(
            tmp_path,
            "gfortran",
            "1.0.0",
            "License-Expression: GPL-3.0-or-later WITH GCC-exception-3.1\n",
        )
    )
    assert expression.status == "ok"
    notice = "\n".join(
        [
            "License-Expression: BSD-3-Clause",
            "License: Copyright (c) Example.",
            " Redistribution and use in source and binary forms, with or without",
            " modification, are permitted.",
            " Name: GCC runtime library",
            " Files: numpy.libs/libgfortran*.so",
            " License: GPL-3.0-or-later WITH GCC-exception-3.1",
            " under the terms of the GNU General Public License.",
            " Name: libquadmath",
            " Files: numpy.libs/libquadmath*.so",
            " License: LGPL-2.1-or-later",
            " GNU Library General Public License.",
        ]
    )
    bundled = checker.verdict_for(_distribution(tmp_path, "numpy-like", "1.0.0", notice))
    assert bundled.status == "ok", bundled


def test_mit_expression_does_not_hide_a_gpl_file(tmp_path: Path) -> None:
    checker = _load()
    dist_info = tmp_path / "hidden_gpl-1.0.0.dist-info"
    licenses = dist_info / "licenses"
    licenses.mkdir(parents=True)
    (dist_info / "METADATA").write_text(
        "Metadata-Version: 2.4\n"
        "Name: hidden-gpl\n"
        "Version: 1.0.0\n"
        "License-Expression: MIT\n"
        "License-File: LICENSE\n",
        encoding="utf-8",
    )
    (licenses / "LICENSE").write_text(
        "GNU GENERAL PUBLIC LICENSE\nVersion 3, 29 June 2007\n",
        encoding="utf-8",
    )
    verdict = checker.verdict_for(importlib.metadata.Distribution.at(dist_info))
    assert verdict.rejected
    assert "GPL" in verdict.detail


def test_mpl_is_rejected_for_every_package(tmp_path: Path) -> None:
    checker = _load()
    pathspec = checker.verdict_for(
        _distribution(
            tmp_path,
            "pathspec",
            "1.1.1",
            "Classifier: License :: OSI Approved :: Mozilla Public License 2.0 (MPL 2.0)\n",
        )
    )
    assert pathspec.rejected
    assert "MPL" in pathspec.detail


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


def test_python_licence_mentions_the_gpl_without_granting_it(tmp_path: Path) -> None:
    checker = _load()
    dist_info = tmp_path / "psf_notice-1.0.0.dist-info"
    licenses = dist_info / "licenses"
    licenses.mkdir(parents=True)
    (dist_info / "METADATA").write_text(
        "Metadata-Version: 2.4\n"
        "Name: psf-notice\n"
        "Version: 1.0.0\n"
        "License-Expression: PSF-2.0\n"
        "License-File: LICENSE\n",
        encoding="utf-8",
    )
    (licenses / "LICENSE").write_text(
        "PYTHON SOFTWARE FOUNDATION LICENSE VERSION 2\n"
        "previously distributed under the GNU General Public License (GPL), the\n"
        "law of the Commonwealth of Virginia shall govern this License Agreement.\n",
        encoding="utf-8",
    )
    verdict = checker.verdict_for(importlib.metadata.Distribution.at(dist_info))
    assert verdict.status == "ok", verdict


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
