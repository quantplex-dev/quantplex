"""Publish Sphinx HTML onto the gh-pages branch.

Invoked only by .github/workflows/docs.yml. A pull request never reaches
this script. It does not upload a Pages artifact and it does not call the
Pages deploy action.

On ``release`` it builds ``gh-pages/<version>/`` and, when that version is
the newest one present, replaces ``gh-pages/latest/``. On
``workflow_dispatch`` it builds ``main`` into ``gh-pages/dev/``. Both paths
rewrite ``switcher.json``, ``CNAME``, and ``.nojekyll`` at the branch root.
"""

from __future__ import annotations

import base64
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

CNAME_HOST = "docs.quantplex.org"
SITE = f"https://{CNAME_HOST}"
VERSION_RE = re.compile(r"\d+\.\d+\.\d+(?:(?:a|b|rc)\d+)?\Z")


def version_key(value: str) -> tuple[int, int, int, int, int]:
    match = VERSION_RE.fullmatch(value)
    if match is None:
        raise ValueError(f"not a version directory name: {value}")
    numbers = re.fullmatch(
        r"(\d+)\.(\d+)\.(\d+)(?:(a|b|rc)(\d+))?",
        value,
    )
    if numbers is None:
        raise ValueError(value)
    major, minor, patch, pre, pre_n = numbers.groups()
    pre_rank = {None: 3, "rc": 2, "b": 1, "a": 0}[pre]
    return (int(major), int(minor), int(patch), pre_rank, int(pre_n or 0))


def release_directories(pages: Path) -> list[str]:
    names = [
        path.name for path in pages.iterdir() if path.is_dir() and VERSION_RE.fullmatch(path.name)
    ]
    return sorted(names, key=version_key, reverse=True)


def switcher_entries(pages: Path) -> list[dict[str, object]]:
    """dev, latest, then each deployed release, newest first."""
    entries: list[dict[str, object]] = [
        {"name": "dev", "version": "dev", "url": f"{SITE}/dev/"},
        {
            "name": "latest",
            "version": "latest",
            "url": f"{SITE}/latest/",
            "preferred": True,
        },
    ]
    for version in release_directories(pages):
        entries.append(
            {
                "name": version,
                "version": version,
                "url": f"{SITE}/{version}/",
            }
        )
    return entries


def root_index_html(pages: Path) -> str:
    target = "latest/" if (pages / "latest").is_dir() else "dev/"
    return (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n'
        "<head>\n"
        '  <meta charset="utf-8">\n'
        "  <title>QuantPlex documentation</title>\n"
        f'  <meta http-equiv="refresh" content="0; url={target}">\n'
        f'  <link rel="canonical" href="{SITE}/{target}">\n'
        "</head>\n"
        "<body>\n"
        f'  <p><a href="{target}">QuantPlex documentation</a></p>\n'
        "</body>\n"
        "</html>\n"
    )


def write_root_files(pages: Path) -> None:
    (pages / "CNAME").write_text(CNAME_HOST + "\n", encoding="utf-8")
    (pages / ".nojekyll").write_text("", encoding="utf-8")
    (pages / "switcher.json").write_text(
        json.dumps(switcher_entries(pages), indent=2) + "\n",
        encoding="utf-8",
    )
    (pages / "index.html").write_text(root_index_html(pages), encoding="utf-8")


def basic_authorization_header(token: str) -> str:
    """HTTP header value for git, matching actions/checkout.

    GitHub's git HTTPS endpoint accepts Basic auth with username
    ``x-access-token`` and the token as the password. A Bearer header is
    not accepted, and git then prompts for a username.
    """
    encoded = base64.b64encode(f"x-access-token:{token}".encode()).decode("ascii")
    return f"AUTHORIZATION: basic {encoded}"


def redact_secrets(text: str, token: str) -> str:
    """Remove the token and the Authorization header from text we might print."""
    if not text:
        return ""
    header = basic_authorization_header(token)
    encoded = header.removeprefix("AUTHORIZATION: basic ")
    return (
        text.replace(header, "AUTHORIZATION: basic ***")
        .replace(encoded, "***")
        .replace(token, "***")
    )


def git_argv(args: list[str], token: str) -> list[str]:
    """git invocation with the Basic extraheader. The token is not in the URL."""
    return ["git", "-c", f"http.extraheader={basic_authorization_header(token)}", *args]


def classify_ls_remote(returncode: int) -> str:
    """Interpret ``git ls-remote --exit-code``.

    Exit 0 means the branch exists. Exit 2 means it does not. Any other
    status, including 128, is an error and must not be treated as "missing".
    """
    if returncode == 0:
        return "present"
    if returncode == 2:
        return "missing"
    return "error"


def _git(args: list[str], *, cwd: Path, token: str) -> subprocess.CompletedProcess[str]:
    completed = subprocess.run(git_argv(args, token), cwd=cwd, text=True, capture_output=True)
    if completed.returncode != 0:
        sys.stderr.write(redact_secrets(completed.stderr, token))
        sys.stderr.write(redact_secrets(completed.stdout, token))
        raise SystemExit(f"git failed with status {completed.returncode}")
    return completed


def _checkout_pages(dest: Path, repo: str, token: str) -> None:
    if dest.exists():
        shutil.rmtree(dest)
    probe = subprocess.run(
        git_argv(
            [
                "ls-remote",
                "--exit-code",
                "--heads",
                f"https://github.com/{repo}.git",
                "gh-pages",
            ],
            token,
        ),
        text=True,
        capture_output=True,
    )
    state = classify_ls_remote(probe.returncode)
    if state == "error":
        sys.stderr.write(redact_secrets(probe.stderr, token))
        sys.stderr.write(redact_secrets(probe.stdout, token))
        raise SystemExit(f"could not inspect gh-pages ({probe.returncode})")
    if state == "present":
        _git(
            [
                "clone",
                "--branch",
                "gh-pages",
                "--single-branch",
                "--depth",
                "1",
                f"https://github.com/{repo}.git",
                str(dest),
            ],
            cwd=dest.parent,
            token=token,
        )
        return
    dest.mkdir(parents=True)
    _git(["init", "-b", "gh-pages"], cwd=dest, token=token)
    _git(
        ["remote", "add", "origin", f"https://github.com/{repo}.git"],
        cwd=dest,
        token=token,
    )


def _build_html(version: str, destination: Path) -> None:
    if destination.exists():
        shutil.rmtree(destination)
    destination.mkdir(parents=True)
    doctrees = Path(tempfile.mkdtemp(prefix="quantplex-doctrees-"))
    env = os.environ.copy()
    env["DOCS_VERSION"] = version
    subprocess.check_call(
        ["sphinx-build", "-W", "-d", str(doctrees), "docs", str(destination)],
        env=env,
    )
    shutil.rmtree(doctrees, ignore_errors=True)


def _replace_tree(source: Path, destination: Path) -> None:
    if destination.exists():
        shutil.rmtree(destination)
    shutil.copytree(
        source,
        destination,
        ignore=shutil.ignore_patterns(".doctrees"),
    )


def _commit_and_push(pages: Path, token: str, message: str) -> None:
    _git(["add", "-A"], cwd=pages, token=token)
    status = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=pages,
        text=True,
        capture_output=True,
        check=True,
    )
    if not status.stdout.strip():
        print("gh-pages already matches this build")
        return
    _git(
        [
            "-c",
            "user.name=github-actions[bot]",
            "-c",
            "user.email=41898282+github-actions[bot]@users.noreply.github.com",
            "commit",
            "-m",
            message,
        ],
        cwd=pages,
        token=token,
    )
    _git(["push", "origin", "HEAD:gh-pages"], cwd=pages, token=token)


def _release_version(tag: str) -> str:
    version = tag[1:] if tag.startswith("v") else tag
    if VERSION_RE.fullmatch(version) is None:
        raise SystemExit(f"refusing to publish docs for unrecognized tag {tag!r}")
    return version


def main() -> None:
    event = os.environ.get("EVENT_NAME", "")
    if event not in {"release", "workflow_dispatch"}:
        raise SystemExit("publish_gh_pages.py only runs from the docs deploy job")
    repo = os.environ.get("GITHUB_REPOSITORY", "")
    token = os.environ.get("GITHUB_TOKEN", "")
    if not repo or not token:
        raise SystemExit("GITHUB_REPOSITORY and GITHUB_TOKEN are required")

    pages = Path(tempfile.mkdtemp(prefix="quantplex-gh-pages-"))
    _checkout_pages(pages, repo, token)
    html_root = Path(tempfile.mkdtemp(prefix="quantplex-html-"))

    if event == "workflow_dispatch":
        dev = html_root / "dev"
        _build_html("dev", dev)
        _replace_tree(dev, pages / "dev")
        message = "docs: publish dev"
    else:
        version = _release_version(os.environ.get("RELEASE_TAG", ""))
        built = html_root / version
        _build_html(version, built)
        _replace_tree(built, pages / version)
        newest = release_directories(pages)[0]
        if newest == version:
            latest = html_root / "latest"
            _build_html("latest", latest)
            _replace_tree(latest, pages / "latest")
        else:
            print(f"{version} is not the newest release ({newest}); latest/ left unchanged")
        message = f"docs: publish {version}"

    write_root_files(pages)
    _commit_and_push(pages, token, message)


if __name__ == "__main__":
    main()
