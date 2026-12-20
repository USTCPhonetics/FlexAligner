"""Read-only inventory of pinned Hub snapshots. No network or inference imports."""

from __future__ import annotations

import hashlib
import json
import stat
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import model_download as md
from .errors import ModelValidationError


def snapshot_dir(cache: Path) -> Path:
    return (
        cache.expanduser()
        / ("models--" + md.DEFAULT_MODEL_REPO.replace("/", "--"))
        / "snapshots"
        / md.DEFAULT_MODEL_REVISION
    )


def catalog_files(code: str) -> dict[str, tuple[int, str]]:
    path = Path(__file__).with_name("assets") / md.MODEL_MANIFEST
    try:
        raw = path.read_bytes()
    except OSError as error:
        raise ModelValidationError(
            "Packaged model catalog is unavailable. Reinstall FlexAligner."
        ) from error
    if hashlib.sha256(raw).hexdigest() != md.MODEL_MANIFEST_SHA256:
        raise ModelValidationError("Packaged model catalog checksum mismatch")
    files = {
        f["path"]: (f["size"], f["sha256"])
        for f in json.loads(raw)["files"]
        if f["path"].startswith(code + "/")
    }
    if set(files) != set(md._allow_patterns(code)) - {md.MODEL_MANIFEST}:
        raise ModelValidationError("Packaged catalog does not match the pinned language files")
    return files


@dataclass
class Inventory:
    code: str
    expected: dict[str, tuple[int, str]]
    status: str = "not_installed"
    missing: list[str] = field(default_factory=list)
    invalid: list[str] = field(default_factory=list)
    present: int = 0
    dictionary_present: bool = False

    def row(self, cache: Path) -> dict[str, Any]:
        command = None
        if self.status == "not_installed" or self.repairable:
            command = [
                "flexaligner",
                "models",
                "fetch",
                "--language",
                self.code,
                "--model-cache-dir",
                str(cache),
            ]
            if self.repairable:
                command.append("--repair")
        return dict(
            language=self.code,
            status=self.status,
            present_files=self.present,
            expected_files=len(self.expected),
            size_bytes=sum(v[0] for v in self.expected.values()),
            dictionary_included=f"{self.code}/word.dict" in self.expected,
            dictionary_present=self.dictionary_present,
            missing_files=self.missing,
            invalid_files=self.invalid,
            next_command=command,
        )

    @property
    def repairable(self) -> bool:
        return (
            self.status in {"invalid", "incomplete"}
            and bool(self.missing or self.invalid)
            and set(self.missing + self.invalid) <= self.expected.keys()
        )


def _mode(path: Path) -> int:
    try:
        return path.stat().st_mode
    except FileNotFoundError:
        return 0


def inspect_model(cache: Path, code: str, *, verify: bool = False) -> Inventory:
    result = Inventory(code, catalog_files(code))
    root = snapshot_dir(cache)
    folder = root / code
    manifest = root / md.MODEL_MANIFEST
    try:
        if not _mode(root):
            return result
        if not stat.S_ISREG(_mode(manifest)) or md._sha256(manifest) != md.MODEL_MANIFEST_SHA256:
            if not _mode(manifest):
                result.missing.append(md.MODEL_MANIFEST)
                result.status = "incomplete"
            else:
                result.invalid.append(md.MODEL_MANIFEST)
                result.status = "invalid"
            return result
        if not _mode(folder) and not folder.is_symlink():
            return result
        if not stat.S_ISDIR(_mode(folder)) or folder.is_symlink():
            result.invalid.append(code)
        else:
            for item in folder.iterdir():
                if item.name in {"chunker", "aligner"} and item.is_dir() and not item.is_symlink():
                    for child in item.iterdir():
                        name = child.relative_to(root).as_posix()
                        if name not in result.expected:
                            result.invalid.append(name)
                elif item.relative_to(root).as_posix() not in result.expected:
                    result.invalid.append(item.relative_to(root).as_posix())
            for name, (size, digest) in result.expected.items():
                target = root / name
                mode = _mode(target)
                if not mode:
                    result.missing.append(name)
                elif not stat.S_ISREG(mode) or target.stat().st_size != size:
                    result.invalid.append(name)
                else:
                    result.present += 1
                    if verify and md._sha256(target) != digest:
                        result.invalid.append(name)
                    elif name == f"{code}/word.dict":
                        result.dictionary_present = True
        result.status = (
            "invalid"
            if result.invalid
            else "incomplete"
            if result.missing
            else "verified"
            if verify
            else "installed"
        )
    except OSError:
        result.status = "unreadable"
    return result


def list_models(cache: Path, *, verify: bool, as_json: bool) -> int:
    import os
    import shlex
    import sys
    from subprocess import list2cmdline

    def display(text: str) -> str:
        # Keep Unicode on consoles and avoid encoding failures on redirected output.
        encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
        return text.encode(encoding, errors="backslashreplace").decode(encoding)

    rows = [inspect_model(cache, lang, verify=verify).row(cache) for lang in ("en", "zh")]
    if as_json:
        print(
            json.dumps(
                dict(
                    schema_version=1,
                    repo_id=md.DEFAULT_MODEL_REPO,
                    model_release=md.DEFAULT_MODEL_RELEASE,
                    revision=md.DEFAULT_MODEL_REVISION,
                    cache_dir=str(cache),
                    check="full" if verify else "quick",
                    models=rows,
                ),
                # PowerShell can pipe JSON through a legacy Windows code page.
                ensure_ascii=True,
            )
        )
    else:
        print(f"FlexAligner Models   {md.DEFAULT_MODEL_REPO}@{md.DEFAULT_MODEL_RELEASE}")
        print(f"Revision: {md.DEFAULT_MODEL_REVISION}\nCache: {display(str(cache))}\n")
        print("Language    ID   Status           Files    Size       Dictionary")
        for r in rows:
            name = "English" if r["language"] == "en" else "Mandarin"
            status = r["status"].replace("_", " ").capitalize()
            count = f"{r['present_files']}/{r['expected_files']}"
            dictionary = "Included" if r["dictionary_included"] else "User required"
            print(
                f"{name:<12}{r['language']:<5}{status:<17}{count:<9}{r['size_bytes'] / 2**30:.2f} GiB   {dictionary}"
            )
        for r in rows:
            lang = r["language"]
            for key in ("missing_files", "invalid_files"):
                if r[key]:
                    print(f"{lang} {key}: {', '.join(r[key])}")
            if command := r["next_command"]:
                print(display(list2cmdline(command) if os.name == "nt" else shlex.join(command)))
            elif r["status"] in {"unreadable", "invalid", "incomplete"}:
                print(
                    f"{lang}: Check cache permissions and the shared manifest or use another --model-cache-dir."
                )
        if not verify:
            print("Quick check only. Run flexaligner models list --verify for SHA-256 checks.")
    return (
        3
        if any(
            r["status"] == "unreadable" or (verify and r["status"] in {"invalid", "incomplete"})
            for r in rows
        )
        else 0
    )
