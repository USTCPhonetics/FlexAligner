import hashlib
import json
from pathlib import Path

import pytest
from tests.e2e import frozen_metadata as fm


def test_platform_policy(monkeypatch, tmp_path):
    original = Path(__file__).resolve().parents[1] / "fixtures/e2e/linux/new.chunker.json"
    expected = hashlib.sha256(original.read_bytes()).hexdigest()
    path = tmp_path / "test.json"

    def write(**changes):
        data = json.loads(original.read_bytes())
        data["words"][0].update(changes)
        path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
            newline="\n",
        )

    score = json.loads(original.read_bytes())["words"][0]["value"]
    write(value=score + 0.000006)
    monkeypatch.setattr(fm.platform, "system", lambda: "Linux")
    monkeypatch.setattr(fm.platform, "machine", lambda: "x86_64")
    with pytest.raises(AssertionError):
        fm.check_metadata(path, "new", expected)
    for system in ("Darwin", "Windows"):
        monkeypatch.setattr(fm.platform, "system", lambda system=system: system)
        write(value=score + 0.000006)
        fm.check_metadata(path, "new", expected)
        with pytest.raises(AssertionError):
            fm.check_metadata(path, "new", "0" * 64)
        for changes in (
            dict(value=score + 0.000011),
            dict(log_value=-1.4978),
            dict(value=float("nan")),
            dict(value=True),
            dict(value="0.22"),
            dict(word_index=False),
            dict(pronunciation_source="system"),
            dict(extra=0),
        ):
            write(**changes)
            with pytest.raises(AssertionError):
                fm.check_metadata(path, "new", expected)
