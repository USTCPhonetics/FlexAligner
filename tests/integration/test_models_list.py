import json
from pathlib import Path

import pytest

from flexaligner import cli
from flexaligner import model_download as md


def test_new_windows_user(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cache = tmp_path / "语音 models"
    monkeypatch.setenv("HF_HUB_CACHE", str(cache))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    assert cli.main(["models", "list"]) == 0
    output = capsys.readouterr().out
    assert "English" in output and "Mandarin" in output and "Not installed" in output
    assert cli.main(["models", "list", "--json", "--verify"]) == 0
    items = json.loads(capsys.readouterr().out)["models"]
    assert [row["language"] for row in items] == ["en", "zh"]
    assert all(row["status"] == "not_installed" for row in items)
    assert not cache.exists()


@pytest.mark.parametrize(("first", "second"), [("en", "zh"), ("zh", "en")])
def test_second_language_missing(tmp_path: Path, first: str, second: str) -> None:
    snap = tmp_path / "models--USTCPhonetics--FlexAligner" / "snapshots" / md.DEFAULT_MODEL_REVISION
    (snap / first).mkdir(parents=True)
    (snap / md.MODEL_MANIFEST).write_bytes(
        (Path(md.__file__).parent / "assets" / md.MODEL_MANIFEST).read_bytes()
    )
    assert md.find_cached_models(language=second, cache_dir=tmp_path) is None


def test_allow_only_manifest_anchored_inventory(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from flexaligner.model_status import snapshot_dir

    snap = snapshot_dir(tmp_path)
    snap.mkdir(parents=True)
    (snap / md.MODEL_MANIFEST).write_text("{}")
    cmd = ["models", "list", "--model-cache-dir", str(tmp_path), "--json"]
    assert cli.main([*cmd, "--verify"]) == 3
    assert all(
        r["status"] == "invalid" and r["next_command"] is None
        for r in json.loads(capsys.readouterr().out)["models"]
    )
    (snap / md.MODEL_MANIFEST).write_bytes(
        (Path(md.__file__).parent / "assets" / md.MODEL_MANIFEST).read_bytes()
    )
    (snap / "en").mkdir()
    assert cli.main(cmd) == 0
    en, zh = json.loads(capsys.readouterr().out)["models"]
    assert en["status"] == "incomplete" and "--repair" in en["next_command"]
    assert zh["status"] == "not_installed"
    assert en["expected_files"] == zh["expected_files"] == 13
    assert en["dictionary_included"] and not en["dictionary_present"]


@pytest.mark.parametrize(("first", "second"), [("en", "zh"), ("zh", "en")])
def test_other_language_does_not_force_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, first: str, second: str
) -> None:
    from flexaligner import LocalModelBundle
    from flexaligner.model_status import snapshot_dir

    snap = snapshot_dir(tmp_path)
    (snap / first).mkdir(parents=True)
    (snap / md.MODEL_MANIFEST).write_bytes(
        (Path(md.__file__).parent / "assets" / md.MODEL_MANIFEST).read_bytes()
    )
    calls = []

    def download(**kwargs: object) -> LocalModelBundle:
        calls.append(kwargs)
        return LocalModelBundle(
            chunker_dir=snap / second / "chunker", aligner_dir=snap / second / "aligner"
        )

    monkeypatch.setattr(cli, "_download_models", download)
    assert (
        cli.main(
            ["models", "fetch", "--model-cache-dir", str(tmp_path), "--language", second, "--yes"]
        )
        == 0
    )
    assert len(calls) == 1 and not calls[0].get("force_download")
    assert (snap / first).is_dir()


def test_invalid_user_dictionary_fails_before_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        cli, "_resolve_or_download_models", lambda **kw: pytest.fail("download attempted")
    )
    assert (
        cli.main(
            [
                "align",
                "--language",
                "en",
                "--audio",
                "test.wav",
                "--text",
                "hello",
                "--output",
                "test.TextGrid",
                "--lexicon",
                str(tmp_path / "absent.dict"),
                "--yes",
            ]
        )
        == 3
    )


def test_model_list_legacy_pipe(tmp_path, monkeypatch):
    import io
    import sys

    cache = tmp_path / "语音 models"
    for extra in ([], ["--json"]):
        stream = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
        monkeypatch.setattr(sys, "stdout", stream)
        assert cli.main(["models", "list", "--model-cache-dir", str(cache), *extra]) == 0
        stream.flush()
        output = stream.buffer.getvalue().decode("cp1252")
        if extra:
            assert json.loads(output)["cache_dir"] == str(cache)
        else:
            assert "Mandarin" in output
