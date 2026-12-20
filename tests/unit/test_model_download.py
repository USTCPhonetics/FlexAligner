from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

import flexaligner.model_download as model_download
from flexaligner import ModelDownloadError, ModelValidationError


def _make_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, language: str = "en"
) -> Path:
    snapshot = tmp_path / "snapshot"
    entries: list[dict[str, object]] = []
    for role in ("chunker", "aligner"):
        for filename in (
            "config.json",
            "model.safetensors",
            "preprocessor_config.json",
            "special_tokens_map.json",
            "tokenizer_config.json",
            "vocab.json",
        ):
            relative = f"{language}/{role}/{filename}"
            path = snapshot / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            payload = f"{role}:{filename}".encode()
            path.write_bytes(payload)
            entries.append(
                {
                    "path": relative,
                    "size": len(payload),
                    "sha256": hashlib.sha256(payload).hexdigest(),
                }
            )
    dictionary_path: str | None = None
    if language in ("zh", "en"):
        dictionary_path = f"{language}/word.dict"
        dictionary = snapshot / dictionary_path
        dictionary.write_text(
            "日 r iz4\n" if language == "zh" else "word W ER1 D\n", encoding="utf-8"
        )
        entries.append(
            {
                "path": dictionary_path,
                "size": dictionary.stat().st_size,
                "sha256": hashlib.sha256(dictionary.read_bytes()).hexdigest(),
            }
        )
    language_manifest: dict[str, object] = {
        "chunker_path": f"{language}/chunker",
        "aligner_path": f"{language}/aligner",
    }
    if dictionary_path is not None:
        language_manifest["dictionary_path"] = dictionary_path
    manifest = {
        "schema_version": 2,
        "bundle_version": model_download.MODEL_BUNDLE_VERSION,
        "languages": {language: language_manifest},
        "files": entries,
    }
    manifest_path = snapshot / "model_manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setattr(
        model_download,
        "MODEL_MANIFEST_SHA256",
        hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
    )
    return snapshot


def test_default_cache_precedence(tmp_path: Path) -> None:
    assert (
        model_download.default_model_cache_dir(
            {"HF_HUB_CACHE": str(tmp_path / "hub"), "HF_HOME": str(tmp_path / "home")}
        )
        == tmp_path / "hub"
    )
    assert model_download.default_model_cache_dir({"HF_HOME": str(tmp_path / "home")}) == (
        tmp_path / "home" / "hub"
    )
    assert (
        model_download.default_model_cache_dir({"XDG_CACHE_HOME": str(tmp_path / "xdg")})
        == tmp_path / "xdg" / "huggingface" / "hub"
    )


def test_validate_snapshot_returns_local_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot = _make_snapshot(tmp_path, monkeypatch)
    bundle = model_download.validate_english_snapshot(snapshot)
    assert bundle.chunker_dir == snapshot / "en/chunker"
    assert bundle.aligner_dir == snapshot / "en/aligner"
    assert bundle.manifest_path == snapshot / "model_manifest.json"
    assert bundle.dictionary_path == snapshot / "en/word.dict"
    assert model_download.has_validated_system_dictionary(bundle) is True


def test_validate_snapshot_rejects_manifest_trust_root_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot = _make_snapshot(tmp_path, monkeypatch)
    monkeypatch.setattr(model_download, "MODEL_MANIFEST_SHA256", "0" * 64)
    with pytest.raises(ModelValidationError, match="trust root"):
        model_download.validate_english_snapshot(snapshot)


def test_validate_snapshot_rejects_hash_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot = _make_snapshot(tmp_path, monkeypatch)
    (snapshot / "en/chunker/config.json").write_text("changed", encoding="utf-8")
    with pytest.raises(ModelValidationError, match=r"size|SHA-256"):
        model_download.validate_english_snapshot(snapshot)


def test_validate_snapshot_rejects_extra_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot = _make_snapshot(tmp_path, monkeypatch)
    (snapshot / "en/chunker/extra.bin").write_bytes(b"unexpected")
    with pytest.raises(ModelValidationError, match="file set"):
        model_download.validate_english_snapshot(snapshot)


def test_cache_lookup_is_strictly_local_and_anonymous(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot = _make_snapshot(tmp_path, monkeypatch)
    captured: dict[str, Any] = {}

    def fake_snapshot_download(**kwargs: object) -> str:
        captured.update(kwargs)
        return str(snapshot)

    monkeypatch.setattr(model_download, "_snapshot_download", fake_snapshot_download)
    bundle = model_download.find_cached_english_models(cache_dir=tmp_path / "cache")
    assert bundle is not None
    assert captured["local_files_only"] is True
    assert captured["token"] is False
    assert captured["revision"] == model_download.DEFAULT_MODEL_REVISION
    assert captured["allow_patterns"] == list(model_download._ALLOW_PATTERNS)


def test_mandarin_cache_lookup_uses_exact_zh_subset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot = _make_snapshot(tmp_path, monkeypatch, language="zh")
    captured: dict[str, Any] = {}

    def fake_snapshot_download(**kwargs: object) -> str:
        captured.update(kwargs)
        return str(snapshot)

    monkeypatch.setattr(model_download, "_snapshot_download", fake_snapshot_download)
    bundle = model_download.find_cached_models(language="zh", cache_dir=tmp_path / "cache")
    assert bundle is not None
    assert bundle.chunker_dir == snapshot / "zh/chunker"
    assert bundle.aligner_dir == snapshot / "zh/aligner"
    assert bundle.dictionary_path == snapshot / "zh/word.dict"
    assert model_download.has_validated_system_dictionary(bundle) is True
    assert captured["allow_patterns"] == list(model_download._allow_patterns("zh"))
    assert all(
        path == "model_manifest.json" or str(path).startswith("zh/")
        for path in captured["allow_patterns"]
    )
    assert "zh/word.dict" in captured["allow_patterns"]


def test_validated_bundle_cannot_be_replaced_with_unvalidated_dictionary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot = _make_snapshot(tmp_path, monkeypatch, language="zh")
    bundle = model_download.validate_model_snapshot(snapshot, language="zh")

    with pytest.raises(TypeError, match="snapshot validation"):
        replace(bundle, dictionary_path=tmp_path / "arbitrary.dict")


def test_mandarin_snapshot_requires_manifest_dictionary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot = _make_snapshot(tmp_path, monkeypatch, language="zh")
    manifest_path = snapshot / "model_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["languages"]["zh"].pop("dictionary_path")
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setattr(
        model_download,
        "MODEL_MANIFEST_SHA256",
        hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
    )

    with pytest.raises(ModelValidationError, match="dictionary path"):
        model_download.validate_model_snapshot(snapshot, language="zh")


def test_mandarin_snapshot_rejects_dictionary_hash_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot = _make_snapshot(tmp_path, monkeypatch, language="zh")
    (snapshot / "zh/word.dict").write_text("日 r ix4\n", encoding="utf-8")

    with pytest.raises(ModelValidationError, match=r"size|SHA-256"):
        model_download.validate_model_snapshot(snapshot, language="zh")


def test_pinned_model_contract_matches_0_6_release() -> None:
    assert model_download.DEFAULT_MODEL_RELEASE == "candidate-0.6.0a1"
    assert model_download.DEFAULT_MODEL_REVISION == "f815136bd3e6390e2e6d439eb4974d596eecf61f"
    assert (
        model_download.MODEL_MANIFEST_SHA256
        == "40d653578dcfcdf5ce04709ab0a7815810ac853dbe8560aa978683f1324c966c"
    )


def test_cache_miss_returns_none(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class Missing(Exception):
        pass

    def missing(**kwargs: object) -> str:
        del kwargs
        raise Missing

    monkeypatch.setattr(model_download, "_snapshot_download", missing)
    monkeypatch.setattr(model_download, "_is_local_cache_miss", lambda error: True)
    assert model_download.find_cached_english_models(cache_dir=tmp_path) is None


def test_download_uses_one_selected_endpoint_without_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot = _make_snapshot(tmp_path, monkeypatch)
    captured: dict[str, Any] = {}

    def fake_snapshot_download(**kwargs: object) -> str:
        captured.update(kwargs)
        return str(snapshot)

    monkeypatch.setattr(model_download, "_snapshot_download", fake_snapshot_download)
    model_download.download_english_models(cache_dir=tmp_path / "cache", source="mirror")
    assert captured["endpoint"] == "https://hf-mirror.com"
    assert captured["local_files_only"] is False
    assert captured["token"] is False
    assert captured["force_download"] is False


def test_explicit_repair_forces_hub_redownload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot = _make_snapshot(tmp_path, monkeypatch)
    captured: dict[str, Any] = {}

    def fake_snapshot_download(**kwargs: object) -> str:
        captured.update(kwargs)
        return str(snapshot)

    monkeypatch.setattr(model_download, "_snapshot_download", fake_snapshot_download)
    model_download.download_english_models(
        cache_dir=tmp_path / "cache",
        source="official",
        force_download=True,
    )

    assert captured["endpoint"] == "https://huggingface.co"
    assert captured["force_download"] is True


def test_forced_repair_still_revalidates_every_snapshot_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot = _make_snapshot(tmp_path, monkeypatch)
    (snapshot / "en/aligner/model.safetensors").unlink()
    monkeypatch.setattr(model_download, "_snapshot_download", lambda **kwargs: str(snapshot))

    with pytest.raises(ModelValidationError, match="file set"):
        model_download.download_english_models(
            cache_dir=tmp_path / "cache",
            source="mirror",
            force_download=True,
        )


def test_download_wraps_network_error_without_sensitive_exception_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(**kwargs: object) -> str:
        del kwargs
        raise RuntimeError("https://token@example.invalid/private?secret=yes")

    monkeypatch.setattr(model_download, "_snapshot_download", fail)
    with pytest.raises(ModelDownloadError) as caught:
        model_download.download_english_models(cache_dir=tmp_path, source="official")
    serialized = json.dumps(caught.value.to_dict())
    assert "token@example" not in serialized
    assert caught.value.context["exception_type"] == "RuntimeError"


@pytest.mark.parametrize("language", ["en", "zh"])
@pytest.mark.parametrize("damage", ["missing", "size", "hash"])
def test_selective_repair(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    language: str,
    damage: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import huggingface_hub

    from flexaligner import cli, model_repair, model_status

    snap = _make_snapshot(tmp_path, monkeypatch, language=language)
    name = language + "/word.dict"
    target = snap / name
    original = target.read_bytes()
    expected = {
        f["path"]: (f["size"], f["sha256"])
        for f in json.loads((snap / "model_manifest.json").read_text())["files"]
    }
    monkeypatch.setattr(model_status, "snapshot_dir", lambda cache: snap)
    monkeypatch.setattr(model_status, "catalog_files", lambda code: expected)
    monkeypatch.setattr(model_repair, "snapshot_dir", lambda cache: snap)
    if damage == "missing":
        target.rename(tmp_path / "saved.dict")
    else:
        target.write_bytes(b"X" * (len(original) if damage == "hash" else 1))
    quick = model_status.inspect_model(tmp_path, language)
    assert quick.status == {"hash": "installed", "size": "invalid", "missing": "incomplete"}[damage]
    assert model_status.inspect_model(tmp_path, language, verify=True).repairable
    calls = []

    def download(**kwargs: Any) -> str:
        calls.append(kwargs)
        target.write_bytes(original)
        return str(target)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    cmd = [
        "models",
        "fetch",
        "--language",
        language,
        "--model-source",
        "official",
        "--repair",
        "--model-cache-dir",
        str(tmp_path),
    ]
    assert cli.main(cmd) == 3
    assert not calls
    assert cli.main([*cmd, "--yes"]) == 0
    assert len(calls) == 1
    assert calls[0]["filename"] == name
    assert calls[0]["force_download"] == (damage != "missing")
    assert calls[0]["token"] is False
    assert calls[0]["revision"] == model_download.DEFAULT_MODEL_REVISION
    assert calls[0]["endpoint"] == model_download.OFFICIAL_ENDPOINT
    assert json.loads(capsys.readouterr().out)["dictionary"] == str(target)
    assert cli.main([*cmd, "--yes"]) == 0
    assert len(calls) == 1


def test_repair_rejects_untrusted_manifest_and_extras(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from flexaligner import model_repair, model_status

    snap = _make_snapshot(tmp_path, monkeypatch)
    monkeypatch.setattr(model_status, "snapshot_dir", lambda cache: snap)
    monkeypatch.setattr(model_status, "catalog_files", lambda code: {})
    for change in (snap / "en/unknown", snap / "model_manifest.json"):
        change.write_text("invalid")
        with pytest.raises(ModelValidationError, match="trusted manifest"):
            model_repair.repair_models(
                tmp_path, "en", "official", lambda _: pytest.fail("unexpected confirmation")
            )
        assert change.read_text() == "invalid"


def test_repair_revalidates_download(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import huggingface_hub

    from flexaligner import model_repair, model_status

    snap = _make_snapshot(tmp_path, monkeypatch)
    monkeypatch.setattr(model_status, "snapshot_dir", lambda cache: snap)
    monkeypatch.setattr(model_repair, "snapshot_dir", lambda cache: snap)
    expected = {
        f["path"]: (f["size"], f["sha256"])
        for f in json.loads((snap / "model_manifest.json").read_text())["files"]
    }
    monkeypatch.setattr(model_status, "catalog_files", lambda code: expected)
    (snap / "en/word.dict").write_text("bad")
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda **kwargs: None)
    with pytest.raises(ModelValidationError, match="size"):
        model_repair.repair_models(tmp_path, "en", "official", lambda _: True)


def test_model_recovery_does_not_leak_private_url(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import errno

    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    for exc in (PermissionError(), OSError(errno.ENOSPC, "no space"), TimeoutError("secret-url")):
        error = model_download.download_error(
            exc, tmp_path / "模型 cache", "mirror", "zh", repair=True
        )
        assert "secret-url" not in str(error.to_dict())
        cmd = error.context["suggested_command"]
        if isinstance(exc, TimeoutError):
            assert "official" in str(cmd) and "--repair" in str(cmd) and "模型 cache" in str(cmd)
        else:
            assert cmd is None


def test_interrupted_repair_preserves_regular_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import huggingface_hub

    from flexaligner import model_repair, model_status

    snap = _make_snapshot(tmp_path, monkeypatch)
    expected = {
        f["path"]: (f["size"], f["sha256"])
        for f in json.loads((snap / "model_manifest.json").read_text())["files"]
    }
    monkeypatch.setattr(model_status, "catalog_files", lambda code: expected)
    monkeypatch.setattr(model_status, "snapshot_dir", lambda cache: snap)
    monkeypatch.setattr(model_repair, "snapshot_dir", lambda cache: snap)
    path = snap / "en/word.dict"
    path.write_text("invalid")

    def interrupt(**kwargs: Any) -> None:
        assert not path.exists()
        assert kwargs["filename"] == "en/word.dict"
        raise TimeoutError("do not echo")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", interrupt)
    with pytest.raises(ModelDownloadError) as caught:
        model_repair.repair_models(tmp_path, "en", "mirror", lambda _: True)
    assert path.read_text() == "invalid"
    assert "do not echo" not in str(caught.value.to_dict())


@pytest.mark.parametrize("kind", ["wrong-link", "dangling", "copy"])
def test_hub_repair_real_cache_layout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    """Exercise the actual Hub cache writer. Only HTTP and metadata are stubbed."""
    from huggingface_hub import file_download as hub

    from flexaligner import model_repair, model_status

    revision = "1" * 40
    monkeypatch.setattr(model_download, "DEFAULT_MODEL_REVISION", revision)
    snap = model_status.snapshot_dir(tmp_path)
    snap.parent.mkdir(parents=True)
    _make_snapshot(tmp_path, monkeypatch).rename(snap)
    expected = {
        f["path"]: (f["size"], f["sha256"])
        for f in json.loads((snap / "model_manifest.json").read_text())["files"]
    }
    monkeypatch.setattr(model_status, "catalog_files", lambda code: expected)
    target = snap / "en/word.dict"
    original = target.read_bytes()
    target.rename(tmp_path / "original")
    other = tmp_path / "other"
    if kind == "copy":
        target.write_bytes(b"X" * len(original))
    else:
        if kind == "wrong-link":
            other.write_bytes(b"X" * len(original))
        try:
            target.symlink_to(other)
        except OSError:
            pytest.skip("Symlink creation unavailable")
    hits = []

    def metadata(**kwargs: Any) -> tuple[Any, ...]:
        hits.append(kwargs["filename"])
        return ("https://example.invalid/fixture", "2" * 40, revision, len(original), None, None)

    def transfer(url: str, temp_file: Any, **kwargs: Any) -> None:
        temp_file.write(original)

    monkeypatch.setattr(hub, "_get_metadata_or_catch_error", metadata)
    monkeypatch.setattr(hub, "http_get", transfer)
    model_repair.repair_models(tmp_path, "en", "official", lambda _: True)
    assert hits == ["en/word.dict"]
    assert target.read_bytes() == original
    if kind == "wrong-link":
        assert other.read_bytes() == b"X" * len(original)
