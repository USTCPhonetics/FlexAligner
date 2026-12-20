"""Explicit selective repair, restricted to files in the pinned manifest."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from uuid import uuid4

from . import model_download as md
from .contracts import LocalModelBundle
from .errors import ModelDownloadError, ModelValidationError
from .model_status import inspect_model, snapshot_dir


def repair_models(
    cache: Path, code: str, source: str, confirm: Callable[[str], bool]
) -> LocalModelBundle:
    from huggingface_hub import hf_hub_download

    state = inspect_model(cache, code, verify=True)
    root = snapshot_dir(cache)
    if state.status == "verified":
        return md.validate_model_snapshot(root, language=code, allow_legacy_zh=False)
    if not state.repairable:
        raise ModelValidationError(
            "Selective repair requires a trusted manifest and only missing or damaged language files. Check models list --verify or use a separate cache.",
            context={"language": code, "status": state.status},
        )
    names = state.missing + state.invalid
    size = sum(state.expected[n][0] for n in names)
    if not confirm(f"Repair {', '.join(names)} ({size} bytes) via {source}? [y/N] "):
        raise ModelDownloadError(
            "Repair was not authorized. Use --repair --yes for non-interactive repair."
        )
    for name in names:
        target = root / name
        backup = None
        if name in state.invalid or target.is_symlink():
            # Hub does not replace an existing pointer on force_download. Move the
            # pointer itself (never its referent) or a Windows plain copy aside.
            if not target.is_symlink() and not target.is_file():
                raise ModelValidationError(
                    "Repair target is not a regular file", context={"path": name}
                )
            backup = cache / "flexaligner-recovery" / uuid4().hex / name
            try:
                backup.parent.mkdir(parents=True, exist_ok=True)
                target.rename(backup)
            except OSError as exc:
                raise md.download_error(exc, cache, source, code, repair=True) from exc
        try:
            hf_hub_download(
                repo_id=md.DEFAULT_MODEL_REPO,
                revision=md.DEFAULT_MODEL_REVISION,
                cache_dir=str(cache),
                filename=name,
                token=False,
                endpoint=md.endpoint_for_source(source),
                force_download=name in state.invalid,
            )
        except Exception as exc:
            raise md.download_error(exc, cache, source, code, repair=True) from exc
        finally:
            if backup is not None and not target.exists() and not target.is_symlink():
                backup.rename(target)
    return md.validate_model_snapshot(root, language=code, allow_legacy_zh=False)
