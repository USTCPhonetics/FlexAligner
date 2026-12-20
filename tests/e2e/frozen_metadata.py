"""以 Linux 冻结原件校验元数据。仅允许跨平台的两个声学分数轻微变化。"""

import hashlib
import json
import math
import platform
from pathlib import Path

_BASE = Path(__file__).resolve().parents[1] / "fixtures" / "e2e" / "linux"
_LIMITS = {"value": 1e-5, "log_value": 2e-5}


def check_metadata(path: Path, case: str, expected_hash: str) -> None:
    frozen = (_BASE / f"{case}.chunker.json").read_bytes()
    assert hashlib.sha256(frozen).hexdigest() == expected_hash, f"{case}: frozen fixture changed"
    raw = path.read_bytes()
    if platform.system() == "Linux" and platform.machine().lower() in {"x86_64", "amd64"}:
        assert hashlib.sha256(raw).hexdigest() == expected_hash, f"{case}: Linux digest changed"
        return
    actual, expected = json.loads(raw), json.loads(frozen)
    # Reject duplicate keys, changes to formatting, and Python bool/int equivalence.
    assert _serialize(actual) == raw, f"{case}: non-canonical metadata"
    for index, (word, reference) in enumerate(zip(actual["words"], expected["words"], strict=True)):
        for field, limit in _LIMITS.items():
            value = word.get(field)
            label = f"{case}.words[{index}].{field}"
            assert type(value) is float and math.isfinite(value), label
            assert abs(value - reference[field]) <= limit, (label, value, reference[field], limit)
            word[field] = reference[field]
    assert _serialize(actual) == frozen, f"{case}: non-score metadata changed"


def _serialize(data: object) -> bytes:
    return (json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode()
