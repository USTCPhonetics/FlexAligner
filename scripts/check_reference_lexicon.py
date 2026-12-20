"""将固定版本的 CMUdict 转换为带原始许可的系统词典 并检查两阶段音素。"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

from flexaligner.adapters.lexicon_file import load_lexicon
from flexaligner.core.stage1 import strip_arpabet_stress


def convert(source: Path, models: Path, output: Path) -> None:
    revision = (source / "revision").read_text().strip()
    if not re.fullmatch("[a-f0-9]{40}", revision):
        raise ValueError("Invalid source revision")
    license_text = (source / "LICENSE").read_text(encoding="utf-8")
    if "Carnegie Mellon University" not in license_text:
        raise ValueError("Missing CMUdict license")
    vocab = [
        set(json.loads((models / role / "vocab.json").read_text()))
        for role in ("chunker", "aligner")
    ]
    lines = [
        f"# Derived from https://github.com/cmusphinx/cmudict/tree/{revision}",
        *("# " + line for line in license_text.splitlines()),
    ]
    raw = (source / "cmudict.dict").read_bytes()
    words = set()
    count = 0
    for i, line in enumerate(raw.decode().splitlines(), 1):
        content = line.partition("#")[0].strip()
        if not content:
            continue
        key, *phones = content.split()
        word = re.sub(r"\(\d+\)$", "", key).lower()
        if (
            not word
            or not phones
            or any(p not in vocab[1] or strip_arpabet_stress(p) not in vocab[0] for p in phones)
        ):
            raise ValueError(f"Incompatible CMUdict row {i}: {content}")
        words.add(word)
        count += 1
        lines.append(" ".join([word, *phones]))
    output.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    lex = load_lexicon(output, source="system")
    if set(lex.entries) != words or sum(map(len, lex.entries.values())) != count:
        raise ValueError("Lexicon roundtrip lost entries")
    print(
        json.dumps(
            dict(
                revision=revision,
                source_sha256=hashlib.sha256(raw).hexdigest(),
                words=len(words),
                rows=count,
                variants=sum(len(v) > 1 for v in lex.entries.values()),
                sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
            )
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "models", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    convert(args.source, args.models, args.output)
