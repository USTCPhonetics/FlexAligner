import json
import runpy
from pathlib import Path

import pytest

convert = runpy.run_path(
    str(Path(__file__).resolve().parents[2] / "scripts/check_reference_lexicon.py")
)["convert"]


def test_cmu_conversion(tmp_path: Path) -> None:
    for role, phone in (("chunker", "AH"), ("aligner", "AH0")):
        (tmp_path / role).mkdir()
        (tmp_path / role / "vocab.json").write_text(json.dumps({phone: 0, "B": 1}))
    (tmp_path / "revision").write_text("a" * 40)
    (tmp_path / "LICENSE").write_text("Carnegie Mellon University")
    source = tmp_path / "cmudict.dict"
    source.write_text("'bout B AH0 # comment\n'bout(2) AH0 B\n")
    output = tmp_path / "word.dict"
    convert(tmp_path, tmp_path, output)
    assert output.read_text().endswith("'bout B AH0\n'bout AH0 B\n")
    source.write_text("bad UNKNOWN\n")
    with pytest.raises(ValueError, match="row 1"):
        convert(tmp_path, tmp_path, output)
