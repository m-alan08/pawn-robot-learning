"""The project must work on its own: no code, path or setting of the repository it came from, and
nothing tied to one machine. Documentation may name that repository (PROVENANCE.md)."""

import re

from pawm.paths import data_dir
from pawm.splits import ROOT

FORBIDDEN = {
    "import of the original package": r"^\s*(from|import)\s+(farc|quantrl)\b",
    "setting or data directory of the original project": r"FARC_|farc-data",
    "path of the original repository": r"failure-aware-robot-control|\.claude/worktrees",
    "absolute home directory": r"/(Users|home)/\w+",
}
CHECKED = ("src/**/*", "tests/**/*", "configs/**/*", "pyproject.toml", "uv.lock")


def test_no_reference_to_the_original_repository_or_to_one_machine():
    files = [f for pattern in CHECKED for f in ROOT.glob(pattern)]
    files = [f for f in files if f.is_file() and "__pycache__" not in f.parts]
    assert len(files) > 30
    found = [
        f"{file.relative_to(ROOT)}: {what}"
        for file in files
        if file.name != "test_independence.py"
        for what, pattern in FORBIDDEN.items()
        if re.search(pattern, file.read_text(), re.MULTILINE)
    ]
    assert found == []


def test_the_data_directory_has_its_own_setting(monkeypatch, tmp_path):
    monkeypatch.setenv("FARC_DATA_DIR", str(tmp_path / "other"))
    monkeypatch.delenv("PAWM_DATA_DIR", raising=False)
    assert data_dir().name == "pawm-data"
    monkeypatch.setenv("PAWM_DATA_DIR", str(tmp_path / "mine"))
    assert data_dir() == tmp_path / "mine"
