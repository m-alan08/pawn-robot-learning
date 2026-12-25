"""External data locations.

Checkpoints and collected datasets are kept outside the repository under the data directory:
``$PAWM_DATA_DIR`` if set, otherwise ``~/pawm-data``.
"""

from __future__ import annotations

import os
from pathlib import Path

DEFAULT_DATA_DIR = "~/pawm-data"


def data_dir() -> Path:
    return Path(os.environ.get("PAWM_DATA_DIR") or DEFAULT_DATA_DIR).expanduser()


def checkpoint_path(checkpoint_id: str) -> Path:
    return data_dir() / "checkpoints" / checkpoint_id / "checkpoint.pt"
