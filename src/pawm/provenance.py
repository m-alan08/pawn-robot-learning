"""What is needed to identify the code, model and versions behind a dataset or rollout."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

from pawm.base_policy.checkpoint import file_sha256
from pawm.env import ENV_ID, ShiftedDynamicsEnv
from pawm.run_info import collect_run_metadata
from pawm.splits import ROOT


def untracked_source(root: Path = ROOT) -> list[str] | None:
    """Untracked files that could affect a run. ``run_info.git_state`` ignores untracked files,
    so on its own it reports a tree with uncommitted new modules as clean."""
    try:
        output = subprocess.run(
            ["git", "ls-files", "--others", "--exclude-standard", "src", "configs", "scripts"],
            cwd=root, capture_output=True, text=True, check=True,
        ).stdout  # fmt: skip
    except (OSError, subprocess.CalledProcessError):
        return None
    return output.split("\n")[:-1]


def collect_provenance(env: ShiftedDynamicsEnv, seed: int) -> dict[str, Any]:
    raw = env.raw
    assets = Path(raw.fullpath).parent
    metadata = collect_run_metadata(seed)
    del metadata["seed"]  # seeds are recorded by role in the manifest
    untracked = untracked_source()
    metadata["git"]["untracked_source"] = untracked
    clean = metadata["git"]["dirty"] is False and untracked == []
    lock = ROOT / "uv.lock"
    return {
        **metadata,
        "source_is_committed": clean,
        "uv_lock_sha256": file_sha256(lock) if lock.is_file() else None,
        "env_id": ENV_ID,
        "max_episode_steps": env.spec.max_episode_steps if env.spec else None,
        "control_period_s": float(raw.dt),
        "simulation_substeps": int(raw.n_substeps),
        "reward_type": raw.reward_type,
        "success_threshold_m": float(raw.distance_threshold),
        "nominal_model_sha256": env.nominal_model_digest,
        "model_xml_sha256": {
            name: file_sha256(assets / name) for name in ("push.xml", "shared.xml", "robot.xml")
        },
    }
