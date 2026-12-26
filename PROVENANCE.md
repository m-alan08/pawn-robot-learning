# Provenance

This project started inside the failure-aware robot control repository (`farc`) and was moved here on 2026-12-25 as a standalone project with its own history. That repository was only read. Nothing here imports it, reads its files or uses its settings.

| Item | Value |
| --- | --- |
| Source commit | `ac8a2fb9b569669fd60d9f0527a2f96ceec9807c` ("Add PAWM milestone 1") |
| Source branch | `claude/pawm-m1-benchmark`, local only when this was written, so the commit may not resolve on GitHub |

## File map

| Source | Here | Changes |
| --- | --- | --- |
| `src/farc/pawm/*.py` | `src/pawm/` | imports; the repository root is one level up; wording |
| `configs/pawm/` | `configs/pawm/` | none (the splits digest is unchanged, so the description in `splits_v1.json` still names `docs/PAWM_BENCHMARK.md`, now `docs/BENCHMARK.md`) |
| `tests/test_pawm_*.py` | `tests/test_*.py` | imports, the renamed data variable, and one replaced test (below) |
| `docs/PAWM_BENCHMARK.md` | `docs/BENCHMARK.md` | commands and links |
| `scripts/pawm.py` | `pawm` command, `python -m pawm` | a script named `pawm.py` would hide the package |
| `src/farc/paths.py` | `src/pawm/paths.py` | `PAWM_DATA_DIR` and `~/pawm-data` instead of the old names; unused parts dropped |
| `src/farc/utils/run_info.py` | `src/pawm/run_info.py` | pandas and matplotlib no longer listed |
| `src/farc/envs/{factory,observation_layout}.py` | `src/pawm/envs/` | only what FetchPush needs |
| `src/farc/base_policy/` | `src/pawm/base_policy/` | FetchPush entries and the episode loop only |
| `FrozenNormalizer` in `src/farc/disturbances/rollout.py` | `src/pawm/base_policy/normalizer.py` | error text |
| `SEED_RANGES` in `src/farc/disturbances/config.py` | `RESERVED_SEED_RANGES` in `src/pawm/splits.py` | name |

The environment helpers, normalizer, network, evaluation loop and run metadata came to `farc` from [quantrl-fetch](https://github.com/m-alan08/quantrl-fetch) at commit `f2591d0` (the observation layout at `3b3f495`).

**Replaced test.** One test compared PAWM's delay and gain with `farc`'s disturbance engine. Bringing that engine along for one test was not worth it, so `tests/test_env.py` has a short independent implementation instead. The two were compared once, over the same four cases, and gave bit-identical episodes.

**Not transferred:** all other `farc` experiments, results, figures and scripts; checkpoints; datasets.

## Check that the transfer changed nothing

Both versions were run on the same machine and package versions, in separate processes:

- 10 collections (nominal, train, validation, id_test and smoke; random actions with 2 episodes per configuration, and the three frozen policies with noise and 3 episodes): identical `content_sha256`.
- Nominal model and 4 shifted models: identical digests.

The one later change to the package, `step` refusing after a failed reset ([docs/MILESTONE_1.md](docs/MILESTONE_1.md)), was checked the same way and also changed none of these.
