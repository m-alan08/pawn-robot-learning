# PAWM: Policy-Aware World Models for Online Robot Adaptation

A research project on how learned robot dynamics models respond to environment changes they were not trained on.

**Status: milestone 1, benchmark infrastructure only.** There is no world model, policy-aware loss or model-based RL here yet, and no scientific claim. The benchmark provides, for Gymnasium-Robotics `FetchPush-v4`:

- validated dynamics shifts: object mass, object-table friction, action gain and action delay;
- frozen nominal, training, validation, in-distribution test and held-out splits, separated by parameter values;
- a transition dataset pipeline with integrity checks, use restrictions and exact replay.

## Quick start

Python 3.12 and [uv](https://docs.astral.sh/uv/):

```bash
uv sync --locked
```
```bash
uv run pytest -q
```
```bash
uv run pawm smoke
```

`uv run pawm --help` lists the other commands.

## Documentation

- [docs/BENCHMARK.md](docs/BENCHMARK.md): parameters, state and action definitions, splits, dataset format, limitations
- [docs/MILESTONE_1.md](docs/MILESTONE_1.md): acceptance criteria and the validation of the MuJoCo dynamics shifts
- [docs/DATASETS.md](docs/DATASETS.md): the collected training and validation data, its checks and its limitations
- [docs/SUSTAINED_PUSH.md](docs/SUSTAINED_PUSH.md): scripted pushes with matched commands, and how identifiable mass and friction are
- [docs/DATA.md](docs/DATA.md): data directory, policy checkpoints (not included), seed ranges
- [PROVENANCE.md](PROVENANCE.md): where the code came from and what changed

## Layout

```text
src/pawm/          package (dynamics, env, state, splits, dataset, collect, validation, cli)
configs/pawm/      frozen splits and collection configurations
tests/             test suite
```

Licence: MIT.
