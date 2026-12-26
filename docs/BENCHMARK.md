# PAWM benchmark, milestone 1: FetchPush dynamics shifts

PAWM (Policy-Aware World Models for Online Robot Adaptation) asks how learned robot dynamics models respond to environment changes they were not trained on. This milestone is the infrastructure: controlled dynamics shifts, frozen splits, and a transition dataset pipeline. It contains no world model, no policy-aware loss and no model-based RL, and it makes no scientific claim. The tests show that the code does what this page says, not that the benchmark is a good predictor of anything.

Code: `src/pawm/`. Configurations: `configs/pawm/`. Tests: `tests/`. Origin of the code: [PROVENANCE.md](../PROVENANCE.md).

## Commands

Install (Python 3.12, [uv](https://docs.astral.sh/uv/)):

```bash
uv sync --locked
```

End-to-end smoke test: collect, validate, replay, and collect again to check the result repeats. It uses the frozen policy too if its checkpoint is in `$PAWM_DATA_DIR` ([DATA.md](DATA.md)), and random actions either way:

```bash
uv run pawm smoke
```

Reproduce a nominal rollout. It runs twice in fresh environments and is compared with the policy's original evaluation loop (needs the checkpoint, [DATA.md](DATA.md)):

```bash
uv run pawm rollout --policy fetch_push_fp32_seed0 --env-seed 7900000
```

Show what a dynamics setting changes inside MuJoCo, or list the splits:

```bash
uv run pawm model --mass 1.3 --friction 0.8 --gain 0.9 --delay 1
```
```bash
uv run pawm splits
```

Collect a small nominal dataset, then validate it (`--dry-run` shows the plan only):

```bash
uv run pawm collect --config configs/pawm/collect/nominal.json --episodes-per-config 10 --out ~/pawm-data/datasets/nominal_small
```
```bash
uv run pawm validate ~/pawm-data/datasets/nominal_small --replay 2
```

Check datasets of different splits against each other:

```bash
uv run pawm leakage DATASET_A DATASET_B
```

Tests:

```bash
uv run pytest -q
```

## Dynamics parameters

Constant within an episode; set explicitly in every configuration; refused outside the bounds.

| Parameter | Nominal | Bounds | What changes | Reason for the bounds |
| --- | --- | --- | --- | --- |
| `object_mass_kg` | 2.0 | 0.1 to 2.8 | `body_mass` and `body_inertia` of `object0`, then `mj_setConst` | solid 5 cm cube between 800 and 22,400 kg/m³ |
| `table_friction` | 1.0 | 0.1 to 1.5 | `geom_friction[:, 0]` (sliding) of geom `object0` **and** the table's unnamed geom | about PTFE on steel to rubber on a rough surface |
| `action_gain` | 1.0 | 0.3 to 1.0 | multiplies the command; the model is untouched | loss of effectiveness only |
| `action_delay_steps` | 0 | 0 to 5 | first-in, first-out queue of commands, filled with zeros at reset | 0 to 200 ms at 40 ms per step |

What to know about each:

- **Mass.** The nominal cube is already denser than lead (16,000 kg/m³), so there is little physically plausible room above it; held-out masses are lighter. `mj_setConst` refreshes the inverse weights MuJoCo derives from mass. Without it the contact solver uses stale values and the motion differs. With it, all model arrays equal those of a model compiled from an XML with the new values, and so do contact episodes ([MILESTONE_1.md](MILESTONE_1.md)).
- **Friction.** MuJoCo uses the larger of two geoms' coefficients, and all geoms have 1.0, so lowering the object's friction alone changes nothing. Setting both geoms makes the object-table coefficient exactly `table_friction`. Contacts of the object or table with the gripper (and of the object with the floor) use `max(table_friction, 1.0)`: unchanged up to 1.0, raised with it above. The fingers often touch the table, so shifts above 1.0 are not purely object-table shifts. Above 1.0 a fast cube also starts to tip rather than slide.
- **Gain.** FetchPush has no actuators (`nu = 0`): an action displaces a mocap body welded to the gripper. There is no motor strength to change, so the command is scaled. Gains above 1 are excluded because `env.step` would clip the result.
- **Delay.** Integer control steps, deterministic. During the first `d` steps a zero command is executed.

Order within a step: clip the command to [-1, 1], delay, scale, `env.step`. Every reset rebuilds the model from the unmodified one and empties the queue. The initial object position and goal depend only on the environment seed, so configurations can be compared on the same starts. The robot and cube settle under nominal dynamics ([details](MILESTONE_1.md#known-property-the-start-state)).

## State and action definitions

A control step is 40 ms (20 simulation substeps). Episodes last 50 steps, always end by truncation and never terminate.

| Field | Shape | Meaning |
| --- | --- | --- |
| `commanded_action` | 4 | what the policy issued, before clipping, delay and gain. x, y, z gripper displacement (one unit asks for 0.05 m) and gripper opening |
| `executed_action` | 4 | what `env.step` received: the command from `d` steps ago, clipped, times the gain |
| `observation` | 25 | the environment's observation; layout in `pawm.envs.observation_layout` |
| `achieved_goal`, `desired_goal` | 3, 3 | object position, target position (m) |
| `qpos`, `qvel` | 22, 21 | full simulator state: 15 robot joints, then the object's free joint. The manifest's `joint_layout` gives the indices |
| `qacc_warmstart` | 21 | the contact solver's initial guess; only needed for bit-exact replay |
| `delay_buffer` | 5 × 4 | pending commands, next to execute first, zero-padded. Read it together with the delay |
| `contact` | 12 | snapshot at the state: contact points, normal and tangential force for object-table, object-robot, robot-table, object-floor |
| `step_contact` | 12 | over the step: fraction of substeps in contact, normal and tangential impulse, same pairs |
| `reward`, `is_success` | 1, 1 | 0 or -1 at the 5 cm threshold; success flag |

The fourth action entry has no effect in FetchPush (blocked fingers). The executed action is an input, not the resulting motion: the weld is soft and the gripper covers only part of the requested displacement.

**Use `step_contact` to detect pushes.** Pushes are short impacts. In a 60-episode nominal sample the robot touched the object in 11.8% of steps, but was still touching it at the end of only 5.7%. Force values can be very large (tens of kN when the gripper is pressed into the table by the stiff weld) and are not realistic magnitudes.

### What is a Markov state here

- **`(qpos, qvel)` with the executed action, mass and friction** determines the next state, up to solver tolerance. Over a third of the `train` steps the largest difference was 2e-5 in `qpos` and 9e-4 in `qvel`; 99.9% were below 1e-9. Sustained pushes are less forgiving: in 12 of 88,383 pilot steps the cube's angular velocity differed by 0.001 to 0.6 rad/s, because the contact flickers and a tiny difference decides when it closes. Adding `qacc_warmstart` makes it bit-exact.
- **Delay adds hidden history.** With the *commanded* action as input, the state must also contain `delay_buffer`. Otherwise the problem is partially observable, even if the delay is constant.
- **The 25-entry observation is not strictly Markov.** It lacks the arm's joint state and the gripper's orientation. In a small check (82 pairs of recorded arm poses with the same observation, at rest) the effect on the next gripper position was about 0.1 mm (median) and 1 mm (largest), against steps of about 25 mm. The effect on contacts was not measured; the gripper does tilt during pushes.
- **Unobserved parameters.** If the parameters vary across the data and are not an input, the model faces a hidden-parameter problem. That is PAWM's adaptation setting, and it should be a stated choice.

`TransitionDataset.model_arrays(spec)` applies these rules and raises `PartialObservabilityError`, naming what is missing, unless the caller passes `accept_partial_observability=True`.

## Splits

`configs/pawm/splits_v1.json` lists all four parameters for every configuration. Its digest is pinned in `splits_v1.sha256`; to change the splits, add a new version.

| Split | Configurations | Use | Content |
| --- | --- | --- | --- |
| `nominal` | 1 | training | unmodified dynamics |
| `train` | 18 | training | single shifts; mass × friction; gain × delay |
| `validation` | 10 | model selection | unseen values inside the training ranges, same kinds of combination |
| `id_test` | 19 | evaluation | nominal and training configurations with fresh seeds: the in-distribution reference |
| `heldout` | 18 | final evaluation | `extrapolation` (9): one parameter outside its training range. `composition` (6): training values, but object and actuation shifts together, which training never contains. `combined_extrapolation` (3): two or more parameters outside |
| `smoke` | 7 | smoke tests only | nominal and training configurations |

Training ranges: mass 1.0 to 2.4 kg, friction 0.7 to 1.15, gain 0.7 to 1.0, delay {0, 1, 3}. Held-out values: mass 0.25 and 0.5; friction 0.3, 0.45 and 1.5; gain 0.4 and 0.5; delay 4 and 5.

`pawm.splits.validate` derives the training ranges and combinations from the file and refuses splits that leak. A dataset records its split and opens only for that split's use, so validation or held-out data cannot be loaded for training. Collecting held-out data needs `--allow-heldout`.

Three kinds of seed are separate, and different in every split:
- **environment seeds** (7,000,000 to 7,999,999, clear of the reserved ranges in [DATA.md](DATA.md)) set the object position and goal;
- the **rollout seed** drives exploration noise or random actions;
- the **data-sampling seed** is for shuffling with `epoch_batches`.

**Disclosure.** While choosing the ranges, the frozen seed-0 policy was run on 40 smoke-block seeds at a sweep of single-parameter values that includes several held-out ones, to confirm that the shifts matter. No model was trained or selected on them. Success was 95% nominal, 100% at every mass tried (0.25 to 8 kg), 90% at friction 0.5, 33% at friction 0.3, 73% at gain 0.4, and 88%, 33%, 25%, 25% and 15% at delays 1 to 5. These are exploratory numbers from one policy. They suggest that task success barely reflects mass shifts, so prediction error matters more there.

## Dataset format

```text
<dataset>/
├── manifest.json      split and uses, configurations, seeds, policy hashes, versions, commit, model hash
├── manifest.sha256
└── shards/<k>_<disturbance id>.npz      one per configuration, compressed, no pickled objects
```

An episode of T steps stores T+1 states and T steps, so each next state is stored once and cannot come from another episode. `TransitionDataset.load(path, purpose).transitions()` returns one row per transition with state, next state, both actions, reward, flags, goals, contacts, episode id, timestep, seed, dynamics vector and disturbance id. About 0.7 kB per transition.

Loading checks the hashes and schema. `validate` also recomputes executed actions, delay buffers, rewards and success flags, checks seeds and parameters against the splits, and re-simulates episodes. `content_sha256` ignores file timestamps, so two collections can be compared. Unfinished collections never look like datasets, and nothing is overwritten.

Bit-exact replay is expected on the same machine with the locked versions. Other processors or MuJoCo versions will differ in the last digits.

## Versions and design decisions

- **Versions** (from `uv.lock`): Python 3.12, MuJoCo 3.11.0, Gymnasium 1.4.0, Gymnasium-Robotics 1.4.2, NumPy 2.5.4, PyTorch 2.14.1. The supported environment is `FetchPush-v4`; `v4` includes the reset fixes that make resets repeatable.
- **Policies.** Three SAC+HER policies (`fetch_push_fp32_seed0` to `2`, 1,000,000 steps each, nominal dynamics) load through `pawm.base_policy` with SHA-256 checks. A missing checkpoint is an error; nothing is substituted.
- **Delay and gain** are checked bit for bit against a separate implementation in `tests/test_env.py`.
- **`run_info.git_state` ignores untracked files**, so it can call a tree clean when new modules are uncommitted. PAWM manifests also list untracked source and set `source_is_committed`.

## Not done yet

- `nominal`, `train` and `validation` are collected ([DATASETS.md](DATASETS.md)); `id_test` and `heldout` are not.
- The number of episodes per configuration is a starting point, not justified by a learning curve or power analysis.
- The policies were trained on nominal dynamics. Under strong shifts the data shows a failing policy, and policy quality is confounded with the dynamics. Comparisons across configurations need a control for that, such as replaying the same commands.
- Shifts are constant within an episode. Changes during an episode, which online adaptation needs, are not implemented.
- Observation noise, damping, geometry and gravity are not varied.
