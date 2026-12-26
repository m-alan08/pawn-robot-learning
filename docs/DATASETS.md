# Collected datasets: splits_v1

Collected on 2026-12-25 from commit `90a3399` with a clean tree. Files: `$PAWM_DATA_DIR/datasets/splits_v1/<split>` (75 MB, not in git). No model has been trained on them.

| Split | Use | Configurations | Episodes | Transitions | `content_sha256` (first 16) |
| --- | --- | --- | --- | --- | --- |
| `nominal` | training | 1 | 200 | 10,000 | `c61c5f6976e816d1` |
| `train` | training | 18 | 1,800 | 90,000 | `d6f5d364f031470d` |
| `validation` | model selection | 10 | 200 | 10,000 | `7abbd0749ebbdf95` |
| `id_test` | evaluation | 19 | **not collected** | | |
| `heldout` | final evaluation | 18 | **not collected** | | |

To collect them again, run this for each split. It gives the same `content_sha256` on the same machine and versions:

```bash
uv run pawm collect --config configs/pawm/collect/train.json --out ~/pawm-data/datasets/splits_v1/train
```

## Checks

- `pawm validate`: no problems. All 2,200 episodes were re-simulated: whole episodes and single steps match exactly.
- `pawm leakage`: the three splits share no configuration, environment seed, initial state or later state.
- No held-out configuration, no value outside the training ranges, and no seed from the `heldout` or `id_test` blocks is present. Opening `validation` for training is refused.
- A second full collection gave the same three digests.

## Review of the collection plan

The plan (2,940 episodes over all five splits) was reviewed on the smoke split before collecting, with 420 episodes at each noise level. It was run as written; 740 episodes (`id_test`, `heldout`) remain.

| Exploration noise | Final success | Steps with robot-object contact | Cube left or sank below table level (episodes) |
| --- | --- | --- | --- |
| 0.0 | 78.3% | 13.8% | 3.1% |
| 0.1 | 77.4% | 13.5% | 4.0% |
| **0.2 (used)** | 77.4% | 13.3% | 4.3% |
| 0.3 | 79.3% | 13.8% | 4.3% |
| 0.4 | 74.0% | 14.5% | 6.0% |

Noise of 0.2 varies the data without making the policies worse. Contact hardly depends on it. Whether 100 episodes per configuration are enough can only be judged from a model's learning curve. Collecting more is cheap (about 0.05 s per episode), and the first episodes stay the same.

## What the data contains

| Split | Final success | Contact steps | Steps with contact or a moving cube | Episodes with contact |
| --- | --- | --- | --- | --- |
| `nominal` | 98.5% | 1,320 (13.2%) | 26.6% | 97.5% |
| `train` | 84.1% | 12,791 (14.2%) | 28.5% | 97.4% |
| `validation` | 83.0% | 1,420 (14.2%) | 29.3% | 95.0% |

Success in `train` is 94% or more in every configuration without delay, 80 to 98% with a delay of one step, and 13 to 30% with three.

## What to take into account when using it

1. **About 70% of the steps say nothing about the object.** It rests and nothing touches it. An error averaged over all steps mostly measures how well a model predicts a cube that does not move. Report errors on contact steps separately.
2. **The mass signal is weak.** From the same recorded contact state and action, changing one parameter moves the cube after one step by (median):

   | Mass 1.0 kg | Mass 1.5 kg | Mass 2.4 kg | Friction 0.7 | Friction 1.15 |
   | --- | --- | --- | --- | --- |
   | 0.35 mm | 0.14 mm | 0.08 mm | 2.0 mm | 0.9 mm |

3. **The policies often press the cube into the table.** In 60% of the `train` contact steps the table carries more than twice the cube's weight, and in 33% more than ten times. Friction then depends on the pressing force and not on the weight, which is one plausible reason for point 2. The simulated contact is soft and the gripper is driven by a stiff weld, so the cube sinks by more than 10 mm at some point in 24% of `train` episodes (up to 42 mm) and springs back. This is how FetchPush simulates it, not damaged data, but it is not realistic. `step_contact` records these forces, so such steps can be separated.
4. **`validation` is small in contact terms:** 125 to 162 contact steps per configuration, from the same 20 starts. That is enough to compare models overall, but thin for comparing single configurations.
5. **Behaviour differs between splits.** `id_test` and `heldout` are configured without exploration noise, the collected splits have 0.2. Compare held-out error with `id_test`, not with `validation`.
6. **Delay changes the policy's behaviour as well as the dynamics**, so configurations differ in both.
