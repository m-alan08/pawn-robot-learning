# Collected datasets: splits_v1

This page describes the policy rollouts. The scripted pushes (912 training and 480 validation episodes) are described in [SUSTAINED_PUSH.md](SUSTAINED_PUSH.md).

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

**`heldout` stays sealed until the baseline model is selected.** Select models on `validation` only. Do not run `pawm collect` with `--allow-heldout`, and do not collect or look at `id_test` either, before that choice is recorded.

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

## Contact and movement diversity

Measured on 2026-12-25 with one-off scripts that are not in this repository. "Training" is `nominal` and `train` together.

**Verdict: varied enough for a baseline model of pushing. Not suited on its own to show adaptation to mass.** The reason first given here, that contacts are too short, was wrong. The [sustained-push pilot](SUSTAINED_PUSH.md) showed that mass has no systematic effect on motion, however long the contact lasts. A model needs the gripper force to notice it, and the pushes make that much easier.

| | Training | Validation |
| --- | --- | --- |
| Contact steps / separate contacts | 14,111 / 5,465 | 1,420 / 585 |
| Push directions, share of each of 8 sectors | 11 to 14% | 9 to 18% |
| Cube travel per contact step: under 1, 1 to 5, 5 to 20, over 20 mm | 6, 16, 40, 38% | 5, 14, 36, 45% |
| Contact steps turning the cube by more than 2 degrees | 50% | 57% |
| 5 cm table cells in the central 30 x 30 cm with 10 or more contact steps | 35 of 36 | 26 of 36 |
| Contacts lasting 2 steps or less / 4 steps or more | 66% / 20% | 72% / 18% |
| Episodes ending with the cube resting on another face | 18% | 24% |

- **Every training configuration is covered:** 466 to 1,320 contact steps, and at least 7% of the pushes in each of the 8 directions.
- **Training covers validation:** the nearest training contact is as close to a validation contact (median 1.38 in standardised units) as to a contact from another training episode (1.33).
- **More episodes of the same kind help only a little.** A small throwaway network was fitted to part of the training episodes and tested on other training episodes. It is not a baseline model and used no validation data. Its error in cube travel during contact was 10.1, 7.9, 6.7 and 6.3 mm with 11, 21, 42 and 85 episodes per configuration (cube travel itself: 21 mm RMS).
- **That network did not benefit from being told mass and friction:** 6.28 mm with both, 6.27 mm with neither (spread over seeds about 0.07). One-step error on this data can therefore look good without any adaptation. A more accurate model may still use them.

Signal over a whole contact: 2,803 recorded contacts at 2.0 kg and friction 1.0 were replayed with the same actions and one change, up to 10 steps past the contact. Median change in the cube's final position:

| Change | All | Under 4 steps | 4 steps or more, gentle | 4 steps or more, pressing |
| --- | --- | --- | --- | --- |
| Mass 1.0 kg | 3.1 mm | 1.8 to 2.5 mm | 5.7 mm | 11.2 mm |
| Mass 1.5 kg | 1.7 mm | 0.9 to 1.4 mm | 3.7 mm | 7.2 mm |
| Mass 2.4 kg | 1.2 mm | 0.6 to 1.0 mm | 3.4 mm | 6.1 mm |
| Friction 0.7 | 12.3 mm | 7.3 to 13.5 mm | 11.1 mm | 25.8 mm |
| Friction 1.15 | 6.3 mm | 3.9 to 7.3 mm | 7.2 mm | 14.1 mm |
| For comparison: start moved by 0.5 mm | 3.1 mm | 2.2 to 3.3 mm | 5.2 mm | 6.1 mm |

"Gentle" means the table carries at most twice the cube's weight on average. For most contacts a mass shift is no larger than the effect of a 0.5 mm error in the starting position. Long contacts show larger differences, but mostly because they amplify any small change: moving the start by only 0.1 mm shifts the result by 2.0 to 2.6 mm there. These are distances without a direction. Measured with a sign, the effect of mass on motion averages out to nothing ([SUSTAINED_PUSH.md](SUSTAINED_PUSH.md)). Friction is clearly visible.

## What to take into account when using it

1. **About 70% of the steps say nothing about the object.** It rests and nothing touches it. An error averaged over all steps mostly measures how well a model predicts a cube that does not move. Report errors on contact steps separately.
2. **The mass signal is weak.** From the same recorded contact state and action, changing one parameter moves the cube after one step by (median):

   | Mass 1.0 kg | Mass 1.5 kg | Mass 2.4 kg | Friction 0.7 | Friction 1.15 |
   | --- | --- | --- | --- | --- |
   | 0.35 mm | 0.14 mm | 0.08 mm | 2.0 mm | 0.9 mm |

3. **The policies often press the cube into the table.** In 60% of the `train` contact steps the table carries more than twice the cube's weight, and in 33% more than ten times. Friction then depends on the pressing force more than on the weight. The simulated contact is soft and the gripper is driven by a stiff weld, so the cube sinks by more than 10 mm at some point in 24% of `train` episodes (up to 42 mm) and springs back. This is how FetchPush simulates it, not damaged data, but it is not realistic. `step_contact` records these forces, so such steps can be separated.
4. **`validation` is small in contact terms:** 125 to 162 contact steps per configuration, from the same 20 starts. That is enough to compare models overall, but thin for comparing single configurations.
5. **Behaviour differs between splits.** `id_test` and `heldout` are configured without exploration noise, the collected splits have 0.2. Compare held-out error with `id_test`, not with `validation`.
6. **Delay changes the policy's behaviour as well as the dynamics**, so configurations differ in both.
7. **The cube is often tipped over.** In 18% of the training episodes it ends up resting on another face. The model input needs the full orientation, not only the rotation about the vertical axis.
