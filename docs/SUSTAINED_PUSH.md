# Sustained-push data

Scripted pushes that keep the gripper on the cube for a planned time, recorded under every training and validation configuration. They add to the policy rollouts in [DATASETS.md](DATASETS.md), which stay unchanged.

**Status: collected.** A first pilot failed its rule. A second one, with the gripper force as an allowed input and a new rule fixed beforehand, passed. The size of the final datasets comes from a learning curve.

| Dataset (`$PAWM_DATA_DIR/datasets/`) | Use | Configurations | Scenarios | Episodes | Transitions | `content_sha256` (first 16) |
| --- | --- | --- | --- | --- | --- | --- |
| `sustained_v2/train` | training | 19 | 48 | 912 | 109,440 | `6934b4b1c7310fcd` |
| `sustained_v2/validation` | model selection | 10 | 48 | 480 | 57,600 | `70bd16e70626c5b1` |
| `sustained_v2/pilot` | study only | 19 | 48 | 912 | 109,440 | `dd67608a924c1802` |
| `sustained_v1/pilot` | study only | 19 | 48 | 912 | 109,440 | `e06a5e5f5e915...` |

In short:

- **From motion alone, mass cannot be read** from the pushes or from the existing rollouts. More data of either kind will not change that.
- **With the gripper force as an input, it can.** On unseen scenarios and with sensor noise, 8 steps of a push give mass R2 0.68 (typical error 22%). The existing rollouts reach 0.21 at best.
- **Mass and friction are told apart only partly.**

## Design

- **Scenario:** a cube position (environment seed) and a push plan. Every configuration of a role runs the same scenarios.
- **Matched commands:** configurations with the same gain and delay receive exactly the same commands, so their episodes differ only in mass and friction. In training these are 11 configurations (nominal and all mass and friction shifts), in validation 6. The other 8 and 4 change gain or delay and have nominal mass and friction.
- **The pusher knows none of the parameters.** Before the push it steers by the gripper's observed position. During the push its commands depend on time only.
- **Varied:** target contact of 4, 8, 16 and 32 control steps (0.16 to 1.28 s; "steps" are the 40 ms steps in which actions are given); speed 2.5 to 22 mm per step; any heading; pusher offset up to 10 mm to either side; fingertips 4 to 18 mm above the table; speed profile steady, flick (faster at the end, so that the cube slides on) or oscillating. The second design, used for the final data, replaces the flick by a stronger release ([below](#what-changed)).
- **Force** cannot be commanded. The gripper follows its target almost rigidly, so the force follows from speed changes, mass and friction. Profile and height vary it.
- **Recorded in addition to the usual fields:** mean force vectors from robot and table, the contact point on the cube, the running and longest contact duration, the phase and the plan. Full orientation and linear and angular velocity of the cube are in `qpos[18:22]` and `qvel[15:21]`.
- **Episodes** last 120 steps instead of 50, to leave time for the approach (about 35 steps, up to 70 with low gain or long delay) and for sliding after the push.
- **Separation:** roles are defined in `configs/pawm/sustained_v1.json` and `sustained_v2.json`, with environment seeds that no split uses. `heldout` and `id_test` have no role, and a design that names them is refused.

## What exploration showed before the pilot

Tried on throwaway seeds from the smoke block, with about 150 pushes. These results shaped the rule below.

- Contact lasts about as long as planned in most pushes.
- **Longer contact does not make mass visible in the motion.** Changing the mass from 2.0 to 1.5 kg moved the cube's final position by 1.5 mm. Moving the start by 0.1 mm did about the same (1.3 mm). With a gripper that dictates the motion, all forces on the cube scale with its mass, so mass cancels out.
- **The gripper force does show mass:** 15, 24, 31 and 35 N at 1.0, 1.5, 2.0 and 2.4 kg.

The pilot therefore measures two sets of sensors: `motion` alone, and `force`, which adds the gripper's contact with the cube as a wrist force sensor would report it. The force between cube and table is never used. At rest it equals the cube's weight, so it would give the mass away.

A first pilot run was discarded before its study finished: with a delay of 3 steps the approach oscillated and some long pushes reached the end of the 100-step episode. The approach was slowed slightly and episodes were extended to 120 steps. The rule below did not change.

## First pilot: rule

Fixed in `GATE` in `src/pawm/identifiability.py` before the pilot was run. Full collection goes ahead only if all three hold for the `force` sensors, for the pushes compared with the existing rollouts given the same sensors:

1. **Signal to noise** of a mass change from 2.0 to 1.5 kg at least doubles, and the 95% intervals do not overlap. The signal is the median change in mean gripper force, the noise the scatter caused by moving the start by 0.5 mm.
2. **A probe reads mass better:** R2 on unseen scenarios rises by at least 0.15, with sensor noise and equally many windows, and the interval excludes zero.
3. **It still does so** when the probe for the existing data may use all of it.

The same tests are reported for `motion` alone. They do not decide, because exploration already suggested they would fail. If they do, the data can only help models that receive the gripper force.

**Dataset size:** the smallest number of training scenarios after which doubling improves neither the mass nor the friction error of the probe by 5% or more. Validation gets the smallest number for which the standard error of those errors is at most 5%.

## First pilot: results

Pilot: commit `b56d865`, `content_sha256` `e06a5e5f5e915...`, 912 episodes, 109,440 steps. All episodes replay exactly. "Rollouts" are the existing `nominal` and `train` datasets. Full numbers: `docs/results/sustained_v1_pilot.json`.

### Decision

| Test, `force` sensors | Pushes | Rollouts | Required | Result |
| --- | --- | --- | --- | --- |
| Signal to noise, mass 2.0 to 1.5 kg | 2.6 | 4.1 | at least double | **fail** (0.64 times) |
| Mass R2, equal data, 16 steps | 0.12 | -0.20 | +0.15, interval above 0 | **fail** (+0.32, interval -0.43 to 0.77) |
| Mass R2 against all rollouts | 0.12 | -0.16 | interval above 0 | **fail** (interval -0.47 to 0.72) |

The same tests on `motion` alone fail as well.

### 1 and 2. Sensitivity to mass and friction, against moving the start

400 recorded contacts of each kind, replayed with one change. Distance is the median change of the cube's final position. The signal-to-noise ratio divides the median *signed* change by the scatter from a 0.5 mm shift of the start. A ratio well below 1 means the change is lost in that scatter.

| Change | Pushes: distance | motion ratio | force ratio | Rollouts: distance | motion ratio | force ratio |
| --- | --- | --- | --- | --- | --- | --- |
| Start moved 0.1 mm | 1.2 mm | | | 0.5 mm | | |
| Start moved 0.5 mm | 1.4 mm | | | 3.2 mm | | |
| Mass 1.0 kg | 1.3 mm | 0.17 | 6.4 | 3.2 mm | 0.06 | 9.9 |
| Mass 1.5 kg | 1.1 mm | 0.01 | 2.6 | 1.7 mm | 0.06 | 4.1 |
| Mass 2.4 kg | 1.2 mm | 0.06 | 1.7 | 1.3 mm | 0.03 | 2.6 |
| Friction 0.7 | 3.6 mm | 1.3 | 4.0 | 12.6 mm | 2.3 | 4.3 |
| Friction 0.85 | 1.5 mm | 0.36 | 1.5 | 7.3 mm | 1.1 | 1.5 |
| Friction 1.15 | 1.4 mm | 0.14 | 0.5 | 6.5 mm | 0.4 | 1.9 |

- **Mass:** no systematic effect on motion in either dataset. The force changes by about -24% at 1.5 kg in both.
- **Friction:** visible in motion, and more so in the rollouts, whose fast impacts make the cube slide further.

### 3. Telling mass from friction

A steady push shows only the product of mass and friction. Two pairs of configurations have nearly the same product. The linear probe described below ranks them correctly in 69% (1.5 kg, 1.0 against 2.0 kg, 0.7) and 52% (2.0 kg, 0.85 against 2.4 kg, 0.7) of cases, where chance is 50%. For the rollouts it is 74% and 65%. (An earlier version of this page and of the result files gave the second pair the wrong way round, as 48%.) Its errors in mass and friction are correlated (-0.46). **Mass and friction are not reliably separated.**

### 4. Contact duration

| Planned steps | 4 | 8 | 16 | 32 |
| --- | --- | --- | --- | --- |
| Achieved, median | 5 | 9 | 17 | 33 |

Half of all push contacts last 11 steps or more, against 2 in the rollouts. All four durations are feasible under every training gain and delay.

### 5. Tipping

No push tipped the cube onto another face or off the table. In the rollouts 20% of episodes end on another face.

### 6. Does more history help?

Mass R2 on unseen scenarios with the force sensors, and in brackets friction R2, from the steadier linear probe (see below):

| Steps of history | 1 | 2 | 4 | 8 | 16 | 32 |
| --- | --- | --- | --- | --- | --- | --- |
| Pushes | 0.25 (0.26) | 0.33 (0.34) | 0.42 (0.44) | 0.48 (0.52) | 0.47 (0.53) | 0.48 (0.54) |
| Rollouts | 0.00 (0.07) | 0.01 (0.12) | 0.03 (0.18) | 0.05 (0.25) | 0.07 (0.30) | 0.08 (0.32) |

With force, history helps up to about 8 steps (0.32 s), because contact flickers and single force readings scatter. With motion alone, mass R2 is zero or below at every length in both datasets.

## First pilot: why the tests disagree (after the fact)

These checks were made after the result was known. They explain it and do not change the decision. Numbers: `docs/results/sustained_v1_pilot_followup.json`.

- **The probe fixed in advance was unstable.** At 16 steps it extrapolated wildly on some of the 48 scenarios. A linear probe limited to the range of the targets, and the same network with that limit, agree with each other for the pushes: mass R2 0.47 (0.32 to 0.59) and 0.49 (0.33 to 0.61). For the rollouts they give 0.07 and -0.16.
- **The first test asked a narrower question than identifiability.** It compares each contact with itself at another mass. In use, a model sees one contact and does not know what the force would have been. What matters then is how much the force differs between contacts for other reasons:

| | Contact steps | Change of log force at 1.5 kg | Spread of log force between contacts | Ratio |
| --- | --- | --- | --- | --- |
| Rollouts | 1-2 | 0.28 | 1.38 | 0.2 |
| Rollouts | 3-11 | 0.25 to 0.27 | 2.2 to 2.7 | 0.1 |
| Pushes | 3-5 | 0.26 | 0.30 | 0.9 |
| Pushes | 6-23 | 0.27 to 0.28 | 0.22 to 0.23 | 1.2 to 1.3 |
| Pushes | 24 and more | 0.27 | 0.13 | 2.0 |

In the rollouts the gripper presses the cube into the table with very different forces, and that hides the mass.

## Second pilot: design and rule

**Written and committed before the second pilot was run.** It rests on one decision by the project owner: models may receive the gripper force. The first pilot's result stands as it is.

### What changed

- **Force as a vector.** A wrist sensor reports three components, the first pilot used only their size. The rollouts did not record them, so they are recovered by exact re-simulation in memory. The stored files are not changed.
- **More long pushes, and fast releases.** `configs/pawm/sustained_v2.json` plans 4, 8, 16 and 32 steps in the ratio 1:1:2:2. Half of the pushes speed up to 30 mm per step at the end, so that the cube slides on.
- **Steadier estimators.** A linear and a network probe, both limited to the target range, on 8 steps of history. In addition a *force balance*, which fits Newton's and Coulomb's laws to one episode and is then corrected linearly on other scenarios.
- **New seeds.** The pilot uses the block 7,850,000 to 7,900,000, which nothing has used before.

### Rule

All sensors have noise. "Rollouts" are the existing `nominal` and `train` datasets. Full collection goes ahead only if **all four** hold:

1. **Windows.** With both probes, mass R2 from pushes exceeds the *best* mass R2 from rollouts by at least 0.15, and the 95% interval of the gain excludes zero. The best is taken over both probes, every history from 1 to 32 steps, and equal or all data.
2. **Episodes.** The force balance gains at least 0.15 in mass R2 as well, with the interval excluding zero.
3. **Contacts.** The change of the log force at 1.5 kg, divided by the spread of the log force between contacts, at least doubles, and the intervals do not overlap.
4. **Level.** With both probes, the lower end of the interval of mass R2 from pushes is at least 0.3.

The thresholds of 1 and 2 are those of the first pilot. **The design and the estimators were tried out beforehand** on the first pilot and on throwaway pushes (seeds 7,810,000 to 7,820,000, not kept), and there the rule was met: window gain 0.5, episode gain 0.3, ratio 1.1 against 0.2. The second pilot therefore tests whether this holds on new scenarios. It is not a blind prediction.

### Size of the full datasets

If the rule is met:

1. Collect training pushes in growing numbers. The last 48 scenarios serve as the test set of the learning curve. Validation data is not used.
2. Fit both probes to 12, 24, 48, 96 and 192 of the other scenarios. The training size is the smallest from which on no doubling lowers any of the four errors (mass and friction, both probes) by 5% or more. If the last doubling still does, double again.
3. The validation size is the smallest that measures those errors with a standard error of at most 5%.

## Second pilot: results

Commit `731f8e3`, 912 episodes. All replay exactly. Full numbers: `docs/results/sustained_v2_pilot.json`. **All four conditions were met.**

| Condition | Pushes | Rollouts | Required | Result |
| --- | --- | --- | --- | --- |
| 1. Windows, linear probe: mass R2 | 0.68 | 0.21 (best of all) | +0.15 | **+0.47** (0.41 to 0.53) |
| 1. Windows, network probe: mass R2 | 0.67 | 0.21 (best of all) | +0.15 | **+0.46** (0.40 to 0.53) |
| 2. Episodes, force balance: mass R2 | 0.73 | 0.38 | +0.15 | **+0.34** (0.28 to 0.41) |
| 3. Force change over spread between contacts | 1.25 | 0.22 | at least double | **5.8 times** |
| 4. Lowest end of the intervals of mass R2 | 0.63 | | 0.3 | **met** |

The rollouts are not worthless: with the force vector and a whole episode, the force balance reads some mass from them too (0.38). The first pilot, which used only the size of the force, did not show this.

**Sensitivity.** 400 contacts of each kind, replayed with one change. Ratios compare the median signed change with the scatter from a 0.5 mm shift of the start.

| Change | Pushes: distance | motion ratio | force ratio | Rollouts: distance | motion ratio | force ratio |
| --- | --- | --- | --- | --- | --- | --- |
| Start moved 0.1 mm | 2.8 mm | | | 0.5 mm | | |
| Start moved 0.5 mm | 2.9 mm | | | 3.2 mm | | |
| Mass 1.5 kg | 2.8 mm | 0.06 | 2.6 | 1.7 mm | 0.06 | 4.1 |
| Friction 0.7 | 8.7 mm | 1.7 | 3.8 | 12.6 mm | 2.3 | 4.3 |
| Friction 1.15 | 3.5 mm | 0.3 | 0.5 | 6.5 mm | 0.4 | 1.8 |

By this measure, the one that decided the first pilot, the rollouts still have the clearer mass signal in each single contact. The pushes win because their contacts resemble each other, so the force can be interpreted without knowing how hard the gripper happens to press.

**Friction.** R2 0.64 (linear) and 0.59 (network) from windows of pushes, 0.29 and 0.16 from rollouts.

**Mass against friction.** Pairs with nearly the same product of mass and friction are ranked correctly in 83% and 64% of cases by the linear probe (rollouts 78% and 66%), and in 84% and 69% by the force balance (rollouts 65% and 64%). The errors in mass and friction remain correlated (-0.65): a model that overestimates one underestimates the other. **The separation is partial, and the pushes hardly improve it for the probes.**

**Contact duration.** Quantiles 5, 25, 50, 75, 95%: 4, 9, 17, 32, 34 steps (rollouts 1, 2, 2, 3, 6). **Tipping:** 0.3% of episodes (rollouts 20%), all in pushes that end in a release; 0.2% leave the table.

**History.** Mass R2 of the linear probe, in brackets friction:

| Steps of history | 1 | 2 | 4 | 8 | 16 | 32 |
| --- | --- | --- | --- | --- | --- | --- |
| Pushes, force | 0.37 (0.40) | 0.47 (0.47) | 0.59 (0.57) | 0.68 (0.64) | 0.68 (0.65) | 0.66 (0.65) |
| Rollouts, force | 0.00 (0.08) | 0.03 (0.15) | 0.10 (0.22) | 0.15 (0.29) | 0.19 (0.33) | 0.21 (0.36) |
| Pushes, motion only | 0.00 (0.02) | 0.00 (0.03) | -0.01 (0.04) | -0.02 (0.04) | -0.04 (0.07) | -0.05 (0.09) |

History helps up to 8 steps (0.32 s) and not beyond.

## Learning curve

240 training scenarios were collected for it, 48 of them kept back as its test set. Typical error in log mass and log friction on those (`docs/results/sustained_v2_curve.json`):

| Training scenarios | Linear, mass | Linear, friction | Network, mass | Network, friction | Largest gain from doubling |
| --- | --- | --- | --- | --- | --- |
| 12 | 0.232 | 0.128 | 0.243 | 0.145 | 14.5% |
| 24 | 0.215 | 0.120 | 0.208 | 0.131 | 8.9% |
| **48** | 0.201 | 0.111 | 0.191 | 0.119 | 4.3% |
| 96 | 0.196 | 0.108 | 0.183 | 0.117 | 3.2% |
| 192 | 0.194 | 0.107 | 0.181 | 0.113 | |

By the rule this gives **48 training scenarios**. Four times as many would lower the errors by another 4 to 6%. **48 validation scenarios** measure them with a standard error of 3 to 5%.

The 240 scenarios were not kept. The final training set is identical to their first 48, and none of the 48 test scenarios is in it.

## Final data: checks

- `pawm validate`: no problems. All 1,392 episodes were re-simulated and match exactly.
- Matched configurations (11 in training, 6 in validation) have identical starts and commands, and different outcomes.
- `pawm leakage`: no training dataset, old or new, shares a configuration, seed or state with a validation dataset, old or new.
- No held-out configuration is present. `id_test` consists of the training configurations with its own seeds, and none of those seeds was used.
- The 35 files of `splits_v1` have the same SHA-256 as before this work.
- Contact quantiles 4, 9, 17, 32, 34 steps in training and 4, 9, 17, 33, 34 in validation. The cube tipped in 2 of 912 training episodes and in none of the validation episodes.

## Limitations

- **The benefit depends on a force input.** It is the simulator's exact gripper-cube force with added noise (5% plus 0.5 N). A real wrist sensor also has drift and picks up the gripper's own inertia.
- **`splits_v1` does not contain the force vector.** `with_force_vectors` in `src/pawm/confirm.py` recovers it by exact re-simulation. A model with a force input needs this step before it can train on both kinds of data.
- **The motion result is partly a property of FetchPush.** The gripper is moved by a stiff constraint and does not yield to the cube. A compliant or force-limited robot could behave differently. For the same reason, mass shifts are not expected to be a useful test of adaptation for models that see motion only.
- **The second pilot was not a blind test.** Its design and thresholds were chosen after trying them on other seeds. It confirms the result on new scenarios of the same kind.
- **The size is right for reading mass and friction with small probes.** A world model predicts more than that and may need more data. The curve also leaves out the gain and delay configurations. Check again with the baseline model's own learning curve. A larger set starts with the same scenarios.
- **The pushes are scripted.** They cover sustained contact, not the behaviour of a policy. Use them together with the rollouts.
- **Force could not be commanded**, only varied through speed and height.
- **Never give a model the force between cube and table** (`contact`, `step_contact`, `table_force`) in an adaptation test. At rest it equals the cube's weight.

## Reproduce

Final data and the second pilot:

```bash
uv run pawm collect-pushes --role pilot --scenarios 48 --design configs/pawm/sustained_v2.json --out ~/pawm-data/datasets/sustained_v2/pilot
```
```bash
uv run pawm confirm --pushes ~/pawm-data/datasets/sustained_v2/pilot --rollouts ~/pawm-data/datasets/splits_v1/nominal ~/pawm-data/datasets/splits_v1/train --out docs/results/sustained_v2_pilot.json
```
```bash
uv run pawm collect-pushes --role train --scenarios 240 --design configs/pawm/sustained_v2.json --out /tmp/pawm_curve
```
```bash
uv run pawm curve --pushes /tmp/pawm_curve --sizes 12 24 48 96 192 --test-scenarios 48 --out docs/results/sustained_v2_curve.json
```
```bash
uv run pawm collect-pushes --role train --scenarios 48 --design configs/pawm/sustained_v2.json --out ~/pawm-data/datasets/sustained_v2/train
```
```bash
uv run pawm collect-pushes --role validation --scenarios 48 --design configs/pawm/sustained_v2.json --out ~/pawm-data/datasets/sustained_v2/validation
```
```bash
uv run pawm validate ~/pawm-data/datasets/sustained_v2/train --replay 48
```
```bash
uv run pawm leakage ~/pawm-data/datasets/sustained_v2/train ~/pawm-data/datasets/sustained_v2/validation
```

First pilot:

```bash
uv run pawm collect-pushes --role pilot --scenarios 48 --out ~/pawm-data/datasets/sustained_v1/pilot
```
```bash
uv run pawm validate ~/pawm-data/datasets/sustained_v1/pilot --replay 48
```
```bash
uv run pawm describe ~/pawm-data/datasets/sustained_v1/pilot
```
```bash
uv run pawm study --pushes ~/pawm-data/datasets/sustained_v1/pilot --rollouts ~/pawm-data/datasets/splits_v1/nominal ~/pawm-data/datasets/splits_v1/train --out docs/results/sustained_v1_pilot.json
```
```bash
uv run pawm study-followup --pushes ~/pawm-data/datasets/sustained_v1/pilot --rollouts ~/pawm-data/datasets/splits_v1/nominal ~/pawm-data/datasets/splits_v1/train --out docs/results/sustained_v1_pilot_followup.json
```
