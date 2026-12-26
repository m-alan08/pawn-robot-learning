# Sustained-push data

Scripted pushes that keep the gripper on the cube for a planned time, recorded under every training and validation configuration. They add to the policy rollouts in [DATASETS.md](DATASETS.md), which stay unchanged.

**Status: the pilot failed the rule fixed before it was run. No full-scale training or validation pushes have been collected.** Only the pilot exists (48 pushes in each of 19 training configurations, 912 episodes).

In short:

- **From motion alone, mass cannot be read** from the pushes or from the existing rollouts. More data of either kind will not change that.
- **With the gripper force as an extra input**, mass can partly be read from the pushes and hardly at all from the rollouts. This was clear only in checks made after the pilot, so it needs a confirmation on new seeds.

## Design

- **Scenario:** a cube position (environment seed) and a push plan. Every configuration of a role runs the same scenarios.
- **Matched commands:** configurations with the same gain and delay receive exactly the same commands, so their episodes differ only in mass and friction. In training these are 11 configurations (nominal and all mass and friction shifts), in validation 6. The other 8 and 4 change gain or delay and have nominal mass and friction.
- **The pusher knows none of the parameters.** Before the push it steers by the gripper's observed position. During the push its commands depend on time only.
- **Varied:** target contact of 4, 8, 16 and 32 control steps (0.16 to 1.28 s; "steps" are the 40 ms steps in which actions are given); speed 2.5 to 22 mm per step; any heading; pusher offset up to 10 mm to either side; fingertips 4 to 18 mm above the table; speed profile steady, flick (faster at the end, so that the cube slides on) or oscillating.
- **Force** cannot be commanded. The gripper follows its target almost rigidly, so the force follows from speed changes, mass and friction. Profile and height vary it.
- **Recorded in addition to the usual fields:** mean force vectors from robot and table, the contact point on the cube, the running and longest contact duration, the phase and the plan. Full orientation and linear and angular velocity of the cube are in `qpos[18:22]` and `qvel[15:21]`.
- **Episodes** last 120 steps instead of 50, to leave time for the approach (about 35 steps, up to 70 with low gain or long delay) and for sliding after the push.
- **Separation:** roles are defined in `configs/pawm/sustained_v1.json`, with environment seeds that no split uses. `heldout` and `id_test` have no role, and a design that names them is refused.

## What exploration showed before the pilot

Tried on throwaway seeds from the smoke block, with about 150 pushes. These results shaped the rule below.

- Contact lasts about as long as planned in most pushes.
- **Longer contact does not make mass visible in the motion.** Changing the mass from 2.0 to 1.5 kg moved the cube's final position by 1.5 mm. Moving the start by 0.1 mm did about the same (1.3 mm). With a gripper that dictates the motion, all forces on the cube scale with its mass, so mass cancels out.
- **The gripper force does show mass:** 15, 24, 31 and 35 N at 1.0, 1.5, 2.0 and 2.4 kg.

The pilot therefore measures two sets of sensors: `motion` alone, and `force`, which adds the gripper's contact with the cube as a wrist force sensor would report it. The force between cube and table is never used. At rest it equals the cube's weight, so it would give the mass away.

A first pilot run was discarded before its study finished: with a delay of 3 steps the approach oscillated and some long pushes reached the end of the 100-step episode. The approach was slowed slightly and episodes were extended to 120 steps. The rule below did not change.

## Rule for going ahead

Fixed in `GATE` in `src/pawm/identifiability.py` before the pilot was run. Full collection goes ahead only if all three hold for the `force` sensors, for the pushes compared with the existing rollouts given the same sensors:

1. **Signal to noise** of a mass change from 2.0 to 1.5 kg at least doubles, and the 95% intervals do not overlap. The signal is the median change in mean gripper force, the noise the scatter caused by moving the start by 0.5 mm.
2. **A probe reads mass better:** R2 on unseen scenarios rises by at least 0.15, with sensor noise and equally many windows, and the interval excludes zero.
3. **It still does so** when the probe for the existing data may use all of it.

The same tests are reported for `motion` alone. They do not decide, because exploration already suggested they would fail. If they do, the data can only help models that receive the gripper force.

**Dataset size:** the smallest number of training scenarios after which doubling improves neither the mass nor the friction error of the probe by 5% or more. Validation gets the smallest number for which the standard error of those errors is at most 5%.

## Pilot results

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

## Why the tests disagree (after the fact)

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

## Limitations

- **The benefit depends on a force input.** It is the simulator's exact gripper-cube force with added noise (5% plus 0.5 N). A real wrist sensor would be worse.
- **Even then it is partial.** With 8 steps of history the typical mass error is 29%, against about 42% for always guessing the average.
- **The motion result is partly a property of FetchPush.** The gripper is moved by a stiff constraint and does not yield to the cube. A compliant or force-limited robot could behave differently. For the same reason, mass shifts are not expected to be a useful test of adaptation for models that see motion only.
- **48 pilot scenarios** are few. Intervals are wide.
- **Force could not be commanded**, only varied through speed and height.
- **Never give a model the force between cube and table** (`contact`, `step_contact`, `table_force`) in an adaptation test. At rest it equals the cube's weight.

## Dataset size

Not determined. The rule above and the command `pawm curve` exist, but choosing a size makes sense only after a pilot passes. The curve uses the probe that proved unstable, so that must be replaced first.

## What a second pilot would need

1. A decision that models may receive the gripper force. Without it, no push data will make mass identifiable.
2. New pilot seeds, and a new rule fixed in advance: a probe limited to the target range with 8 steps of history, and the force change compared with the spread between contacts.
3. More long pushes, since those carry the clearest signal, and faster releases to separate friction from mass.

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

## Reproduce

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
