# Sustained-push data

Scripted pushes that keep the gripper on the cube for a planned time, recorded under every training and validation configuration. They add to the policy rollouts in [DATASETS.md](DATASETS.md), which stay unchanged.

**Status: design and pass/fail rule fixed, pilot not yet run.**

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

- Contact lasts as long as planned in most pushes.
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
