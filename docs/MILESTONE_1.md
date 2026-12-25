# Milestone 1: acceptance criteria and dynamics validation

Milestone 1 is benchmark infrastructure. These criteria show that the code does what [BENCHMARK.md](BENCHMARK.md) says. They are not evidence for any scientific claim.

## Acceptance criteria

All are checked by `uv run pytest -q`, `uv run pawm smoke`, `uv run ruff check .` and `uv run mypy`.

| # | Criterion | Where |
| --- | --- | --- |
| 1 | Dynamics parameters are explicit, bounded and validated | `tests/test_dynamics.py` |
| 2 | Splits are frozen and free of parameter or seed leakage | `tests/test_splits.py` |
| 3 | Resets and episodes repeat bit for bit; commanded and executed actions are kept apart | `tests/test_env.py` |
| 4 | Datasets have a checked schema, integrity hashes and use restrictions, and replay exactly | `tests/test_dataset.py` |
| 5 | Collect, validate, replay and repeat works end to end | `uv run pawm smoke` |
| 6 | The project does not depend on the repository it came from | `tests/test_independence.py` |
| **7** | **Physical consistency of shifted models** | `tests/test_model_consistency.py`, `tests/test_dynamics.py` |
| 7a | A shifted model equals a model compiled with the same parameters, for lighter and heavier masses, friction, and every configuration in the splits | `test_shifted_model_equals_one_built_from_edited_xml`, `test_no_model_field_is_overlooked`, `test_every_benchmark_configuration_gives_a_consistent_model` |
| 7b | Derived constants match rigid-body formulas | `test_derived_constants_match_rigid_body_formulas` |
| 7c | A contact episode equals one in an environment built with those parameters | `test_a_contact_episode_equals_one_in_the_built_environment` |
| 7d | Motion obeys Coulomb friction and Newton's second law at every mass | `test_sliding_distance_does_not_depend_on_mass`, `test_acceleration_under_a_force_matches_newton` |
| 7e | No stale constant or state survives a reset, an abandoned episode or a change of dynamics; a failed reset cannot be stepped | `test_no_stale_constants_through_a_sequence_of_changes`, `test_repeated_resets_do_not_drift`, `test_a_failed_reset_cannot_be_stepped` |
| 7f | The checks notice a missing refresh, for lighter and heavier masses | `test_a_missing_refresh_would_be_noticed` |

**Criterion for later milestones:** a new model parameter (damping, geometry, gravity, ...) needs its own row in the table below and must pass 7a, 7c, 7e and 7f before data is collected with it.

## How parameters change the model

MuJoCo computes some constants from mass when it compiles a model. Writing `body_mass` later does not update them, and the contact solver keeps using the old ones. `mujoco.mj_setConst(model, data)` recomputes them.

| Parameter | Written | Derived by MuJoCo | Refresh |
| --- | --- | --- | --- |
| object mass | `body_mass`, and `body_inertia` in proportion (same cube, uniform density) | `body_invweight0`, `body_subtreemass`, `dof_M0`, `dof_invweight0`, `light_poscom0`, `stat.meaninertia`, `stat.meanmass` | `mj_setConst`, on scratch data so that the live state is not touched |
| table friction | `geom_friction[:, 0]` of cube and table | nothing | not needed |
| action gain, delay | nothing | nothing | not needed |

The derived column is measured, not assumed: it is the set of fields that differ between two *compiled* models with different masses. `ModelPatch.apply` always starts from the unmodified model and raises if any other field changes.

## Results (2026-12-25, MuJoCo 3.11.0, Apple silicon)

**The Milestone 1 implementation already refreshed the constants correctly.** It was checked here without using the implementation or audit of the other project where the defect was found. The reference is an environment compiled from an edited copy of the FetchPush XML.

- **Model.** For masses 0.1, 1.0, 2.4 and 2.8 kg, frictions 0.7 and 1.15, and the pair (1.3 kg, 0.8), MuJoCo's binary dump of the shifted model is byte-identical to the compiled one. On a grid of 55 masses, 10 differ, by at most one unit in the last digit (3e-16 relative). The tests allow 1e-12.
- **Motion.** 50-step pushing episodes with those parameters are bit-identical to the compiled environment (the tests allow 1e-9), given the same start state.
- **Resets.** Across a sequence of light, heavy, friction-only, combined and nominal dynamics with episodes abandoned at different points, model and solver state after each reset equal those of a new environment.

**What the defect would have done.** The refresh was removed on purpose:

| Cube mass (kg) | Error in inverse weights | Resting penetration, correct → stale (µm) | Sliding distance, correct → stale (mm) |
| --- | --- | --- | --- |
| 0.1 | 95% | 107.8 → 5.5 | 26.7 → 116.5 |
| 1.0 | 50% | 107.8 → 54.5 | 26.9 → 54.0 |
| 2.4 | 17% | 107.8 → 128.5 | 26.9 → 22.4 |
| 2.8 | 29% | 107.8 → 148.9 | 26.9 → 19.2 |

Error is relative to the larger of the two values. Sliding is from 0.4 m/s at friction 0.3, where Coulomb's law gives 27.2 mm at any mass. With stale constants, a mass shift would also have been a hidden friction shift.

**Mutation check.** In a temporary copy, each of these made `tests/test_model_consistency.py` fail: no refresh; refresh for lighter masses only; inertia not scaled; friction set on the cube only; derived constants not restored.

**One defect found and fixed.** If a reset raised because the model had been changed from outside, and the caller caught the error, `step` still ran on that model when an earlier reset had succeeded. Now `step` refuses until a reset succeeds. No recorded result was affected: collections stay identical.

## Known property: the start state

FetchPush lets the robot and cube settle for ten control steps when it is constructed, and PAWM does this with the nominal model. The start state therefore depends on the seed only, which is what makes configurations comparable. An environment compiled with shifted parameters settles slightly differently:

| Shift | Largest difference in the start state |
| --- | --- |
| mass 0.1 to 2.8 kg | 3e-8 (m or rad) |
| friction 0.7 | 0.07 mm (cube height) |
| friction 1.15 | 1.1 mm (gripper position), 0.013 rad (arm joints) |

This is a different but valid start state, not a stale constant. After a friction shift the resting cube therefore moves vertically by up to 0.07 mm, mostly in the first five steps. After a mass shift it does not move (0.02 µm, as in the nominal case).
