# Desorption branch in the measurement identity

Last updated: 2026-11-10

Scope: `observations.branch` (`adsorption`/`desorption`) becomes part of the
identity `(isotherm_id, adsorbate_id, branch, pressure_key)`. Uploads take an
optional branch column; NIST and unlabelled uploads go through
`domain.canonical.assign_branches`. Analytics, fitting and ML read the stored
adsorption branch.

## Schema

- `20261110_unified_baseline` regenerated from the ORM (`produce_migrations` +
  `render_python_code`, `user_module_prefix="schema_types."`, ruff format). The
  diff adds the `branch` column, `ck_observations_branch`, and `branch` in
  `uq_observations_identity` and `ix_observations_species_pressure`.
- Upgrading an empty SQLite database and running `compare_metadata`: no diff.
- The empty local database was renamed to
  `%LOCALAPPDATA%\ADSMOD\data\database.db.before-desorption-branch` (0 datasets,
  0 observations) and recreated at the regenerated baseline, now with `branch`.

## NIST before and after

Unit fixtures (`test_nist_branches_are_inferred_from_point_order`), four
single-species ISODB payloads:

| Fixture | Points (bar, source order) | Before | After |
|---|---|---|---|
| `loop` | 0.5, 1, 2, 4, 2, 1 | skipped, duplicate (1 and 2 bar repeat) | imported: 4 adsorption + 2 desorption |
| `step` | 0.5, 1, 1, 2 | skipped, duplicate | skipped, duplicate on the adsorption branch |
| `cycles` | 0.5, 2, 1, 1.5 | imported (all as adsorption) | skipped, `ambiguous_branch` |
| `falling` | 4, 2, 1 | imported (all as adsorption) | imported: 3 desorption points (desorption-only) |

Fixture totals: before 2 imported / 2 skipped, after 2 imported / 2 skipped.

Follow-up the same day: desorption-only series are allowed. A species needs two
distinct pressures on one branch, and a series that falls from its first point
is inferred as desorption throughout. The tables show the final rule.

The pre-unified backup (`database.db.before-unified-baseline`, read-only) kept
every NIST point in source order (`source_row == sequence_index + 1` for all
points), duplicates included. `nist_replay.py` rebuilds the
2,032 NIST experiments from it and runs them through the old rule (no branch)
and the new rule (`assign_branches`, then `normalize_experiment`):

| | Imported | Duplicate | Too few pressures |
|---|---|---|---|
| Before | 1,942 | 87 | 3 |
| After | 1,942 | 87 | 3 |

- No duplicate skip is resolved. All 87 are adjacent points at one pressure
  (77 records before the maximum, 11 at or after it); none is an
  adsorption/desorption pair at one pressure, because ISODB mostly publishes the
  desorption branch as its own record. Earlier notes cite 86; this replay
  counts 87, and the source of the one-record difference was not established.
- 42 imported records now carry a desorption branch (296 points): 41 records
  whose pressures fall from the first point (desorption-only, which the old
  model stored as adsorption) and 1 loop with a 3-point desorption branch.
- 0 records hit `ambiguous_branch`. Under the intermediate rule (two
  adsorption pressures required) the 41 desorption-only records were skipped
  and imports fell to 1,901.

Run: `app/server/.venv/Scripts/python.exe assets/QA/desorption-branch-2026-11-10/nist_replay.py <repo root> <backup .db>`.

## Automated checks

- `pytest app/tests/unit app/tests/backend -q -p no:cacheprovider`: 390 passed
  (383 before; new cases cover a hysteresis upload with shared pressures,
  same-branch duplicates and unknown labels, inferred upload branches and the
  ambiguous pattern, NIST inference, desorption-only storage (not fittable, no
  empty adsorption series), edit relabelling, and analytics series and
  uptake-at-pressure per branch; fitting recovers exact Langmuir parameters from
  the 7 adsorption points while the 4 shifted desorption points are ignored).
- `npm test`: 134 passed; `npm run lint` and `npm run build`: clean.
- `app/server/openapi/backend.json` regenerated with a throwaway
  `ADSMOD_STORAGE_ROOT` under `runtimes/cache/`.

## Live check

Backend `python -m server.cli` on port 6045 with an isolated
`ADSMOD_STORAGE_ROOT` under `runtimes/cache/`, in-app browser:

- `worksheet-both-branches.jpg`: an uploaded
  11-point loop with a branch column shows a Branch column and filter.
- `worksheet-desorption-filter.jpg`: the
  Desorption filter sends `branch=desorption` and lists 4 measurements.
- `plot-hysteresis.jpg`: desorption drawn as a separate
  dashed series with hollow markers.
- `edit-branch-collision-rejected.jpg`:
  relabelling the 0.8 bar desorption point as adsorption is rejected on save
  and the cell is flagged.
- `import-preview-inferred-branches.jpg`:
  the same loop without a branch column previews 4 inferred desorption points,
  a Branch column, and a `branches_inferred` warning.

The server was stopped, port 6045 was confirmed free, and the throwaway root
was deleted.

## Remaining limitations

- Inference relies on source order. In an unlabelled upload, a replicate row
  placed after the pressure maximum is read as desorption (a warning is shown).
- A file listed in falling pressure without a branch column is stored as
  desorption (with a warning); map the column if it is really adsorption.
- Desorption-only experiments are stored and plotted but cannot be fitted.
- Desorption is stored, listed and plotted but not fitted, compared on
  dashboards by default, or used for ML.
- A live NIST acquisition was not rerun; PostgreSQL was not run.
