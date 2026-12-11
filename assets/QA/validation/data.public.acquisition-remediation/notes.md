# Acquisition remediation validation, 2026-11-10

Revision: `develop` at `c59af11d`. Isolated backend on port 6045 with
`ADSMOD_STORAGE_ROOT=runtimes/cache/qa-acq-remediation` (SQLite), real NIST,
PubChem and COD, `sync_max_records_per_run` = 30.

## Bounded live runs (`live_runs.py`, `live_runs.json`)

| Run | Processed | Imported | Skipped | Failed | Pending |
|---|---|---|---|---|---|
| NIST experiments 1% (1) | 30 | 17 | 13 | 0 | 370 |
| NIST experiments 1% (2) | 30 | 16 | 32 | 0 | 370 |
| NIST guest 20% | 30 | 30 | 0 | 0 | 61 |
| NIST host 5% | 30 | 30 | 0 | 0 | 437 |
| PubChem enrich (1) | 30 | 30 | 0 | 0 | 8 |
| PubChem enrich (2) | 8 | 8 | 0 | 0 | 0 |
| COD bulk | 30 | 0 | 30 | 0 | 4 |

- **The cap holds.** Every manual run stopped at 30 records and reported the rest as `pending_count`. The second PubChem run finished the remaining 8 without refetching the first run's resolved species.
- **The exclusion bug, and its fix.**
  - Run 2 refetched 12 of the 13 records that run 1 had settled as permanent (wt% without molar mass, `% Volume Adsorbed`).
  - Cause: exclusions are stored in source case, but they were compared with normalized identifiers.
  - Fixed in `c59af11d`. After a restart, a third 1% run refetched 0 of the 15 earlier exclusions and imported 29 new isotherms.
- **COD outcomes are timed negative results.** Out of 30 materials, 28 were not found and 2 had no exact name match. All 30 are stored with a 30-day retry time.

## Upload safeguards (API and wizard on the built bundle)

`qa-ambiguous.csv` has a `pressure (mpa)` header and a species with two different SMILES.

- **Before choosing a unit.** Preview detects no pressure unit; mmol/g and K are still detected. Validate asks for the unit explicitly instead of silently using MPa.
- **After choosing MPa in the wizard.** Validation shows one blocking error: "Species 'CO2' in experiment 'EXP-1' has conflicting SMILES values: 'O=C=O' and 'C(=O)=O'."
- The Acquire page renders with no console errors.

## Test suites

- **Unit, backend and persistence:** 371 passed (`app/tests`, excluding `e2e`).
- **E2E against the isolated backend:** 27 passed and 6 failed, after rebuilding the bundle, which was older than `4ffd410e`.
  - The failures are stale expectations from earlier UI redesigns: a page title of 'ADSMOD Adsorption Modeling' (it is now 'Home · ADSMOD'), the old homepage markup, and `.dataset-row-facts dd` on the dataset list.
  - In the failing import test, validation reached "Valid" and the save completed before the stale list selector.
  - These failures were not re-run on the pre-remediation revision.

## Not covered

- PostgreSQL was not run; no connection is configured.
- Exponential transient backoff was not implemented (see `public_data.md` retry rules).
- Benchmark wall times were measured while the live runs and e2e tests ran at the same time (`../acquisition_bench/report.md`).
