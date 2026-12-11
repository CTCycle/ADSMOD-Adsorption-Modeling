# Acquisition remediation re-verification on `440622ef`

Why: the unified-measurement rewrite (`8af8f2d8` to `440622ef`) changed the NIST and upload
persistence path after the remediation was validated on `c59af11d`. Same method as
[`notes.md`](notes.md): isolated backend on port 6045, fresh SQLite under
`runtimes/cache/qa-acq-reverify` (deleted afterwards), real NIST, PubChem and COD,
`sync_max_records_per_run` = 30, script `live_runs.py`, output
`reverify_440622ef.json`. No source change was needed.

## Results

| Gate | Result |
|---|---|
| Test suites (unit, backend, persistence; e2e excluded) | 400 passed |
| Cap | Every manual run stopped at 30 and reported `pending_count` (NIST 370/61/437, PubChem 10 then 0, COD 4) |
| NIST exclusions | Run 1: 16 imported, 14 permanent exclusions. Run 2: 30 fetched (27 imported, 3 new exclusions), 0 of run 1's exclusions refetched |
| PubChem | Run 2 resolved only the remaining 10; no resolved species refetched |
| COD | 30 materials, all timed negative results (no unique exact match), none linked |
| Idempotency | Targeted re-request of 5 imported NIST isotherms: 5 skipped; isotherms, observations, components and isotherm provenance unchanged (43 / 1,140 / 44 / 43). The 4 new `source_records` rows were the referenced compounds and materials (by design), with no duplicate identities |
| Branches | All 1,140 stored observations carry a branch (`adsorption`) |
| Upload units | `pressure (mpa)` header: preview declares no unit; validate blocks with "The pressure unit is unknown; choose it explicitly." |
| Conflicting species | With MPa chosen, validate blocks on CO2's conflicting SMILES (`O=C=O` vs `C(=O)=O`) |

## Not covered

PostgreSQL (no server configured), e2e and browser suites, benchmark timings.
