# ADSMOD end-to-end QA — 2026-11-19

Branch `develop` @ `e59a03e7`. Frontend bundle rebuilt from current sources (the shipped `dist` predated six UI commits). Backend served on `127.0.0.1:6045` with an isolated `ADSMOD_STORAGE_ROOT` (deleted afterwards). Tested in the Claude desktop in-app browser (Chromium, browser locale `it-IT`), at 1440×900 and 375×812, in the dark and light themes. External providers (NIST, PubChem, COD) were reached live. Deep learning was installed (CUDA, RTX 3060).

Test data was synthetic, with known ground truth: pure Langmuir isotherms (Exp B: qsat 3.5 mol/kg, K 8e-6 Pa⁻¹; Exp C: qsat 6, K 3e-6), a hysteresis loop, a two-species file, malformed and replicate files, an empty file, and a 400-experiment / 10,000-point file with 1 % noise.

## 1. Verdict

**Conditionally ready for single-user, English-locale, small-to-medium datasets. Not ready for general release.**

The scientific core works. Imports are stored exactly, fitted parameters recover the ground truth to 4–5 significant figures, unit conversion and interpolation are correct, and the delete, stale and concurrency guards all hold. The release blockers are:

- numbers can be misread depending on the browser locale;
- fitting session pages and endpoints slow down as experiment counts grow;
- a one-click path deletes a source dataset from the Deep Learning page.

## 2. Feature coverage

| Area | Result | Notes |
|---|---|---|
| Import wizard: CSV, auto-detection, units, mapping | Pass | Units and columns detected at 88–100 %; stored values match the file exactly |
| Import validation: bad, empty, replicate, mixed-temperature, hysteresis, multi-species | Pass | Blocking errors are correct; some messages are imprecise (L5) |
| Duplicate dataset name (case- and whitespace-insensitive) | Pass | Rejected only at the final step (L3) |
| Dataset explorer: table, plot, keyboard navigation, deep links, not found | Pass | No column labels distinguishing source from canonical values (L1) |
| Dataset edit: validate, cancel/discard, save, persistence | Pass, with a defect | "abc" is rewritten to "NaN" (M4) |
| Dataset delete: impact summary, cascade, running-fit guard (409) | Pass | |
| Fitting wizard: readiness, mixture exclusion, model filters, settings validation | Pass | |
| Fit correctness (parameters, best model by AICc) | Pass | Langmuir qsat 3.500 / 6.000, k 0.8 / 0.3 bar⁻¹ |
| Large fit (400 × 8 = 3,200 fits) | Pass, with slow pages | 2 min 58 s; 3,196 ok, 4 Dual-Site Langmuir failures with clear reasons (H2) |
| Cancel fit, concurrent-session block, running-session delete block | Pass | Cancel discards all partial results (M3) |
| Stale-session marking after a data edit | Pass | |
| Model catalog: bounds validation, save, disable; propagation to wizard | Pass | Input fields too narrow (L9) |
| Dashboards: overview counts, explore filters, URL state, uptake-at-pressure, units | Pass, with defects | Values verified by hand (M5, H1) |
| Sources: NIST targeted search and fetch, PubChem search, COD search | Pass | Result list goes stale after a fetch (L7) |
| Deep learning: build, train, dashboard, checkpoint, resume | Pass, with defects | M6, H3, L10 |
| Settings: autosave, validation, effect on upload | Fail | M1 |
| Docs (/help anchors), 404 page, theme persistence, Jobs panel | Pass | |
| Responsive at 375 px (12 routes) | Pass | No page-level horizontal overflow |
| **Partially tested** | | NIST bulk fetch and resume; COD import and structure linking; PubChem bulk and 3D conformers; per-session bound overrides; Excel import; Database switch; Deep learning install/uninstall in Settings |
| **Not tested** | | Native `confirm()` paths (the embedded browser auto-declines them); file picker (files were injected through `DataTransfer`); multiple simultaneous users; scheduled NIST sync |

## 3. Findings

### High

**H1. Number formatting depends on the browser locale, and is inconsistent across pages.**
- *Reproduce*: use a browser with an `it`/`de`/`fr` locale and open a fitting session.
  - The session shows `k 100 ± 40,093 bar⁻¹` (meaning 40.093) and `AICc -236,582`.
  - The import wizard on the same browser shows `1,000–1,000,000 Pa` with commas as thousands separators.
  - The dashboard shows `MEASUREMENTS 10.069` (meaning 10,069) next to `UPTAKE 0.001699–9.167`.
  - Dates appear as both `19 nov 2026` and `Nov 19, 2026`.
- *Impact*: scientific results are ambiguous to an English-speaking reader; "40,093" can be read as forty thousand.
- *Root cause*: [`session-format.ts:27`](../../../../app/client/src/app/features/modeling/fitting/session-format.ts) and `sources-page.component.ts:534` use `Intl.NumberFormat(undefined)`; `overview-view.component.ts:120`, `info-modal.component.ts:81` and `acquire-view` use bare `toLocaleString()`. `dataset-details-page.component.ts:49` and `dataset-import-wizard.component.ts:48` hard-code `'en-US'`. The document is `lang="en"`.

**H2. Fitting session pages slow down sharply as experiment counts grow.**
- *Reproduce*: fit the 400-experiment dataset, then open the session.

| Request | State | Time | Payload |
|---|---|---|---|
| `GET /fitting/sessions/{id}` | idle | 2.8 s | 3.2 MB |
| `GET /fitting/sessions/{id}` | fit running | 6–36 s | — |
| `GET /fitting/sessions` (list, 3 sessions) | idle | 3.4 s | — |
| `/datasets` (comparison) | — | ~20 ms | — |

- The session page needs 5.4 s to render and builds about 64,000 DOM nodes (3,622 table rows, no pagination).
- During a run, **Cancel fitting** appears only after about 4.6 s, because the page waits for this request.
- *Root cause*: `_session_staleness` ([services/fitting.py:875-889](../../../../app/server/services/fitting.py)) runs on every detail **and list** request. It calls `datasets.fitting_series()` once per experiment, and each call issues about 5 eager-load queries, so a 400-experiment session costs about 2,000 queries. These compete with the CPU-bound fit thread. `fitted_order.index()` inside the sort key is also O(n²).

**H3. The Deep Learning page can delete a source dataset in one click.**
- *Reproduce*: open Modeling → Deep Learning → Data processing and click 🗑️ ("Delete Dataset") on a source row.
- This calls `DELETE /datasets/{id}`, which removes the canonical dataset with all its experiments and fitting sessions.
- The only protection is a native `window.confirm`, with no impact summary ([dataset-builder-card.component.ts:252-262](../../../../app/client/src/app/features/training/components/dataset-builder-card.component.ts)). The Datasets page, by contrast, states the counts of experiments, measurements and sessions that will be removed.
- The page is about preparing training inputs, so users won't expect it to destroy source data. In the embedded browser `confirm()` returns false, so the button silently does nothing.

### Medium

**M1. Settings autosave persists edits the UI says were not saved.**
- *Reproduce*: in Settings → Data import, untick `.csv`, `.xls` and `.xlsx` one after another.
- The UI shows "Correct the highlighted values to save", but the server has already stored `allowed_extensions: [".xlsx"]` from the intermediate state.
- Uploading a CSV then fails with "Unsupported file type '.csv'. Allowed file types: .xlsx."

**M2. The Temkin bound warning is misleading and fires on most fits.**
- The UI shows `k = 100 bar⁻¹` alongside "Parameter 'k' reached its lower search bound (0.001)", while the configured bounds are 1e-16…1e6.
- *Root cause*:
  - `fitting.py:351-352` silently raises the lower bound to 1/p_min.
  - `_bound_warnings` (`fitting.py:413`) prints the bound in canonical Pa⁻¹ with no unit, while the result is displayed in bar⁻¹.
- The warning fired on 329 of 400 Temkin fits (82 %), which turns it into noise.

**M3. Cancel discards all partial results.**
- After cancelling at 41 % (162 of 400 experiments fitted), the session shows 0/0 results.
- The stored log still lists "Best model: …" for those 162 experiments.
- Either keep the completed experiments or state clearly that the results were discarded.

**M4. The dataset worksheet rewrites invalid input as "NaN".**
- *Reproduce*: in Edit dataset, type `abc` in an uptake cell and press Tab. The cell now reads `NaN`.
- Errors and `aria-invalid` appear only after clicking Save. Validation then works correctly and nothing is persisted.

**M5. Dashboards include desorption points, contrary to the documentation.**
- The overview uptake range ends at 9.167 mol/kg, which is a desorption point of `hyst`; the adsorption maximum is 9.091.
- The measurement count also includes desorption points.
- `operations/workflows.md` states that dashboards use the adsorption branch.

**M6. Training dataset build drops experiments without saying so.**
- QA Langmuir has 3 experiments; the build reports "1 train, 1 val" and gives no reason for the missing one, in the UI or in the log.
- Training then runs on one sample (R² −2.1) with no warning.

### Low

1. The measurement table repeats the headers `PRESSURE [Pa] | UPTAKE [mol/kg]` for source and canonical values with nothing to tell them apart.
2. "Saved 1 experiments".
3. Some conflicts are reported only after completing every wizard step:
   - duplicate dataset name (import wizard);
   - "A fitting session is already running" (fitting wizard).
4. A single invalid experiment blocks the whole import; there is no option to skip it.
5. Imprecise import error messages:
   - a missing temperature is reported as "Measurement must be finite";
   - "Experiment 'Rep' contains inconsistent temperature k values" exposes a field name.
6. The column-mapping step offers "Group experiments by pressure/uptake".
7. NIST targeted search keeps showing "Available" with selectable checkboxes for just-fetched isotherms until the search is re-run.
8. In Explore, the isotherm table has no experiment-name column, so the 400 `big` rows are indistinguishable.
9. Model bound inputs (70 px) clip `1000000` to `10000C`.
10. Deep Learning wizard labels:
    - "Validation %" holds `0,2`, a fraction;
    - "Max Uptake (mol/g)" uses a unit found nowhere else in the app;
    - "SMILE Length" is a typo;
    - Configure build is disabled with no hint that a row must be selected.
11. The unsaved-changes guard uses native `window.confirm` (`unsaved-changes.guard.ts:14`), while Cancel on the same page uses the in-app dialog. The fitting wizard has no guard at all.
12. Readiness copy says "exclude them from this session" when every experiment is ineligible, and no exclude option is shown.
13. The fitting-settings docs mention "display units"; the wizard has no such control.
14. `favicon.ico` returns 404 on every navigation.
15. The temperature-coverage chart hides bins with a count of 1 next to a bin of 400 (linear axis).
16. Every import sends species names to PubChem automatically, with no opt-in.
17. `aria-invalid` is missing on invalid model bounds and on Max iterations.
18. "Activated carbon" is described at import as "kept with this dataset", but it survives the dataset's deletion as an unused record.

## 4. Remediation plan (priority order)

1. **H1** — Centralise number and date formatting in one shared formatter pinned to the UI locale (`en-US`), or to an explicit user setting. Replace every `Intl.NumberFormat(undefined)` and bare `toLocaleString()`. Add a unit test that runs under an `it-IT` locale.
2. **H2**
   - Compute staleness in bulk: one query fetching fingerprints for all experiment IDs, or store a dataset content revision and compare it.
   - Drop staleness from the list endpoint, or cache it.
   - Paginate or virtualise per-experiment results on the session page.
   - Render the header and Cancel button from the light job status before the detail request returns.
3. **H3** — Remove source-dataset deletion from the Deep Learning page, or route it through the shared `dataset-delete-dialog` with its impact summary.
4. **M1** — Validate the whole section before autosaving, or debounce, so an intermediate invalid state can't be persisted. Show what is actually saved.
5. **M2** — Show the effective search interval in display units, or drop the hidden 1/p_min floor and flag it in the model description. Suppress the warning when the bound is data-derived and expected.
6. **M3, M6** — Persist completed experiments on cancel and label the session "Cancelled (partial)". Report dropped experiments, with reasons, in the build result. Warn when there are fewer than N training samples.
7. **M4, M5** — Keep raw text in worksheet cells and validate inline. Restrict dashboard aggregates to the adsorption branch, or update the docs.
8. Low items: batch the copy and accessibility fixes (1, 2, 5, 10, 12, 13, 17), then the UX ones (3, 4, 7, 8, 9, 11).

## Evidence

All findings are reproducible with the steps above. API timings were measured with `curl` against the live backend. Fit correctness was checked against the generating parameters. Code references are at `e59a03e7`.
