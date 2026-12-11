# ADSMOD end-to-end QA report — 2026-11-30

Branch `develop` @ `82c3c781`. Built bundle (rebuilt from current source), single FastAPI
process on `127.0.0.1:6045`, fresh SQLite database under a throwaway storage root
(`runtimes/cache/qa-e2e-20261130`, deleted afterwards). Driven through the Claude
built-in browser (Chromium) at 1440×900, 1100×800 and 375×812. Files were handed to the
real `<input type=file>` through a `DataTransfer` object (no native file chooser is
available to the automation); every later step used the UI. ML extension installed
(torch 2.10 + CUDA). No code was modified.

## 1. Overall assessment

**Verdict: usable for its core single-user workflow; not release-clean.**

The core scientific path is sound and verified on actual outcomes, not just success
messages. Import → validate → store → edit → fit gives numerically correct results:
Langmuir parameters were recovered within 2 % of the generating values, unit conversions
are exact, and branch inference is right. Persistence, deletion cascades, stale marking,
and job tracking all held up after reloads.

The defects cluster in three areas:

- **Import robustness.** Valid scientific files are rejected by default (three-decimal
  numbers), and errors are attributed to the wrong species.
- **Silent data loss** in the deep-learning dataset builder.
- **Navigation and accessibility gaps.** Settings and Docs are unreachable below
  1181 px, and the import modal loses focus.

None of them corrupts stored data, so there is no Critical finding. Three are High
because they either block common valid input or silently discard data.

## 2. Feature coverage

| Area | Result | Notes |
|---|---|---|
| Home overview counts | Pass | Counts matched the database after each step (datasets, experiments, species, materials). |
| Dataset import: CSV happy path | Pass | 3 experiments / 30 points; bar→Pa and mmol/g→mol/kg stored correctly. |
| Import: empty file, wrong extension, invalid values | Pass | Clear, row-specific errors; save blocked. |
| Import: hysteresis (branch inference) | Pass | 5 adsorption + 4 desorption points, with a warning. |
| Import: wide multi-species file | **Fail → workaround** | H-1 and H-2; saved only after forcing the decimal separator. |
| Import: duplicate dataset name | Partial | Rejected, but only at the final Save (L-group). |
| Import wizard keyboard / focus | **Fail** | M-1. |
| Dataset list: search, sort, origin filter | Pass | |
| Dataset explorer: table/plot, keyboard navigation, deep link | Pass | |
| Dataset edit: validation, save, persistence | Pass | Values persisted across reload; HTML in text is escaped. |
| Edit: "Go to" issue link | **Fail** | M-2. |
| Dataset delete + cascade | Pass | Counts in the dialog were correct; session removed; API returns 404. |
| Fitting wizard: validation (name, models, iterations, bounds) | Pass | |
| Fitting results correctness | Pass | k = 1.832 (true 1.8), q_sat = 4.966 (true 5.0); hysteresis fit used only adsorption points. |
| Fitting: stale marking, list filters, delete | Pass | |
| Fitting warnings text | Partial | M-5. |
| Model catalog: enable/disable, bound validation, persistence | Pass | Minor: L-group (clipped inputs, Restore defaults). |
| DL: training dataset build | **Fail (silent)** | H-3. |
| DL: training run, live dashboard, survives navigation | Pass | |
| DL: stop training | Partial | M-6 (finished run recorded as cancelled). |
| DL: checkpoints list | Pass | Resume training not exercised. |
| Dashboards overview / explore, drill-down, bad URL params | Pass | |
| Sources: NIST availability, bounded fetch, continuation | Pass | 5 + 5 species stored, "5 already stored" on the second run, visible in Datasets. |
| Sources: PubChem auto-enrichment | Pass (observed) | Runs automatically after import. |
| Settings: autosave, validation, persistence, enforcement | Pass | `.csv`-only setting enforced by both the client and the server. |
| Docs page and anchors | Pass | All in-app `#anchors` exist. |
| Theme switch + persistence | Pass | |
| 404 / bad IDs | Pass | Minor: wrong page title (L-group). |
| Responsive ≤ 1180 px | **Fail** | H-4. |
| **Untested** | — | Database switching (Settings › Database); NIST isotherm and material bulk fetch; targeted NIST fetch; COD structure search/import; PubChem manual lookup; Excel (.xls/.xlsx) parsing; identity review / merge; resume-from-checkpoint; fitting cancellation (fits finished in under 1 s); concurrent tabs; very large files; screen-reader pass. |

## 3. Findings by severity

There are no Critical findings.

### High

**H-1. Decimal auto-detection rejects ordinary three-decimal values.**
Repro:
1. Import a CSV with a value like `1.500`, `2.000` or `1.013` in a numeric column.
   The default decimal separator is "Detect automatically".
2. Validate. Each such value fails with "'1.500' is ambiguous; select decimal-point or
   thousands-point explicitly", even when the same column contains `0.364` and `0.923`.

Impact: any file exported with fixed three-decimal formatting is blocked by default. The
workaround sits under the collapsed "Advanced" section.
Cause (confirmed): [`common/units.py:69-77`](../../../../app/server/common/units.py) decides
per value, with no file- or column-level context.

**H-2. Wide multi-species import attaches errors to the wrong species.**
Repro: import `experiment,P_bar,uptake_CO2,uptake_N2,...` where a `uptake_CO2` cell
fails. The observation table marks the **N2** point from that row as Error with the
CO2 message, and the CO2 point at that pressure disappears.
Evidence: `01-multispecies-error-misattribution.jpg`.
Cause (confirmed):
[`dataset-import-wizard.component.ts:807-810`](../../../../app/client/src/app/features/source/dataset-import-wizard.component.ts)
matches issues to observations by `source_row` only. Wide rows produce one observation
per species.

**H-3. The training-dataset builder silently drops experiments.**
Repro:
1. Deep Learning › Data processing.
2. Select `hysteresis` + `langmuir_good` (4 single-species experiments, 35 adsorption
   points).
3. Configure build → Build.

The UI reports "Training dataset built successfully. (1 train, 1 val)": half of the
experiments are gone and nothing says why. The log shows "Aggregated dataset has 4
experiments", then 2 saved records.
Cause (confirmed during remediation; the `dropna()` suspicion was wrong):
`TrainValidationSplit.remove_underpopulated_classes` drops every adsorbate–adsorbent
pair that occurs in only one experiment (N2/Zeolite 13X and CH4/MOF-5 here), and the
builder never reports it.

**H-4. Settings and Docs are unreachable at viewport widths ≤ 1180 px.**
Repro: resize to 1100×800 (or a phone). The top navigation shows only Home / Sources /
Datasets / Dashboards / Modeling, and the Settings and Docs links render at 0 px width.
Evidence: `08-1100px-no-settings-docs.jpg`.
Cause (confirmed): [`ui-consistency.css`](../../../../app/client/src/ui-consistency.css)
`@media (max-width: 1180px) { .console-sidebar-footer { display: none } }` has no
replacement entry point.

### Medium

**M-1. Import modal loses focus; Escape stops working.**
After "Validate and preview series", the clicked button is removed, focus falls to
`<body>`, and Escape no longer closes the dialog. Tab moves to the "Jobs" button behind
the modal: there is no focus trap, despite `aria-modal="true"`. Escape works on the
Preview step.

**M-2. Dataset edit: "Go to" on a validation issue does nothing.**
Repro: Edit dataset, set a pressure to `-5`, then Save changes. The banner reads "1 value
needs attention … Go to". Clicking Go to (tried twice) neither scrolls to nor focuses
the invalid cell, which stays below the fold.
Cause (suspected): `goToIssue` sets `focusLocation`, but nothing acts on it when the
experiment is already selected
([`dataset-details-page.component.ts:496`](../../../../app/client/src/app/features/datasets/dataset-details-page.component.ts)).
Evidence: `03-edit-goto-does-not-navigate.jpg`.

**M-3. Missing units are reported one at a time, once per row.**
Leaving both uptake and temperature units blank gives 30 identical "temperature unit is
unknown" errors. After fixing that, a second validation gives 30 "uptake unit is
unknown" errors. Step 2 does not flag required units before validation. Column-name
hints `temperature_K` and `uptake_mmolg` are not detected (while `pressure_bar` is), and
chosen units are not remembered between imports.
Evidence: `02-unit-errors-one-at-a-time.jpg`.

**M-4. Deep-learning processing wizard: mislabelled fields.**
- "Validation %" holds a fraction (0.2 = 20 %; the backend allows 0.05–0.5).
- "Max Uptake (mol/g)" is actually mmol/g; the builder converts uptake to mmol/g
  ([`builder.py:115`](../../../../app/server/services/data/builder.py)). The label is off by
  ×1000.
- "SMILE Length" should be "SMILES length".
- "Configure build" and "Open Training Setup" look enabled but stay disabled until a row
  is selected, and nothing tells the user to select one.

Evidence: `06-dl-processing-wizard-labels.jpg`.

**M-5. Bound-hit warnings mix units.**
Temkin reports "Parameter 'k' reached its lower search bound (0.0002)" next to
"k = 20 bar⁻¹". It's the same value (2×10⁻⁴ Pa⁻¹), printed in canonical units without a
unit ([`fitting.py:413-416`](../../../../app/server/services/modeling/fitting.py)). This
data-derived bound also isn't in the Review step's "effective parameter bounds" table,
which shows 1E-16.

**M-6. A finished training run is recorded as cancelled.**
Stop was clicked as epoch 50/50 completed. The log says "Training cancelled", and the
job shows `status: cancelled, progress: 100`, but a full 50-epoch checkpoint was saved.
Evidence: `07-training-completed-then-cancelled.jpg`.

### Low

- **Next button moves under the cursor.** Fitting wizard: after correcting an invalid
  Max iterations value, the first Next click is lost. The error text disappears on blur
  and moves the button about 30 px between mousedown and mouseup.
- **Restore defaults does nothing on an invalid draft.** In the model catalog, it leaves
  `-1` and the error in place; the only recovery is a reload.
- **Clipped bound inputs.** The model-catalog bound inputs are 69 px wide and clip
  `1000000` to "10000C" at 1440 px (`05-…jpg`).
- **Plural copy:** "Saved 1 experiments", "1–12 of 13 speciess".
- **Wrong page title:** the not-found page's tab title is "Datasets · ADSMOD".
- **"Retry" on a missing session:** a deleted fitting session's deep link offers a Retry
  button.
- **Misleading message:** a single blank uptake cell is reported as "Uptake series is
  empty for this experiment".
- **Late duplicate-name check:** a duplicate dataset name is only rejected at the final
  Save; the name pre-filled in step 2 gives no warning.
- **Orphaned generic material:** generic-name materials described as "kept with this
  dataset" survive as Unused after that dataset is deleted.
- **Premature count:** Home counts "1 trained model" while the first run is still in
  progress.
- **Rounded temperature:** the experiment navigator shows `323.15 K` as `323.1 K`.
- **Accessibility nits:**
  - The "Model Type" select and the PubChem / COD query inputs have no accessible label.
  - The three NIST "Fetch" buttons share one name.
  - The import step-2 description field and the dataset-wide constant fields are
    unlabelled.
- **Unlabelled training:** training was allowed on a 1-sample train split with no
  warning.

## 4. Suspected root causes (summary)

| Finding | Location | Confidence |
|---|---|---|
| H-1 | `app/server/common/units.py` `normalize_decimal_separators` — per-value heuristic | Confirmed |
| H-2 | `dataset-import-wizard.component.ts` `toExplorer` — issue match by `source_row` only | Confirmed |
| H-3 | `TrainValidationSplit.remove_underpopulated_classes` drops singleton pairs; the builder reports nothing | Confirmed |
| H-4 | `ui-consistency.css` media query ≤ 1180 px hides `.console-sidebar-footer` | Confirmed |
| M-1 | Validate button unmounted while focused; modal has no focus trap / Escape at dialog level | Likely |
| M-2 | `goToIssue` → `focusLocation` not consumed for the current experiment | Suspected |
| M-4 | Labels in `dataset-processing-wizard.component.ts:41,46` | Confirmed |
| M-5 | `_bound_warnings` formats canonical bound without unit | Confirmed |
| M-6 | Stop request not reconciled with a completed final epoch | Likely |

## 5. Remediation plan (in priority order)

1. **H-1:** infer the decimal convention per column (or per file) in auto mode. Any
   value with a leading `0.` or more than three decimals settles it; only error when a
   column is truly ambiguous, and then name the column once, not once per row. Add a
   regression test with `1.500`.
2. **H-3:** have the builder report excluded experiments and the reason (missing SMILES,
   out of bounds, too short). Show "N of M experiments used" in the success banner and
   in the dataset metadata.
3. **H-2:** match issues by `(source_row, column/species)`. The backend issue already
   carries `column`; fall back to row-level only for row-wide errors.
4. **H-4:** below 1180 px, surface Settings and Docs in the top bar (icon buttons or an
   overflow menu). Add an E2E check at 1024 px.
5. **M-1:** move focus to the step heading or result summary after each wizard step,
   trap focus in the dialog, and handle Escape on the dialog element.
6. **M-2:** make Go to scroll the target cell into view and focus it, even when the
   experiment is already selected.
7. **M-3:** validate required units in step 2. Collapse identical per-row issues into
   one message ("30 rows: temperature unit unknown"). Detect `_K` / `_mmolg`-style
   suffixes, and remember the last units used.
8. **M-4 / M-5:** fix the labels (Validation fraction, Max uptake (mmol/g), SMILES
   length). Explain the disabled build/setup buttons. Print bound warnings in display
   units, and show data-derived bounds in the Review table.
9. **M-6:** when Stop arrives after the last epoch finishes, record the run as
   completed.
10. **Low items:** batch them into one UI-polish pass.
11. **Then cover the untested areas:** database switching, bulk NIST isotherms, COD,
    Excel input, identity review, resume training.

## Remediation status (2026-11-30)

The High findings are fixed on `develop`. Each was re-verified in the browser on a
fresh isolated database with the same inputs that failed:

| Finding | Commit | Fix | Browser re-check |
|---|---|---|---|
| H-1 | `fae73080` | In auto mode the decimal separator is resolved once per file from the mapped numeric columns. Files with no deciding value, or contradictory ones, keep the per-value check. | The multi-species file with `1.500` and `2.000` validates in auto mode: 12 observations, `1.500` read as 1.5. |
| H-2 | `546f71a4` | Row errors from a species uptake column carry `adsorbate` (also prefixed to the message), and the wizard matches issues on row and species. The OpenAPI snapshot is regenerated; it also picked up earlier fitting-schema drift. | With `abc` in one CO2 cell, the issue reads "row 4: CO2: …", and the N2 point from that row is Valid. |
| H-3 | `ba33c09a`, `84e9e167` | The builder counts exclusions per stage. The success or failure message states how many experiments were left out and why. Behaviour is unchanged. | "1 of 3 experiments was excluded: 1 with an adsorbate-adsorbent pair found in no other experiment (the train/validation split needs at least two)." |
| H-4 | `ef8df43e` | Below 1180 px, Docs and Settings sit in the brand row; they are icon-only at phone width and named by their `aria-label`. | Visible and working at 1100 px and 375 px; 1440 px unchanged; no horizontal overflow. |

Medium and Low findings are not addressed.

New observations during re-verification, not yet investigated:

- **Redirect after restart:** right after a backend restart, one hard load of
  `/modeling/deep-learning/processing` redirected to `/datasets`. It did not reproduce
  on the next load; possibly a capability-guard race while the ML extension registers.
- **Close button needed a second click:** once, the import wizard's × button needed a
  second click to close after a validation result.

## Evidence

Screenshots in this folder (`01-…` to `08-…`). Test inputs were generated synthetic
Langmuir data (q = q_sat·K·P / (1 + K·P), ±1 % noise), so expected parameters are known
exactly.
