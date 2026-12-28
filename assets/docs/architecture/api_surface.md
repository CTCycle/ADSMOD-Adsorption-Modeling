# API surface

Last updated: 2026-12-28

ADSMOD exposes one FastAPI backend. Liveness and readiness are available at
`/health/live` and `/health/ready`; there are no service-specific health
aliases or unversioned API aliases.

## Versioned API

The unified backend serves all versioned routes under `/api/v1`:

- `/system/capabilities`, `/system/configuration` and `/system/status` (backend CPU, memory including spawned training workers, database size)
- `/jobs`: read-only unified list of acquisition, fitting and training jobs
- `/datasets/*`, including the unit catalog (`GET /supported-units`) and
  user-defined units (`POST /units`, `DELETE /units/{unit_id}`). Import
  validation reports an unusable unit once as an `unsupported_unit` error. A
  unit saved without a conversion factor is a label only and is never converted.
  Dataset management: `GET /datasets` (summaries with experiment, measurement,
  material, and species counts and `last_update`), `GET /datasets/{id}`,
  `PATCH /datasets/{id}` (atomic edit change set; field-specific issues return
  HTTP 422 with `detail.issues`), `GET /datasets/{id}/delete-impact`,
  `DELETE /datasets/{id}`, `GET /datasets/{id}/experiments` (paginated with
  `offset`, `limit`, `q`, `adsorbent_id`, `adsorbate_id`, temperature range,
  `edited_only`), `GET /datasets/{id}/experiments/{experiment_id}`, and
  `GET /datasets/{id}/experiments/{experiment_id}/observations`
  (`order=pressure|source`, optional `adsorbate_id` for one species, optional
  `branch=adsorption|desorption`; pressure order lists the adsorption branch
  first). An experiment lists its species as `components` (`position`,
  `adsorbate_id`, `name`) and counts `desorption_count`; observation rows carry
  `adsorbate_id`, `branch`, and `gas_mole_fraction`. Edits replace a species by
  `position` and set `branch` and `gas_mole_fraction` per measurement; a
  relabel that gives a species two uptakes at one pressure on one branch, or
  leaves it fewer than two pressures on any branch, returns 422. Import mappings
  accept `gas_mole_fraction` and `branch` column roles,
  `species_columns[].mole_fraction_column`, and `duplicate_policy`
  `reject|average`; validation previews report each point's `branch`, the
  experiment's `desorption_count`, and `branch_assignment`
  (`explicit|inferred`), plus a `branches_inferred` warning or an
  `ambiguous_branch` error when branches are inferred from file order.
- `/materials` and `/species` (list, detail with the datasets that use the
  entity, and `DELETE`, which returns HTTP 409 while experiments reference it)
- `/public-data/*` (NIST, PubChem, and COD provider catalog, acquisition, and
  COD structures)
- `/fitting/*`, dataset-level fitting sessions and global model defaults:
  - `GET /models` (catalog with `enabled`, effective `lower`/`upper`,
    `canonical_lower`/`canonical_upper`, `unit`, `customized`),
    `PUT /models/{key}` (`enabled` and per-parameter bounds in canonical units,
    Pa and mol/kg), `POST /models/{key}/reset`
  - `GET /datasets/{id}/readiness` (eligibility, inverse-sigma availability,
    model incompatibility)
  - `GET /sessions` (`query`, `status[]`, `dataset_id`, `model`, `created_from`,
    `created_to`, `sort=created_at|name|status`, `direction`, `page`,
    `page_size` up to 100; returns `{items, total, page, page_size}`),
    `POST /sessions` (`name`, `dataset_id`, `models`, `optimizer`,
    `max_evaluations`, `weighting`, `parameter_overrides`, `display_units`,
    optional `skip_ineligible`;
    returns `session_id`, `job_id`, `poll_interval`), `GET /sessions/{id}`, and
    `DELETE /sessions/{id}` (204; 409 while running)
  - `GET /sessions/{id}/curves?experiment=<name>` (measurements, fitted curves
    and residuals of one experiment in the session display units; when the data
    changed after the fit, only the curves and a `stale_reason`). The session
    itself never carries curves
  - `GET /jobs/{job_id}` and `DELETE /jobs/{job_id}` for polling and cancel

  A session fits all experiments of exactly one dataset. Start returns 400 when
  any experiment is ineligible (unless `skip_ineligible` is true, which fits the
  eligible ones and records the rest, with reasons, in
  `configuration.skipped_experiments`; 400 when none is eligible), a model is disabled, unknown, or incompatible,
  `inverse_sigma` weighting lacks uncertainties, or a display unit is unknown or
  needs a molar mass (mg/g, g/g, wt%). Global defaults replace the
  canonical `ModelSpec` bounds inside the solver (data-driven heuristics still
  apply within them); session overrides never change the globals. Each fitted
  parameter returns the interval actually searched as `lower_bound` and
  `upper_bound`, in display units (null in sessions saved before it was
  recorded). The effective
  bounds, overrides, experiment input hashes, and model version are stored in
  `fitting_sessions.configuration`. Sessions still `running` at startup are
  marked failed ("Interrupted by application restart"). Staleness compares only the
  fitted experiments' hashes; session list items carry `stale` too. The former
  `POST /fitting/run` and `GET /fitting/runs/{id}` are removed.
- `/bet/*`, BET surface areas (method in [`bet_analysis.md`](bet_analysis.md)):
  - `GET /adsorbates` (reference cross-sectional areas with their sources)
  - `POST /evaluate` (`dataset_id`, `isotherm_id`, `configuration`; calculates without saving)
  - `GET /analyses` (`query`, `verdict[]`, `dataset_id`,
    `sort=created_at|name|surface_area_m2_g`, `direction`, `page`, `page_size` up
    to 100), `POST /analyses` (201; takes a `name` and the same input and calculates
    again on the server), `GET /analyses/{id}`, `DELETE /analyses/{id}` (204)
  - `GET /analyses/{id}/export?format=csv|xlsx`

  Calculations run within the request; there is no job. Unusable data or conditions
  return 400 with the reason, unknown records 404. An analysis that fails a
  check still returns 200 with `verdict: invalid` and a null `surface_area_m2_g`.
- `/analytics/*` (read-only cross-dataset queries for the dashboards:
  `GET /overview`, and `POST /selection`, `/series`, `/uptake-at-pressure`,
  `/distribution`)
- `/home/summary` (read-only totals for the Home page: datasets, experiments,
  stored species and materials, sources with at least one source record, and
  fitting sessions by status; species and materials are stored entity rows,
  the same population the Datasets page lists, whereas `/public-data/overview`
  counts provider-backed entities only)
- `/training/configuration` and the training lifecycle under `/training/*`;
  always mounted; only `/training/build-dataset`, `/training/start` and
  `/training/resume` return 503 unless deep learning is verified, while status,
  list, checkpoint and stop routes stay available
- `/deep-learning/*` for the optional dependency lifecycle; ADSMOD keeps running
  during every operation:
  - `GET /status` returns `status` (`not_installed`, `installing`, `verifying`,
    `installed`, `failed`, `incompatible`), the `actions` currently allowed
    (`install`, `repair`, `uninstall`, `verify`, `cancel`, each with a reason
    when refused), the current or last `operation` (action, phase, progress,
    last output line, error code and hint, log path), the persisted
    `verification` (PyTorch, Keras, scikit-learn, driver CUDA and PyTorch CUDA
    reported separately) and `restart_required`
  - `GET /plan?action=` returns the preflight checks, the packages touched and
    the download size, so the client can confirm before starting
  - `POST /operations` (`{action}`) returns 202, or 409 when refused;
    `POST /verify` and `POST /cancel` follow the same contract
  - `GET /log?lines=` returns the tail of the current operation log

`/system/capabilities` is the authoritative runtime feature-discovery endpoint.
`features.machine_learning` is derived from the verified deep learning status
(real package metadata plus an import probe, whose result is persisted per package fingerprint),
never from persisted state alone. The frontend uses it to expose or hide
machine learning navigation, routes and the Training settings tab.

Analytics responses are computed per request from canonical observations and
are never persisted. A response that shares a pressure axis never mixes
pressure bases (a mixed selection returns 400), every plotted point keeps its
`observation_id`, and calculated values carry a `method` (`measured`,
`nearest`, or `interpolated`). `/series` and `/uptake-at-pressure` read one
stored branch, `adsorption` unless the request sets `branch: desorption`, and
every series point reports its `branch`; a species with no points on the
requested branch (a desorption-only series for `adsorption`) is not listed.
Fixed-pressure comparisons
interpolate in log pressure between bracketing points of that branch and never
extrapolate. Series requests
are capped at 200 series and 50,000 points and report `truncated`.

The canonical OpenAPI snapshot is `app/server/openapi/backend.json`.

The Angular client sends all API requests to the same backend origin. There is
no frontend routing split between core and machine learning services.
