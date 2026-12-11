# Retained validation evidence

Last updated: 2026-12-11

Current validation status, durable decisions, limitations, and revalidation
paths live in [`assets/docs/project_status_ledger.md`](../../docs/project_status_ledger.md).
Stable slice scope and evidence rules live in
[`assets/docs/validation/roadmap.md`](../../docs/validation/roadmap.md).

This directory is an evidence vault, not a second status catalog. Keep it
sparse: retain only a rendered capture, provider response, or raw run artifact
that is needed to support a current claim and cannot be reproduced from source
tests, generated contracts, or hosted CI. Link retained artifacts from the
ledger or the relevant concept document.

Do not add duplicate screenshots, generated contract copies, raw logs, helper
scripts, or per-run narrative reports when the underlying repository test or
hosted run is already the durable evidence. Do not store secrets or tokens.
Evidence removed in the 2026-09-30 and 2026-12-11 consolidations remains in Git
history.

## Layout

One folder per ledger concept, so evidence and status share the same name.
Everything else under `assets/QA/` is Git-ignored local output: `archive/` holds
older runs, and nothing in the documentation may depend on it.

| Concept | Evidence |
| --- | --- |
| `quality.validation-gates` | [4.0.0 release audit](quality.validation-gates/release-4.0.0-audit-2026-12-11.md), browser passes of [2026-11-30](quality.validation-gates/browser-pass-2026-11-30.md) and [2026-11-19](quality.validation-gates/browser-pass-2026-11-19.md), [full local E2E](quality.validation-gates/local-full-e2e-2026-10-20.md) |
| `data.public.sync` | [Live provider run](data.public.sync/live-e2e-2026-10-20/README.md), which also covers NIST, PubChem and COD |
| `data.public.acquisition-remediation` | [Notes](data.public.acquisition-remediation/notes.md), [re-verification](data.public.acquisition-remediation/reverify-440622ef.md), [benchmark](data.public.acquisition-remediation/benchmark.md) |
| `data.identity-canonicalization` | [Report](data.identity-canonicalization/report-2026-11-09.md) |
| `datasets.management` | [Report](datasets.management/report-2026-11-05.md) |
| `datasets.unified-model` | [Report](datasets.unified-model/report-2026-11-10.md), [desorption branches](datasets.unified-model/desorption-branch-2026-11-10.md) |
| `runtime.application-settings` | [Report](runtime.application-settings/settings-and-env-validation-2026-10-21.md) |
| `runtime.memory-footprint` | [Report](runtime.memory-footprint/report-2026-11-09.md) |
| `runtime.ml-capabilities` | [Blocker recheck](runtime.ml-capabilities/blocker-recheck-2026-09-28.md) |
| `ui.dashboards` | [Browser run](ui.dashboards/browser-2026-10-21/README.md) |
| `ui.data-collections` | [Refinement run](ui.data-collections/refinement-2026-10-21/README.md) |
| `ui.responsive-accessibility` | [Layout regression](ui.responsive-accessibility/layout-regression-2026-10-21/README.md) |
