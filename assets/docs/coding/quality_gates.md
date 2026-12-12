# ADSMOD quality gates

Last updated: 2026-12-12

## Python

- Run Ruff over `app/server`, `app/tests`, and `app/scripts`.
- Run the backend package tests plus `app/tests/backend`,
  `app/tests/persistence`, and `app/tests/unit`.
- Run dependency-boundary tests that enforce framework, persistence, and
  optional-extension import direction.
- Validate both dependency profiles: base backend without ML and backend with
  the `ml` extra installed.
- Regenerate `app/server/openapi/backend.json`; require no unexpected diff
  after generation. Training and checkpoint routes are mounted on every
  profile, so either profile generates the same snapshot.

## Frontend

For client changes, run `npm run lint`, `npm test`, and `npm run build` from
`app/client`. Run `npm run browser:validate` when layout, responsive behavior,
or browser interactions change. The browser suite checks four representative
viewports: 1440px, 1280px, 900px, and 600px; tests can set narrower widths for
specific boundary assertions.

Capability-sensitive tests must cover both `features.machine_learning = false`
and `features.machine_learning = true` so the frontend does not expose an
optional feature that the backend cannot provide.

## Cross-cutting

Validate the smallest relevant scope first, then expand when a change crosses
backend, optional-extension, or frontend boundaries. Distinguish automated
checks from live browser, hardware-specific, and long-running ML validation.
For application settings, verify persistence in the active database,
full-model validation, runtime application, restart indicators, and the actual
Settings page at desktop and narrow widths. For database configuration,
verify protected file persistence, connection testing, and switching or
rollback behavior for the available backend profile.

## Manual browser passes

- Run against an isolated `ADSMOD_STORAGE_ROOT`, never the user's data, and
  delete it afterwards.
- Rebuild the frontend first; a stale `dist` hides recent changes.
- Embedded automation browsers may auto-decline native `confirm()` and offer no
  file chooser. Hand files to the real file input through a `DataTransfer`
  object and report those paths as not exercised natively.
- Check scientific results against synthetic data with known parameters, not
  success messages (for example Langmuir `q = qsat·K·P / (1 + K·P)`).
