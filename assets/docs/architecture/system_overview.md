# System overview

Last updated: 2026-12-11

## Repository layout

```text
settings/   storage-root bootstrap template (no database connection values)
app/
  server/
    api/                      FastAPI routers and HTTP entrypoints
    common/                   framework-neutral shared helpers
    configurations/           typed app settings, database file, bootstrap
    domain/                   transport and workflow contracts
    models/                   optional ML model and training primitives
    repositories/             operational persistence and snapshots
    services/                 core workflows and lazy ML services
    migrations/               Alembic package-local history and configuration
    app.py                    explicit FastAPI factory
    cli.py                    command-line entrypoint
    openapi/backend.json      canonical generated API contract
    pyproject.toml            single Hatch package
    uv.lock
  client/      Angular application
  scripts/     maintenance and migration entry points
  tests/       Python, browser, and integration validation
```

## Runtime flow

The Windows launcher reads runtime endpoints through `server.runtime_config`.
The data root is resolved before connection settings are loaded from its
independent `database.json`; runtime endpoints come from `settings/.env` or
the process environment. It synchronizes the backend workspace, starts one FastAPI backend on the configured backend port,
which also serves the built Angular bundle on the same origin. The browser
uses the same backend for datasets, NIST data, fitting, capability discovery,
and optional machine learning operations.

The `server.api` layer owns HTTP routing, `server.services` owns workflows,
and `server.repositories` owns database-backed data and immutable snapshots.
When the ML extra is installed, the unified application loads the optional ML
services and provides in-process training-data access. No second backend
process, internal HTTP service token, or service-to-service proxy is required.

## Optional machine learning

The base backend installation does not install the heavy ML dependencies. The
optional `ml` dependency extra, managed from Settings > Deep learning, installs
them. The backend always mounts the ML routes, gates those that start work on
the verified deep learning status, serves them through `LazyMlContainer` (`server.services.ml_lazy`), and reports availability via `/api/v1/system/capabilities`. The training services load on the
first training request, but torch and keras are imported only inside the
spawned training process (`server.models.training.process`); the API process
reports devices from the persisted deep-learning verification and loads only
scikit-learn, during a dataset build. Opening the ML pages therefore costs a
few megabytes instead of roughly 600 MB of resident memory. The Angular client uses the capability as its single source of truth
for ML navigation and route access.

## Configuration flow

`UserSettings` validates the complete application settings model. The console
stores it in the selected SQLite or PostgreSQL `application_settings` table.
`AdsmodConfig` assembles those values with connection settings from
`database.json`. Normal startup, the launcher, and the frontend proxy do not
read or maintain a JSON file for application settings.
