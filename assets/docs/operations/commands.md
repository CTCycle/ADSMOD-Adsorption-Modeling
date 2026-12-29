# ADSMOD operational commands

Last updated: 2026-12-29

## Launch and maintenance

Launch ADSMOD with the batch wrapper. It invokes PowerShell 7 and runs the setup script in -Launch mode. Start the maintenance menu directly with setup_and_maintenance.ps1.

```powershell
.\start_on_windows.bat
```

Use the menu for dependency synchronization, frontend rebuild, database
initialization, log removal, cache cleanup, checkpoint removal, and uninstall.
Runtime host, ports, and CORS values are loaded from `settings/.env` or the
process environment, with process values taking precedence. Database selection
and connection values are loaded from `database.json` under the configured data
root. `settings/.env` may also set `ADSMOD_STORAGE_ROOT`; see
[runtime configuration](../runtime/configuration.md).

Preview a cleanup action without deleting files:

```powershell
.\setup_and_maintenance.ps1 -DryRun
```

Choose **Remove logs**, **Clear cache**, **Remove checkpoints**, **Remove all
data**, or **Uninstall application** in the menu. Dry-run mode previews only
these cleanup actions; it does not run launch, install, update, or build actions.
The launcher resolves the same configured storage root as the backend without
installing runtimes. QA folders are excluded from cleanup.

**Clear cache** removes recognized runtime/tool caches, nested Python and
frontend caches, known test temporary folders, interrupted launcher downloads,
backend and frontend coverage output, TypeScript compiler output, and the
generated frontend build. **Uninstall application**
also removes portable runtimes, Python environments, frontend dependencies, and
application logs, while preserving database configuration, the selected local
database, checkpoints, and training artifacts. **Remove all data** is the
separate persistent-data action; it lists the configured database, sidecars,
database configuration, logs, checkpoints, and training artifacts before
confirmation. A configured PostgreSQL database is reported as external and is
never modified.

## Backend workspace

```powershell
& .\runtimes\uv\uv.exe sync --locked --project .\app\server --all-packages --group dev
```

Migrations run at startup, through the migrator that supplies the selected
database. The Alembic command line has no database of its own here, so commands
such as `alembic upgrade` stop with an explicit error.

## Tests and schemas

```cmd
app\tests\run_tests.bat
```

```powershell
& .\app\server\.venv\Scripts\python.exe -m pytest -c app\tests\pytest.ini app\tests --ignore app\tests\e2e -v --basetemp .\runtimes\cache\pytest-tmp
& .\app\server\.venv\Scripts\python.exe -m pytest -c app\tests\pytest.ini app\tests\e2e -v --basetemp .\runtimes\cache\pytest-tmp-e2e
```

Run the two commands separately. The e2e tests need a running backend, and the
event loop their browser driver leaves open breaks later `asyncio.run` tests in
the same process.

The launcher has its own checks, which need no test framework and change only
temporary folders:

```powershell
.\app\tests\launcher_cleanup.tests.ps1
.\app\tests\launcher_dependencies.tests.ps1
```

The current schema is created on first launch when the selected database is
empty, and a database at an earlier revision of the current chain is upgraded.
Database files stamped with revisions from before `20261110_unified_baseline`
are not upgraded; create a fresh database and select it through the Database settings page. Startup does
not remove or recreate existing database files.

Training and deep-learning management routes are mounted on every profile, so
the canonical OpenAPI snapshot can be generated from any development
environment:

```powershell
& .\runtimes\uv\uv.exe run --project .\app\server --group dev python app\scripts\generate_openapi.py --output app\server\openapi\backend.json
```

## Frontend

From `app/client`, run `npm ci`, `npm run dev`, `npm run lint`, `npm test`,
`npm run build`, and `npm run browser:validate` as appropriate. The proxy sends
training requests before the general `/api/v1` route.
