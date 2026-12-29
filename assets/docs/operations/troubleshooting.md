# ADSMOD troubleshooting

Last updated: 2026-12-29

## Backend or UI unreachable

- Check `ADSMOD_HOST`, `ADSMOD_BACKEND_PORT`, and `ADSMOD_FRONTEND_PORT` in
  `settings/.env` or the process environment. Environment values override
  `.env`; restart ADSMOD after changing them.
- Check `settings/.env` for runtime CORS values and `ADSMOD_STORAGE_ROOT`.
  Database selection and connection values are in `database.json` under that
  data root.
- Confirm the backend responds at `/health/ready`.
- Confirm `app/client/dist/browser/index.html` exists; the backend serves it at
  its own URL, and without it `/` redirects to `/docs`.
- Check the launcher console and backend logs under the configured storage root.

The launcher uses dependency-state manifests and a content fingerprint for the
frontend build. Source, Angular configuration, package manifests, public
assets, the build verification script, or the pinned Node version can trigger
the corresponding repair/build. Documentation and test-only changes do not.
**Rebuild frontend** always performs an intentional frontend build.

## Configured port is already in use

The launcher checks all configured ports together before runtime or dependency
work. It reports every port, PID, and process name, deduplicates a process
that owns more than one port, and asks once whether to terminate the listed
processes.

- Answer `N` or run from a non-interactive console: startup is cancelled and
  no process is terminated.
- If an owner cannot be resolved, startup fails closed. Stop the owning
  application manually and retry.
- If ownership changes, termination is denied, a process fails to exit, or a
  port remains occupied after termination, startup is cancelled and the final
  owner is reported.
- A process that exits during the confirmation/termination race is treated as
  already resolved.

While ADSMOD runs, the launcher console shows the backend log; press Ctrl+C there
to stop it. If the launcher was force-killed and the backend survived, start the
launcher again and use **Kill all application processes**. Unrelated processes
remain untouched.

## Missing dependencies

Run **Install / update dependencies** in `setup_and_maintenance.ps1`. The installer
uses the locked backend workspace and `npm ci`, and writes the dependency-state
manifest only after the installation succeeds. Automatic repair preserves the
recorded Standard/Development profile and keeps any deep learning packages
that Settings installed; if the record is missing, the profile is taken from the
packages that are installed. The launcher does not install deep learning; use
**Settings > Deep learning**. If its packages cannot be synced, for example
offline, the launcher warns and starts ADSMOD without them. Resolve filesystem or
network errors and rerun the action rather than reusing a partial environment.

If a state manifest is missing or stale, the first normal launch may perform
one synchronization. A stale frontend build state causes a build after
dependency repair; a current dependency/build state skips both operations.

## Training unavailable

Open **Settings > Deep learning** (or query `/api/v1/deep-learning/status`).
`features.machine_learning` in `/api/v1/system/capabilities` is true only when
the status is `installed`, meaning the packages exist **and** the verification
probe succeeded. `/training/build-dataset`, `/start` and `/resume` return 503
otherwise and the UI hides training; status, list and stop stay available. A link
to a training page opens **Settings > Deep learning** until the check succeeds.

- `not_installed`: lightweight mode; use **Install**.
- `verifying` / `installing`: wait; progress, phase and the last output line are
  shown, and **Cancel** restores the previous environment. The operation keeps
  running if you leave Settings.
- `failed`: read the error code and hint. Typical causes are `network` (retry),
  `disk_full` (free about 8 GB), `file_locked` (close programs using the
  environment), `validation` (verification failed; use **Repair**), and
  `interrupted` (ADSMOD stopped mid-operation; the next start removes package
  files it left behind, then start the action again). A failed install or repair
  rolls back to the previous packages.
- "Files are missing or damaged": an interrupted operation or another program,
  such as an antivirus quarantine, removed package files. Use **Repair**, which
  reinstalls the named packages. The check runs at startup and around each
  operation, so files deleted while ADSMOD runs are noticed at the next start.
- `incompatible`: only Windows x64 is supported.
- A GPU warning means PyTorch cannot use CUDA (the locked build needs a driver
  supporting CUDA 13). The driver CUDA version and the PyTorch CUDA version are
  shown separately. Choosing the CPU always works; choosing the GPU without a
  usable CUDA falls back to the CPU with a notice in the training log; the
  checkpoint keeps the GPU choice, so a later resume uses the GPU again. ADSMOD
  never changes drivers. After a driver or GPU change the check repeats once at
  the next start.
- "Restart ADSMOD first": repair and uninstall are refused after a dataset build
  or training loaded scikit-learn's binary modules into the backend process.
  Stop and start ADSMOD, then retry. "Files in use" means another process
  (another ADSMOD, a terminal, a training run) has files of the environment
  open; close it and retry.
- "Wait: ... is changing dependencies": the launcher's dependency sync or another
  instance holds `runtimes/dependencies.lock`. The lock is released when its
  holder exits, so a stale file never blocks. The launcher waits 15 seconds for
  it before stopping with the same explanation; run it again afterwards.

Each operation writes a log below `<storage root>\deep_learning\logs` (the last 10
are kept); its path is shown in Settings. If the environment is damaged, run
**Install / update dependencies** in the launcher menu; that restores the core
packages and keeps deep learning only if Settings last recorded it as installed.

## Upgrading the database

ADSMOD 4.1.0 upgrades a 4.0.x database at its first start and keeps the stored
data and settings. ADSMOD makes no backup, and 4.0.x refuses the upgraded
database (it leaves the file unchanged). To be able to go back with SQLite, close
ADSMOD before updating and copy `data\database.db` in the storage root, together
with any `database.db-wal` and `database.db-shm` files. For PostgreSQL, take a
dump with your usual tools.

## Database startup failure

Inspect the backend logs below the configured storage root. Historical or
unknown revisions and non-empty unversioned schemas are rejected deliberately.
Create a fresh database for the current baseline; startup never drops or
recreates an existing database. For PostgreSQL, verify connectivity,
credentials, and the role's database-creation permission.

ADSMOD 4 cannot open databases from 3.0.0 or earlier. To start fresh with
SQLite, close ADSMOD, rename `data\database.db` in the storage root (together
with any `database.db-wal` and `database.db-shm` files) and start ADSMOD again.
