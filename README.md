<p align="center"><img src="app/client/public/adsmod-logo.png" alt="ADSMOD logo" width="72"></p>

<h1 align="center">ADSMOD</h1>

<p align="center">A local workspace for adsorption data, isotherm fitting, and analysis.</p>

<p align="center">
  <a href="https://github.com/CTCycle/ADSMOD-Adsorption-Modeling/stargazers"><img alt="GitHub stars" src="https://img.shields.io/github/stars/CTCycle/ADSMOD-Adsorption-Modeling?style=flat-square"></a>
  <a href="https://github.com/CTCycle/ADSMOD-Adsorption-Modeling/commits"><img alt="Last commit" src="https://img.shields.io/github/last-commit/CTCycle/ADSMOD-Adsorption-Modeling?style=flat-square"></a>
  <a href="https://github.com/CTCycle/ADSMOD-Adsorption-Modeling/releases"><img alt="Release" src="https://img.shields.io/github/v/release/CTCycle/ADSMOD-Adsorption-Modeling?display_name=tag&style=flat-square"></a>
  <a href="https://github.com/CTCycle/ADSMOD-Adsorption-Modeling/actions/workflows/ci.yml?query=branch%3Adevelop"><img alt="CI" src="https://img.shields.io/github/actions/workflow/status/CTCycle/ADSMOD-Adsorption-Modeling/ci.yml?branch=develop&label=CI&style=flat-square"></a>
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/github/license/CTCycle/ADSMOD-Adsorption-Modeling?style=flat-square"></a>
</p>

<p align="center">
  <a href="https://www.python.org/"><img alt="Python 3.14.7" src="https://img.shields.io/badge/Python-3.14.7-3776AB?logo=python&logoColor=white&style=flat-square"></a>
  <a href="https://angular.dev/"><img alt="Angular 21" src="https://img.shields.io/badge/Angular-21-DD0031?logo=angular&logoColor=white&style=flat-square"></a>
  <a href="https://www.microsoft.com/windows"><img alt="Platform: Windows" src="https://img.shields.io/badge/Platform-Windows-0078D4?logo=windows&logoColor=white&style=flat-square"></a>
</p>

<p align="center">
  <a href="#capabilities">Capabilities</a> ·
  <a href="#start-adsmod">Start ADSMOD</a> ·
  <a href="#configuration">Configuration</a> ·
  <a href="#development">Development</a> ·
  <a href="assets/docs/project_index.md">Documentation</a>
</p>

<p align="center"><img src="assets/figures/fitting-results.jpg" alt="ADSMOD fitting session on the sample dataset, with the measurements, fitted curves, and residuals of Langmuir, Sips, and Freundlich" width="900"></p>

<p align="center"><em>A fitting session on the included sample dataset, comparing Langmuir, Sips, and Freundlich with a plot of the fitted curves and residuals.</em></p>

ADSMOD is a local web application for organizing adsorption measurements, fitting isotherm models, and exploring stored results. SQLite is the default database; PostgreSQL is also supported.

## Capabilities

| Workspace | What it does |
| --- | --- |
| **Sources** | Fetch adsorption records, chemical data, and crystal structures from NIST, PubChem, and COD. |
| **Datasets** | Import, validate, and edit CSV, XLS, and XLSX data, including multi-species experiments and desorption branches. |
| **Dashboards** | Filter, plot, and compare stored isotherms. |
| **Modeling** | Fit nine built-in isotherm models, calculate BET surface areas, and, with the optional deep learning install, train neural networks. |

## Start ADSMOD

The supported local setup is Windows with PowerShell 7. From a PowerShell 7 window:

```powershell
git clone https://github.com/CTCycle/ADSMOD-Adsorption-Modeling.git
Set-Location ADSMOD-Adsorption-Modeling
.\start_on_windows.bat
```

The batch launcher invokes PowerShell 7 in -Launch mode. On first use, it downloads the pinned Python, uv, and Node.js runtimes, installs the selected dependency profile, and builds the web client. This setup can take several minutes. Keep the console open while using ADSMOD; press Ctrl+C there to stop it.

The default lightweight install includes the Sources, Datasets, Dashboards, fitting, and BET workspaces. To enable training and checkpoint workflows, install the optional deep learning packages from Settings > Deep learning; ADSMOD stays open while it installs them (a download of about 2 GB, with a CUDA-enabled PyTorch build). Initial setup and public-provider requests require network access.

## Workflows

### Import and inspect a dataset

Add a CSV, XLS, or XLSX file, review the detected structure, map columns and units, then validate the experiment series before saving. Saved datasets retain their source mapping and can be used in fitting and dashboards. The decimal separator is detected from the whole file. If no value settles it (for example, when every number looks like `1,234`), ambiguous numbers are rejected until you set it under **Advanced** in the mapping step.

<p align="center"><img src="assets/figures/dataset-details.jpg" alt="ADSMOD dataset page for the sample dataset, listing its two experiments and the measurements of Experiment A" width="900"></p>

<p align="center"><em>The <a href="app/tests/fixtures/sample_adsorption.csv">sample adsorption file</a> after import: two experiments and 21 measurements. Screenshots show ADSMOD 4.1.0 or an identical earlier page.</em></p>

### Fit isotherm models

A fitting session fits every experiment of one dataset. Choose the dataset, select models, and set the optimizer, weighting, and iteration limit; models whose inputs are missing (for example Dubinin-Radushkevich without relative or saturation pressure) are marked unavailable. The built-in models are Langmuir, Sips, Freundlich, Temkin, Toth, Dubinin-Radushkevich, Dual-Site Langmuir, Redlich-Peterson, and Jovanovic. Results report each model's status, parameters and metrics per experiment, with a plot of the fitted curves and residuals; ADSMOD marks the best fit using the configured metric.

A numerical fit describes how a model follows the observations. It does not establish an adsorption mechanism.

### Calculate BET surface areas

Under **Modeling > BET Surface Area**, choose an experiment, enter the saturation pressure if the data are in absolute pressure, and let ADSMOD select the fitting range or set it yourself. The result shows the surface area, monolayer capacity, and C constant with confidence intervals, four plots, and the checks behind the verdict. When a check fails, no surface area is reported, even if the fit looks linear. Saved analyses export to CSV and Excel. The method, references, and validation results are in [BET surface area](assets/docs/architecture/bet_analysis.md).

<p align="center"><img src="assets/figures/bet-analysis.jpg" alt="ADSMOD BET analysis of a published nitrogen isotherm, with the surface area, checks, and plots" width="900"></p>

<p align="center"><em>BET analysis of a published nitrogen isotherm on HKUST-1 at 77 K, from the BETSI validation set.</em></p>

### Explore stored measurements

The overview summarizes the database. Explore filters by source, pressure basis, temperature, material, adsorbate, or dataset, then plots isotherm curves, uptake at a selected pressure against temperature, or a value distribution. Views can be linked with their current filters.

<p align="center"><img src="assets/figures/dashboards-explore.jpg" alt="ADSMOD Dashboards showing nine NIST carbon dioxide isotherms on ZIF-8, coloured by temperature" width="900"></p>

<p align="center"><em>Carbon dioxide isotherms on ZIF-8 fetched from NIST, coloured by temperature.</em></p>

<p align="center"><img src="assets/figures/dashboards-overview.jpg" alt="ADSMOD Dashboards overview with record counts, temperature coverage, and most measured materials and adsorbates" width="900"></p>

### Retrieve public records

The Sources workspace can acquire adsorption records from NIST, resolve chemical identities and properties through PubChem, and search the Crystallography Open Database (COD) for structures. Provider availability varies; local records remain available when a provider cannot be reached.

<p align="center"><img src="assets/figures/sources-acquire.jpg" alt="ADSMOD Sources page with NIST collections, PubChem lookup, and COD structure search" width="900"></p>

### Train models (optional)

Installing deep learning adds data processing, training datasets, training jobs, checkpoints, and a training dashboard. Training is not required for dataset import, fitting, or dashboards.

## Upgrading

**From 4.0.x to 4.1.0:** the database is upgraded automatically at the first start and keeps your data and settings. The upgrade is one-way: 4.0.x cannot open the database afterwards, so close ADSMOD and [copy the database](assets/docs/operations/troubleshooting.md#upgrading-the-database) first if you may want to go back.

**From 3.0.0 or earlier:** ADSMOD 4 cannot open these databases. Your old database is left unchanged; [start with a new one](assets/docs/operations/troubleshooting.md#database-startup-failure) and import your data again. Models trained in 3.0.0 should be retrained.

## Configuration

On Windows, ADSMOD stores its database, logs, and training artifacts under `%LOCALAPPDATA%\ADSMOD` by default. Set `ADSMOD_STORAGE_ROOT` in `settings/.env` or the process environment to use another directory. SQLite is selected by default; PostgreSQL connection settings are managed in **Settings → Database**.

See [runtime configuration](assets/docs/runtime/configuration.md) for database and networking options, or [troubleshooting](assets/docs/operations/troubleshooting.md) for common startup issues.

## Development

The backend uses Python 3.14+ and FastAPI; the client uses Angular 21. The launcher provisions the pinned runtimes for normal use. For manual startup and frontend development, see the [startup guide](assets/docs/runtime/startup.md). The [quality guide](assets/docs/coding/quality_gates.md) describes the project checks.

The [project documentation index](assets/docs/project_index.md) links to architecture, API, runtime, UI, and workflow documentation.

## Contributing

Issues and focused pull requests are welcome. Please follow the conventions in the [quality guide](assets/docs/coding/quality_gates.md).

## License

[MIT](LICENSE)
