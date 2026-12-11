# ADSMOD pre-release audit

Last updated: 2026-12-11

Audited: `develop` at `22b87182` (20 commits after `ffd583d9`), then `316f4b92` for CI.
Windows 11, RTX 3060 Laptop.

## Verdict: GO for 4.0.0

No critical or high-severity defect found by the audit is still open. v3.0.0 databases cannot be opened; by decision this ships as a breaking change in 4.0.0, with instructions in the release notes. CI passed on `316f4b92`; it must also pass on the 4.0.0 commit before tagging.

## Fixed defects

| Severity | Defect | Commit |
| --- | --- | --- |
| Critical | Clean install failed: portable Node.js was not unpacked | `38fd0625` |
| Critical | Training learned nothing: output stuck at zero, learning-rate schedule counted batches instead of epochs | `036aa6bf` |
| Critical | Single-point model was trained against the wrong targets | `7ada3720` |
| High | Deep learning could not be installed on a standard setup; a failed rollback left an operation running | `992cfebd` |
| High | Import dropped everything after `#`; several numbers in one cell became one number | `87100375` |
| High | Stored names ran as HTML in chart tooltips | `10423349` |
| High | Fits with very small coefficients used wrong derivative steps | `a5ffbd3f` |
| High | Interrupted training could not be resumed | `1be8e52b` |
| High | CI workflow referenced deleted files, then used the wrong Python on GitHub | `935d0aa8`, `316f4b92` |
| Medium | Every launch installed development tools | `827a1817` |
| Medium | Crash dump on Ctrl+C while training | `0b9e9050` |
| Medium | Download progress looked stalled | `5bc2d80d` |
| Medium | Incompatible database gave no reason | `c3813825` |
| Low | Settings height, page names, plural, link colour, sort order | `a61e4270` |
| Tests | Stale E2E and visual tests; linter; Base-install skips | `81d5a1c5`, `8945091e` |

## Final gate

Run on application code `0c6199e6`; the later commit changes documentation only.

| Check | Result |
| --- | --- |
| pytest (backend, persistence, unit) | 457 passed |
| E2E pytest | 33 passed |
| Vitest | 157 passed |
| Playwright visual, 4 viewports | 63 passed, 1 skipped |
| Ruff, ESLint, Angular build, launcher cleanup | pass |
| Fresh clone, clean launch | 151 s |
| Cold deep learning install | 333 s, no restart needed |
| Import, NIST fetch, fitting (450 of 450), GPU and CPU training | pass |
| Ctrl+C while training | 2.0 s, port and GPU released, checkpoint resumable |
| Relaunch | 10.9 s, nothing reinstalled, deep learning still detected |

## Evidence by area

- **Deep learning:** install, cancel, interruption, uninstall, warm reinstall (19 s), repair (22 s) and offline install (fails cleanly, rolls back) all ran live. Single-point model: validation R² 0.97–0.98 on GPU, 0.93 on CPU after 30 epochs. Series model: 0.95–0.97 with 2 encoder layers.
- **Computation:** formulas, fits, errors and statistics match an independent SciPy check. 600 fits took 9.5 s.
- **Data:** 1,800 points matched from CSV through SQLite and API to charts.
- **Fetching:** NIST, PubChem and COD ran live: repeat, cancel, kill and resume. With the network cut, NIST and COD report a clear error and the rest of the app keeps working.
- **UI:** 21 routes at 4 sizes: no overflow or console errors.
- **Performance:** 165 MB idle; API 4–35 ms.

## Limitations

- **Default series model** (4 layers) is unreliable on small data: R² ranged from 0.3 to 0.9 between like-for-like runs on 120 samples. All training data was synthetic.
- **NIST:** the first index load took about 200 s, longer than the browser's 120 s search timeout. About 165 isotherms were skipped with stated reasons, 61 of them because mass units need a molar mass that ADSMOD does not supply.
- Models trained before this audit learned nothing useful and need retraining.
- Low, left open: the Deep Learning page redirects without a message if verification takes over 20 s; rows without enrichment are dropped from training.

## Not tested

PostgreSQL; HTTP 429/5xx from providers (unit tests only); screen readers; long runs. Partly tested: Jobs panel and identity-review actions (automated tests only).
