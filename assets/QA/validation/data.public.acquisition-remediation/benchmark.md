# Acquisition benchmark: before vs after

Baseline `4ffd410e` (`baseline.json`) vs remediated HEAD `5e1619e8` (`after.json`).
Same harness, same 100,000-row CSV (40 experiments x 2 species), same machine.
See `README.md` for method and what is mocked.

## Dataset import

| Step | Wall s (before / after) | Max loop gap ms (before / after) | Peak MB (before / after) |
|---|---|---|---|
| preview | 0.34 / 0.35 | 319 / 37 | 80.0 / 80.0 |
| validate | 18.5 / 20.4 | 18,482 / 157 | 122.1 / 122.2 |
| commit | 26.5 / 32.2 | 26,461 / 275 | 126.7 / 126.6 |

## Outbound requests (50 species / 50 materials, mocked transport)

| Endpoint | Before | After |
|---|---|---|
| pubchem name to CIDs | 50 | 50 |
| pubchem properties by CID | 100 | 100 |
| pubchem synonyms | 50 | 50 |
| pubchem conformer SDF | 50 | 0 |
| **PubChem total** | **250** | **200** |
| cod search count | 50 | 50 |
| cod search json | 50 | 50 |
| cod CIF | 50 | 50 |
| **COD total** | **150** | **150** |

## Interpretation

- The upload handlers no longer block the loop: the largest gap fell from 18-26 s to 0.16-0.27 s (preview 0.32 s to 37 ms), and ticks during a request rose from about 6 to 683-1025. Wall time did not improve; commit is about 20% slower (32 s vs 26 s), consistent with thread hand-off and a loop now competing for the GIL (one run each, so some of this may be noise). Peak memory is unchanged.
- PubChem requests fell 20% (250 to 200) because resolve no longer downloads the SDF (50 fewer calls); the property row carries `ConformerCount3D` instead (canned responses supply it).
- COD is unchanged at 150 requests. This benchmark does not exercise the remediation here: all 50 material names are distinct (nothing to dedup) and every search has exactly one exact match (no ties to skip).
- The `sync_max_records_per_run` cap (default 200) did not bind: 50 candidates per run, so record counts are comparable (50 processed and imported in both).
