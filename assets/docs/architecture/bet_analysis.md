# BET surface area

Last updated: 2026-12-28

How ADSMOD turns one adsorption isotherm into a BET (Brunauer–Emmett–Teller)
surface area, when it refuses to report one, and how the calculation was
checked. Code: `app/server/services/modeling/bet.py` (calculation),
`services/bet.py` (use cases), `services/bet_export.py`, `repositories/bet.py`,
`api/bet.py`, and `app/client/src/app/features/modeling/bet/`.

BET is separate from the curve-fitting catalog. It is a linear regression over a
selected part of the isotherm with validity checks, so it is never ranked
against models that are fitted to the whole curve.

## Calculation

With `x = p/p₀` and uptake `n`, over the selected points:

- BET plot: `x / [n(1 − x)] = i + s·x`, ordinary least squares
- Monolayer capacity: `n_m = 1 / (s + i)`
- Constant: `C = 1 + s/i`
- Surface area: `n_m · σ · N_A`, with `N_A = 6.02214076e23 mol⁻¹`

Relative data are used as stored. Absolute data are divided by the p₀ entered
for the analysis, or else the one stored with the experiment. A missing p₀ is an
error; it is never estimated. Points outside `0 < x < 1` or without positive
uptake are left out and listed.

Standard errors come from the covariance of slope and intercept (delta method),
and 95% intervals from Student's t. They describe scatter around the line only,
not the choice of range or the uncertainty of σ (possibly about 20% for nitrogen
on some surfaces, according to IUPAC). C has no interval when the intercept
cannot be told apart from zero.

### Adsorbates

| Gas | σ (nm²) | At | Source |
| --- | --- | --- | --- |
| Nitrogen | 0.162 | 77 K | IUPAC 2015 |
| Argon | 0.142 | 87 K | IUPAC 2015 |
| Krypton | 0.202 | 77 K | Customary; published values run from 0.17 to 0.23, so it always adds a caution |
| Carbon dioxide, xenon, other | none | — | Published values disagree; the user must enter one |

σ can be changed per analysis and is stored with it. Critical temperatures come
from the NIST Chemistry WebBook. The gas recorded with the experiment decides
the temperature check, so choosing another adsorbate cannot bypass it.

## Range selection

Neither a fixed range nor the highest R² identifies the BET region. On the
reference isotherms below, the customary 0.05–0.30 range fails the checks for 16
of 18 materials; for 7 of those 16, R² is above 0.995.

**Automatic**, following BETSI:

1. Take every range of at least 10 consecutive points below the first decrease
   of `n(1 − x)`.
2. Keep the ranges that pass every check, with R² ≥ 0.995 and a rising BET plot.
3. Of those ending at the highest pressure, choose the one whose monolayer
   pressure agrees best with `1/(√C + 1)`.
4. If none passes, repeat with at least 5 points and add a caution. If still none
   passes, report no area and name the check that blocked it.

**Manual**: two limits containing at least 3 points. The same checks apply,
except that a low R² is a caution.

## Checks and verdict

| Check | Rule |
| --- | --- |
| C constant | Intercept above zero and `C ≥ 2` |
| Rouquerol | `n(1 − x)` rises throughout the range |
| Monolayer | `n_m` lies within the uptake of the range |
| Agreement | x at `n_m` is within 20% of `1/(√C + 1)` |
| Temperature | Below the critical temperature |

- `invalid`: any check fails. No area is reported anywhere: `surface_area_m2_g` is
  null in the result, the list and the exports. The rejected numbers stay available as
  labelled diagnostics.
- `caution`: every check passes, but something limits the result: C below 50 or above
  150, fewer than 10 points, R² below 0.995, a σ or temperature other than the
  reference, valid ranges whose areas differ by more than 10%, or a Type I plateau.
- `valid`: every check passes without cautions.

The plateau rule is ADSMOD's own heuristic, not a published criterion: uptake at
`x = 0.4` below 1.25 `n_m` means that the isotherm levels off at about one
monolayer, as micropore filling does. BET theory predicts about 1.7 `n_m` there.

R² is never enough. A synthetic isotherm with C = 1.5 lies exactly on a line
(R² ≈ 1) and is `invalid`; pure Langmuir isotherms are never `valid`.

## Validation

Automated in `app/tests/unit/test_bet_analysis.py` with the isotherms under
`app/tests/fixtures/betsi` and `app/tests/fixtures/pygaps`, which keep their MIT notices.

### Published areas

Nitrogen isotherms and areas (m²/g) from Osterrieth et al., Table 1. Test tolerance: 1%.

| Material | Published | ADSMOD | Difference | Range (p/p₀) | Points | Verdict | With 0.05–0.30 | R² there |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Al fumarate | 1007 | 1007.1 | +0.01% | 0.0026–0.0447 | 13 | caution | invalid, −17.6% | 0.9969 |
| DMOF-1 | 1924 | 1923.8 | −0.01% | 0.000561–0.0174 | 17 | caution | invalid, −29.7% | 0.9927 |
| HKUST-1 | 1556 | 1556.1 | +0.00% | 0.00201–0.0196 | 10 | caution | invalid, −19.7% | 0.9967 |
| MCM-41 | 1001 | 1000.6 | −0.04% | 0.056–0.316 | 11 | valid | caution, −2.9% | 1.0000 |
| MIL-100 | 2199 | 2199.1 | +0.01% | 0.0717–0.144 | 11 | caution | invalid, −17.9% | 0.9903 |
| MIL-101 | 2446 | 2446.5 | +0.02% | 0.00545–0.139 | 20 | caution | invalid, +2.6% | 0.9978 |
| MOF-5 | 3255 | 3254.6 | −0.01% | 0.00853–0.0438 | 11 | caution | invalid, −24.0% | 0.9944 |
| Mg-MOF-74 | 1010 | 1010.2 | +0.02% | 0.000393–0.0278 | 21 | caution | invalid, −19.9% | 0.9969 |
| NU-1000 | 2068 | 2067.6 | −0.02% | 0.0498–0.197 | 13 | valid | invalid, +16.8% | 0.9625 |
| NU-1102 | 4931 | 4929.9 | −0.02% | 0.0482–0.153 | 14 | caution | invalid, −19.1% | 0.9921 |
| NU-1104 | 5684 | 5682.7 | −0.02% | 0.135–0.178 | 14 | caution | invalid, +28.5% | 0.9689 |
| NU-1105 | 3635 | 3634.2 | −0.02% | 0.133–0.233 | 11 | caution | invalid, +17.0% | 0.9716 |
| PCN-777 | 2079 | 2077.9 | −0.05% | 0.15–0.33 | 13 | caution | caution, −8.8% | 0.9993 |
| TPB-DMTP-COF | 2875 | 2893.4 | +0.64% | 0.069–0.214 | 10 | caution | invalid, +25.3% | 0.9401 |
| UiO-66 | 1145 | 1144.2 | −0.07% | 9.59e-05–0.0561 | 49 | caution | invalid, −20.2% | 0.9951 |
| UiO-66-NH2 | 1424 | 1424.5 | +0.03% | 0.00594–0.0803 | 12 | caution | invalid, −16.1% | 0.9963 |
| ZIF-8 | 1709 | 1708.6 | −0.02% | 0.000685–0.0484 | 16 | caution | invalid, −18.1% | 0.9973 |
| Zeolite-13X | 833 | 832.7 | −0.04% | 0.0009–0.0174 | 12 | caution | invalid, −27.2% | 0.9931 |

- 17 of 18 agree within 0.1%. The published areas are rounded to 1 m²/g, and the
  interpolation used to read x at `n_m` differs slightly between implementations.
- TPB-DMTP-COF is 0.64% high. Two neighbouring ranges are almost equally good: the
  one ADSMOD picks (3.0% mismatch, 2893 m²/g) and the one starting a point lower
  (3.2%, 2874 m²/g), which matches the published 2875. The likely cause is
  therefore the choice between them; this was inferred from the areas and not
  confirmed with BETSI itself.

The pyGAPS reference isotherms agree within its own 10% test tolerance: MCM-41 +2.9%,
NaY −2.9%, SiO₂ +6.6%, Takeda 5A +3.8%, UiO-66(Zr) +1.5%. pyGAPS selects its range
by a different rule, so a larger spread is expected.

### Other checks

- Synthetic isotherms for N₂, Ar and Kr return the known `n_m`, C and area in relative and
  absolute pressure and in several units.
- Regression matches `scipy.stats.linregress`; standard errors match a Monte Carlo run.
- Noisy, falling, supercritical, too short and otherwise unusable data are
  rejected or marked, never reported as `valid`.

### Performance

Measured on 2026-12-28 on a development computer, for isotherms on which every
range has to be tested (the slowest case):

| Points | Ranges | Median time | Peak extra memory |
| --- | --- | --- | --- |
| 50 | 861 | 4 ms | 0.3 MB |
| 500 | 120,786 | 47 ms | 1.0 MB |
| 2,000 | 1,983,036 | 262 ms | 3.3 MB |

The first analysis after a start also loads SciPy (about 0.8 s). Memory did not grow over
1,000 repeated calculations or 500 API requests.

## Limits

- Adsorption branch and single-species experiments only, as in curve fitting.
- One experiment per analysis.
- A noisy dip of `n(1 − x)` at low pressure ends the automatic range early. The
  plot shows it, and the range can be set by hand.
- p₀ and uptake use the built-in units only.
- Micropore volume, t-plot and pore-size methods are not included. For microporous solids
  the result is an apparent area.

## References

- M. Thommes et al., *Pure Appl. Chem.* 87 (2015) 1051–1069, DOI 10.1515/pac-2014-1117 (IUPAC)
- J. W. M. Osterrieth et al., *Adv. Mater.* 34 (2022) 2201502, DOI 10.1002/adma.202201502 (BETSI)
- pyGAPS test data: <https://github.com/pauliacomi/pyGAPS>
- NIST Chemistry WebBook, SRD 69 (critical temperatures)
