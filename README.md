# Dual-Hemisphere Pre-Sputnik Optical Transient Search (Harvard DASCH DR7)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25309403.svg)](https://doi.org/10.5281/zenodo.25309403)

**Pre-registration & frozen sample package for [Project Lost Light](https://www.researchhub.com/rfp/32931/project-lost-light?view=rfp)**  
**Principal Investigator:** Matthew Ayers (independent researcher)  
**ResearchHub Pre-Registration (#34073):** https://www.researchhub.com/proposal/34073/do-pre-sputnik-optical-flashes-flip-parallax-across-hemispheres-a-calibrated-dual-hemisphere-earth-shadow-test-on-3297-harvard-dasch-plates-18931957  
**Zenodo Archive DOI (`v1.0-prereg`):** https://doi.org/10.5281/zenodo.25309403  
**Pre-registration Freeze SHA-256 (`FREEZE_HARVARD_V1.json`):** `8224a2ef5f851418ca8742897c61105805698d1165e484d262674961d353c010`  
**Blind Status (`v1.3-blind-amendment`):** Full Stage 3A+3B blinded extraction (`3,635` unique plates, `2,930` OK, `0` download errors, `12/12` standalone Outside Judge PASS) and secondary vetting (Gaia DR3, Pan-STARRS DR2, SkyMapper DR4, IMCCE SkyBoT, IMO meteor radiants) are **complete and SHA-256 sealed**, while **all Earth-shadow labels remain 100% blind/unopened** pending post-January 15, 2027 unblinding.  
**Real-Data Pre-Unblinding Calibration (`v1.3`):** Full-size `2° × 2°` plate dispersion (`NB2 r = 0.634`, `α = 1.58`) supersedes the pre-extraction pilot `φ = 1.5` (`1.19%` UL) extrapolation: realistic plate-level Tier B 95% UL is **`~11–18%`** (median `12.0%`, verified `≥ 94.5%` coverage) with `79.5%` (`20%`) / `100%` (`30%`) H1 power, while within-plate shadow-edge bisection (`82` plates) cancels plate-to-plate variance (`SE ≈ 1.95%`, `~3.2%` median UL). All primary confirmatory tests use **night-clustered 1,000-permutation calibration** plus a heavy-tail-robust **stratified log-rate HC1** companion (`SD(Z) = 0.999–1.003`, `SE = 0.058`).  
**Conflict of Interest:** None declared (independent researcher; no affiliation with VASCO, Palomar, Athanatos Foundation, ResearchHub, or Lost Light RFP organizers/judges).

---

## Scientific Overview

This pre-registered study tests whether single-epoch point-source transients on original pre-Sputnik (1893–1957) glass negatives from the **Harvard College Observatory Plate Stacks (DASCH DR7)** are suppressed in Earth's geostationary shadow (**H1**), and whether any deficit tracks the **opposite-sign geostationary parallax flip across hemispheres** (**H2**):

- **Southern Hemisphere (Boyden, South Africa `−29.04° S` / Arequipa `−16.37° S`):** `a` (0.60 m Bruce Doublet) and `mf` (0.25 m Metcalf Triplet) — geostationary shadow (`42,164 km`) shifts **`+4.2°` NORTH** of the anti-solar point.
- **Northern Hemisphere (Oak Ridge ` +42.51° N` / Cambridge `+42.38° N`):** `mc` (0.40 m Metcalf Doublet) — geostationary shadow shifts **`−5.8°` SOUTH** of the anti-solar point.

### Frozen Main Sample (`|b| ≥ 10°`, `exptime ≥ 20 min`, Sun `< −12°`, Alt `> 10°`)
- **Tier B (Full Dual-Hemisphere Sample):** **3,297 exposures** (`1,099` Earth-shadow: `813` South + `286` North; `2,198` 2:1 declination/season/year-matched sunlit controls; `668.3` effective full-shadow plates; `50` in 1949–1957; `323` high-contrast parallax plates with $|s_{\text{topo}} - s_{\text{geo}}| \ge 0.50$).
- **Tier A (Same-Night Vetted Pairs):** **819 same-night overlapping pairs** (`273` Earth-shadow + `546` 2:1 matched sunlit pairs) for direct static/variable-star vetting.
- **Pilot Exclusion:** All **24** pilot/tuning plates (`manifests/tuning_pairs_excluded.csv`) are permanently excluded (`0` overlap with Tier A or Tier B).

### Sunlit Pilot Calibration & Monte Carlo Power
- **Empirical donor-PSF injection recovery (16 sunlit Harvard plates):** **`95.8%`** (`7σ`) / **`92.1%`** (`10σ`) across `G = 12.0–16.0`, half-efficiency `G50 ≈ 16.5` (`10σ`) / `17.1` (`7σ`), astrometric median residual `0.37"–0.68"`.
- **Expected 95% Upper Limit under H0 (`10σ`):** **`1.19%`** glint share (Tier B) / **`3.03%`** (Tier A).
- **Detection Power (2,000 NB trials, `φ = 1.5`, `p < 0.01`):** At `5%` glint share, Tier B H1 **`100.0%` (`7.0σ`)** and H2 opposite-sign parallax **`99.9%` (`5.3σ`)**; at `10%` glint share, **both hemispheres independently exceed `5σ`** on parallax (`8.8σ` South, `5.5σ` North).

---

## Repository Contents

- [`preregistration_package/PREREGISTRATION_RESEARCHHUB.md`](preregistration_package/PREREGISTRATION_RESEARCHHUB.md) — Complete 6-section ResearchHub pre-registration
- [`preregistration_package/FREEZE_HARVARD_V1.json`](preregistration_package/FREEZE_HARVARD_V1.json) — SHA-256 freeze manifest covering all configuration, manifests, pilot outputs, and scripts
- [`preregistration_package/config/analysis_harvard_v1.json`](preregistration_package/config/analysis_harvard_v1.json) — Frozen thresholds, vetoes, and decision rules
- [`preregistration_package/manifests/tier_b_main_sample.csv`](preregistration_package/manifests/tier_b_main_sample.csv) — Frozen 3,297-exposure Tier B sample
- [`preregistration_package/manifests/tier_a_same_night_pairs.csv`](preregistration_package/manifests/tier_a_same_night_pairs.csv) — Frozen 819-pair Tier A same-night sample
- [`preregistration_package/manifests/tuning_pairs_excluded.csv`](preregistration_package/manifests/tuning_pairs_excluded.csv) — 24 excluded pilot/tuning plates
- [`preregistration_package/pilot/`](preregistration_package/pilot/) — Sunlit pilot calibration (`dasch_same_night_pilot.json`) and 2,000-trial MC power (`mc_power_b10.json`)
- [`amendments/V1_1_BLIND_AMENDMENT.md`](amendments/V1_1_BLIND_AMENDMENT.md) — Pre-unblinding `v1.1` blind amendment & point-by-point response to ResearchHub AI Review and peer reviewer S. Choudhury
- [`amendments/V1_2_BLIND_AMENDMENT.md`](amendments/V1_2_BLIND_AMENDMENT.md) — Pre-unblinding `v1.2` blind statistical amendment addressing peer reviewer P. Karmakar (`#90810`): site-separated Boyden/Arequipa/Oak Ridge H1/H2, `1949–1957` era & `δ = −30°` balance, `459`-plate sunlit-only artificial shadow-edge placebo (`+0.17% ± 1.18%`), single-hemisphere-null MC verification (`≤ 0.05`), constant-flux PSF-extent/center sensitivity (`0.7×–1.4×` FWHM), explicit `κ = f_glint × η_shadow` & optical fluence brackets, and `10/10` zero-shared-import Stage 4 Outside Judge verification (`Δ = 0.000000`)
- [`amendments/V1_3_BLIND_AMENDMENT.md`](amendments/V1_3_BLIND_AMENDMENT.md) — Pre-unblinding `v1.3` blind statistical amendment addressing peer reviewer N. Garibli (`#90856`): real-dispersion empirical NB2 MC power & standardized 95% UL (`~12%` Tier B / `~3.2%` within-plate edge), `1,000` within-stratum + `1,000` night-clustered permutation calibration, heavy-tail-robust stratified log-rate HC1 (`SD(Z) = 0.999–1.003`), `165°–175°` near-shadow opposition sunlit control annulus, strict PSF-consistent subsample, elongated-stamp pilot check (`q = 0.50–0.80`), per-series NB2 Fisher weights, and exported per-plate injection recovery curves
- [`amendments/stage4_permutation_and_empirical_mc.json`](amendments/stage4_permutation_and_empirical_mc.json) — `1,000` within-stratum & `1,000` night-clustered permutation null calibration + real-dispersion empirical NB2 MC + per-series Fisher weights
- [`amendments/per_plate_injection_recovery_curves.csv`](amendments/per_plate_injection_recovery_curves.csv) — Strictly blind per-plate injection recovery curves for all `2,930` OK plates (for third-party reweighting)
- [`amendments/stage3_final_blind_seal.json`](amendments/stage3_final_blind_seal.json) — Locked Stage 3B blinded transient catalog SHA-256 checksums (`7850b305…`, `d8154475…`, `5f7769c6…`)
- [`amendments/outside_judge_harvard_blind_full.json`](amendments/outside_judge_harvard_blind_full.json) — Independent 12/12 zero-shared-import Outside Judge parity report (`Δ = 0`, 12/12 raw S3 FITS SHA-256 match)
- [`amendments/outside_judge_stage4_DRYRUN_BLIND.json`](amendments/outside_judge_stage4_DRYRUN_BLIND.json) — Independent 10/10 zero-shared-import Stage 4 Outside Judge dry-run parity report (`Δ = 0.000000`)
- [`amendments/mc_joint_power_amendment.json`](amendments/mc_joint_power_amendment.json) — Shared-plate joint 4-gate Monte Carlo power (global null, single-hemisphere nulls, and `5%/10%` signal)
- [`amendments/pilot_psf_extent_sensitivity.json`](amendments/pilot_psf_extent_sensitivity.json) — Constant-aperture-flux brief-flash PSF extent (`0.7×–1.4×`) and sub-pixel center (`0–0.5 px`) sensitivity on excluded sunlit pilot plates
- [`amendments/stage4_DRYRUN_PERMUTED_BLIND.json`](amendments/stage4_DRYRUN_PERMUTED_BLIND.json) — Stage 4 dry-run verification strictly on within-series permuted dummy labels
- [`scripts/`](scripts/) — Complete deterministic Stage 1–4 pipeline (pure NumPy/SciPy/Astropy; `stage4_unblind_analysis.py` defaults strictly to `--mode dry-run-permuted`)

---

## Verify Freeze Integrity

```bash
python3 scripts/verify_freeze.py
```

This verifies all 11 SHA-256 checksums against `preregistration_package/FREEZE_HARVARD_V1.json`, confirms `0` overlap between excluded tuning plates and the blinded main samples, and checks the `|b| ≥ 10°` Galactic-latitude cut across all rows.

## License

MIT License — see [`LICENSE`](LICENSE).
