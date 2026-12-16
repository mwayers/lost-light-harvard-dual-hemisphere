# Dual-Hemisphere Pre-Sputnik Optical Transient Search (Harvard DASCH DR7)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25309403.svg)](https://doi.org/10.5281/zenodo.25309403)

**Pre-registration & frozen sample package for [Project Lost Light](https://www.researchhub.com/rfp/32931/project-lost-light?view=rfp)**  
**Principal Investigator:** Matthew Ayers (independent researcher)  
**Zenodo Archive DOI (`v1.0-prereg`):** https://doi.org/10.5281/zenodo.25309403  
**Pre-registration Freeze SHA-256 (`FREEZE_HARVARD_V1.json`):** `8224a2ef5f851418ca8742897c61105805698d1165e484d262674961d353c010`  
**Blind Status:** All Earth-shadow main-sample plates in `tier_b_main_sample.csv` and `tier_a_same_night_pairs.csv` are **100% unopened and unanalyzed** as of freeze (`v1.0-prereg`).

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
- [`scripts/`](scripts/) — Pure NumPy/SciPy measurement, census, pilot calibration, package builder, standalone outside-judge, and freeze verifier

---

## Verify Freeze Integrity

```bash
python3 scripts/verify_freeze.py
```

This verifies all 11 SHA-256 checksums against `preregistration_package/FREEZE_HARVARD_V1.json`, confirms `0` overlap between excluded tuning plates and the blinded main samples, and checks the `|b| ≥ 10°` Galactic-latitude cut across all rows.

## License

MIT License — see [`LICENSE`](LICENSE).
