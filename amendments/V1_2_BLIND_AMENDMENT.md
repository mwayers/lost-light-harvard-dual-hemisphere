# v1.2 Pre-Unblinding Blind Statistical Amendment & Peer-Review Response (P. Karmakar, Review #90810)

**Date:** 2026-12-18 (Strictly 100% Shadow-Blind — Pre-Unblinding)  
**Pre-Registration:** ResearchHub Proposal #34073 (`v1.0-prereg`: `doi:10.5281/zenodo.25309403`; `v1.1-blind-seal`: `doi:10.5281/zenodo.25366026`)  
**Freeze Integrity:** All 11 frozen v1.0 files (`FREEZE_HARVARD_V1.json`) and all 3 sealed Stage 3B blinded catalogs (`stage3_final_blind_seal.json`) remain **bit-for-bit untouched** (`verify_freeze.py`: `11/11 PASS`).  
**Blinding Status:** Zero real Earth-shadow labels have been joined with candidate counts. All Stage 4 statistical outputs below are either (a) strictly non-outcome plate metadata / geometric profiles / synthetic-injection tests, (b) strictly **sunlit-only** empirical placebos (`orig role == 'sunlit'`, `s_edge_max == 0.0`), or (c) Stage 4 `--mode dry-run-permuted` outputs using within-series permuted dummy labels.

---

## Summary of v1.2 Blind Additions Addressing Review #90810

### 1. Explicit `κ = f_glint × η_shadow` Parameterization, Null UL Spread & Optical Fluence Brackets
- **Parameterization (`stage4_unblind_analysis.py`):** Explicitly defines the shadow-modulated parameter as $\kappa = f_{\text{glint}} \cdot \eta_{\text{shadow}}$, where $f_{\text{glint}}$ is the fraction of vetted Tier B single-epoch candidates attributable to sunlit orbital reflectors outside Earth's shadow and $\eta_{\text{shadow}} \in (0, 1]$ is the fractional umbral extinction efficiency ($\eta_{\text{shadow}} = 1.0$ for complete umbral extinction; partial suppression scales the implied glint-fraction bound as $f_{\text{glint,UL95}} = \kappa_{\text{UL95}} / \eta_{\text{shadow}}$).
- **Simulated Null UL Spread (`mc_joint_power_amendment.json`):** Under the pilot-calibrated global null ($\kappa_S = \kappa_N = 0$), the simulated 95% upper limit on $\kappa$ has median **`1.03%`** with `p10–p90 = [1.03%, 1.82%]` (consistent with the `1.19%` pilot-calibrated expectation in `v1.0`).
- **Real Full-Size Plate NB2 Calibration & Physical Fluence Worked Example (`stage4_DRYRUN_PERMUTED_BLIND.json`):** Full-size `2° × 2°` plate extraction (`2,635` OK Tier B plates spanning `5,803.1` effective $\text{deg}^2\cdot\text{hr}$, median exposure `45.0 min`, `637,615` vetted $10\sigma$ candidates) reveals heavier plate-to-plate dispersion than the small pilot cutouts (`a`: median `513`, mean `810.2`, `NB2 r = 0.60`; `mf`: median `65`, mean `93.9`, `NB2 r = 0.52`; `mc`: median `50`, mean `172.4`, `NB2 r = 0.17`). Switching to an exact stratified **NB2 GLM** (`gammaln`, fitted `r = 0.634`, `α = 1.58`) yields a permuted-dry-run $\text{SE}(\hat{\kappa}) = 0.066$ and $\kappa_{\text{UL95}} = 4.92\%$ (`5.40 glints deg^-2 hr^-1` at $\eta_{\text{shadow}} = 1$). Using the Gaia DR3 $G$-band zero-point flux ($F_0 \approx 1.01 \times 10^{-8}\text{ W m}^{-2}$) over a `45 min` (`2,700 s`) exposure, the `G50 = 16.5` threshold maps across reciprocity brackets $\Delta m_{\text{rec}} \in [0.0, 2.0]$ mag to minimum brief-flash optical fluences of **`1.09 × 10^-12` to `6.85 × 10^-12 J m^-2`** (`1.09 × 10^-9` to `6.85 × 10^-9 erg cm^-2`, equivalent to a `1 s` flash of `G = 7.92–9.92`).

### 2. Site-Separated H1/H2, Worked Parallax Geometry Examples, `1949–1957` Era & `δ = −30°` Boundary Balance
- **Site-Separated Reporting (`site_separated_h1_h2`):** Stage 4 now separately reports H1 and H2 for all three historical observatories: **Boyden (`−29.04° S`, `1,663` OK plates)**, **Arequipa (`−16.37° S`, `299` OK plates)**, and **Oak Ridge (`+42.51° N`, `673` OK plates)**.
- **Worked Parallax Geometry Examples (`parallax_geometry_examples`, zero candidate counts):**
  - **Boyden (`a14196`, 1929):** `s_topo(GEO) = 1.000`, `s_geo = 0.000`, `Δδ = +3.24°` (`3.33°` total), dropping from `1.000` (`20–35.8k km`) to `0.000` (`50k km`).
  - **Arequipa (`a08673`, 1908):** `s_topo(GEO) = 1.000`, `s_geo = 0.000`, total parallax shift `2.75°` (hour-angle + latitude offset), dropping to `0.182` at `50k km`.
  - **Oak Ridge (`mc35322`, 1947):** `s_topo(GEO) = 1.000`, `s_geo = 0.000`, `Δδ = −6.40°` (`6.97°` total), dropping to `0.000` at `50k km`.
- **`1949–1957` POSS-I Overlap Subsample (`era_1949_1957`):** `132` OK plates (`46` shadow + `86` matched sunlit), median shadow exposure `45.0 min` (`IQR 45.0–60.0 min`), `44.25` shadow exposure-hours (`114.88` effective $\text{deg}^2\cdot\text{hr}$), closely matched depth & recovery (`G0 = 14.56` shadow vs `14.43` sunlit; `rec10_12_16 = 74.4%` vs `73.8%`).
- **`δ = −30°` Pan-STARRS DR2 / SkyMapper DR4 Boundary (`dec_minus30_catalog_boundary`):** Only `62 / 2,635` (`2.35%`) of Tier B plates lie south of `δ = −30°` (`71 / 2,635 = 2.69%` within `±3°` of the boundary); median plate area (`4.000` vs `3.999 deg²`), `G0` (`13.79` vs `13.91`), and median injection veto survival (`1.000` on both sides) are tightly balanced.

### 3. Strictly Shadow-Blind Sunlit-Only Artificial Shadow-Edge Placebo (`459` Real Sunlit Plates)
- Projecting the exact relative shadow-edge bisection geometry from each bisected shadow plate onto its 2 closest series/declination-matched **strictly sunlit-only** plates (`orig role == 'sunlit'`, `s_edge_max == 0.0` — zero real shadow plates touched) yields **`459` sunlit placebo plates** (`138,556` vetted candidates vs `22,101` empirical injection controls):
  - `obs / exp = 69,609.86 / 69,731.85 = 0.9983`
  - **Apparent deficit bias = `+0.17% ± 1.18%`** (`Z = +0.148`, `p_two_sided = 0.882`)
- This directly calibrates spatial plate-gradient artifacts on real Harvard negatives with `SE = 1.18%` (>4× finer than a `5%` target signal) while remaining 100% shadow-blind.

### 4. Single-Hemisphere-Null Joint Monte Carlo Verification (`mc_joint_power_amendment.json`)
- Using `1,000` shared-plate NB trials explicitly modeling the `622` plates present in both Tier A and Tier B:
  - **Global null (`κ_S = κ_N = 0`):** Joint 4-gate false-positive rate = **`0.000–0.001` (`≤ 0.1%`)**.
  - **Single-hemisphere null (`South = 5% or 10%, North = 0%`, or `North = 5% or 10%, South = 0%`):** Requiring `p_pool < 0.01 ∧ p_S < 0.05 ∧ p_N < 0.05` caps joint 4-gate false positives at **`1.2%–4.9%` (`≤ 0.05`)** across all four single-hemisphere-null regimes (confirming the reviewer's exact analytical bound).
  - **Dual-hemisphere signal (`5%` / `10%`):** Joint 4-gate power = **`86.9%` / `100.0%`** (realistic vetted amplification) and **`48.0%` / `96.4%`** (conservative equal-share).

### 5. Constant-Aperture-Flux Brief-Flash PSF Extent & Sub-Pixel Center Sensitivity (`pilot_psf_extent_sensitivity.json`)
- Tested across 3 **excluded** sunlit pilot plates (`a13489`, `mf20782`, `mc33675`, `240` clean injections across `G = 12–16`) holding aperture flux (`r ≤ 3.5 px`) strictly constant while rescaling radial PSF extent (`0.70×, 0.85×, 1.00×, 1.20×, 1.40×` stellar FWHM) and shifting sub-pixel centroids (`0.00, 0.25, 0.50 px`):
  - `10σ` recovery stays flat across the entire `2×` FWHM range and sub-pixel shift grid: **`91.3%` (`0.70×`)**, **`90.4%` (`0.85×`)**, **`90.0%` (`1.00×`)**, **`90.0%` (`1.20×`)**, **`90.8%` (`1.40×`)**, **`88.8%` (`0.25 px`)**, **`92.1%` (`0.50 px`)**, with **`0 / 240` morphology rejections** across every configuration.

### 6. Audit Provenance, `s_edge_max` Order of Operations & Actual Runtime
- **24 Excluded Plates (`preregistration_package/manifests/tuning_pairs_excluded.csv`):** Complete provenance is frozen in `v1.0`: `16` plates from the 8 sunlit same-night tuning pairs (`sunlit_same_night_tuning_8_pairs`), `4` initial single-cutout pipeline validation plates (`pilot_4_single_cutouts`: `a21951`, `a22039`, `mc27657`, `mc36954`), and `4` early crowded Galactic-center cutouts dropped before setting `|b| ≥ 10°` (`pilot_gal_center_truncated`: `a21247`, `a21249`, `a27313`, `a27314`).
- **Exact `s_edge_max` Order of Operations (`scripts/full_ecliptic_census_dasch.py` L124–L189):** `s_topo` and `s_geo` are time-averaged over `21` uniform instants across `[t_start, t_end]` at the plate center; `s_edge_max` is the **maximum** instantaneous eclipse fraction across `5` field points (plate center plus `±0.7 × fov_half` in RA/Dec) evaluated at `3` instants (start, midpoint, end of exposure), ensuring sunlit controls (`s_edge_max == 0.0`) remain strictly outside Earth's penumbra throughout the exposure.
- **Actual Full-Survey Wall-Clock Time:** End-to-end Stage 3A+3B extraction (HTTP Range streaming of `3,635` full-res `2° × 2°` Rice-1 boxes + Gaia DR3 + IMCCE SkyBoT + Pan-STARRS DR2 + SkyMapper DR4) completed in **~8 hours** (`0` download errors, `6.3 GB` total cache), and Stage 4 + `outside_judge_stage4.py` (`10/10 PASS`, `Δ = 0.000000`) complete in **`14.4 s` + `3.5 s`**.
