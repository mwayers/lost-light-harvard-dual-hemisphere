<!-- Project Lost Light ($150K RFP — Deadline Jan 15, 2027) Pre-Registration
     Formatted to the exact six-section Lost Light ResearchHub template.
     Every number below is directly measured from the frozen files hashed in
     preregistration_package/FREEZE_HARVARD_V1.json
     (SHA-256: 8224a2ef5f851418ca8742897c61105805698d1165e484d262674961d353c010).
     Items in [SQUARE BRACKETS] are the GitHub / Zenodo links to paste in after Step 2 (repo release). -->

# Do Pre-Sputnik Optical Flashes Flip Parallax Across Hemispheres? A Calibrated, Dual-Hemisphere Earth-Shadow Test on 3,297 Harvard DASCH Plates (1893–1957)

## 1. Abstract

**(1) Rationale and plan.** Single-epoch point-source transients on First Palomar Sky Survey (POSS-I) photographic plates have been reported to be scarcer inside Earth's geostationary shadow (Villarroel et al. 2025; Bruehl et al. 2026; Doherty 2026), as expected if a fraction were sunlight glints from reflective objects in high orbit before Sputnik 1 (4 October 1957), though plate defects and selection systematics remain actively debated (Watters et al. 2026). Every single-hemisphere test faces a fundamental confound: from a Northern-Hemisphere observatory, Earth's geostationary shadow (`42,164 km`) is always displaced south of the anti-solar point (e.g., `−4.7°` at Palomar, `−5.8°` at Oak Ridge). Here we exploit **both hemispheres simultaneously** using original pre-Sputnik glass negatives from the Harvard College Observatory Plate Stacks (DASCH DR7): **2,439 Southern-Hemisphere exposures** from Boyden Observatory, South Africa (`−29.04° S`, where geostationary parallax shifts Earth's shadow **`+4.2°` NORTH** of the anti-solar point; series `a` 0.60 m Bruce Doublet and `mf` 0.25 m Metcalf Triplet) and **858 Northern-Hemisphere exposures** from Oak Ridge / Cambridge, Massachusetts (`+42.51° N`, where parallax shifts the shadow **`−5.8°` SOUTH**; series `mc` 0.40 m Metcalf Doublet) — a **~10° opposite-sign parallax flip** that no declination, airmass, seasonal, or emulsion systematic can mimic. Across **3,297 dark-eligible, off-Galactic-plane (`|b| ≥ 10°`) pre-Sputnik exposures** (`1,099` Earth-shadow + `2,198` matched sunlit controls, including `819` same-night overlapping pairs for direct static/variable-star vetting), we test both **(H1)** whether calibrated single-epoch transients are suppressed in Earth's topocentric shadow and **(H2)** whether the deficit tracks the opposite-sign North-vs-South geostationary parallax shift. Empirical donor-star injection calibration on 16 sunlit pilot plates already verifies **92.1%–95.8% recovery** across `G = 12–16` (half-efficiency depth `G50 ≈ 16.5` at `10σ`, `17.1` at `7σ`). If no sources are glints, the primary design limits their share to **1.19%** (95% confidence) and sets calibrated physical rate upper limits (glints deg⁻² hr⁻¹) ~2 magnitudes deeper than 0.40 m twin-plate searches.

**(2) Team and facilities.** Matthew Ayers, an independent researcher, is the principal investigator. All plate pixels are publicly served by the Harvard DASCH DR7 / Starglass archive (AWS S3 presigned FITS and cutouts), Gaia DR3 catalogs via ESA TAP, and all image processing runs locally on dedicated Apple Silicon workstation hardware (256 GB unified memory). No human or animal subjects are involved and no ethics approval is required.

**(3) Timeline.** Pre-registration and SHA-256 sample freeze are submitted prior to **15 January 2027** with all Earth-shadow pixels 100% blind and unopened. Full blinded extraction runs February–April 2027; independent outside-judge verification and drand-timelocked unblinding run May–June 2027; public release of catalogs/code, arXiv preprint, and peer-reviewed journal submission complete by **August–September 2027** (within the 9-month RFP window).

**(4) Data sharing.** All code, frozen manifests, SHA-256 checksums, extracted candidate catalogs, injection-recovery sensitivity maps, null checks, and independent audit outputs are released publicly under an MIT license on GitHub (https://github.com/mwayers/lost-light-harvard-dual-hemisphere) and archived on Zenodo with a permanent DOI ([ZENODO DOI]).

---

## 2. Introduction

A photographic transient is a point-like optical source recorded on a single historical exposure that is absent from modern sky surveys and from other exposures of the same field. Villarroel et al. (2025) reported a statistically significant deficit of POSS-I transients inside Earth's shadow at geostationary altitude (~`42,164 km`), subsequently examined with machine-learning artifact filtering (Bruehl et al. 2026), independent catalog re-analysis (Doherty 2026), and critical re-evaluation attributing the apparent deficit to plate defects and observing-schedule confounds (Watters et al. 2026; reply in Villarroel et al. 2026). Resolving whether pre-Sputnik optical glints existed requires **independent, non-Palomar photographic archives** exposed before 4 October 1957, using **original glass negatives** (eliminating POSS-I copy-plate confounds), **explicit empirical injection-recovery calibration**, and **pre-registered blinded statistical decision rules**.

Existing pre-Sputnik searches face a sharp tradeoff between depth, sample size, era coverage, and defect rejection:
- Shallow patrol cameras (e.g., 0.10 m Bamberg, limiting magnitude ~13.2) and small-aperture twin plates (0.40 m Heidelberg Bruce, half-efficiency `G ≈ 14.75`, with only 1 shadow pair after 1937) reject plate defects cleanly but miss faint flashes 2–5 magnitudes brighter than POSS-I.
- Single-hemisphere searches cannot decisively separate a true geostationary-altitude shadow deficit from subtle declination-, airmass-, or opposition-surge-correlated backgrounds, because the topocentric shadow offset always points in the same direction (south of the anti-solar point in the Northern Hemisphere).

The **Harvard College Observatory Plate Stacks (DASCH DR7)** uniquely resolve both bottlenecks. Harvard operated deep, wide-field astrographs on **original glass negatives** in **both hemispheres** throughout 1893–1957:
1. **Southern Hemisphere (Boyden Observatory, Bloemfontein, South Africa, `−29.04° S`, and pre-1927 Arequipa, Peru, `−16.37° S`):** the **24-inch (0.60 m) Bruce Doublet** (`a` series, 24,525 scanned plates, median exposure 45 min, `p90` limiting magnitude `17.78`) and the **10-inch (0.25 m) Metcalf Triplet** (`mf` series, 33,025 scanned plates, median exposure 45 min, `p90` limiting magnitude `17.36`). From Boyden, Earth's shadow at geostationary radius (`42,164 km`) is displaced **`+4.2°` NORTH** of the geocentric anti-solar point.
2. **Northern Hemisphere (Oak Ridge / Agassiz Station, Massachusetts, `+42.51° N`, and pre-1932 Cambridge, `+42.38° N`):** the **16-inch (0.40 m) Metcalf Doublet** (`mc` series, 33,285 scanned plates, `p90` limiting magnitude `17.47`), where geostationary parallax displaces Earth's shadow **`−5.8°` SOUTH** of the anti-solar point.

This geometry creates a **~10° opposite-sign parallax separation** between Southern and Northern plates observing identical ecliptic latitudes and seasons, alongside **273 same-night overlapping Earth-shadow plate pairs** (`≤ 4 h`, `≤ 2.5°` separation, off-Galactic-plane) where static uncatalogued stars, faint galaxies, variable stars, and novae appear on both exposures and are directly vetoed.

### Hypotheses

Let $s_{\text{topo}}(x)$ be the 21-instant time-averaged fraction of the Solar disc hidden by Earth (with Danjon `1 + 1/85` atmospheric radius) along the **topocentric** line of sight from the plate's observatory to geostationary radius (`42,164 km`), and let $s_{\text{geo}}(x)$ be the corresponding **geocentric** shadow fraction from Earth's center (zero parallax). Under a physical model of sunlit high-orbit glints superimposed on shadow-independent background $B_i$, the expected transient density on plate $i$ is:

$$\lambda_i(x) = B_i w_i(x) + \eta E_i \,[1 - \kappa s_{\text{topo}}(x)]$$

where $E_i$ is the plate's injection-calibrated effective exposure-efficiency product, $\eta$ is the glint rate, and $\kappa \in [-1, 1]$ is the shadow suppression factor ($\kappa = 1$ for complete suppression in full shadow; $\kappa = 0$ under the null $H_0$).

#### H1 (Primary Outcome): Pre-Sputnik single-epoch transients are suppressed in Earth's topocentric shadow
$H_1$ states that $\kappa > 0$ across our frozen dual-hemisphere sample. A positive claim requires **all four** pre-specified gates to pass simultaneously:
1. **Tier B (Full Dual-Hemisphere Sample, 3,297 exposures)** rejects $H_0: \kappa = 0$ one-sided at **$p < 0.01$** using the calibrated negative-binomial/profile-likelihood shadow-deficit test AND agrees in sign with the within-plate shadow-edge test;
2. **Tier A (Same-Night Vetted Pair Sample, 819 pairs)** independently rejects $H_0$ one-sided at **$p < 0.01$**;
3. **Both negative controls pass** ($p \ge 0.01$): (a) random-position empirical injected flashes (introduced uniformly without regard to Earth's shadow) show no spurious shadow deficit, and (b) catalogued faint Gaia stars / vetted static sources show no shadow deficit;
4. **Data-quality balance passes:** standardized mean differences $|d| \le 0.5$ between shadow and matched sunlit plates across astrometric residual, limiting depth ($G_{50}$), aperture noise, and empirical injection efficiency.

If $H_1$ does not reject and all quality/injection checks pass, the result is a **clean null**, and we report calibrated **95% confidence upper limits** on both glint share and physical flash rate ($\text{glints deg}^{-2}\,\text{hr}^{-1}$) across `G = 12.0–16.5` (`10σ`) and `G = 12.0–17.1` (`7σ`). Any mixed or failed-check result is classified **inconclusive**.

#### H2 (Co-Primary Physical Discriminator): The deficit tracks the opposite-sign North-vs-South geostationary parallax flip
If transients are genuine sunlight glints at geostationary altitude (`~42,164 km`), the deficit must follow $s_{\text{topo}}$ rather than $s_{\text{geo}}$ — shifting **North** in Southern-Hemisphere Boyden plates and **South** in Northern-Hemisphere Oak Ridge plates. We test the orthogonalized parallax contrast $\Delta s_\perp = (s_{\text{topo}} - s_{\text{geo}})_\perp$ residualized against $s_{\text{geo}}$:
- **H2 claim requires:** (a) the pooled parallax contrast $\Delta s_\perp$ rejects zero-parallax $s_{\text{geo}}$ one-sided at **$p < 0.01$**, AND (b) **both hemispheres independently** show positive topocentric-over-geocentric preference (South Boyden one-sided $p < 0.05$ **and** North Oak Ridge one-sided $p < 0.05$).

---

## 3. Methods

### Sample Construction & Blinding

From a 180-point dense ecliptic-belt census (`λ = 0°..354°` at `6°` spacing × `β = −8°, 0°, +8°`, returning 25,027 unique pre-Sputnik DASCH DR7 exposures with zero API errors), we constructed two strictly nested, SHA-256 frozen samples (`preregistration_package/FREEZE_HARVARD_V1.json`, SHA-256 `8224a2ef5f851418ca8742897c61105805698d1165e484d262674961d353c010`):

1. **Eligibility filters applied prior to any pixel inspection:**
   - Exposure midpoint strictly before **4 October 1957 00:00 UTC** (Sputnik 1 launch);
   - Exposure duration **$\ge 20\text{ min}$** (`1,070` of `1,099` shadow plates — **97.4%** — satisfy $\ge 30\text{ min}$);
   - Astronomical darkness: Solar altitude $< -12^\circ$ and field center altitude $> 10^\circ$ at mid-exposure;
   - **Galactic-plane exclusion $|b| \ge 10^\circ$** (motivated directly by our sunlit pilot, where two Galactic-center fields at $|b| < 2^\circ$ saturated ESA Gaia TAP's 50,000-row synchronous query cap);
   - **Strict pilot exclusion:** all **24 plates** inspected during pilot development (`manifests/tuning_pairs_excluded.csv`) are permanently excluded from both main samples.

2. **Tier B — Full Dual-Hemisphere Frozen Main Sample (`manifests/tier_b_main_sample.csv`):**
   - **1,099 Earth-shadow exposures** ($s_{\text{edge,max}} \ge 0.05$ over the `2°×2°` central test box): **813 Southern Hemisphere** (`211` `a` 0.60 m Bruce + `602` `mf` 0.25 m Metcalf) and **286 Northern Hemisphere** (`286` `mc` 0.40 m Metcalf), totaling **668.3 effective full-shadow plates** (`50` in the 1949–1957 POSS-I era; `323` high-contrast parallax exposures with $|s_{\text{topo}} - s_{\text{geo}}| \ge 0.50$: `224` South + `99` North).
   - **2,198 matched sunlit controls** ($s_{\text{edge,max}} = 0.00$), assigned 2:1 within the **same plate series** using deterministic random order (`seed = 20261216`) minimizing $|\Delta\delta|/10^\circ + |\Delta\text{yr}|/10 + 2\,\|\mathbf{u}_{\text{season}}\|$.
   - **Total Tier B sample:** **3,297 exposures** (`2,439` South + `858` North).

3. **Tier A — Same-Night Vetted Pair Frozen Sample (`manifests/tier_a_same_night_pairs.csv`):**
   - **273 Earth-shadow same-night overlapping pairs** ($\Delta t \le 240\text{ min}$, center separation $\le 2.5^\circ$, both plates $|b| \ge 10^\circ$ and $\ge 20\text{ min}$: `225 mf+mf`, `44 mc+mc`, `3 a+a`, `1 a+mf`; `229` South + `44` North; `16` in 1949–1957; `102.9` effective full-shadow pairs).
   - **546 matched sunlit same-night pairs** (2:1 within same pair type), totaling **819 pairs** (`1,638` exposures).

### Sample Size and Statistical Power

Using 2,000 Negative-Binomial Monte Carlo trials per grid point (`overdispersion φ = 1.5`, calibrated to the real sunlit pilot candidate rates of `60` candidates per `2°×2°` box at `10σ` and `11` per box at `15σ`, in `pilot/mc_power_b10.json`):

| Frozen Sample & Threshold (`|b| ≥ 10°`, `2°×2°` box) | $N$ (Eff. Shadow) | H0 95% UL (Glint Share) | H1 Power @ `5%` (`p<0.01`) | H1 Power @ `10%` (`p<0.01`, med $Z$) | H2 Parallax Power @ `5%` / `10%` (`p<0.01`) |
|---|---|---|---|---|---|
| **Tier B Dual-Hemisphere (`10σ` primary)** | 3,297 (`668.3`) | **1.19%** | **100.0%** (`7.0σ`) | **100.0%** (`13.9σ`) | **99.9%** (`5.3σ`) / **100.0%** (`10.4σ`) |
| **Tier B Dual-Hemisphere (`15σ` ultra-clean)** | 3,297 (`668.3`) | **2.67%** | **77.4%** (`3.0σ`) | **100.0%** (`6.1σ`) | **49.0%** (`2.3σ`) / **98.8%** (`4.5σ`) |
| **Tier A Same-Night Pairs (`10σ` primary)** | 819 (`102.9`) | **3.03%** | **64.2%** (`2.7σ`) | **99.9%** (`5.4σ`) | **37.3%** (`2.0σ`) / **95.4%** (`4.0σ`) |
| **Tier B South-Only (`a+mf`, `−29° S`, `10σ`)** | 2,439 (`484.0`) | **1.33%** | **100.0%** (`6.1σ`) | **100.0%** (`11.9σ`) | **98.5%** (`4.4σ`) / **100.0%** (`8.8σ`) |
| **Tier B North-Only (`mc`, `+42.5° N`, `10σ`)** | 858 (`184.3`) | **2.22%** | **92.9%** (`3.7σ`) | **100.0%** (`7.3σ`) | **68.9%** (`2.8σ`) / **100.0%** (`5.5σ`) |

Under $H_0$ (`0%` glints), empirical false-positive rates are calibrated at `0.044–0.053` ($\alpha = 0.05$) and `0.006–0.012` ($\alpha = 0.01$). Notably, at `10%` glint share, **both hemispheres independently detect the opposite-sign geostationary parallax flip at `> 5σ`** (`8.8σ` North-shifted in South Africa; `5.5σ` South-shifted in Massachusetts).

### Materials, Image Processing, and Selection Procedures

Every parameter is frozen in `config/analysis_harvard_v1.json` and executed by deterministic, pure NumPy/SciPy code with zero machine-learning black boxes:

1. **Pixel ingestion & astrometric registration:** Each plate's central `2°×2°` region is retrieved from DASCH DR7 (presigned AWS S3 full-resolution FITS mosaics / calibrated cutouts) and verified against SHA-256 hashes. Local background is estimated via `64 px` median boxes (`3×3` median-filtered, bilinearly interpolated), smoothed with a `1.2 px` Gaussian, and segmented at `4.0σ` (`≥ 7 px` 8-connected). Every plate is registered directly to proper-motion-propagated **Gaia DR3** positions at the plate's exact JD epoch via a `±120"` 2D offset histogram followed by a 4-stage iterative 6-parameter affine tangent-plane least-squares fit (`12" → 6" → 3" → 2"`). Plates failing to achieve `< 1.5"` median Gaia residual or `< 30` matched stars are rejected prior to unblinding and reported by role.
2. **Photographic saturation & flux-dependent morphology calibration:** Because scanned glass plates saturate nonlinearly (peak density caps while stellar FWHM grows approximately as $\text{flux}^{1/3}$), each plate is calibrated individually against its isolated Gaia-matched stars:
   - **Flux-dependent FWHM law:** 3-iteration `3σ`-clipped linear fit $\log_{10}(\text{FWHM}) = a \log_{10}(\text{flux}) + b$; point-like candidates must satisfy $\text{FWHM} / \text{FWHM}_{\text{exp}}(\text{flux}) \in [0.5, 1.8]$ and axis ratio $\ge 0.35$.
   - **2-parameter H&D saturation curve:** $\log_{10}(\text{ap}_{3.5\text{px}}) = \log A - \log_{10}(1 + 10^{0.4(G - G_0)})$ fitted by L1 Nelder-Mead minimization.
3. **Aperture photometry & catalog/solar-system vetoes:** Aperture flux is measured in an `r = 3.5 px` circular disk with noise $\sigma_{\text{ap}}$ estimated from `3,000` sigma-clipped random sky positions (`primary threshold z ≥ 10.0σ`, with `15.0σ` ultra-clean and `7.0σ` deep sensitivity tiers). Candidates are vetoed if within:
   - **`5.0"`** of any Gaia DR3 source propagated to plate epoch;
   - **`5.0"`** of any Pan-STARRS DR1 (North/equatorial) or Legacy Survey DR10 / SkyMapper (South) optical source brighter than $G_{\text{cand}} + 2\text{ mag}$;
   - **`60.0"`** of any computed numbered asteroid ephemeris track over the exposure;
   - **`5.0°`** of an active IMO major meteor shower radiant;
   - Bright-star halo/diffraction mask (interpolated by Gaia $G$, `60"` around $G < 9$ stars) and DASCH scanner/ink-marking masks.
4. **Tier A same-night second-plate vetting:** On all `819` Tier A pairs, forced `3.5 px` aperture photometry is evaluated on the same-night partner plate (taking the `3×3 px` max around the astrometrically mapped sky position to allow `1–2"` residual jitter). Any source with $z_{\text{partner}} \ge 3.5\sigma$ is vetoed as a persistent static or variable object.
5. **Empirical donor-star injection calibration (per plate):** On every plate, `240–600` synthetic flashes (`G = 12.0–18.5`) are injected using **3-bin tapered empirical donor-star stamps** (`25×25 px`, built from isolated Gaia-matched stars in `G ∈ [11.5,14.5), [14.5,16.5), [16.5,19.0]`, scaled by the plate's empirical saturation curve and clipped at plate max) — passing through the exact same detection, morphology, catalog, and same-night partner-veto code. Control positions for within-plate shadow tests are drawn from passing injected-flash positions (matching Villarroel 2026 replication guidelines: controls are neither stars nor observed transients, and inherit exact crowding/edge/vignetting losses).

### Planned Analyses, Blinding, and Independent Audit

- **Two-stage blinded execution:** Stage 1 downloads and extracts all candidates, injection curves, and quality diagnostics **blind to Earth-shadow labels** (plate timestamps and shadow values are stripped from the extraction module). Stage 1 writes the complete candidate catalog and hashes it with SHA-256 (optionally encrypted via drand timelock to a pre-announced unlock round). Stage 2 verifies every SHA-256 checksum against `FREEZE_HARVARD_V1.json`, computes the H1, H2, within-plate shadow-edge, and positive/negative control statistics, and checks shadow-vs-sunlit data quality balance.
- **Standalone Outside-Judge Verification:** Following our validated Phase 2 methodology (`scripts/outside_judge_phase2.py`), a zero-shared-import standalone verification script independently re-reads raw FITS bytes, verifies all SHA-256 hashes, and recomputes empirical recovery, candidate counts, and H1/H2 test statistics within pre-registered tolerances (`|Δrecovery| ≤ 0.05`, exact candidate-count parity).
- **Limitations & safeguards:**
  1. *Single-plate emulsion defects:* Unlike simultaneous twin astrographs, individual Harvard plates contain single-plate defects that dilute fractional glint share for a fixed physical glint rate. We guard against false positives via Tier A same-night vetting, optical-PSF local shape comparison, matched sunlit controls, within-plate shadow-edge tests, and the **H2 dual-hemisphere opposite-sign parallax flip** (which defects cannot produce), and we report calibrated physical rates ($\text{glints deg}^{-2}\,\text{hr}^{-1}$) alongside glint shares.
  2. *Reciprocity failure:* Brief sub-second flashes may record 0.5–2.0 mag brighter than steady stars of equal fluence; this systematic is carried explicitly as a bracket when converting limiting $G$ to physical flash energy, and does not affect H1 or H2 shadow/parallax tests.
  3. *Southern vs. Northern optical catalog depth:* Pan-STARRS covers $\delta > -30^\circ$ while deeper southern Boyden fields ($\delta < -30^\circ$) use Gaia DR3 + Legacy Survey DR10 / SkyMapper. Because sunlit controls are matched 2:1 in declination within the same plate series, any declination-dependent catalog completeness cancels by construction and is further checked by the South-only and North-only H2 tests.

### Ethics, Data Management, and AI Disclosure

All scans and star catalogs are public archival datasets with no human or animal subjects. All code, frozen manifests, extracted catalogs, and verification logs will be published openly on GitHub (MIT license) and Zenodo (DOI), with the manuscript posted on arXiv and submitted to a peer-reviewed journal (e.g., *MNRAS* or *PASP*).

**AI Assistance Disclosure:** AI coding assistants were used to assist in writing the deterministic Python image-processing pipeline, executing the ecliptic census/pilot calibration scripts, and drafting prose. All scientific design choices, blinding protocols, and verification checks are reviewed and owned by the investigator, and **zero AI/ML models are used to classify or adjudicate transient candidates**: every cut is a deterministic, logged numerical computation reproducible bit-for-bit from the public scans.

---

## 4. Pilot Data

Prior to freezing this pre-registration, we executed two end-to-end sunlit/calibration pilots (leaving all main-sample Earth-shadow pixels 100% blind):

1. **Dual-Hemisphere Same-Night Sunlit Harvard DASCH Pilot (`pilot/dasch_same_night_pilot.json`):** We downloaded 16 real FITS cutouts (`835×835 px`, `1.44"/px`, `20'×20'`) forming **8 clean off-Galactic-plane (`|b| ≥ 15°`) sunlit same-night pairs** across all three core series (`2 a+a` South, `3 mf+mf` South, `3 mc+mc` North) and ran full astrometric solving, empirical 3-bin donor-PSF injection (`1,920` injections across `G = 12.0–18.5`), and same-night partner-plate vetting:
   - **Astrometric accuracy:** All 16 plates locked onto Gaia DR3 with median residuals **`0.37"–0.68"`** (`168–461` matched stars `< 2"` per cutout).
   - **Photographic calibration:** 2-parameter H&D saturation curve fit all plates with **`MAD = 0.033–0.056 dex`** and zero analytic PSF fallbacks (`13–40` empirical donors per brightness bin).
   - **Single-epoch injection recovery WITH same-night partner veto (`G = 12.0–16.0`):** **`95.8%`** (`1,104/1,153`) at `7σ`, **`92.1%`** at `10σ`, and **`76.3%`** in `G = 16.0–16.5` (half-efficiency `G50 ≈ 16.5` at `10σ`, `17.1` at `7σ`). The same-night partner veto (`z_partner < 3.5σ`) incurred only **`0.1%`** true-flash loss while removing **`34.1%`** (`10σ`) to **`37.5%`** (`15σ`) of real uncatalogued persistent/variable contaminants (`1.69` vetted candidates per `0.11 deg²` at `10σ`; `0.31` at `15σ`).
   - **Throughput:** Full calibration + extraction ran in **~0.5 s per cutout** locally on Apple Silicon, confirming the full `3,297`-plate main run (`2°×2°` boxes) is comfortably executable locally in under 1–2 weeks of wall-clock time (including polite API download pacing).
2. **Independent Twin-Plate Pipeline Validation (Heidelberg Bruce v2):** Before selecting Harvard DASCH, we independently validated our exact FITS decoding, affine Gaia solver, H&D saturation model, and standalone zero-shared-import outside-judge architecture on 8 real Heidelberg Bruce twin pairs (`4` CAL + `4` blind HO), achieving **88.89% bright recovery** (`656/738`) with **0.0000 shifted-chance false twins/pair** and exact `Δ = 0.00000` primary/outside-judge agreement across all 16 plates.

---

## 5. Budget & 9-Month Execution Milestones

**Total funding requested at pre-registration: `$0`.**

All data (Harvard DASCH DR7 via AWS S3 presigned FITS / Starglass API, Gaia DR3 via ESA TAP, Pan-STARRS/Legacy Survey) are publicly accessible at zero cost, and all compute and storage (~1–2 TB working cache) will execute on existing local workstation hardware (Apple Mac Studio, 256 GB unified memory). No upfront grant support is requested; the team is competing strictly for Project Lost Light's retrospective awards.

| Milestone | Target Window | Deliverable |
|---|---|---|
| **M1 — Pre-registration & Freeze** | By **15 Jan 2027** | Publish pre-registration on ResearchHub + Zenodo DOI of `FREEZE_HARVARD_V1.json` and manifests |
| **M2 — Blinded Ingestion & Extraction** | Feb – Apr 2027 | Process all 3,297 Tier B exposures & 819 Tier A pairs blind to shadow labels; register SHA-256 of candidate catalog |
| **M3 — Outside-Judge Audit & Unblinding** | May – Jun 2027 | Standalone outside-judge verification; unblind H1, H2 parallax flip, within-plate, and null/quality checks |
| **M4 — Open Release & Journal Submission** | Jul – Sep 2027 | Public GitHub/Zenodo data & code release, arXiv preprint, and peer-reviewed journal submission (*MNRAS* / *PASP*) |

---

## 6. References

1. Bruehl, S., Doherty, B., Streblyanska, A. & Villarroel, B. (2026). Use of machine learning to enhance detection of transient astronomical phenomena in historical observatory images. *Scientific Reports*, **16**, 31890.
2. Doherty, B. (2026). Independent replication of nuclear test-transient correlations and Earth shadow deficit in POSS-I photographic plates. *arXiv:2604.00056*.
3. Gaia Collaboration, Vallenari, A. et al. (2023). Gaia Data Release 3: Summary of the content and survey properties. *Astronomy & Astrophysics*, **674**, A1.
4. Grindlay, J. et al. (2012). Opening the 100-year window for time-domain astronomy (DASCH). *IAU Symposium*, **285**, 29–34; DASCH Data Release 7 / Starglass (`https://starglass.cfa.harvard.edu`).
5. Hill, D. (2026). Do flashes on simultaneous Heidelberg plates avoid Earth's shadow? Pre-registration & Zenodo archive (`doi:10.5281/zenodo.24090376`).
6. Solano, E., Villarroel, B. & Rodrigo, C. (2022). Discovering vanishing objects in POSS I red images using the Virtual Observatory. *MNRAS*, **515**, 1380.
7. Villarroel, B. et al. (2021). Exploring nine simultaneously occurring transients on April 12th 1950. *Scientific Reports*, **11**, 12794.
8. Villarroel, B. et al. (2025). Aligned, multiple-transient events in the First Palomar Sky Survey. *PASP*, **137**, 104504.
9. Villarroel, B. (2026). Replications, validations and exciting developments (Recommendations for future replication efforts). VASCO Network, 11 July 2026.
10. Villarroel, B., Streblyanska, A., Bruehl, S. & Geier, S. (2026). A response to "Critical evaluation of studies alleging evidence for technosignatures in the POSS1-E photographic plates". *arXiv:2602.15171*.
11. Watters, W. A. et al. (2026). Critical evaluation of studies alleging evidence for technosignatures in the POSS1-E photographic plates. *arXiv:2601.21946*.
