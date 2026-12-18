# Pre-Unblinding v1.1 Blind Amendment & Response to Peer Reviews (Proposal #34073)

**Author:** Matthew Ayers (Independent Researcher)  
**Proposal:** [ResearchHub #34073](https://www.researchhub.com/proposal/34073/do-pre-sputnik-optical-flashes-flip-parallax-across-hemispheres-a-calibrated-dual-hemisphere-earth-shadow-test-on-3297-harvard-dasch-plates-18931957)  
**Frozen Repository & Zenodo Archive:** `https://github.com/mwayers/lost-light-harvard-dual-hemisphere` | `https://doi.org/10.5281/zenodo.25309403`  
**Blinding Status:** **100% SHADOW-BLIND** (Zero Earth-shadow labels joined or inspected prior to this amendment; Stage 4 unblinding code dry-run strictly on within-series permuted dummy labels.)

---

## 0. Conflict-of-Interest Statement (Addressing AI Review Weakness #4)

I declare **no financial, professional, institutional, or personal conflicts of interest**. I have no affiliation with the VASCO project, the Palomar Observatory/POSS-I team, the Athanatos Foundation, ResearchHub, or any member of the Project Lost Light organizing or judging committees, and I have not previously published peer-reviewed studies on Palomar transients. I am competing solely as an eligible independent researcher under the RFP guidelines.

---

## 1. Stage 3 Blinded Extraction & Secondary Vetting Complete — Public SHA-256 Transient Catalog Seal (Addressing S. Choudhury Rigor i)

To strengthen technical blinding beyond trusting the investigator, we have already completed **100% shadow-blind** pixel extraction, per-plate empirical donor-PSF injection calibration, and multi-catalog vetting across the entire frozen manifest **before unblinding**, and we publicly lock the resulting transient catalogs here via SHA-256 prior to the January 15, 2027 pre-registration close:

- **Full-Survey Blinded Coverage (`0` download errors across all archives):**
  - `3,635 / 3,635` unique plates processed (`2,930` passing QC: `478` Boyden `a`, `1,731` Boyden `mf`, `721` Oak Ridge `mc`; `662` unscanned/no-mosaic `solnum = -1`; `43` (`1.4%`) QC/WCS rejects).
  - Median Gaia DR3 astrometric residual across all `2,930` plates: **`0.736"`** (`p95 = 1.096"` vs. `1.5"` gate); H&D saturation curve median **`MAD = 0.0548 dex`**.
  - **`468,800`** empirical donor-star synthetic flash injections evaluated in `G = 12–16` (`761,800` total across `G = 12–18.5`).
  - **Tier A same-night partner-plate veto (`699` complete OK pairs):** eliminated **`68.5%`** (`10σ`) to **`76.1%`** (`15σ`) of raw Gaia-unmatched contaminants at **`1.98%`** true-flash loss.
  - **Secondary optical & solar-system vetoes (`0` errors):** Pan-STARRS DR2 (`δ > −30°`) + SkyMapper DR4 (`δ ≤ −30°`) removed **`23.07%`** of Tier B `10σ` contaminants (and only **`2.19%`** of Tier A same-night vetted survivors — a `10.5×` independent confirmation of same-night vetting) while incurring only **`0.23%`** dead-area loss on `134,232` synthetic flash controls. IMCCE SkyBoT numbered asteroid tracks (`221,783` tracks across all `2,930` plates) and IMO major meteor radiants (`5.0°`) were applied identically to candidates and injection controls (`95.27%` control survival).
- **Standalone Zero-Shared-Import Blind Outside Judge:** Passed **`12 / 12`** stratified plates (`4 a`, `4 mf`, `4 mc`) with bit-for-bit raw AWS S3 Rice FITS + `b01HeaderGz` SHA-256 match and exact `Δ = 0` parity across all `36` candidate counts (`7σ / 10σ / 15σ`).
- **Publicly Locked Stage 3B Blinded Transient Catalog SHA-256 Checksums (frozen prior to unblinding):**
  - `FREEZE_HARVARD_V1.json` (11/11 files verified): `8224a2ef5f851418ca8742897c61105805698d1165e484d262674961d353c010`
  - `stage3_final_blind_tier_b_z10.parquet` (`678,089` vetted `10σ` / `343,792` `15σ` survivors): `7850b3057fc78b6568061af70da19e8a64bc00b0b8c4f42ce6343daddad1135c`
  - `stage3_final_blind_tier_a_z10.parquet` (`66,302` vetted `10σ` / `27,270` `15σ` survivors): `d8154475c27f16fdf125c0313f1f34d1a7747a19deaa4b67da84f16fa5071086`
  - `stage3_final_blind_injections_z10.parquet` (`134,232` passing `10σ` controls): `5f7769c6aa43ad5673fb4c303979e249e80701ac561fc3854b37f377f887858f`

Both the locked Stage 3B Parquet catalogs and our deterministic Stage 4 unblinding script (`scripts/stage4_unblind_analysis.py`) will be archived on GitHub/Zenodo (`v1.1-blind-seal`) prior to unblinding so **any independent third party** can execute Stage 4 directly against the frozen hashes without relying on investigator trust. We are holding actual unblinding strictly sealed until after January 15, 2027 (and will also register these exact hashes via the organizers' forthcoming Python SHA-256 registration tool).

---

## 2. Pre-Unblinding v1.1 Methodological Amendments (Directly Addressing Both Reviews)

All five methodological upgrades below have been coded into `scripts/stage4_unblind_analysis.py` and dry-run verified strictly on within-series permuted dummy shadow labels:

1. **Multi-Altitude Orbital Sweep (`20,000–50,000 km`, addressing AI Weakness #2 & S. Choudhury Rigor ix):**
   - Rather than testing only geostationary radius (`h = 35,786 km`, `r = 42,164 km`), Stage 4 now pre-registers a 5-point orbital-altitude sweep across **`h = 20,000, 25,000, 30,000, 35,786 (GEO), and 50,000 km`** using exact 11-instant topocentric umbra geometry (`Danjon 1 + 1/85`), reporting `κ̂(h)` and `Z_H2(h)` across the full altitude range discussed in the RFP.
2. **Hemisphere–Series Confounding & Archive-Immune Within-Plate Shadow-Edge Test (addressing AI Weakness #0 & S. Choudhury Importance i):**
   - Both reviewers rightly note that our original phrasing (*"no systematic can mimic the parallax flip"*) overstated immunity because North uses `mc` (Oak Ridge) and South uses `a`/`mf` (Boyden/Arequipa). We explicitly qualify that claim:
     - First, **every shadow plate is compared solely against 2:1 matched sunlit controls from the exact same telescope series, site, decade, season, and declination**, cancelling static inter-archive/scanning baseline differences.
     - Second, to guard against any subtle archive-specific seasonal or scanning confound, we elevate our **within-plate shadow-edge bisection test** on individual plates where the topocentric shadow boundary bisects a single glass negative (`0.05 < s_topo < 0.95`), comparing surviving candidates inside vs. outside the shadow edge against **that exact same plate's passing empirical injection controls**. Because both sides sit on the same glass plate, exposed simultaneously and scanned in the same pass, inter-archive or inter-site processing differences cancel identically.
3. **POSS-I Depth & Reciprocity-Failure Mapping (addressing AI Weakness #1 & S. Choudhury Rigor ix):**
   - Stage 4 explicitly maps calibrated physical flash-rate 95% upper limits (`glints / deg² / hr` at `G50 ≈ 16.5` for `10σ` and `17.1` for `7σ`) onto equivalent steady-star POSS-I magnitudes across the reciprocity-failure bracket **`Δm_rec ∈ {0.0, 0.5, 1.0, 2.0} mag`** (showing transparently where Harvard constrains the bright end of the POSS-I transient flux distribution and where fainter POSS-I events remain unconstrained).
4. **Joint Four-Gate Monte Carlo Power Accounting for `Tier A ⊂ Tier B` Overlap (addressing S. Choudhury Rigor ii & vi & AI Weakness #3):**
   - Using `1,000` shared-plate Negative-Binomial trials explicitly modeling the `622` overlapping plates between Tier A and Tier B (`scripts/mc_joint_power_amendment.py`, `outputs/mc_joint_power_amendment.json`):
     - Under `H0` (`0%` glints), the **joint** false-positive rate across all four gates simultaneously is **`≤ 0.1%`** (`0.000–0.001`).
     - Accounting for Tier A's empirically measured `68.5%` contaminant rejection (which amplifies a `5%` Tier B glint share to `14.3%` on Tier A and `10%` to `26.1%`, explicitly reflecting Tier A and Tier B's distinct effective background levels), the **joint 4-gate pass probability** is **`88.3%`** at `5%` Tier B glint share and **`100.0%`** at `10%`.
     - Even under a conservative equal-share model (`κ_A = κ_B`, ignoring Tier A background reduction), joint 4-gate power is `45.4%` at `5%` and **`95.6%`** at `10%`.
   - We also note clearly that the pooled dual-hemisphere `H2` contrast (`99.8%` power at `5%`) is the primary parallax statistic, with South-only (`a+mf`) and North-only (`mc`) reported with full confidence intervals as directional consistency gates.
5. **Complete 4-Category Outcome Classifier, `κ < 0` Falsification Check, & Unconditional Publication Commitment (addressing S. Choudhury Overall i–ii, Rigor iii, Rigor viii, Additional i):**
   - We explicitly define the mixed outcome **`MIXED_NON_GEO_OR_SYSTEMATIC` (`H1+` without `H2+`)**: a statistically significant shadow deficit that fails the opposite-sign parallax flip is **not** claimed as a geostationary glint discovery, and is reported as an unconfirmed / non-GEO or systematic effect requiring follow-up (e.g., altitude-sweep inspection and independent archive re-analysis).
   - Allowing `κ ∈ [−0.95, +0.95]` explicitly serves as a falsification/systematic diagnostic: a significant **`κ < 0`** (`Z ≤ −2.33`, excess transients inside Earth's shadow) would directly flag an unmodeled observational or scheduling confound.
   - Regardless of whether the unblinded result is **confirmed positive**, **clean null**, or **mixed/marginal**, we commit to posting the complete manuscript, open catalogs, and verification scripts on **arXiv, GitHub, and Zenodo**, and submitting to a peer-reviewed journal (*MNRAS* or *PASP*).
   - *Clarification on prior Heidelberg reference (S. Choudhury Importance ii):* Hill (2026) (`doi:10.5281/zenodo.24090376`) is an independent prior pre-registration on Heidelberg Bruce twin plates cited as an archival benchmark (`G50 ≈ 14.75`, 1 shadow pair post-1937); our separate Phase 2 pilot used public Heidelberg scans solely to validate our FITS decoding, H&D calibration, and outside-judge software before selecting Harvard DASCH for 2+ mag greater depth, 64-year baseline, and dual-hemisphere coverage.
   - *Formatting note (S. Choudhury Rigor iv):* Thank you for flagging the duplicated Section 5 heading from rich-text paste formatting — we will clean that up in the final manuscript and repository documentation.
