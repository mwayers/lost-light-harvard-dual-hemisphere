#!/usr/bin/env python3
"""Build the clean, SHA-256 frozen pre-registration package for the Harvard DASCH
Dual-Hemisphere Pre-Sputnik Transient Search (Project Lost Light $150K RFP).
Applies the |b| >= 10 deg Galactic-latitude cut (eliminating Galactic-center crowding
identified during sunlit pilot), builds deterministic 2:1 matched sunlit controls,
recomputes exact 2,000-trial NB Monte Carlo power for H1 and H2, and writes:
  preregistration_package/config/analysis_harvard_v1.json
  preregistration_package/manifests/tier_b_main_sample.csv
  preregistration_package/manifests/tier_a_same_night_pairs.csv
  preregistration_package/manifests/tuning_pairs_excluded.csv
  preregistration_package/pilot/dasch_same_night_pilot.json
  preregistration_package/pilot/mc_power_b10.json
  preregistration_package/FREEZE_HARVARD_V1.json
"""
import csv, hashlib, json, math, os, shutil
import numpy as np

PKG = "preregistration_package"
for sub in ("config", "manifests", "pilot"):
    os.makedirs(os.path.join(PKG, sub), exist_ok=True)

def gal_lat(ra_deg, dec_deg):
    ra = math.radians(ra_deg); dec = math.radians(dec_deg)
    ra_ngp = math.radians(192.85948); dec_ngp = math.radians(27.12825)
    sb = math.sin(dec) * math.sin(dec_ngp) + math.cos(dec) * math.cos(dec_ngp) * math.cos(ra - ra_ngp)
    return math.degrees(math.asin(max(-1.0, min(1.0, sb))))

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

exps = json.load(open("data/dasch_census/exposures_full_ecliptic.json"))
pairs = json.load(open("data/dasch_census/same_night_pairs_full_ecliptic.json"))
pilot_manifest = json.load(open("data/dasch_pilot_pairs/manifest.json"))
pilot_4 = json.load(open("data/dasch_pilot/manifest.json"))

# Exclude ALL plates ever touched in any pilot (both the 4 single cutouts and the 8 sunlit pairs + 2 Gal-center plates)
excluded_plates = set()
for r in pilot_manifest:
    excluded_plates.add(r["a"]); excluded_plates.add(r["b"])
for r in pilot_4:
    excluded_plates.add(r["plate_id"])
excluded_plates.update(["a27314", "a27313", "a21249", "a21247"])

MAIN_SERIES = {"a", "mf", "mc", "adh"}
GAL_B_MIN = 10.0

# Filter Tier B: dark-eligible, |b| >= 10 deg, exptime >= 20 min, not in tuning/pilot
dark_b10 = []
for e in exps:
    if not e["eligible_dark"] or e["ser"] not in MAIN_SERIES:
        continue
    if e["exptime_min"] < 20.0 or e["plate_id"] in excluded_plates:
        continue
    gb = gal_lat(e["ra"], e["dec"])
    if abs(gb) < GAL_B_MIN:
        continue
    e2 = dict(e, gal_b=round(gb, 2))
    dark_b10.append(e2)

shadow_b10 = [e for e in dark_b10 if e["s_edge_max"] >= 0.05]
sunlit_pool = [e for e in dark_b10 if e["s_edge_max"] == 0.0]

# Deterministic 2:1 matching within same series (dec/10 + year/10 + season*2)
rng = np.random.default_rng(20261216)
def doy_angle(yr):
    return 2.0 * math.pi * (yr % 1.0)

sunlit_by_ser = {}
for e in sunlit_pool:
    sunlit_by_ser.setdefault(e["ser"], []).append(e)
for ser in sunlit_by_ser:
    sunlit_by_ser[ser].sort(key=lambda x: (x["plate_id"], x["expnum"]))
shadow_b10.sort(key=lambda x: (x["plate_id"], x["expnum"]))

sh_order = list(range(len(shadow_b10)))
rng.shuffle(sh_order)
matched_sunlit = []
used_sunlit = set()
for _ in (1, 2):
    for idx in sh_order:
        sh = shadow_b10[idx]
        ang_s = doy_angle(sh["yr"])
        best_e = None; best_d = 1e9
        for cand in sunlit_by_ser.get(sh["ser"], []):
            key = (cand["plate_id"], cand["expnum"])
            if key in used_sunlit:
                continue
            ang_c = doy_angle(cand["yr"])
            d = (abs(cand["dec"] - sh["dec"]) / 10.0
                 + abs(cand["yr"] - sh["yr"]) / 10.0
                 + math.hypot(math.cos(ang_c) - math.cos(ang_s), math.sin(ang_c) - math.sin(ang_s)) * 2.0)
            if d < best_d:
                best_d = d; best_e = cand
        if best_e is not None:
            used_sunlit.add((best_e["plate_id"], best_e["expnum"]))
            matched_sunlit.append(best_e)

# Tier A: Same-night pairs with |b| >= 10 deg, exptime >= 20 min, excluding pilot plates
sn_sh = []
sn_su_pool = []
for p in pairs:
    if p["a"] in excluded_plates or p["b"] in excluded_plates:
        continue
    if p["a_exp"] < 20.0 or p["b_exp"] < 20.0:
        continue
    gb = gal_lat(p["ra"], p["dec"])
    if abs(gb) < GAL_B_MIN:
        continue
    p2 = dict(p, gal_b=round(gb, 2))
    if p["is_shadow"]:
        sn_sh.append(p2)
    elif p["is_sunlit"]:
        sn_su_pool.append(p2)

# Match 2:1 sunlit same-night pairs within same ptype
sn_su_by_pt = {}
for p in sn_su_pool:
    sn_su_by_pt.setdefault(p["ptype"], []).append(p)
for pt in sn_su_by_pt:
    sn_su_by_pt[pt].sort(key=lambda x: (x["a"], x["b"]))
sn_sh.sort(key=lambda x: (x["a"], x["b"]))
sn_order = list(range(len(sn_sh)))
rng.shuffle(sn_order)
sn_su_matched = []
used_sn = set()
for _ in (1, 2):
    for idx in sn_order:
        sh = sn_sh[idx]
        ang_s = doy_angle(sh["a_yr"])
        best_p = None; best_d = 1e9
        for cand in sn_su_by_pt.get(sh["ptype"], []):
            key = (cand["a"], cand["b"])
            if key in used_sn:
                continue
            ang_c = doy_angle(cand["a_yr"])
            d = (abs(cand["dec"] - sh["dec"]) / 10.0
                 + abs(cand["a_yr"] - sh["a_yr"]) / 10.0
                 + math.hypot(math.cos(ang_c) - math.cos(ang_s), math.sin(ang_c) - math.sin(ang_s)) * 2.0)
            if d < best_d:
                best_d = d; best_p = cand
        if best_p is not None:
            used_sn.add((best_p["a"], best_p["b"]))
            sn_su_matched.append(best_p)

# Write CSV manifests
tb_path = os.path.join(PKG, "manifests/tier_b_main_sample.csv")
tb_cols = ["role", "plate_id", "ser", "hemi", "expnum", "solnum", "ra", "dec", "gal_b",
           "yr", "expdate", "exptime_min", "lim_mag", "s_topo", "s_geo", "s_edge_max", "sun_alt", "field_alt"]
with open(tb_path, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=tb_cols)
    w.writeheader()
    for role, lst in (("shadow", shadow_b10), ("sunlit", matched_sunlit)):
        for e in lst:
            row = {k: e.get(k) for k in tb_cols}
            row["role"] = role
            w.writerow(row)

ta_path = os.path.join(PKG, "manifests/tier_a_same_night_pairs.csv")
ta_cols = ["role", "ptype", "hemi", "a", "b", "a_sol", "b_sol", "ra", "dec", "gal_b",
           "a_date", "a_yr", "sep_deg", "dt_min", "a_exp", "b_exp", "a_lim", "b_lim",
           "a_s_topo", "b_s_topo", "a_s_geo", "b_s_geo", "overlap_exp"]
with open(ta_path, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=ta_cols)
    w.writeheader()
    for role, lst in (("shadow", sn_sh), ("sunlit", sn_su_matched)):
        for p in lst:
            row = {k: p.get(k) for k in ta_cols}
            row["role"] = role
            w.writerow(row)

tu_path = os.path.join(PKG, "manifests/tuning_pairs_excluded.csv")
with open(tu_path, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["plate_id", "exclusion_reason"])
    for pid in sorted(excluded_plates):
        reason = "pilot_4_single_cutouts" if pid in {r["plate_id"] for r in pilot_4} else (
            "pilot_gal_center_truncated" if pid in {"a27314", "a27313", "a21249", "a21247"} else "sunlit_same_night_tuning_8_pairs")
        w.writerow([pid, reason])

# Copy pilot JSON
shutil.copy("outputs/dasch_same_night_pilot.json", os.path.join(PKG, "pilot/dasch_same_night_pilot.json"))

# Recompute exact 2,000-trial NB Monte Carlo power on the |b| >= 10 deg frozen manifests!
def run_mc(s_t, s_g, mu, overdisp=1.5, n_trials=2000, seed=20261216):
    rng_m = np.random.default_rng(seed)
    n = len(s_t)
    st_c = s_t - s_t.mean(); st_ss = float(np.sum(st_c ** 2))
    X = np.column_stack((np.ones(n), s_g))
    d = s_t - s_g
    d_perp = d - X @ np.linalg.lstsq(X, d, rcond=None)[0]
    d_ss = float(np.sum(d_perp ** 2))

    def sim(f_glint):
        lam = mu * np.maximum(1.0 - f_glint * s_t, 1e-4)
        r = lam / (overdisp - 1.0)
        Y = rng_m.poisson(rng_m.gamma(shape=r[None, :], scale=(overdisp - 1.0), size=(n_trials, n)))
        yc = Y - Y.mean(axis=1, keepdims=True)
        var_y = np.var(Y, axis=1, ddof=1)
        z1 = -(yc @ st_c) / np.sqrt(np.maximum(var_y * st_ss, 1e-9))
        z2 = -(yc @ d_perp) / np.sqrt(np.maximum(var_y * d_ss, 1e-9))
        sl1 = (yc @ st_c) / st_ss
        int1 = Y.mean(axis=1) - sl1 * s_t.mean()
        fh = -sl1 / np.maximum(int1, 1e-6)
        return z1, z2, fh

    z1_0, z2_0, f_0 = sim(0.0)
    ul95 = float(1.64485 * np.std(f_0))
    grid = []
    for f in [0.02, 0.05, 0.10, 0.15, 0.25]:
        z1, z2, _ = sim(f)
        grid.append(dict(
            glint_share=f,
            h1_p05=round(float(np.mean(z1 >= 1.64485)), 4),
            h1_p01=round(float(np.mean(z1 >= 2.32635)), 4),
            h1_5sig=round(float(np.mean(z1 >= 5.0)), 4),
            h1_medZ=round(float(np.median(z1)), 2),
            h2_p05=round(float(np.mean(z2 >= 1.64485)), 4),
            h2_p01=round(float(np.mean(z2 >= 2.32635)), 4),
            h2_medZ=round(float(np.median(z2)), 2),
        ))
    return dict(n=n, eff_shadow=round(float(np.sum(s_t)), 1), mu=mu, overdisp=overdisp,
                h0_fp_p05=round(float(np.mean(z1_0 >= 1.64485)), 4),
                h0_fp_p01=round(float(np.mean(z1_0 >= 2.32635)), 4),
                h0_ul95_share=round(ul95, 4), grid=grid)

tb_all = shadow_b10 + matched_sunlit
tb_st = np.array([e["s_topo"] for e in tb_all], float)
tb_sg = np.array([e["s_geo"] for e in tb_all], float)
tb_h = np.array([0 if e["hemi"] == "S" else 1 for e in tb_all], int)

ta_all = sn_sh + sn_su_matched
ta_st = np.array([0.5 * (p["a_s_topo"] + p["b_s_topo"]) for p in ta_all], float)
ta_sg = np.array([0.5 * (p["a_s_geo"] + p["b_s_geo"]) for p in ta_all], float)

power = dict(
    gal_b_min_deg=GAL_B_MIN,
    tier_b_10s=run_mc(tb_st, tb_sg, 60.0, 1.5, 2000, 101),
    tier_b_15s=run_mc(tb_st, tb_sg, 11.0, 1.5, 2000, 102),
    tier_a_10s=run_mc(ta_st, ta_sg, 60.0, 1.5, 2000, 103),
    tier_a_15s=run_mc(ta_st, ta_sg, 11.0, 1.5, 2000, 104),
    tier_b_south_10s=run_mc(tb_st[tb_h == 0], tb_sg[tb_h == 0], 60.0, 1.5, 1000, 105),
    tier_b_north_10s=run_mc(tb_st[tb_h == 1], tb_sg[tb_h == 1], 60.0, 1.5, 1000, 106),
)
pwr_path = os.path.join(PKG, "pilot/mc_power_b10.json")
json.dump(power, open(pwr_path, "w"), indent=1)

# Print exact sample counts & power
def count_by(lst, key):
    out = {}
    for x in lst:
        out[x[key]] = out.get(x[key], 0) + 1
    return out

summary = dict(
    gal_b_min_deg=GAL_B_MIN,
    excluded_pilot_plates=len(excluded_plates),
    tier_b=dict(
        shadow_total=len(shadow_b10), sunlit_total=len(matched_sunlit), total=len(tb_all),
        shadow_by_hemi=count_by(shadow_b10, "hemi"),
        shadow_by_series=count_by(shadow_b10, "ser"),
        shadow_1949_57=sum(1 for e in shadow_b10 if e["yr"] >= 1949.0),
        shadow_exp30m=sum(1 for e in shadow_b10 if e["exptime_min"] >= 30.0),
        shadow_parallax_ge50=sum(1 for e in shadow_b10 if abs(e["s_topo"] - e["s_geo"]) >= 0.50),
        shadow_parallax_south=sum(1 for e in shadow_b10 if e["hemi"] == "S" and abs(e["s_topo"] - e["s_geo"]) >= 0.50),
        shadow_parallax_north=sum(1 for e in shadow_b10 if e["hemi"] == "N" and abs(e["s_topo"] - e["s_geo"]) >= 0.50),
        eff_shadow_plates=round(float(np.sum(tb_st)), 1),
    ),
    tier_a=dict(
        shadow_pairs=len(sn_sh), sunlit_pairs=len(sn_su_matched), total_pairs=len(ta_all),
        shadow_by_ptype=count_by(sn_sh, "ptype"),
        shadow_by_hemi=count_by(sn_sh, "hemi"),
        shadow_1949_57=sum(1 for p in sn_sh if p["a_yr"] >= 1949.0),
        eff_shadow_pairs=round(float(np.sum(ta_st)), 1),
    ),
)

# Write locked analysis config JSON
cfg = dict(
    config_version="harvard-dual-hemisphere-v1",
    date="2026-12-16",
    sample_selection=dict(
        archive="Harvard College Observatory Plate Stacks via DASCH DR7 / Starglass Public API",
        series_included={"a": "24-in (0.60m) Bruce Doublet (Boyden -29.04 S / Arequipa -16.37 S)",
                         "mf": "10-in (0.25m) Metcalf Triplet (Boyden / Arequipa)",
                         "adh": "32/36-in (0.76-0.81m) Baker-Schmidt (Boyden -29.04 S)",
                         "mc": "16-in (0.40m) Metcalf Doublet (Oak Ridge +42.51 N / Cambridge +42.38 N)"},
        end_before_utc="1957-10-04T00:00:00Z",
        min_exptime_min=20.0,
        sun_alt_max_deg=-12.0,
        field_alt_min_deg=10.0,
        galactic_lat_min_deg=GAL_B_MIN,
        test_box_deg=2.0,
        sunlit_per_shadow=2,
        matching_seed=20261216,
        matching_metric="abs(d_dec)/10 + abs(d_yr)/10 + 2*chord(season) within same plate series",
        same_night_max_dt_min=240.0,
        same_night_max_sep_deg=2.5,
        excluded_tuning_plates=len(excluded_plates),
    ),
    shadow_physics=dict(
        geo_radius_km=42164.0, earth_radius_km=6371.0, danjon_enlargement="1 + 1/85",
        sun_radius_km=695700.0, instants_per_exposure=21,
        south_parallax_shift_deg="+4.2 deg North (Boyden -29.04 S)",
        north_parallax_shift_deg="-5.8 deg South (Oak Ridge +42.51 N)",
    ),
    detection_and_selection=dict(
        bkg_box_px=64, smooth_sigma_px=1.2, detect_sigma=4.0, min_npix=7,
        aperture_radius_px=3.5, primary_z_min=10.0, clean_z_min=15.0, deep_z_min=7.0,
        gaia_match_arcsec=2.5, gaia_veto_arcsec=5.0, ps1_veto_arcsec=5.0, ps1_dmag=2.0,
        asteroid_veto_arcsec=60.0, meteor_radiant_veto_deg=5.0,
        fwhm_law="log10(FWHM) = a * log10(flux) + b fitted to isolated Gaia stars per plate",
        fwhm_rel_bounds=[0.5, 1.8], axis_ratio_min=0.35,
        same_night_partner_veto_z_max=3.5,
        injection_model="2-param H&D saturation curve log10(ap)=logA-log10(1+10^(0.4*(G-G0))) + 3-bin tapered empirical donor PSF (25x25)",
    ),
    decision_rules=dict(
        alpha_primary=0.01,
        h1_claim="Both Tier B dual-hemisphere likelihood test AND Tier A same-night vetted test reject H0 (kappa=0) one-sided at p<0.01, all null/injection checks pass (p>=0.01), and shadow/sunlit data-quality standardized differences |d|<=0.5.",
        h2_parallax_claim="Topocentric GEO shadow s_topo outperforms geocentric s_geo (residualized contrast p<0.01) AND both Southern (North-shifted) and Northern (South-shifted) hemispheres show same-sign positive deficit (each one-sided p<0.05).",
        null_outcome="If H1 fails to reject and all quality/injection checks pass, report calibrated 95% upper limits on glint share and physical flash rate (glints / deg^2 / hr) down to G=16.5 (10sigma) and G=17.1 (7sigma).",
    ),
    sample_summary=summary,
)
cfg_path = os.path.join(PKG, "config/analysis_harvard_v1.json")
json.dump(cfg, open(cfg_path, "w"), indent=1)

# Build FREEZE_HARVARD_V1.json
freeze_files = [
    cfg_path, tb_path, ta_path, tu_path,
    os.path.join(PKG, "pilot/dasch_same_night_pilot.json"), pwr_path,
    "scripts/full_ecliptic_census_dasch.py",
    "scripts/run_dasch_same_night_pilot.py",
    "scripts/build_prereg_package_harvard.py",
    "scripts/lib_p2.py",
    "scripts/outside_judge_phase2.py",
]
hashes = {p: dict(bytes=os.path.getsize(p), sha256=sha256_file(p)) for p in freeze_files}
freeze = dict(
    freeze_id="lost-light-harvard-dual-hemisphere-v1",
    created_utc="2026-12-16",
    blind_status="ALL Earth-shadow plates in tier_b_main_sample.csv and tier_a_same_night_pairs.csv are 100% UNOPENED/UNSCANNED.",
    files=hashes,
)
frz_path = os.path.join(PKG, "FREEZE_HARVARD_V1.json")
json.dump(freeze, open(frz_path, "w"), indent=1)
frz_sha = sha256_file(frz_path)

print("=== FINAL |b|>=10 DEG FROZEN SAMPLE SUMMARY ===")
print(json.dumps(summary, indent=1))
print("\n=== RECOMPUTED POWER ON |b|>=10 DEG FROZEN SAMPLE ===")
for k in ("tier_b_10s", "tier_b_15s", "tier_a_10s", "tier_a_15s", "tier_b_south_10s", "tier_b_north_10s"):
    r = power[k]
    g5 = next(x for x in r["grid"] if x["glint_share"] == 0.05)
    g10 = next(x for x in r["grid"] if x["glint_share"] == 0.10)
    print(f"  {k:17s}: N={r['n']:4d} effSh={r['eff_shadow']:5.1f} | H0_UL95={r['h0_ul95_share']*100:4.2f}% | "
          f"@5%: H1={g5['h1_p01']*100:5.1f}%({g5['h1_medZ']:4.1f}s) H2={g5['h2_p01']*100:5.1f}%({g5['h2_medZ']:4.1f}s) | "
          f"@10%: H1={g10['h1_p01']*100:5.1f}%({g10['h1_medZ']:4.1f}s) H2={g10['h2_p01']*100:5.1f}%({g10['h2_medZ']:4.1f}s)")
print(f"\nFREEZE_HARVARD_V1.json SHA-256: {frz_sha}")
