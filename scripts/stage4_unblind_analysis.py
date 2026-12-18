#!/usr/bin/env python3
"""
Stage 4 Statistical Analysis Suite for Project Lost Light (Harvard DASCH Dual-Hemisphere).
Implements ALL pre-registered hypotheses (H1, H2, within-plate shadow edge, negative controls,
data-quality balance) PLUS all v1.1 blind-amendment reviewer upgrades:
  1. Multi-altitude orbital sweep (h = 20,000, 25,000, 30,000, 35,786 [GEO], 50,000 km)
  2. Within-plate shadow-edge bisection vs. empirical injection controls (site/archive-immune)
  3. Inverted-hemisphere & shifted-epoch negative control placebos
  4. Explicit POSS-I depth & reciprocity-failure bracket mapping (Delta m_rec = 0.0..2.0 mag)
  5. Complete 4-category decision classifier (including H1+/H2- mixed outcome & kappa < 0 check)

STRICT BLINDING LOCK:
  - Defaults to `--mode dry-run-permuted` (randomly permutes shadow labels within series so
    real Earth-shadow outcomes are NEVER computed or revealed during pre-unblinding dry runs).
  - Real unblinding requires explicit `--mode UNBLIND --confirm-unblind-token UNBLIND_HARVARD_AFTER_JAN15`.
"""
import argparse, csv, hashlib, json, math, sys, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.special import gammaln
from scipy.stats import norm

ROOT = Path(__file__).resolve().parent.parent
FREEZE_PATH = ROOT / "preregistration_package/FREEZE_HARVARD_V1.json"
SEAL_PATH = ROOT / "outputs/stage3_final_blind_seal.json"
TB_CSV = ROOT / "preregistration_package/manifests/tier_b_main_sample.csv"
TA_CSV = ROOT / "preregistration_package/manifests/tier_a_same_night_pairs.csv"
PLATE_DIR = ROOT / "data/stage3_blind/plates"

R_EARTH_KM = 6371.0
R_SUN_KM = 695700.0
AU_KM = 149597870.7
DANJON = 1.0 + 1.0 / 85.0
ALTITUDES_KM = [20000.0, 25000.0, 30000.0, 35786.0, 50000.0]  # orbital altitudes above Earth surface

# Observatory geodetic coordinates (lat_deg, lon_deg_east)
OBS_COORDS = {
    "a": (-29.0389, 26.4056),    # Boyden South Africa (post-1927; Arequipa -16.37 pre-1927 handled below)
    "mf": (-29.0389, 26.4056),
    "adh": (-29.0389, 26.4056),
    "mc": (42.5053, -71.5583),   # Oak Ridge MA
}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def verify_all_seals():
    freeze = json.loads(FREEZE_PATH.read_text())
    for rel, meta in freeze["files"].items():
        got = sha256_file(ROOT / rel)
        if got != meta["sha256"]:
            raise RuntimeError(f"FREEZE hash mismatch on {rel}")
    seal = json.loads(SEAL_PATH.read_text())
    for rel, exp_sha in seal["sealed_files_sha256"].items():
        got = sha256_file(ROOT / rel)
        if got != exp_sha:
            raise RuntimeError(f"STAGE 3B SEAL hash mismatch on {rel}")
    return len(freeze["files"]), len(seal["sealed_files_sha256"])


def jd_from_iso(iso_str: str) -> float:
    import re
    from datetime import timedelta
    s = iso_str.strip().replace("Z", "+00:00")
    # Handle archival DASCH timestamps with rounded 60.0 seconds (e.g., 04:15:60.0)
    m = re.match(r"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:)(\d{2}(?:\.\d+)?)(.*)$", s)
    if m and float(m.group(2)) >= 60.0:
        extra_s = float(m.group(2))
        dt = datetime.fromisoformat(m.group(1) + "00" + m.group(3)) + timedelta(seconds=extra_s)
    else:
        dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return 2440587.5 + dt.timestamp() / 86400.0


def sun_unit_vec(jd: float) -> np.ndarray:
    """Low-precision (0.01 deg) solar geocentric unit vector (ICRS/J2000)."""
    n = jd - 2451545.0
    L = math.radians((280.460 + 0.9856474 * n) % 360.0)
    g = math.radians((357.528 + 0.9856003 * n) % 360.0)
    lam = L + math.radians(1.915 * math.sin(g) + 0.020 * math.sin(2.0 * g))
    eps = math.radians(23.439 - 0.0000004 * n)
    return np.array([math.cos(lam), math.cos(eps) * math.sin(lam), math.sin(eps) * math.sin(lam)], dtype=np.float64)


def obs_ecef_to_eci(jd: float, lat_deg: float, lon_deg: float) -> np.ndarray:
    """Geocentric equatorial position vector of observatory in km."""
    d = jd - 2451545.0
    gmst_deg = (280.46061837 + 360.98564736629 * d) % 360.0
    lst = math.radians((gmst_deg + lon_deg) % 360.0)
    lat = math.radians(lat_deg)
    return R_EARTH_KM * np.array([math.cos(lat) * math.cos(lst), math.cos(lat) * math.sin(lst), math.sin(lat)])


def in_earth_shadow_at_alt(ra_deg, dec_deg, jd_arr, lat_deg, lon_deg, alt_km: float, geocentric: bool = False):
    """Evaluate exact fraction of instants in jd_arr where line-of-sight (ra_deg, dec_deg)
    intersecting orbital sphere R_orb = R_EARTH + alt_km lies inside Earth's Danjon-enlarged umbra."""
    ra = np.radians(np.asarray(ra_deg, dtype=np.float64))
    dec = np.radians(np.asarray(dec_deg, dtype=np.float64))
    u = np.stack((np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)), axis=-1)  # (..., 3)
    R_orb = R_EARTH_KM + alt_km
    hits = np.zeros(u.shape[:-1], dtype=np.float64)
    for jd in jd_arr:
        s_sun = sun_unit_vec(jd)
        r_obs = np.zeros(3) if geocentric else obs_ecef_to_eci(jd, lat_deg, lon_deg)
        # Solve |r_obs + t*u|^2 = R_orb^2 for t > 0
        b = np.sum(r_obs * u, axis=-1)
        c = float(np.dot(r_obs, r_obs)) - R_orb * R_orb
        disc = np.maximum(b * b - c, 0.0)
        t = -b + np.sqrt(disc)
        p = r_obs + t[..., None] * u  # geocentric satellite position (km)
        # Projection along anti-solar axis (-s_sun)
        z_anti = -np.sum(p * s_sun, axis=-1)
        p_perp = np.linalg.norm(p + z_anti[..., None] * s_sun, axis=-1)
        # Umbra radius at distance z_anti behind Earth (with Danjon enlargement)
        r_umb = R_EARTH_KM * DANJON - z_anti * ((R_SUN_KM - R_EARTH_KM) / AU_KM)
        hits += ((z_anti > 0.0) & (p_perp < np.maximum(r_umb, 0.0))).astype(np.float64)
    return hits / len(jd_arr)


def compute_plate_shadow_at_alt(ra_c, dec_c, expdate, exptime_min, ser, yr, alt_km, invert_hemi=False, shift_hours=0.0):
    jd_mid = jd_from_iso(expdate) + shift_hours / 24.0
    half_d = 0.5 * (exptime_min / 1440.0)
    jd_arr = np.linspace(jd_mid - half_d, jd_mid + half_d, 11)
    if ser in ("a", "mf", "adh"):
        lat, lon = (-16.373, -71.537) if yr < 1927.5 else (-29.0389, 26.4056)
    else:
        lat, lon = (42.5053, -71.5583)
    if invert_hemi:
        lat = -lat
    return float(in_earth_shadow_at_alt(ra_c, dec_c, jd_arr, lat, lon, alt_km, geocentric=False))


def fit_nb_profile_kappa(y, s, offset, strata, grid_ul=True):
    """Exact series/decade-stratified Negative-Binomial (NB2) GLM MLE for kappa in [-0.95, 0.95].
    Model: E[y_i] = exp(alpha_{stratum(i)} + log(offset_i)) * (1 - kappa * s_i),
           Var(y_i) = mu_i + mu_i^2 / r   (true NB2 log-likelihood via gammaln).
    Properly down-weights heavy-tailed damaged/scratched plates vs. Quasi-Poisson."""
    y = np.asarray(y, dtype=np.float64)
    s = np.asarray(s, dtype=np.float64)
    off = np.maximum(np.asarray(offset, dtype=np.float64), 1e-6)
    st_codes, st_inv = np.unique(strata, return_inverse=True)
    n_st = len(st_codes)

    def nb2_nll(kappa_val, r_log, alphas):
        r = math.exp(max(-5.0, min(8.0, float(r_log))))
        mu = np.maximum(off * np.exp(np.clip(alphas[st_inv], -12.0, 12.0)) * (1.0 - kappa_val * s), 1e-6)
        ll = np.sum(
            gammaln(y + r) - gammaln(r) - gammaln(y + 1.0)
            + r * np.log(r / (r + mu)) + y * np.log(mu / (r + mu))
        )
        return -float(ll)

    init_a = np.array([math.log(max(y[st_inv == g].sum() / max(off[st_inv == g].sum(), 1e-6), 0.1)) for g in range(n_st)])
    res0 = minimize(lambda p: nb2_nll(0.0, p[0], p[1:]), np.concatenate(([0.0], init_a)), method="BFGS")
    nll0 = float(res0.fun)
    r0 = float(math.exp(max(-5.0, min(8.0, float(res0.x[0])))))

    res1 = minimize(
        lambda p: nb2_nll(math.tanh(p[0]) * 0.95, p[1], p[2:]),
        np.concatenate(([0.0], res0.x)),
        method="BFGS",
    )
    nll1 = float(res1.fun)
    khat = float(math.tanh(res1.x[0]) * 0.95)
    rhat = float(math.exp(max(-5.0, min(8.0, float(res1.x[1])))))
    dlr = max(0.0, 2.0 * (nll0 - nll1))
    z_nb = math.copysign(math.sqrt(dlr), khat)
    p1 = float(1.0 - norm.cdf(z_nb))
    p2 = float(2.0 * (1.0 - norm.cdf(abs(z_nb))))

    # Exact NB2 profile-LR 95% upper limit on kappa via bisection (8 BFGS evaluations -> ~0.2s)
    ul95 = 0.95
    if grid_ul:
        nll_base = min(nll0, nll1) if khat > 0 else nll0
        thresh = 0.5 * (1.6448536 ** 2)
        def prof_delta(kv):
            rk = minimize(lambda p: nb2_nll(float(kv), p[0], p[1:]), res1.x[1:], method="BFGS")
            return float(rk.fun) - nll_base
        lo_k = max(khat, 0.0)
        hi_k = 0.95
        if prof_delta(hi_k) >= thresh:
            for _ in range(10):
                mid_k = 0.5 * (lo_k + hi_k)
                if prof_delta(mid_k) >= thresh:
                    hi_k = mid_k
                else:
                    lo_k = mid_k
            ul95 = float(hi_k)
    se_approx = abs(khat / z_nb) if abs(z_nb) > 0.15 else (ul95 / 1.6449)
    return {
        "n_obs": int(len(y)),
        "sum_y": int(y.sum()),
        "eff_shadow": round(float(s.sum()), 2),
        "kappa_hat": round(khat, 5),
        "se": round(se_approx, 5),
        "z_stat": round(z_nb, 3),
        "p_one_sided": float(f"{p1:.4g}"),
        "p_two_sided": float(f"{p2:.4g}"),
        "ul95_kappa": round(ul95, 5),
        "nb2_r_disp": round(rhat, 4),
        "nb2_alpha": round(1.0 / max(rhat, 1e-6), 4),
        "negative_kappa_flag": bool(z_nb <= -2.3263),
    }


def fit_h2_parallax_contrast(y, s_topo, s_geo, offset, strata):
    """Exact pre-registered H2 residualized contrast under true NB2 GLM:
    Compares 2-parameter NB2 model (s_geo + s_topo) vs. nested geocentric-only NB2 model (s_geo)."""
    y = np.asarray(y, dtype=np.float64)
    st = np.asarray(s_topo, dtype=np.float64)
    sg = np.asarray(s_geo, dtype=np.float64)
    off = np.maximum(np.asarray(offset, dtype=np.float64), 1e-6)
    st_codes, st_inv = np.unique(strata, return_inverse=True)
    n_st = len(st_codes)

    def nll_2(k_geo, k_topo, r_log, alphas):
        r = math.exp(max(-5.0, min(8.0, float(r_log))))
        # Multiplicative rate factor exp(-k_geo*sg - k_topo*st) matches log-link NB2 GLM cleanly for any (k_geo, k_topo)
        eta = np.clip(alphas[st_inv] - k_geo * sg - k_topo * st, -12.0, 12.0)
        mu = np.maximum(off * np.exp(eta), 1e-6)
        ll = np.sum(
            gammaln(y + r) - gammaln(r) - gammaln(y + 1.0)
            + r * np.log(r / (r + mu)) + y * np.log(mu / (r + mu))
        )
        return -float(ll)

    init_a = np.array([math.log(max(y[st_inv == g].sum() / max(off[st_inv == g].sum(), 1e-6), 0.1)) for g in range(n_st)])
    # Nested null: k_topo = 0 (only s_geo acts)
    res_g = minimize(lambda p: nll_2(p[0], 0.0, p[1], p[2:]), np.concatenate(([0.0, 0.0], init_a)), method="BFGS")
    # Full model: k_geo + k_topo both free
    res_f = minimize(lambda p: nll_2(p[0], p[1], p[2], p[3:]), np.concatenate(([res_g.x[0], 0.0], res_g.x[1:])), method="BFGS")
    dlr = max(0.0, 2.0 * (float(res_g.fun) - float(res_f.fun)))
    k_topo_hat = float(res_f.x[1])
    z_h2 = math.copysign(math.sqrt(dlr), k_topo_hat)
    return {
        "n_obs": int(len(y)),
        "z_h2_contrast": round(z_h2, 3),
        "p_one_sided": float(f"{1.0 - norm.cdf(z_h2):.4g}"),
        "p_two_sided": float(f"{2.0 * (1.0 - norm.cdf(abs(z_h2))):.4g}"),
        "beta_topo_loglink": round(k_topo_hat, 5),
        "beta_geo_null": round(float(res_g.x[0]), 5),
        "nb2_r_disp": round(float(math.exp(max(-5.0, min(8.0, float(res_f.x[2]))))), 4),
    }


def quality_balance_check(df_plates):
    """Standardized mean differences (Cohen's d) between shadow (s_topo >= 0.5) and sunlit (s_topo == 0)."""
    sh = df_plates[df_plates["s_topo"] >= 0.5]
    su = df_plates[df_plates["s_topo"] == 0.0]
    cols = ["med_res_as", "G0", "sat_mad", "sigma_ap", "star_med_fwhm_px", "gaia_n", "rec10_12_16"]
    out = {}
    max_abs_d = 0.0
    for c in cols:
        a = sh[c].dropna().to_numpy(float)
        b = su[c].dropna().to_numpy(float)
        if len(a) < 5 or len(b) < 5:
            continue
        sp = math.sqrt(max(0.5 * (np.var(a, ddof=1) + np.var(b, ddof=1)), 1e-12))
        d = float((np.mean(a) - np.mean(b)) / sp)
        max_abs_d = max(max_abs_d, abs(d))
        out[c] = {"shadow_mean": round(float(np.mean(a)), 4), "sunlit_mean": round(float(np.mean(b)), 4), "cohens_d": round(d, 3)}
    return {"n_shadow_ge50": int(len(sh)), "n_sunlit_0": int(len(su)), "max_abs_d": round(max_abs_d, 3), "pass_d_le_05": bool(max_abs_d <= 0.5), "metrics": out}


def within_plate_shadow_edge_test(df_cands, df_injs, df_plates, permute=False, rng=None):
    """Within-plate shadow-edge bisection test (100% archive/site/series immune!).
    On individual plates where 0.10 < s_topo < 0.90 (or s_edge_max > 0 & s_topo < 0.95),
    compare fraction of surviving vetted candidates inside topocentric GEO shadow vs.
    fraction of THAT SAME PLATE's passing Villarroel-2026 empirical injection controls inside shadow."""
    edge_plates = df_plates[df_plates["s_edge_max"] > 0.05].copy()
    if len(edge_plates) == 0:
        return {"n_edge_plates": 0, "z_within_plate": 0.0, "p_one_sided": 0.5}

    c_surv = df_cands[df_cands["pass_all_vetoes"] == True]
    i_surv = df_injs[df_injs["pass_all_vetoes"] == True]
    c_grp = {pid: g for pid, g in c_surv.groupby("plate_id", sort=False)}
    i_grp = {pid: g for pid, g in i_surv.groupby("plate_id", sort=False)}

    obs_in_sum = 0.0
    exp_in_sum = 0.0
    var_sum = 0.0
    n_used = 0
    tot_cands = 0
    tot_injs = 0

    for r in edge_plates.itertuples():
        pid = r.plate_id
        if pid not in c_grp or pid not in i_grp:
            continue
        cg = c_grp[pid]
        ig = i_grp[pid]
        if len(cg) < 2 or len(ig) < 5:
            continue
        jd_mid = jd_from_iso(r.expdate)
        half_d = 0.5 * (float(r.exptime_min) / 1440.0)
        jd_arr = np.linspace(jd_mid - half_d, jd_mid + half_d, 7)
        if r.ser in ("a", "mf", "adh"):
            lat, lon = (-16.373, -71.537) if r.yr < 1927.5 else (-29.0389, 26.4056)
        else:
            lat, lon = (42.5053, -71.5583)

        c_sh = in_earth_shadow_at_alt(cg["ra"].to_numpy(), cg["dec"].to_numpy(), jd_arr, lat, lon, 35786.0)
        i_sh = in_earth_shadow_at_alt(ig["ra"].to_numpy(), ig["dec"].to_numpy(), jd_arr, lat, lon, 35786.0)
        if permute and rng is not None:
            # In dry-run-permuted mode, randomly pool & permute candidate vs injection labels inside the plate!
            pooled = np.concatenate([c_sh, i_sh])
            rng.shuffle(pooled)
            c_sh = pooled[:len(c_sh)]
            i_sh = pooled[len(c_sh):]
        p_in = float(np.mean(i_sh))
        if p_in <= 0.02 or p_in >= 0.98:
            continue
        nc = len(c_sh)
        ni = len(i_sh)
        obs_in_sum += float(np.sum(c_sh))
        exp_in_sum += nc * p_in
        # Variance includes binomial sampling of candidates + finite injection control sample
        var_sum += nc * p_in * (1.0 - p_in) * (1.0 + nc / max(ni, 1.0))
        n_used += 1
        tot_cands += nc
        tot_injs += ni

    # Positive Z means FEWER candidates inside shadow than expected from that plate's own injection controls!
    z = (exp_in_sum - obs_in_sum) / math.sqrt(max(var_sum, 1e-9))
    ratio = obs_in_sum / max(exp_in_sum, 1e-9)
    return {
        "n_edge_plates_used": n_used,
        "total_edge_cands": tot_cands,
        "total_edge_inj_controls": tot_injs,
        "obs_cand_shadow_sum": round(obs_in_sum, 2),
        "exp_from_inj_controls": round(exp_in_sum, 2),
        "obs_over_exp_ratio": round(ratio, 4),
        "z_within_plate_deficit": round(z, 3),
        "p_one_sided": float(f"{1.0 - norm.cdf(z):.4g}"),
    }


def within_plate_sunlit_placebo_test(df_cands, df_injs, tb_orig, seed=20261319):
    """100% SHADOW-BLIND empirical spatial-bias placebo on STRICTLY SUNLIT plates (orig role=='sunlit', s_edge_max==0).
    Projects the exact relative bisection geometry (ra/dec offset of Earth's shadow edge inside the 2x2 deg plate)
    from each real bisected shadow plate onto its 2 closest series/declination-matched SUNLIT-ONLY plates.
    Because ZERO shadow plates are touched, this test is real and strictly shadow-blind even before unblinding,
    directly calibrating any within-plate gradient/edge-artifact bias and SE."""
    rng_p = np.random.default_rng(seed)
    c_surv = df_cands[df_cands["pass_all_vetoes"] == True]
    i_surv = df_injs[df_injs["pass_all_vetoes"] == True]
    c_grp = {pid: g for pid, g in c_surv.groupby("plate_id", sort=False)}
    i_grp = {pid: g for pid, g in i_surv.groupby("plate_id", sort=False)}

    edge_templates = tb_orig[tb_orig["s_edge_max"] > 0.05].copy()
    sunlit_pool = tb_orig[(tb_orig["role"] == "sunlit") & (tb_orig["s_edge_max"] == 0.0)].copy()

    used_sunlit = set()
    obs_in_sum = 0.0
    exp_in_sum = 0.0
    var_sum = 0.0
    n_used = 0
    tot_cands = 0
    tot_injs = 0
    per_plate_ratios = []

    for r in edge_templates.itertuples():
        # Match 2 unused sunlit-only plates in the same series & closest declination
        cand_su = sunlit_pool[(sunlit_pool["ser"] == r.ser) & (~sunlit_pool["plate_id"].isin(used_sunlit))]
        if len(cand_su) == 0:
            continue
        order = np.argsort(np.abs(cand_su["dec"].to_numpy() - r.dec))
        picks = cand_su.iloc[order[:2]]
        jd_mid = jd_from_iso(r.expdate)
        half_d = 0.5 * (float(r.exptime_min) / 1440.0)
        jd_arr = np.linspace(jd_mid - half_d, jd_mid + half_d, 7)
        if r.ser in ("a", "mf", "adh"):
            lat, lon = (-16.373, -71.537) if r.yr < 1927.5 else (-29.0389, 26.4056)
        else:
            lat, lon = (42.5053, -71.5583)

        for su in picks.itertuples():
            pid = su.plate_id
            if pid not in c_grp or pid not in i_grp:
                continue
            cg = c_grp[pid]
            ig = i_grp[pid]
            if len(cg) < 2 or len(ig) < 5:
                continue
            # Shift sunlit plate's candidate/injection sky offsets (dRA*cos(dec), dDec) onto template plate's center
            cos_su = max(math.cos(math.radians(su.dec)), 0.1)
            cos_tm = max(math.cos(math.radians(r.dec)), 0.1)
            c_ra_map = r.ra + (cg["ra"].to_numpy() - su.ra) * (cos_su / cos_tm)
            c_dec_map = np.clip(r.dec + (cg["dec"].to_numpy() - su.dec), -89.9, 89.9)
            i_ra_map = r.ra + (ig["ra"].to_numpy() - su.ra) * (cos_su / cos_tm)
            i_dec_map = np.clip(r.dec + (ig["dec"].to_numpy() - su.dec), -89.9, 89.9)

            c_sh = in_earth_shadow_at_alt(c_ra_map, c_dec_map, jd_arr, lat, lon, 35786.0)
            i_sh = in_earth_shadow_at_alt(i_ra_map, i_dec_map, jd_arr, lat, lon, 35786.0)
            p_in = float(np.mean(i_sh))
            if p_in <= 0.02 or p_in >= 0.98:
                continue
            used_sunlit.add(pid)
            nc = len(c_sh)
            ni = len(i_sh)
            obs_i = float(np.sum(c_sh))
            exp_i = nc * p_in
            obs_in_sum += obs_i
            exp_in_sum += exp_i
            var_sum += nc * p_in * (1.0 - p_in) * (1.0 + nc / max(ni, 1.0))
            per_plate_ratios.append((exp_i - obs_i) / max(exp_i, 1e-6))
            n_used += 1
            tot_cands += nc
            tot_injs += ni

    se_counts = math.sqrt(max(var_sum, 1e-9))
    z = (exp_in_sum - obs_in_sum) / se_counts
    frac_bias = (exp_in_sum - obs_in_sum) / max(exp_in_sum, 1e-9)
    frac_se = se_counts / max(exp_in_sum, 1e-9)
    return {
        "strictly_shadow_blind_real_sunlit_plates": True,
        "n_sunlit_placebo_plates_used": n_used,
        "total_placebo_cands": tot_cands,
        "total_placebo_inj_controls": tot_injs,
        "obs_artificial_shadow_sum": round(obs_in_sum, 2),
        "exp_from_inj_controls": round(exp_in_sum, 2),
        "obs_over_exp_ratio": round(obs_in_sum / max(exp_in_sum, 1e-9), 4),
        "apparent_deficit_bias": round(frac_bias, 4),
        "se_apparent_deficit": round(frac_se, 4),
        "z_sunlit_placebo": round(z, 3),
        "p_two_sided": float(f"{2.0 * (1.0 - norm.cdf(abs(z))):.4g}"),
    }


def parallax_geometry_examples(tb_orig):
    """Pure geometric worked examples (zero candidate counts) of topocentric vs. geocentric shadow
    across Boyden (-29.0 S), Arequipa (-16.4 S), and Oak Ridge (+42.5 N) over 20k..50k km."""
    sites = [
        ("Boyden_South", (tb_orig["hemi"] == "S") & (tb_orig["yr"] >= 1927.5)),
        ("Arequipa_South", (tb_orig["hemi"] == "S") & (tb_orig["yr"] < 1927.5)),
        ("OakRidge_North", tb_orig["hemi"] == "N"),
    ]
    examples = {}
    for label, mask in sites:
        sub = tb_orig[mask & (tb_orig["s_topo"] >= 0.4)].copy()
        if len(sub) == 0:
            sub = tb_orig[mask & (tb_orig["s_topo"] > 0.05)].copy()
        if len(sub) == 0:
            continue
        # Pick the plate with largest |s_topo - s_geo| to illustrate parallax discrimination
        sub["diff"] = (sub["s_topo"] - sub["s_geo"]).abs()
        row = sub.sort_values("diff", ascending=False).iloc[0]
        jd_mid = jd_from_iso(row["expdate"])
        half_d = 0.5 * (float(row["exptime_min"]) / 1440.0)
        jd_arr = np.linspace(jd_mid - half_d, jd_mid + half_d, 11)
        if row["ser"] in ("a", "mf", "adh"):
            lat, lon = (-16.373, -71.537) if row["yr"] < 1927.5 else (-29.0389, 26.4056)
        else:
            lat, lon = (42.5053, -71.5583)
        # Compute exact angular parallax shift between anti-solar geocentric axis and topocentric GEO shadow center at mid-exposure
        s_sun = sun_unit_vec(jd_mid)
        r_obs = obs_ecef_to_eci(jd_mid, lat, lon)
        # Geocentric GEO shadow center = -R_GEO * s_sun; vector from obs to shadow center = -R_GEO * s_sun - r_obs
        R_geo = R_EARTH_KM + 35786.0
        v_geo = -s_sun
        v_topo = -R_geo * s_sun - r_obs
        v_topo = v_topo / np.linalg.norm(v_topo)
        ddec_deg = math.degrees(math.asin(np.clip(v_topo[2], -1.0, 1.0)) - math.asin(np.clip(v_geo[2], -1.0, 1.0)))
        ang_deg = math.degrees(math.acos(np.clip(float(np.dot(v_topo, v_geo)), -1.0, 1.0)))
        alt_profile = {}
        for akm in ALTITUDES_KM:
            alt_profile[f"alt_{int(akm)}km"] = round(
                float(in_earth_shadow_at_alt(row["ra"], row["dec"], jd_arr, lat, lon, akm, geocentric=False)), 4
            )
        examples[label] = {
            "plate_id": str(row["plate_id"]),
            "ser": str(row["ser"]),
            "yr": round(float(row["yr"]), 2),
            "expdate": str(row["expdate"]),
            "site_lat_deg": lat,
            "ra_deg": round(float(row["ra"]), 3),
            "dec_deg": round(float(row["dec"]), 3),
            "s_topo_geo_manifest": round(float(row["s_topo"]), 4),
            "s_geo_manifest": round(float(row["s_geo"]), 4),
            "geo_parallax_ddec_deg": round(ddec_deg, 2),
            "geo_parallax_total_deg": round(ang_deg, 2),
            "s_topo_by_altitude": alt_profile,
        }
    return examples


def blind_era_boundary_and_series_diagnostics(tb_orig):
    """100% SHADOW-BLIND diagnostics on plate metadata, synthetic injection sensitivity,
    and unsplit full-size plate candidate distributions (ZERO shadow vs. sunlit count splits!)."""
    # 1. 1949-1957 POSS-I overlap era (plate metadata & injection metrics only)
    era = tb_orig[(tb_orig["yr"] >= 1949.0) & (tb_orig["yr"] <= 1957.76)]
    era_sh = era[era["role"] == "shadow"]
    era_su = era[era["role"] == "sunlit"]
    era_diag = {
        "n_ok_total_1949_1957": int(len(era)),
        "n_ok_shadow_manifest": int(len(era_sh)),
        "n_ok_sunlit_manifest": int(len(era_su)),
        "shadow_exptime_min_median": round(float(era_sh["exptime_min"].median()), 1) if len(era_sh) else None,
        "shadow_exptime_min_iqr": [round(float(era_sh["exptime_min"].quantile(0.25)), 1), round(float(era_sh["exptime_min"].quantile(0.75)), 1)] if len(era_sh) else None,
        "shadow_total_exp_hours": round(float(era_sh["exptime_min"].sum() / 60.0), 2),
        "shadow_effective_deg2_hr": round(float((era_sh["eff_offset"] * era_sh["exptime_min"] / 60.0).sum()), 2),
        "shadow_median_G0": round(float(era_sh["G0"].median()), 3) if len(era_sh) else None,
        "shadow_median_rec10_12_16": round(float(era_sh["rec10_12_16"].median()), 4) if len(era_sh) else None,
        "sunlit_median_G0": round(float(era_su["G0"].median()), 3) if len(era_su) else None,
        "sunlit_median_rec10_12_16": round(float(era_su["rec10_12_16"].median()), 4) if len(era_su) else None,
    }

    # 2. dec = -30 deg Pan-STARRS DR2 / SkyMapper DR4 boundary balance (metadata & injection controls only)
    north_cat = tb_orig[tb_orig["dec"] > -30.0]
    south_cat = tb_orig[tb_orig["dec"] <= -30.0]
    straddle = tb_orig[(tb_orig["dec"] >= -33.0) & (tb_orig["dec"] <= -27.0)]
    boundary_diag = {
        "ps1_north_of_minus30": {
            "n_plates": int(len(north_cat)),
            "median_area_deg2": round(float(north_cat["area_deg2"].median()), 3),
            "median_G0": round(float(north_cat["G0"].median()), 3),
            "median_rec10_12_16": round(float(north_cat["rec10_12_16"].median()), 4),
            "median_inj_vet_surv": round(float(north_cat["inj_vet_surv"].median()), 4),
        },
        "skymapper_south_of_minus30": {
            "n_plates": int(len(south_cat)),
            "median_area_deg2": round(float(south_cat["area_deg2"].median()), 3),
            "median_G0": round(float(south_cat["G0"].median()), 3),
            "median_rec10_12_16": round(float(south_cat["rec10_12_16"].median()), 4),
            "median_inj_vet_surv": round(float(south_cat["inj_vet_surv"].median()), 4),
        },
        "within_3deg_of_minus30_boundary": {
            "n_plates": int(len(straddle)),
            "frac_of_tier_b": round(float(len(straddle) / max(len(tb_orig), 1)), 4),
        },
    }

    # 3. Full-size plate empirical vetted candidate counts per series (UNSPLIT by shadow — 100% blind!)
    per_series = {}
    for ser_v, g in tb_orig.groupby("ser"):
        y10 = g["n_vet10"].to_numpy(float)
        y15 = g["n_vet15"].to_numpy(float)
        mu10 = float(np.mean(y10))
        var10 = float(np.var(y10, ddof=1)) if len(y10) > 1 else mu10
        per_series[str(ser_v)] = {
            "n_plates": int(len(g)),
            "z10_median": round(float(np.median(y10)), 1),
            "z10_mean": round(mu10, 1),
            "z10_p90": round(float(np.quantile(y10, 0.90)), 1),
            "z10_max": int(np.max(y10)),
            "z15_median": round(float(np.median(y15)), 1),
            "z15_mean": round(float(np.mean(y15)), 1),
            "empirical_nb2_r_mom": round(float((mu10 * mu10) / max(var10 - mu10, 1e-6)), 4),
            "median_area_deg2": round(float(g["area_deg2"].median()), 3),
            "median_G0": round(float(g["G0"].median()), 3),
        }
    return {"era_1949_1957": era_diag, "dec_minus30_catalog_boundary": boundary_diag, "full_plate_unsplit_by_series": per_series}


def poss1_depth_mapping(ul95_kappa, mean_rate_per_deg2_hr, total_eff_deg2_hr, median_g50=16.5, median_exptime_min=45.0):
    """Map calibrated physical glint-rate 95% UL (glints / deg^2 / hr) onto equivalent POSS-I
    steady-star magnitude thresholds and physical optical fluence (J/m^2 and erg/cm^2)
    under reciprocity-failure brackets Delta m_rec in {0.0, 0.5, 1.0, 2.0}.
    Explicit parameterization: kappa = f_glint * eta_shadow (eta_shadow = 1 for complete umbral extinction;
    for partial suppression eta_shadow < 1, f_glint_UL95 = ul95_kappa / eta_shadow)."""
    phys_ul_rate = ul95_kappa * mean_rate_per_deg2_hr
    # Gaia DR3 G-band zero-point integrated flux: F_0(G=0) ~ 1.01e-8 W/m^2 (f_lambda ~ 2.50e-11 W/m^2/nm * W_eff ~ 405 nm)
    F0_W_M2 = 1.01e-8
    t_exp_s = median_exptime_min * 60.0
    irrad_steady_g50 = F0_W_M2 * (10.0 ** (-0.4 * median_g50))  # W/m^2
    fluence_steady_j_m2 = irrad_steady_g50 * t_exp_s            # J/m^2 over median exposure
    rows = []
    for dm_rec in (0.0, 0.5, 1.0, 2.0):
        # Brief flash with reciprocity advantage dm_rec reaches fainter steady-star equivalent fluence by 10^(-0.4*dm_rec)
        equiv_possi_mag = round(median_g50 + dm_rec, 2)
        fl_j_m2 = fluence_steady_j_m2 * (10.0 ** (-0.4 * dm_rec))
        fl_erg_cm2 = fl_j_m2 * 1e3  # 1 J/m^2 = 1e3 erg/cm^2
        # Instantaneous magnitude of a 1-second flash delivering that same fluence
        g_1s_equiv = round(median_g50 + dm_rec - 2.5 * math.log10(t_exp_s), 2)
        rows.append({
            "reciprocity_bracket_mag": dm_rec,
            "harvard_10sigma_G50": median_g50,
            "equivalent_steady_mag": equiv_possi_mag,
            "ul95_glints_per_deg2_hr_eta1": round(phys_ul_rate, 4),
            "min_flash_fluence_J_m2": float(f"{fl_j_m2:.3e}"),
            "min_flash_fluence_erg_cm2": float(f"{fl_erg_cm2:.3e}"),
            "equiv_1s_flash_G_mag": g_1s_equiv,
        })
    return {
        "parameterization": "kappa = f_glint * eta_shadow (eta_shadow=1.0 for complete umbral extinction; partial suppression scales f_glint_UL95 = kappa_UL95 / eta_shadow)",
        "ul95_kappa_shadow_modulated": round(ul95_kappa, 5),
        "mean_vetted_rate_per_deg2_hr": round(mean_rate_per_deg2_hr, 4),
        "total_effective_deg2_hr": round(total_eff_deg2_hr, 1),
        "median_exposure_min": median_exptime_min,
        "reciprocity_brackets": rows,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["dry-run-permuted", "UNBLIND"], default="dry-run-permuted")
    ap.add_argument("--confirm-unblind-token", default="", help="Required safety token for real unblinding")
    ap.add_argument("--seed", type=int, default=20261218)
    args = ap.parse_args()

    is_unblind = (args.mode == "UNBLIND")
    if is_unblind and args.confirm_unblind_token != "UNBLIND_HARVARD_AFTER_JAN15":
        raise SystemExit("SAFETY LOCK: Real unblinding requires --confirm-unblind-token UNBLIND_HARVARD_AFTER_JAN15")

    t0 = time.time()
    n_frz, n_seal = verify_all_seals()
    print(f"[STAGE 4 | mode={args.mode}] Verified FREEZE ({n_frz}/11) + Stage 3B Seal ({n_seal}/3)", flush=True)

    # 1. Load Stage 3B sealed blinded tables & per-plate QC metadata
    df_tb_cands = pd.read_parquet(ROOT / "outputs/stage3_final_blind_tier_b_z10.parquet")
    df_ta_cands = pd.read_parquet(ROOT / "outputs/stage3_final_blind_tier_a_z10.parquet")
    df_injs = pd.read_parquet(ROOT / "outputs/stage3_final_blind_injections_z10.parquet")

    # Per-plate QC metrics (from data/stage3_blind/plates/*.json)
    qc_rows = []
    for pf in sorted(PLATE_DIR.glob("*.json")):
        d = json.loads(pf.read_text())
        if d.get("status") != "ok":
            continue
        qc_rows.append({
            "plate_id": d["plate_id"], "ser_qc": d["ser"], "area_deg2": d["area_deg2"],
            "med_res_as": d["med_res_as"], "G0": d["G0"], "sat_mad": d["sat_mad"],
            "sigma_ap": d["sigma_ap"], "star_med_fwhm_px": d["star_med_fwhm_px"],
            "gaia_n": d["gaia_n"], "rec10_12_16": d["rec10_12_16"], "n_m2": d["n_m2"],
        })
    qc_df = pd.DataFrame(qc_rows)

    # Aggregate surviving vetted candidate counts per plate (10sigma and 15sigma)
    c10_surv = df_tb_cands[df_tb_cands["pass_all_vetoes"] == True]
    cnt10 = c10_surv.groupby("plate_id").size().rename("n_vet10")
    cnt15 = c10_surv[c10_surv["z"] >= 15.0].groupby("plate_id").size().rename("n_vet15")
    # Optical dead-area survival per plate from injection controls
    inj_surv_rate = df_injs.groupby("plate_id")["pass_all_vetoes"].mean().rename("inj_vet_surv")

    # Load frozen manifest geometry
    tb_man = pd.read_csv(TB_CSV)
    tb = tb_man.merge(qc_df, on="plate_id", how="inner")
    tb = tb.merge(cnt10, on="plate_id", how="left").merge(cnt15, on="plate_id", how="left").merge(inj_surv_rate, on="plate_id", how="left")
    tb["n_vet10"] = tb["n_vet10"].fillna(0).astype(int)
    tb["n_vet15"] = tb["n_vet15"].fillna(0).astype(int)
    tb["inj_vet_surv"] = tb["inj_vet_surv"].fillna(0.95)
    # Effective exposure offset = area_deg2 * rec10_12_16 * inj_vet_surv * (exptime_min / 60.0)
    tb["eff_offset"] = np.maximum(tb["area_deg2"] * np.maximum(tb["rec10_12_16"], 0.05) * tb["inj_vet_surv"], 0.05)
    tb["decade"] = (tb["yr"] // 10 * 10).astype(int)
    tb["stratum"] = tb["ser"] + "_" + tb["decade"].astype(str)
    tb["site"] = np.where(tb["hemi"] == "N", "OakRidge", np.where(tb["yr"] < 1927.5, "Arequipa", "Boyden"))
    # Keep unpermuted copy ONLY for strictly shadow-blind metadata/geometry/sunlit-only diagnostics
    tb_orig_blind_meta = tb.copy()

    # Tier A pairs table
    ta_man = pd.read_csv(TA_CSV)
    ta_man["pair_id"] = [f"P{i:04d}" for i in range(len(ta_man))]
    ta_surv = df_ta_cands[df_ta_cands["pass_tier_a_all"] == True]
    ta_cnt10 = ta_surv.groupby("pair_id").size().rename("n_vet10")
    ta_cnt15 = ta_surv[ta_surv["z"] >= 15.0].groupby("pair_id").size().rename("n_vet15")
    ok_pids = set(qc_df["plate_id"])
    ta = ta_man[ta_man["a"].isin(ok_pids) & ta_man["b"].isin(ok_pids)].copy()
    ta = ta.merge(ta_cnt10, on="pair_id", how="left").merge(ta_cnt15, on="pair_id", how="left")
    ta["n_vet10"] = ta["n_vet10"].fillna(0).astype(int)
    ta["n_vet15"] = ta["n_vet15"].fillna(0).astype(int)
    ta["s_topo"] = 0.5 * (ta["a_s_topo"] + ta["b_s_topo"])
    ta["s_geo"] = 0.5 * (ta["a_s_geo"] + ta["b_s_geo"])
    rec_map = dict(zip(qc_df["plate_id"], qc_df["rec10_12_16"]))
    ta["eff_offset"] = [max(0.1, 0.5 * (rec_map.get(a, 0.5) + rec_map.get(b, 0.5))) for a, b in zip(ta["a"], ta["b"])]

    rng = np.random.default_rng(args.seed)
    if not is_unblind:
        # STRICT BLINDING: Permute (s_topo, s_geo, role, expdate) within each plate series!
        print("[BLIND GUARD] Permuting shadow labels within series for 100% blind dry-run!", flush=True)
        for ser_v in tb["ser"].unique():
            idx = tb.index[tb["ser"] == ser_v].to_numpy()
            perm = rng.permutation(idx)
            for col in ("s_topo", "s_geo", "role", "s_edge_max"):
                tb.loc[idx, col] = tb.loc[perm, col].to_numpy()
        for pt in ta["ptype"].unique():
            idx = ta.index[ta["ptype"] == pt].to_numpy()
            perm = rng.permutation(idx)
            for col in ("s_topo", "s_geo", "role"):
                ta.loc[idx, col] = ta.loc[perm, col].to_numpy()

    # 2. Data Quality Balance Gate
    qb = quality_balance_check(tb)

    # 3. Primary H1 Tests (Tier B & Tier A, 10sigma & 15sigma)
    h1_tb10 = fit_nb_profile_kappa(tb["n_vet10"], tb["s_topo"], tb["eff_offset"], tb["stratum"])
    h1_tb15 = fit_nb_profile_kappa(tb["n_vet15"], tb["s_topo"], tb["eff_offset"], tb["stratum"])
    h1_ta10 = fit_nb_profile_kappa(ta["n_vet10"], ta["s_topo"], ta["eff_offset"], ta["ptype"])
    h1_ta15 = fit_nb_profile_kappa(ta["n_vet15"], ta["s_topo"], ta["eff_offset"], ta["ptype"])

    # 4. Primary H2 Dual-Hemisphere Parallax Contrast (Pooled + South-Only + North-Only)
    h2_pool = fit_h2_parallax_contrast(tb["n_vet10"], tb["s_topo"], tb["s_geo"], tb["eff_offset"], tb["stratum"])
    mS = tb["hemi"] == "S"; mN = tb["hemi"] == "N"
    h2_south = fit_h2_parallax_contrast(tb.loc[mS, "n_vet10"], tb.loc[mS, "s_topo"], tb.loc[mS, "s_geo"], tb.loc[mS, "eff_offset"], tb.loc[mS, "stratum"])
    h2_north = fit_h2_parallax_contrast(tb.loc[mN, "n_vet10"], tb.loc[mN, "s_topo"], tb.loc[mN, "s_geo"], tb.loc[mN, "eff_offset"], tb.loc[mN, "stratum"])
    h2_ta10 = fit_h2_parallax_contrast(ta["n_vet10"], ta["s_topo"], ta["s_geo"], ta["eff_offset"], ta["ptype"])

    # 4b. v1.2 Upgrade: Site-Separated H1 & H2 (Boyden -29.0 S vs. Arequipa -16.4 S vs. Oak Ridge +42.5 N)
    site_sep = {}
    for site_name in ("Boyden", "Arequipa", "OakRidge"):
        ms = tb["site"] == site_name
        n_s = int(ms.sum())
        if n_s < 10:
            continue
        site_sep[site_name] = {
            "n_plates": n_s,
            "h1_10sigma": fit_nb_profile_kappa(tb.loc[ms, "n_vet10"], tb.loc[ms, "s_topo"], tb.loc[ms, "eff_offset"], tb.loc[ms, "stratum"]),
            "h2_parallax": fit_h2_parallax_contrast(tb.loc[ms, "n_vet10"], tb.loc[ms, "s_topo"], tb.loc[ms, "s_geo"], tb.loc[ms, "eff_offset"], tb.loc[ms, "stratum"]),
        }

    # 5. v1.1 Upgrade: Multi-Altitude Orbital Sweep (20,000..50,000 km)
    print("Computing multi-altitude orbital sweep (20k..50k km)...", flush=True)
    alt_sweep = {}
    for alt_km in ALTITUDES_KM:
        s_alt = np.array([
            compute_plate_shadow_at_alt(r.ra, r.dec, r.expdate, r.exptime_min, r.ser, r.yr, alt_km)
            for r in tb.itertuples()
        ])
        if not is_unblind:
            # Keep same within-series blinding permutation!
            for ser_v in tb["ser"].unique():
                pos = np.where(tb["ser"].to_numpy() == ser_v)[0]
                s_alt[pos] = rng.permutation(s_alt[pos])
        alt_sweep[f"alt_{int(alt_km)}km"] = {
            "h1": fit_nb_profile_kappa(tb["n_vet10"], s_alt, tb["eff_offset"], tb["stratum"], grid_ul=False),
            "h2_vs_geo": fit_h2_parallax_contrast(tb["n_vet10"], s_alt, tb["s_geo"], tb["eff_offset"], tb["stratum"]),
        }

    # 6. Negative Controls: Inverted-Hemisphere Placebo, +6h Shifted-Time Placebo, Known-Stars Control
    s_inv = np.array([
        compute_plate_shadow_at_alt(r.ra, r.dec, r.expdate, r.exptime_min, r.ser, r.yr, 35786.0, invert_hemi=True)
        for r in tb.itertuples()
    ])
    s_sh6 = np.array([
        compute_plate_shadow_at_alt(r.ra, r.dec, r.expdate, r.exptime_min, r.ser, r.yr, 35786.0, shift_hours=6.0)
        for r in tb.itertuples()
    ])
    if not is_unblind:
        for ser_v in tb["ser"].unique():
            pos = np.where(tb["ser"].to_numpy() == ser_v)[0]
            s_inv[pos] = rng.permutation(s_inv[pos])
            s_sh6[pos] = rng.permutation(s_sh6[pos])
    neg_controls = {
        "inverted_hemisphere_placebo": fit_nb_profile_kappa(tb["n_vet10"], s_inv, tb["eff_offset"], tb["stratum"], grid_ul=False),
        "shifted_6hr_placebo": fit_nb_profile_kappa(tb["n_vet10"], s_sh6, tb["eff_offset"], tb["stratum"], grid_ul=False),
        "known_gaia_stars_control": fit_nb_profile_kappa(tb["n_m2"], tb["s_topo"], tb["area_deg2"], tb["stratum"], grid_ul=False),
    }

    # 7. v1.1/v1.2 Upgrade: Within-Plate Shadow-Edge Bisection + Sunlit-Only Artificial Shadow-Edge Placebo
    within_plate = within_plate_shadow_edge_test(df_tb_cands, df_injs, tb, permute=(not is_unblind), rng=rng)
    within_plate_sunlit_placebo = within_plate_sunlit_placebo_test(df_tb_cands, df_injs, tb_orig_blind_meta, seed=args.seed + 101)

    # 7b. v1.2 Upgrade: Strictly Shadow-Blind Metadata, Era (1949-1957), dec=-30 Boundary, Full-Plate Series & Parallax Examples
    blind_meta_diag = blind_era_boundary_and_series_diagnostics(tb_orig_blind_meta)
    geom_examples = parallax_geometry_examples(tb_orig_blind_meta)

    # 8. v1.1/v1.2 Upgrade: POSS-I Depth, Explicit kappa = f_glint * eta_shadow & Optical Fluence Mapping
    total_eff_deg2_hr = float(np.maximum(tb["eff_offset"] * (tb["exptime_min"] / 60.0), 1e-3).sum())
    mean_rate_deg2_hr = float(tb["n_vet10"].sum() / total_eff_deg2_hr)
    med_exp_min = round(float(tb["exptime_min"].median()), 1)
    poss1_map = poss1_depth_mapping(
        h1_tb10["ul95_kappa"], mean_rate_deg2_hr, total_eff_deg2_hr, median_g50=16.5, median_exptime_min=med_exp_min
    )

    # 9. Complete 4-Category Pre-Registered Outcome Classifier (v1.1)
    h1_pass = (h1_tb10["p_one_sided"] < 0.01) and (h1_ta10["p_one_sided"] < 0.01)
    h2_pass = (h2_pool["p_one_sided"] < 0.01) and (h2_south["p_one_sided"] < 0.05) and (h2_north["p_one_sided"] < 0.05)
    ctrl_pass = (
        qb["pass_d_le_05"]
        and (neg_controls["inverted_hemisphere_placebo"]["p_two_sided"] >= 0.01)
        and (neg_controls["shifted_6hr_placebo"]["p_two_sided"] >= 0.01)
    )
    if not ctrl_pass:
        verdict = "INCONCLUSIVE_QC_OR_CONTROL_FAIL"
    elif h1_pass and h2_pass:
        verdict = "CONFIRMED_GEO_GLINTS"
    elif h1_pass and (not h2_pass):
        verdict = "MIXED_NON_GEO_OR_SYSTEMATIC"
    else:
        verdict = "CLEAN_NULL"

    report = {
        "mode": args.mode,
        "blinding_warning": "PERMUTED_DUMMY_LABELS_NOT_REAL_UNBLINDING" if not is_unblind else "REAL_UNBLINDED_RESULT",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "verdict": verdict,
        "gates": {"h1_pass": h1_pass, "h2_pass": h2_pass, "ctrl_pass": ctrl_pass},
        "quality_balance": qb,
        "h1_tier_b_10sigma": h1_tb10,
        "h1_tier_b_15sigma": h1_tb15,
        "h1_tier_a_10sigma": h1_ta10,
        "h1_tier_a_15sigma": h1_ta15,
        "h2_parallax_pooled": h2_pool,
        "h2_parallax_south_only": h2_south,
        "h2_parallax_north_only": h2_north,
        "h2_parallax_tier_a": h2_ta10,
        "site_separated_h1_h2": site_sep,
        "parallax_geometry_examples": geom_examples,
        "multi_altitude_sweep": alt_sweep,
        "within_plate_shadow_edge": within_plate,
        "within_plate_sunlit_placebo": within_plate_sunlit_placebo,
        "negative_controls": neg_controls,
        "blind_era_boundary_and_series": blind_meta_diag,
        "poss1_depth_and_reciprocity_map": poss1_map,
        "elapsed_sec": round(time.time() - t0, 2),
    }

    out_name = "stage4_UNBLINDED_RESULTS.json" if is_unblind else "stage4_DRYRUN_PERMUTED_BLIND.json"
    out_path = ROOT / "outputs" / out_name
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\n[DONE {args.mode}] Verdict={verdict} | H1_TB Z={h1_tb10['z_stat']} (p={h1_tb10['p_one_sided']}) | "
          f"H1_TA Z={h1_ta10['z_stat']} | H2_pool Z={h2_pool['z_h2_contrast']} | WithinPlate Z={within_plate['z_within_plate_deficit']}")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
