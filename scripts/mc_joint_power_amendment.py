#!/usr/bin/env python3
"""
Pre-unblinding blind amendment computation (addressing peer reviewer S. Choudhury,
Rigor point ii): Compute JOINT probability of passing Tier B H1, Tier A H1,
and H2 parallax simultaneously while explicitly modeling the overlap between
Tier A (subset of Tier B) and Tier B using shared plate-level Negative-Binomial draws.

100% SHADOW-BLIND: Uses only the frozen manifest geometry (s_topo, s_geo, plate IDs)
and synthetic Negative-Binomial Monte Carlo draws — zero real candidate counts read.
"""
import csv, json, math, time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import norm

ROOT = Path(__file__).resolve().parent.parent
TB_CSV = ROOT / "preregistration_package/manifests/tier_b_main_sample.csv"
TA_CSV = ROOT / "preregistration_package/manifests/tier_a_same_night_pairs.csv"


def nb_ll_kappa(kappa, y, s, mu_base, phi):
    # Negative binomial log-likelihood (variance = mu + mu^2 / r, phi = 1 + mu/r -> r = mu/(phi-1))
    lam = np.maximum(mu_base * (1.0 - kappa * s), 1e-6)
    # Quasi-Poisson / NB deviance score (exact match to mc_power_dasch.py)
    return float(np.sum(y * np.log(lam) - lam) / phi)


def fit_kappa_z(y, s, mu_base, phi):
    """Fast Newton/Brent MLE for kappa in [-0.95, 0.95] and signed Wald/LR Z-statistic."""
    # Evaluate log-likelihood at kappa=0
    ll0 = nb_ll_kappa(0.0, y, s, mu_base, phi)
    res = minimize_scalar(lambda k: -nb_ll_kappa(k, y, s, mu_base, phi), bounds=(-0.95, 0.95), method="bounded")
    khat = float(res.x)
    ll1 = -float(res.fun)
    dlr = max(0.0, 2.0 * (ll1 - ll0))
    z = math.copysign(math.sqrt(dlr), khat)
    return khat, z


def fit_h2_contrast_z(y, s_topo, s_geo, mu_base, phi):
    """Exact pre-registered H2 residualized contrast: does s_topo beat s_geo?"""
    # Fit baseline model with s_geo alone, then test residual s_perp = s_topo - beta * s_geo
    # Vectorized Fisher score test under NB overdispersion phi:
    # Under H0 (only s_geo acts): resid = y - mu_hat; score = sum(resid * (-s_perp)) / sqrt(phi * sum(mu_hat * s_perp^2))
    # First get kappa_geo MLE
    k_geo, _ = fit_kappa_z(y, s_geo, mu_base, phi)
    mu_g = np.maximum(mu_base * (1.0 - k_geo * s_geo), 1e-6)
    # Orthogonalize s_topo against [1, s_geo] with weights mu_g
    W = mu_g
    A = np.column_stack((np.ones_like(s_geo), s_geo))
    coef = np.linalg.lstsq(A * np.sqrt(W)[:, None], s_topo * np.sqrt(W), rcond=None)[0]
    s_perp = s_topo - A @ coef
    # Positive deficit in s_topo means y is LOWER where s_perp is HIGHER -> score = sum((mu_g - y) * s_perp)
    num = float(np.sum((mu_g - y) * s_perp))
    den = math.sqrt(max(phi * float(np.sum(mu_g * s_perp * s_perp)), 1e-9))
    return num / den


def main():
    t0 = time.time()
    tb = list(csv.DictReader(TB_CSV.open()))
    ta = list(csv.DictReader(TA_CSV.open()))

    # Build unique plate index across Tier B + Tier A
    plates = {}
    for r in tb:
        pid = r["plate_id"]
        if pid not in plates:
            plates[pid] = dict(ser=r["ser"], hemi=r["hemi"], s_topo=float(r["s_topo"]), s_geo=float(r["s_geo"]))
    for r in ta:
        for k, st_k, sg_k in (("a", "a_s_topo", "a_s_geo"), ("b", "b_s_topo", "b_s_geo")):
            pid = r[k]
            if pid not in plates:
                ser = "".join(ch for ch in pid if ch.isalpha())
                plates[pid] = dict(ser=ser, hemi=r["hemi"], s_topo=float(r[st_k]), s_geo=float(r[sg_k]))

    pids = sorted(plates.keys())
    p2i = {p: i for i, p in enumerate(pids)}
    N_all = len(pids)
    s_topo_all = np.array([plates[p]["s_topo"] for p in pids])
    s_geo_all = np.array([plates[p]["s_geo"] for p in pids])

    tb_idx = np.array([p2i[r["plate_id"]] for r in tb])
    tb_hemi = np.array([r["hemi"] for r in tb])
    tb_s_topo = np.array([float(r["s_topo"]) for r in tb])
    tb_s_geo = np.array([float(r["s_geo"]) for r in tb])

    # Tier A pairs: each pair contributes a + b sides; use mean pair s_topo/s_geo or side-level
    ta_a_idx = np.array([p2i[r["a"]] for r in ta])
    ta_b_idx = np.array([p2i[r["b"]] for r in ta])
    ta_s_topo = 0.5 * (np.array([float(r["a_s_topo"]) for r in ta]) + np.array([float(r["b_s_topo"]) for r in ta]))
    ta_s_geo = 0.5 * (np.array([float(r["a_s_geo"]) for r in ta]) + np.array([float(r["b_s_geo"]) for r in ta]))

    # Calibrated 10-sigma rates from pilot (Tier B: mu_B=60/plate; Tier A same-night vetted: mu_A=20/plate-side -> 40/pair;
    # note: shared glint component + independent single-plate defect component!)
    # True glint share on Tier B = kappa_B; on Tier A, same-night vetting removes ~68.5% of background defects
    # while keeping ~98% of true flashes -> effective Tier A glint share is amplified!
    # To be CONSERVATIVE (matching preregistration Table), evaluate BOTH:
    #   (a) conservative equal-share model (kappa_A = kappa_B, mu_A = 40/pair, mu_B = 60/plate)
    #   (b) realistic defect-reduction model (vetting removes 68.5% background -> kappa_A = kappa_B / (kappa_B + (1-kappa_B)*0.315))
    phi = 1.5
    mu_B = 60.0
    mu_A_side = 20.0  # per side (so 40 per pair, matching ~31.5% background survival)
    n_trials = 1000
    rng = np.random.default_rng(20261218)
    z01 = norm.ppf(0.99)   # 2.3263 (p < 0.01 one-sided)
    z05 = norm.ppf(0.95)   # 1.6449 (p < 0.05 one-sided)

    out = {}
    # Evaluate:
    #  1) Global null (kappa_S=0, kappa_N=0) -> also record UL95 spread (median, p10, p90)
    #  2) Single-hemisphere nulls (South signal / North null; North signal / South null) -> verify Type I error <= 0.05!
    #  3) Nominated dual-hemisphere signal levels (5% and 10%)
    scenarios = [
        ("global_null_00pct", 0.0, 0.0),
        ("south_only_05pct_north_null", 0.05, 0.0),
        ("north_only_05pct_south_null", 0.0, 0.05),
        ("south_only_10pct_north_null", 0.10, 0.0),
        ("north_only_10pct_south_null", 0.0, 0.10),
        ("both_hemi_05pct", 0.05, 0.05),
        ("both_hemi_10pct", 0.10, 0.10),
    ]
    hemi_all = np.array([plates[p]["hemi"] for p in pids])
    is_S_all = hemi_all == "S"
    is_N_all = hemi_all == "N"

    for model_name, amplify_tier_a in [("conservative_equal_kappa", False), ("realistic_vetted_amplification", True)]:
        res_model = {}
        for sc_name, kS, kN in scenarios:
            k_true_vec = np.where(is_S_all, kS, kN)
            if amplify_tier_a:
                k_A_vec = np.where(k_true_vec > 0.0, k_true_vec / (k_true_vec + (1.0 - k_true_vec) * 0.315), 0.0)
            else:
                k_A_vec = k_true_vec
            p_tb_h1 = p_ta_h1 = p_joint_h1 = p_h2_pool = p_h2_both_hemi = p_all_gates = 0
            p_h2_S = p_h2_N = 0
            ul95_list = []
            for _ in range(n_trials):
                lam_vet = np.maximum(mu_A_side * (1.0 - k_A_vec * s_topo_all), 1e-4)
                lam_tot = np.maximum(mu_B * (1.0 - k_true_vec * s_topo_all), 1e-4)
                lam_per = np.maximum(lam_tot - lam_vet, 1e-4)
                r_v = lam_vet / (phi - 1.0)
                y_vet = rng.negative_binomial(r_v, r_v / (r_v + lam_vet))
                r_p = lam_per / (phi - 1.0)
                y_per = rng.negative_binomial(r_p, r_p / (r_p + lam_per))
                y_tot = y_vet + y_per

                yB = y_tot[tb_idx]
                khB, zB = fit_kappa_z(yB, tb_s_topo, mu_B, phi)
                if kS == 0.0 and kN == 0.0:
                    # Approximate one-sided 95% UL = max(0, khB) + 1.6449 * se_B
                    se_B = abs(khB / zB) if abs(zB) > 0.2 else (math.sqrt(phi / max(mu_B * float(np.sum(tb_s_topo ** 2)), 1.0)))
                    ul95_list.append(max(0.0, khB) + 1.64485 * se_B)
                yA = y_vet[ta_a_idx] + y_vet[ta_b_idx]
                _, zA = fit_kappa_z(yA, ta_s_topo, 2.0 * mu_A_side, phi)
                zH2 = fit_h2_contrast_z(yB, tb_s_topo, tb_s_geo, mu_B, phi)
                mS = tb_hemi == "S"; mN = tb_hemi == "N"
                zH2_S = fit_h2_contrast_z(yB[mS], tb_s_topo[mS], tb_s_geo[mS], mu_B, phi)
                zH2_N = fit_h2_contrast_z(yB[mN], tb_s_topo[mN], tb_s_geo[mN], mu_B, phi)

                ok_B = zB >= z01
                ok_A = zA >= z01
                ok_H2 = zH2 >= z01
                ok_S = zH2_S >= z05
                ok_N = zH2_N >= z05
                ok_hemi = ok_S and ok_N
                p_tb_h1 += int(ok_B)
                p_ta_h1 += int(ok_A)
                p_joint_h1 += int(ok_B and ok_A)
                p_h2_pool += int(ok_H2)
                p_h2_S += int(ok_S)
                p_h2_N += int(ok_N)
                p_h2_both_hemi += int(ok_H2 and ok_hemi)
                p_all_gates += int(ok_B and ok_A and ok_H2 and ok_hemi)

            entry = {
                "kappa_S": kS, "kappa_N": kN,
                "P_TierB_H1": round(p_tb_h1 / n_trials, 4),
                "P_TierA_H1": round(p_ta_h1 / n_trials, 4),
                "P_Joint_H1_TierB_and_TierA": round(p_joint_h1 / n_trials, 4),
                "P_H2_pooled": round(p_h2_pool / n_trials, 4),
                "P_H2_South_p05": round(p_h2_S / n_trials, 4),
                "P_H2_North_p05": round(p_h2_N / n_trials, 4),
                "P_H2_pooled_and_both_hemi": round(p_h2_both_hemi / n_trials, 4),
                "P_ALL_FOUR_GATES_JOINT": round(p_all_gates / n_trials, 4),
            }
            if ul95_list:
                arr_u = np.array(ul95_list)
                entry["null_ul95_kappa_median"] = round(float(np.median(arr_u)), 5)
                entry["null_ul95_kappa_p10_p90"] = [round(float(np.quantile(arr_u, 0.10)), 5), round(float(np.quantile(arr_u, 0.90)), 5)]
            res_model[sc_name] = entry
        out[model_name] = res_model

    out["n_trials"] = n_trials
    out["overlap_plates_in_both_tiers"] = len(set(r["plate_id"] for r in tb) & (set(r["a"] for r in ta) | set(r["b"] for r in ta)))
    out["elapsed_sec"] = round(time.time() - t0, 2)
    (ROOT / "outputs/mc_joint_power_amendment.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
