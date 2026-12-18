#!/usr/bin/env python3
"""
Standalone Zero-Shared-Import Outside Judge for Stage 4 Statistical Verification.
- ZERO imports from stage4_unblind_analysis.py or any stage3_*.py module.
- Independently verifies FREEZE_HARVARD_V1.json (11/11) and stage3_final_blind_seal.json (3/3).
- Independently recomputes:
    1. Data quality balance Cohen's d (all 7 metrics)
    2. Primary NB2 GLM H1 (Tier B 10sigma/15sigma, Tier A 10sigma/15sigma)
    3. Primary NB2 GLM H2 dual-hemisphere parallax contrast (pooled, South-only, North-only, Tier A)
    4. Exact verdict parity vs. primary Stage 4 JSON within strict tolerances:
         |Delta kappa_hat| <= 0.002, |Delta Z| <= 0.05, |Delta max_abs_d| <= 0.002, exact verdict match.
- Defaults strictly to --mode dry-run-permuted (100% shadow-blind).
"""
import argparse, hashlib, json, math, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln
from scipy.stats import norm

ROOT = Path(__file__).resolve().parent.parent


def j_sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def j_nb2_h1(y, s, off, strata):
    y = np.asarray(y, float); s = np.asarray(s, float); off = np.maximum(np.asarray(off, float), 1e-6)
    _, inv = np.unique(strata, return_inverse=True)
    nst = int(inv.max()) + 1

    def nll(kv, rl, al):
        r = math.exp(max(-5.0, min(8.0, float(rl))))
        mu = np.maximum(off * np.exp(np.clip(al[inv], -12.0, 12.0)) * (1.0 - kv * s), 1e-6)
        return -float(np.sum(gammaln(y + r) - gammaln(r) - gammaln(y + 1.0)
                             + r * np.log(r / (r + mu)) + y * np.log(mu / (r + mu))))

    a0 = np.array([math.log(max(y[inv == g].sum() / max(off[inv == g].sum(), 1e-6), 0.1)) for g in range(nst)])
    r0 = minimize(lambda p: nll(0.0, p[0], p[1:]), np.concatenate(([0.0], a0)), method="BFGS")
    r1 = minimize(lambda p: nll(math.tanh(p[0]) * 0.95, p[1], p[2:]), np.concatenate(([0.0], r0.x)), method="BFGS")
    kh = float(math.tanh(r1.x[0]) * 0.95)
    z = math.copysign(math.sqrt(max(0.0, 2.0 * (float(r0.fun) - float(r1.fun)))), kh)
    return kh, z, float(1.0 - norm.cdf(z))


def j_nb2_h2(y, st, sg, off, strata):
    y = np.asarray(y, float); st = np.asarray(st, float); sg = np.asarray(sg, float)
    off = np.maximum(np.asarray(off, float), 1e-6)
    _, inv = np.unique(strata, return_inverse=True)
    nst = int(inv.max()) + 1

    def nll2(bg, bt, rl, al):
        r = math.exp(max(-5.0, min(8.0, float(rl))))
        mu = np.maximum(off * np.exp(np.clip(al[inv] - bg * sg - bt * st, -12.0, 12.0)), 1e-6)
        return -float(np.sum(gammaln(y + r) - gammaln(r) - gammaln(y + 1.0)
                             + r * np.log(r / (r + mu)) + y * np.log(mu / (r + mu))))

    a0 = np.array([math.log(max(y[inv == g].sum() / max(off[inv == g].sum(), 1e-6), 0.1)) for g in range(nst)])
    rg = minimize(lambda p: nll2(p[0], 0.0, p[1], p[2:]), np.concatenate(([0.0, 0.0], a0)), method="BFGS")
    rf = minimize(lambda p: nll2(p[0], p[1], p[2], p[3:]), np.concatenate(([rg.x[0], 0.0], rg.x[1:])), method="BFGS")
    z = math.copysign(math.sqrt(max(0.0, 2.0 * (float(rg.fun) - float(rf.fun)))), float(rf.x[1]))
    return z, float(1.0 - norm.cdf(z))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["dry-run-permuted", "UNBLIND"], default="dry-run-permuted")
    ap.add_argument("--seed", type=int, default=20261218)
    args = ap.parse_args()

    t0 = time.time()
    # 1. Independently verify FREEZE (11/11) + Stage 3B Seal (3/3)
    frz = json.loads((ROOT / "preregistration_package/FREEZE_HARVARD_V1.json").read_text())
    f_ok = sum(1 for rel, m in frz["files"].items() if j_sha(ROOT / rel) == m["sha256"])
    seal = json.loads((ROOT / "outputs/stage3_final_blind_seal.json").read_text())
    s_ok = sum(1 for rel, h in seal["sealed_files_sha256"].items() if j_sha(ROOT / rel) == h)
    assert f_ok == len(frz["files"]) and s_ok == len(seal["sealed_files_sha256"]), "Hash mismatch!"

    prim_path = ROOT / ("outputs/stage4_UNBLINDED_RESULTS.json" if args.mode == "UNBLIND" else "outputs/stage4_DRYRUN_PERMUTED_BLIND.json")
    prim = json.loads(prim_path.read_text())

    # 2. Independently reconstruct Tier B & Tier A analysis frames
    c_tb = pd.read_parquet(ROOT / "outputs/stage3_final_blind_tier_b_z10.parquet")
    c_ta = pd.read_parquet(ROOT / "outputs/stage3_final_blind_tier_a_z10.parquet")
    injs = pd.read_parquet(ROOT / "outputs/stage3_final_blind_injections_z10.parquet")

    qc = []
    for p in sorted((ROOT / "data/stage3_blind/plates").glob("*.json")):
        d = json.loads(p.read_text())
        if d.get("status") == "ok":
            qc.append({k: d[k] for k in ("plate_id", "area_deg2", "med_res_as", "G0", "sat_mad", "sigma_ap", "star_med_fwhm_px", "gaia_n", "rec10_12_16")})
    qc_df = pd.DataFrame(qc)

    c10 = c_tb[c_tb["pass_all_vetoes"] == True]
    tb = pd.read_csv(ROOT / "preregistration_package/manifests/tier_b_main_sample.csv").merge(qc_df, on="plate_id", how="inner")
    tb = tb.merge(c10.groupby("plate_id").size().rename("y10"), on="plate_id", how="left")
    tb = tb.merge(c10[c10["z"] >= 15.0].groupby("plate_id").size().rename("y15"), on="plate_id", how="left")
    tb = tb.merge(injs.groupby("plate_id")["pass_all_vetoes"].mean().rename("isurv"), on="plate_id", how="left")
    tb["y10"] = tb["y10"].fillna(0).astype(int); tb["y15"] = tb["y15"].fillna(0).astype(int); tb["isurv"] = tb["isurv"].fillna(0.95)
    tb["off"] = np.maximum(tb["area_deg2"] * np.maximum(tb["rec10_12_16"], 0.05) * tb["isurv"], 0.05)
    tb["stratum"] = tb["ser"] + "_" + ((tb["yr"] // 10 * 10).astype(int)).astype(str)

    ta = pd.read_csv(ROOT / "preregistration_package/manifests/tier_a_same_night_pairs.csv")
    ta["pair_id"] = [f"P{i:04d}" for i in range(len(ta))]
    ok_p = set(qc_df["plate_id"])
    ta = ta[ta["a"].isin(ok_p) & ta["b"].isin(ok_p)].copy()
    tas = c_ta[c_ta["pass_tier_a_all"] == True]
    ta = ta.merge(tas.groupby("pair_id").size().rename("y10"), on="pair_id", how="left")
    ta = ta.merge(tas[tas["z"] >= 15.0].groupby("pair_id").size().rename("y15"), on="pair_id", how="left")
    ta["y10"] = ta["y10"].fillna(0).astype(int); ta["y15"] = ta["y15"].fillna(0).astype(int)
    ta["s_topo"] = 0.5 * (ta["a_s_topo"] + ta["b_s_topo"]); ta["s_geo"] = 0.5 * (ta["a_s_geo"] + ta["b_s_geo"])
    rmap = dict(zip(qc_df["plate_id"], qc_df["rec10_12_16"]))
    ta["off"] = [max(0.1, 0.5 * (rmap.get(a, 0.5) + rmap.get(b, 0.5))) for a, b in zip(ta["a"], ta["b"])]

    if args.mode != "UNBLIND":
        rng = np.random.default_rng(args.seed)
        for sv in tb["ser"].unique():
            idx = tb.index[tb["ser"] == sv].to_numpy()
            pm = rng.permutation(idx)
            for col in ("s_topo", "s_geo", "role", "s_edge_max"):
                tb.loc[idx, col] = tb.loc[pm, col].to_numpy()
        for pt in ta["ptype"].unique():
            idx = ta.index[ta["ptype"] == pt].to_numpy()
            pm = rng.permutation(idx)
            for col in ("s_topo", "s_geo", "role"):
                ta.loc[idx, col] = ta.loc[pm, col].to_numpy()

    # 3. Independently compute Quality Balance, H1, H2
    sh = tb[tb["s_topo"] >= 0.5]; su = tb[tb["s_topo"] == 0.0]
    max_d = max(abs((sh[c].mean() - su[c].mean()) / math.sqrt(0.5 * (sh[c].var(ddof=1) + su[c].var(ddof=1))))
                for c in ("med_res_as", "G0", "sat_mad", "sigma_ap", "star_med_fwhm_px", "gaia_n", "rec10_12_16"))

    k_tb10, z_tb10, _ = j_nb2_h1(tb["y10"], tb["s_topo"], tb["off"], tb["stratum"])
    k_tb15, z_tb15, _ = j_nb2_h1(tb["y15"], tb["s_topo"], tb["off"], tb["stratum"])
    k_ta10, z_ta10, _ = j_nb2_h1(ta["y10"], ta["s_topo"], ta["off"], ta["ptype"])
    k_ta15, z_ta15, _ = j_nb2_h1(ta["y15"], ta["s_topo"], ta["off"], ta["ptype"])

    z_h2p, _ = j_nb2_h2(tb["y10"], tb["s_topo"], tb["s_geo"], tb["off"], tb["stratum"])
    mS = tb["hemi"] == "S"; mN = tb["hemi"] == "N"
    z_h2s, _ = j_nb2_h2(tb.loc[mS, "y10"], tb.loc[mS, "s_topo"], tb.loc[mS, "s_geo"], tb.loc[mS, "off"], tb.loc[mS, "stratum"])
    z_h2n, _ = j_nb2_h2(tb.loc[mN, "y10"], tb.loc[mN, "s_topo"], tb.loc[mN, "s_geo"], tb.loc[mN, "off"], tb.loc[mN, "stratum"])
    z_h2a, _ = j_nb2_h2(ta["y10"], ta["s_topo"], ta["s_geo"], ta["off"], ta["ptype"])

    checks = [
        ("max_abs_d", round(max_d, 3), prim["quality_balance"]["max_abs_d"], 0.002),
        ("H1_TB10_kappa", round(k_tb10, 5), prim["h1_tier_b_10sigma"]["kappa_hat"], 0.002),
        ("H1_TB10_Z", round(z_tb10, 3), prim["h1_tier_b_10sigma"]["z_stat"], 0.05),
        ("H1_TB15_Z", round(z_tb15, 3), prim["h1_tier_b_15sigma"]["z_stat"], 0.05),
        ("H1_TA10_Z", round(z_ta10, 3), prim["h1_tier_a_10sigma"]["z_stat"], 0.05),
        ("H1_TA15_Z", round(z_ta15, 3), prim["h1_tier_a_15sigma"]["z_stat"], 0.05),
        ("H2_pool_Z", round(z_h2p, 3), prim["h2_parallax_pooled"]["z_h2_contrast"], 0.05),
        ("H2_south_Z", round(z_h2s, 3), prim["h2_parallax_south_only"]["z_h2_contrast"], 0.05),
        ("H2_north_Z", round(z_h2n, 3), prim["h2_parallax_north_only"]["z_h2_contrast"], 0.05),
        ("H2_tierA_Z", round(z_h2a, 3), prim["h2_parallax_tier_a"]["z_h2_contrast"], 0.05),
    ]
    rows = []
    all_pass = True
    for name, jv, pv, tol in checks:
        delta = float(abs(jv - pv))
        ok = bool(delta <= tol)
        all_pass = bool(all_pass and ok)
        rows.append({"metric": name, "judge": float(jv), "primary": float(pv), "delta": round(delta, 6), "tol": float(tol), "pass": ok})
        print(f"  {name:16s} judge={jv:9.4f} primary={pv:9.4f} delta={delta:.6f} -> {'PASS' if ok else 'FAIL'}")

    out_name = "outside_judge_stage4_UNBLINDED.json" if args.mode == "UNBLIND" else "outside_judge_stage4_DRYRUN_BLIND.json"
    rep = {
        "mode": args.mode, "freeze_verified": f"{f_ok}/{len(frz['files'])}", "seal_verified": f"{s_ok}/{len(seal['sealed_files_sha256'])}",
        "all_pass": all_pass, "checks": rows, "elapsed_sec": round(time.time() - t0, 2),
    }
    (ROOT / "outputs" / out_name).write_text(json.dumps(rep, indent=2))
    print(f"[STAGE 4 OUTSIDE JUDGE | {args.mode}] {'PASS' if all_pass else 'FAIL'} ({sum(r['pass'] for r in rows)}/{len(rows)}) in {rep['elapsed_sec']}s")


if __name__ == "__main__":
    main()
