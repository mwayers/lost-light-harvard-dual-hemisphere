#!/usr/bin/env python3
"""
Stage 3B Step 3: Finalize Strictly SHADOW-BLIND Vetted Transient Catalogs &
SHA-256 Seal Manifest (joining Gaia, Pan-STARRS DR2 / SkyMapper DR4, IMO meteor
shower radiants, IMCCE SkyBoT numbered asteroid tracks, and Tier A same-night
partner vetting).

STRICT BLINDING GUARANTEE:
  - NEVER reads role, s_topo, s_geo, s_edge_max, sun_alt, or field_alt.
  - Produces the final SHA-256-sealed blinded transient catalogs ready for
    Project Lost Light checksum registration prior to Stage 4 unblinding.
"""
import csv, hashlib, json, math, time
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
BLIND_DIR = ROOT / "data/stage3_blind"
SKYBOT_DIR = BLIND_DIR / "veto_cache/skybot"
OUT_DIR = ROOT / "outputs"

IMO_SHOWERS = [
    ("Quadrantids", 3, 5, 230.0, 49.0),
    ("Lyrids", 112, 6, 271.0, 34.0),
    ("Eta_Aquariids", 126, 12, 338.0, -1.0),
    ("S_Delta_Aquariids", 211, 14, 340.0, -16.0),
    ("Alpha_Capricornids", 211, 14, 307.0, -10.0),
    ("Perseids", 224, 14, 48.0, 58.0),
    ("Draconids", 281, 4, 262.0, 54.0),
    ("Orionids", 294, 14, 95.0, 16.0),
    ("S_Taurids", 309, 25, 52.0, 15.0),
    ("N_Taurids", 316, 25, 58.0, 22.0),
    ("Leonids", 321, 7, 152.0, 22.0),
    ("Geminids", 348, 7, 112.0, 33.0),
    ("Ursids", 356, 5, 217.0, 76.0),
]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def load_isolated_epochs():
    epochs = {}
    with (ROOT / "preregistration_package/manifests/tier_b_main_sample.csv").open() as f:
        for r in csv.DictReader(f):
            pid = r["plate_id"]
            dt_str = r["expdate"].strip()
            exptime = float(r["exptime_min"]) if r.get("exptime_min") else 60.0
            try:
                doy = datetime.fromisoformat(dt_str.replace("Z", "")).timetuple().tm_yday
            except Exception:
                doy = None
            epochs[pid] = {"doy": doy, "exptime_min": exptime}
    with (ROOT / "preregistration_package/manifests/tier_a_same_night_pairs.csv").open() as f:
        for r in csv.DictReader(f):
            for k, ek in (("a", "a_exp"), ("b", "b_exp")):
                pid = r[k]
                if pid not in epochs:
                    dt_str = r["a_date"].strip() + "T03:00:00"
                    exptime = float(r[ek]) if r.get(ek) else 60.0
                    try:
                        doy = datetime.fromisoformat(dt_str).timetuple().tm_yday
                    except Exception:
                        doy = None
                    epochs[pid] = {"doy": doy, "exptime_min": exptime}
    return epochs


def point_to_segment_arcsec(ra, dec, a_ra, a_dec, dra_hr, ddec_hr, exptime_min):
    """Exact minimum angular distance (arcsec) from point(s) (ra, dec) to asteroid track
    over [-exptime/2, +exptime/2] in local tangent plane."""
    cosd = max(math.cos(math.radians(a_dec)), 0.05)
    # Candidate offsets from asteroid midpoint in arcsec
    dx = (((ra - a_ra + 180.0) % 360.0) - 180.0) * cosd * 3600.0
    dy = (dec - a_dec) * 3600.0
    half_hr = 0.5 * (exptime_min / 60.0)
    vx = dra_hr * half_hr
    vy = ddec_hr * half_hr
    v2 = vx * vx + vy * vy
    if v2 < 1e-6:
        return np.hypot(dx, dy)
    # Project onto segment [-v, +v]: t in [-1, 1]
    t = np.clip((dx * vx + dy * vy) / v2, -1.0, 1.0)
    return np.hypot(dx - t * vx, dy - t * vy)


def flag_meteor_and_asteroid(df, epochs):
    """Vectorized per-plate IMO meteor radiant (5.0 deg) & SkyBoT asteroid track (60.0 arcsec) veto."""
    n = len(df)
    veto_met = np.zeros(n, dtype=bool)
    veto_ast = np.zeros(n, dtype=bool)

    # Pre-group indices by plate_id
    for pid, grp in df.groupby("plate_id", sort=False):
        idxs = grp.index.to_numpy()
        ra = grp["ra"].to_numpy(np.float64)
        dec = grp["dec"].to_numpy(np.float64)
        ep = epochs.get(pid, {})
        doy = ep.get("doy")
        exptime = ep.get("exptime_min", 60.0)

        # 1. IMO major meteor shower radiants (5.0 deg)
        if doy is not None:
            r_rad_arr = np.radians(ra)
            d_rad_arr = np.radians(dec)
            sd_arr = np.sin(d_rad_arr)
            cd_arr = np.cos(d_rad_arr)
            for _, peak, hw, r_sh, d_sh in IMO_SHOWERS:
                dd = abs(((doy - peak + 182) % 365) - 182)
                if dd <= hw:
                    r0, d0 = math.radians(r_sh), math.radians(d_sh)
                    cos_sep = sd_arr * math.sin(d0) + cd_arr * math.cos(d0) * np.cos(r_rad_arr - r0)
                    sep_deg = np.degrees(np.arccos(np.clip(cos_sep, -1.0, 1.0)))
                    hit = sep_deg <= 5.0
                    if np.any(hit):
                        veto_met[idxs[hit]] = True

        # 2. IMCCE SkyBoT numbered asteroid tracks (60.0 arcsec)
        spath = SKYBOT_DIR / f"{pid}.json"
        if spath.exists():
            asts = json.loads(spath.read_text())
            for a in asts:
                dist_as = point_to_segment_arcsec(ra, dec, a["ra"], a["dec"], a.get("dra_hr", 0.0), a.get("ddec_hr", 0.0), exptime)
                hit = dist_as <= 60.0
                if np.any(hit):
                    veto_ast[idxs[hit]] = True

    return veto_met, veto_ast


def main():
    t0 = time.time()
    epochs = load_isolated_epochs()

    # Load full blinded candidate table (z >= 10) + optical vet results
    base = pd.read_parquet(OUT_DIR / "stage3_blind_candidates_full.parquet")
    base10 = base[base["z"] >= 10.0].reset_index(drop=True)
    opt_c10 = pd.read_parquet(BLIND_DIR / "opt_vet_candidates_z10.parquet")
    assert len(base10) == len(opt_c10), f"Row mismatch: {len(base10)} vs {len(opt_c10)}"

    df = base10.copy()
    for col in ("opt_cat", "opt_n", "opt_min_mag", "opt_min_sep_as", "veto_opt"):
        df[col] = opt_c10[col].to_numpy()

    print(f"Flagging IMO meteor radiants & SkyBoT asteroid tracks on {len(df):,} candidates...", flush=True)
    df["veto_meteor"], df["veto_asteroid"] = flag_meteor_and_asteroid(df, epochs)
    df["pass_all_vetoes"] = (~df["veto_opt"]) & (~df["veto_meteor"]) & (~df["veto_asteroid"])

    out_tb = OUT_DIR / "stage3_final_blind_tier_b_z10.parquet"
    df.to_parquet(out_tb, index=False, compression="snappy")

    # Join onto Tier A same-night pairs (z >= 10)
    pa = pd.read_parquet(OUT_DIR / "stage3_blind_tier_a_pairs_full.parquet")
    pa10 = pa[pa["z"] >= 10.0].copy()
    vet_cols = ["plate_id", "cid", "ra", "dec", "g_est", "fwhm", "fwhm_rel", "ratio",
                "opt_cat", "opt_min_mag", "veto_opt", "veto_meteor", "veto_asteroid", "pass_all_vetoes"]
    pa10 = pa10.merge(df[vet_cols], on=["plate_id", "cid"], how="left")
    pa10["pass_tier_a_all"] = (pa10["vetted_single_epoch"] == True) & (pa10["pass_all_vetoes"] == True)
    out_ta = OUT_DIR / "stage3_final_blind_tier_a_z10.parquet"
    pa10.to_parquet(out_ta, index=False, compression="snappy")

    # Apply IDENTICAL meteor + asteroid + optical flags to 134,232 passing z>=10 injection controls!
    inj = pd.read_parquet(BLIND_DIR / "opt_vet_injections_z10.parquet").reset_index(drop=True)
    print(f"Flagging IMO meteor radiants & SkyBoT asteroid tracks on {len(inj):,} injection controls...", flush=True)
    inj["veto_meteor"], inj["veto_asteroid"] = flag_meteor_and_asteroid(inj, epochs)
    inj["pass_all_vetoes"] = (~inj["veto_opt"]) & (~inj["veto_meteor"]) & (~inj["veto_asteroid"])
    out_inj = OUT_DIR / "stage3_final_blind_injections_z10.parquet"
    inj.to_parquet(out_inj, index=False, compression="snappy")

    # Count SkyBoT cache coverage
    n_skybot_files = len(list(SKYBOT_DIR.glob("*.json")))
    n_plates_ok = int(df["plate_id"].nunique())

    def rate_dict(frame, z_thr):
        sub = frame[frame["z"] >= z_thr]
        tot = max(len(sub), 1)
        return {
            "total": int(len(sub)),
            "veto_opt": int(sub["veto_opt"].sum()),
            "veto_opt_pct": round(100.0 * sub["veto_opt"].sum() / tot, 2),
            "veto_meteor": int(sub["veto_meteor"].sum()),
            "veto_asteroid": int(sub["veto_asteroid"].sum()),
            "surviving": int(sub["pass_all_vetoes"].sum()),
            "surviving_pct": round(100.0 * sub["pass_all_vetoes"].sum() / tot, 2),
        }

    ta_sn = pa10[pa10["vetted_single_epoch"] == True]
    seal = {
        "stage": "STAGE_3B_FINAL_BLIND_CATALOG_SEAL",
        "blinding_status": "100%_SHADOW_BLIND_ZERO_OUTCOME_LABELS_READ",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "freeze_master_sha256": sha256_file(ROOT / "preregistration_package/FREEZE_HARVARD_V1.json"),
        "skybot_plates_cached": n_skybot_files,
        "plates_with_z10_cands": n_plates_ok,
        "tier_b_z10": rate_dict(df, 10.0),
        "tier_b_z15": rate_dict(df, 15.0),
        "tier_a_same_night_vetted_z10": rate_dict(ta_sn, 10.0),
        "tier_a_same_night_vetted_z15": rate_dict(ta_sn, 15.0),
        "injection_controls_z10": {
            "total": int(len(inj)),
            "veto_opt_pct": round(100.0 * inj["veto_opt"].mean(), 2),
            "veto_meteor_pct": round(100.0 * inj["veto_meteor"].mean(), 3),
            "veto_asteroid_pct": round(100.0 * inj["veto_asteroid"].mean(), 3),
            "surviving_all_pct": round(100.0 * inj["pass_all_vetoes"].mean(), 2),
        },
        "sealed_files_sha256": {
            "outputs/stage3_final_blind_tier_b_z10.parquet": sha256_file(out_tb),
            "outputs/stage3_final_blind_tier_a_z10.parquet": sha256_file(out_ta),
            "outputs/stage3_final_blind_injections_z10.parquet": sha256_file(out_inj),
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }

    out_seal = OUT_DIR / "stage3_final_blind_seal.json"
    out_seal.write_text(json.dumps(seal, indent=2))
    print(json.dumps(seal, indent=2))
    print(f"Wrote {out_seal}")


if __name__ == "__main__":
    main()
