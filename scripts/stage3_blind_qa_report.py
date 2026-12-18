#!/usr/bin/env python3
"""
Strictly SHADOW-BLIND Quality Assurance & SHA-256 Sealing Report for Stage 3.
Summarizes extraction completeness, WCS accuracy, H&D saturation fit, empirical
donor-PSF injection recovery, Tier A same-night partner veto efficiency, and
candidate rates WITHOUT EVER reading or joining Earth-shadow labels.
"""
import argparse, hashlib, json, math
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
BLIND_DIR = ROOT / "data/stage3_blind"
PLATE_DIR = BLIND_DIR / "plates"
PAIR_DIR = BLIND_DIR / "pairs"
OUT_DIR = ROOT / "outputs"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="tier_a", help="Output tag (tier_a or full)")
    args = ap.parse_args()

    plate_files = sorted(PLATE_DIR.glob("*.json"))
    pair_files = sorted(PAIR_DIR.glob("*.json"))

    st_counts = Counter()
    ser_ok = Counter()
    wcs_res = []
    sat_mad = []
    g0_vals = []
    fwhm_by_ser = {}
    cand_rows = []
    inj_rows_all = []
    agg_curve = None

    for pf in plate_files:
        d = json.loads(pf.read_text())
        st = d.get("status", "unknown")
        st_counts[st] += 1
        if st != "ok":
            continue
        ser = d["ser"]
        ser_ok[ser] += 1
        wcs_res.append(d["med_res_as"])
        sat_mad.append(d["sat_mad"])
        g0_vals.append(d["G0"])
        fwhm_by_ser.setdefault(ser, []).append(d["star_med_fwhm_px"])
        if agg_curve is None:
            agg_curve = [dict(g_lo=b["g_lo"], g_hi=b["g_hi"], n=0, rec7=0, rec10=0, rec15=0) for b in d["inj_curve"]]
        for k, b in enumerate(d["inj_curve"]):
            agg_curve[k]["n"] += b["n"]
            agg_curve[k]["rec7"] += b["rec7"]
            agg_curve[k]["rec10"] += b["rec10"]
            agg_curve[k]["rec15"] += b["rec15"]
        for c in d["candidates"]:
            row = dict(c)
            row["plate_id"] = d["plate_id"]
            row["ser"] = ser
            row["area_deg2"] = d["area_deg2"]
            row["med_res_as"] = d["med_res_as"]
            row["G0"] = d["G0"]
            cand_rows.append(row)

    # Summarize Tier A pairs
    pair_st = Counter()
    ta_raw = {7: 0, 10: 0, 15: 0}
    ta_vet = {7: 0, 10: 0, 15: 0}
    ta_inj_n = ta_r7 = ta_r10 = ta_r7_sn = ta_r10_sn = 0
    pair_cand_rows = []
    for prf in pair_files:
        pr = json.loads(prf.read_text())
        pair_st[pr["status"]] += 1
        if pr["status"] != "ok":
            continue
        for side_k, pl_id in (("a_on_b", pr["a"]), ("b_on_a", pr["b"])):
            s = pr[side_k]
            for thr in (7, 10, 15):
                ta_raw[thr] += s["raw_in_overlap"][str(thr)]
                ta_vet[thr] += s["vetted_single_epoch"][str(thr)]
            n_ij = s["inj_12_16_n"]
            ta_inj_n += n_ij
            ta_r7 += round(s["inj_12_16_rec7"] * n_ij)
            ta_r10 += round(s["inj_12_16_rec10"] * n_ij)
            ta_r7_sn += round(s["inj_12_16_rec7_sn"] * n_ij)
            ta_r10_sn += round(s["inj_12_16_rec10_sn"] * n_ij)
            for c in s["candidates"]:
                pair_cand_rows.append({
                    "pair_id": pr["pair_id"], "plate_id": pl_id, "ptype": pr["ptype"],
                    "cid": c["cid"], "z": c["z"], "z_partner": c["z_partner"],
                    "vetted_single_epoch": c["vetted_single_epoch"],
                })

    # Save blinded Parquet catalogs
    cand_df = pd.DataFrame(cand_rows)
    cand_pq = OUT_DIR / f"stage3_blind_candidates_{args.tag}.parquet"
    cand_df.to_parquet(cand_pq, index=False, compression="snappy")

    pair_df = pd.DataFrame(pair_cand_rows)
    pair_pq = OUT_DIR / f"stage3_blind_tier_a_pairs_{args.tag}.parquet"
    pair_df.to_parquet(pair_pq, index=False, compression="snappy")

    curve_out = []
    if agg_curve:
        for b in agg_curve:
            n = max(b["n"], 1)
            curve_out.append({
                "g_lo": b["g_lo"], "g_hi": b["g_hi"], "n": b["n"],
                "rec7": round(b["rec7"] / n, 4),
                "rec10": round(b["rec10"] / n, 4),
                "rec15": round(b["rec15"] / n, 4),
            })

    b12_16 = [b for b in (agg_curve or []) if b["g_lo"] >= 12.0 and b["g_hi"] <= 16.0]
    n12_16 = max(sum(b["n"] for b in b12_16), 1)

    summary = {
        "tag": args.tag,
        "blinding_status": "100%_SHADOW_BLIND_NO_OUTCOME_LABELS_READ",
        "plates_total_files": len(plate_files),
        "plate_status_counts": dict(st_counts),
        "plates_ok_by_series": dict(ser_ok),
        "wcs_med_res_as_median": round(float(np.median(wcs_res)), 3) if wcs_res else None,
        "wcs_med_res_as_p95": round(float(np.percentile(wcs_res, 95)), 3) if wcs_res else None,
        "sat_mad_median": round(float(np.median(sat_mad)), 4) if sat_mad else None,
        "G0_median": round(float(np.median(g0_vals)), 3) if g0_vals else None,
        "star_fwhm_px_median_by_ser": {s: round(float(np.median(v)), 2) for s, v in fwhm_by_ser.items()},
        "inj_G12_16_n": sum(b["n"] for b in b12_16),
        "inj_G12_16_rec7": round(sum(b["rec7"] for b in b12_16) / n12_16, 4),
        "inj_G12_16_rec10": round(sum(b["rec10"] for b in b12_16) / n12_16, 4),
        "inj_G12_16_rec15": round(sum(b["rec15"] for b in b12_16) / n12_16, 4),
        "inj_curve": curve_out,
        "candidates_total_z7": int(len(cand_df)),
        "candidates_total_z10": int((cand_df["z"] >= 10.0).sum()) if len(cand_df) else 0,
        "candidates_total_z15": int((cand_df["z"] >= 15.0).sum()) if len(cand_df) else 0,
        "tier_a_pairs_total_files": len(pair_files),
        "tier_a_pair_status_counts": dict(pair_st),
        "tier_a_raw_in_overlap": ta_raw,
        "tier_a_vetted_single_epoch": ta_vet,
        "tier_a_veto_reduction_pct": {
            str(thr): round(100.0 * (1.0 - ta_vet[thr] / max(ta_raw[thr], 1)), 2) for thr in (7, 10, 15)
        },
        "tier_a_inj_12_16_n": ta_inj_n,
        "tier_a_inj_12_16_rec10_raw": round(ta_r10 / max(ta_inj_n, 1), 4),
        "tier_a_inj_12_16_rec10_sn": round(ta_r10_sn / max(ta_inj_n, 1), 4),
        "tier_a_partner_veto_flash_loss_pct": round(100.0 * (1.0 - ta_r10_sn / max(ta_r10, 1)), 3),
        "sha256_blind_candidates_parquet": sha256_file(cand_pq),
        "sha256_blind_tier_a_pairs_parquet": sha256_file(pair_pq),
    }

    out_json = OUT_DIR / f"stage3_blind_qa_{args.tag}.json"
    out_json.write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "inj_curve"}, indent=2))
    print(f"Wrote {out_json} and {cand_pq}")


if __name__ == "__main__":
    main()
