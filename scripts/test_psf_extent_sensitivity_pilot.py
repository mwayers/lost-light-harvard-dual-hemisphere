#!/usr/bin/env python3
"""
Brief-Flash PSF Extent & Sub-Pixel Center Sensitivity Check on EXCLUDED Sunlit Pilot Plates.
Addresses peer reviewer P. Karmakar (Review #90810, Rigor point 5):
  "A brief flash (of the same aperture flux) may differ in both centre and extent:
   demonstrate how varying centre and extent (with constant aperture flux) affects results."

100% SHADOW-BLIND & EXCLUDED DATA ONLY:
  Uses 3 excluded sunlit pilot cutouts (a13489, mf20782, mc33675 from data/dasch_pilot_pairs/,
  all listed in tuning_pairs_excluded.csv and excluded from Tier A/B).
  Injects constant-aperture-flux synthetic flashes across G = 12..16 with:
    - spatial FWHM scaling: s_ext in {0.70, 0.85, 1.00, 1.20, 1.40}
    - sub-pixel center offsets: (dx, dy) in {(0.0, 0.0), (0.25, 0.25), (0.50, 0.50)} px
  and evaluates exact recovery through the frozen fast_detect + morphology ([0.5, 1.8] FWHM, ratio <= 2.2)
  + Gaia/halo veto pipeline.
"""
import csv, json, math, sys, time
from pathlib import Path
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scipy import ndimage
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import stage3_extract_blind as s3  # noqa: E402


class LocalWCS:
    def __init__(self, wcs):
        self.w = wcs
    def p2w(self, x, y):
        ra, dec = self.w.all_pix2world(x, y, 0)
        return np.asarray(ra, float), np.asarray(dec, float)
    def w2p(self, ra, dec):
        x, y = self.w.all_world2pix(ra, dec, 0)
        return np.asarray(x, float), np.asarray(y, float)


def load_pilot_gaia(csv_path: Path):
    ras, decs, gs = [], [], []
    with csv_path.open() as f:
        for r in csv.DictReader(f):
            try:
                ras.append(float(r["ra"]))
                decs.append(float(r["dec"]))
                gs.append(float(r["phot_g_mean_mag"]))
            except Exception:
                continue
    ra = np.array(ras, float); dec = np.array(decs, float); g = np.array(gs, float)
    u = s3.unit_vectors(ra, dec)
    tree = cKDTree(u)
    mb = g < 9.0
    tree_b9 = cKDTree(u[mb]) if np.any(mb) else None
    return dict(ra=ra, dec=dec, g=g, tree=tree, tree_b9=tree_b9)


def rescale_and_shift_stamp(stamp: np.ndarray, scale_x: float, scale_y: float, dx: float, dy: float, pa_deg: float = 0.0) -> np.ndarray:
    """Scale donor PSF by `(scale_x, scale_y)` (supporting both isotropic extent and elliptical elongation
    at position angle `pa_deg`) and shift center by `(dx, dy)` px, preserving EXACT constant aperture flux
    inside r <= AP_RADIUS."""
    PH = stamp.shape[0] // 2
    yy, xx = np.mgrid[-PH:PH + 1, -PH:PH + 1].astype(np.float64)
    th = math.radians(pa_deg)
    ct, st = math.cos(th), math.sin(th)
    rx = (xx - dx) * ct + (yy - dy) * st
    ry = -(xx - dx) * st + (yy - dy) * ct
    sx = rx / scale_x
    sy = ry / scale_y
    # Rotate back to stamp coordinates
    coords_x = sx * ct - sy * st + PH
    coords_y = sx * st + sy * ct + PH
    out = ndimage.map_coordinates(stamp.astype(np.float64), [coords_y, coords_x], order=3, mode="constant", cval=0.0)
    rr = np.hypot(xx - dx, yy - dy)
    taper = np.ones_like(rr)
    mr = (rr > 9.0) & (rr < float(PH))
    taper[mr] = 0.5 * (1.0 + np.cos(math.pi * (rr[mr] - 9.0) / (float(PH) - 9.0)))
    taper[rr >= float(PH)] = 0.0
    out *= taper
    disk = rr <= s3.AP_RADIUS
    ap_sum = float(out[disk].sum())
    if ap_sum <= 1e-6:
        return stamp.astype(np.float32)
    return (out / ap_sum).astype(np.float32)


def run_plate_grid(plate_id: str, fits_path: Path, gaia_path: Path):
    with fits.open(fits_path) as hdul:
        hdu = hdul[0] if hdul[0].data is not None else hdul[1]
        arr = np.array(hdu.data, dtype=np.float32)
        wcs = LocalWCS(WCS(hdu.header))
    ga = load_pilot_gaia(gaia_path)
    meas = s3.fast_detect(arr)
    # Calibrate donor PSF bank, H&D curve, and FWHM law using exact Stage 3 routine
    cal, _, _, _, _, _ = s3.calibrate_plate(meas, wcs, ga, arr.shape)
    if cal is None:
        raise RuntimeError(f"Calibration failed on {plate_id}")

    ny, nx = arr.shape
    PH = s3.DONOR_PH
    pad = max(s3.EDGE_MARGIN + PH + 4, 36)
    plate_max = float(np.percentile(arr, 99.99))
    rng = np.random.default_rng(20261218)

    # Generate 80 fixed clean injection sites across G = 12..16 (10 per 0.5 mag bin)
    n_inj = 80
    pts = []
    ix_l, iy_l, ig_l = [], [], []
    edges = np.linspace(12.0, 16.0, 9)
    for bi in range(8):
        placed = 0
        tries = 0
        while placed < 10 and tries < 5000:
            tries += 1
            x = float(rng.uniform(pad, nx - pad))
            y = float(rng.uniform(pad, ny - pad))
            if pts and min((x - px) ** 2 + (y - py) ** 2 for px, py in pts) < 35.0 ** 2:
                continue
            # Ensure away from bright stars so we measure pure PSF-extent/center sensitivity
            ra_i, dec_i = wcs.p2w(np.array([x]), np.array([y]))
            u_i = s3.unit_vectors(ra_i, dec_i)
            d_gaia = float(s3.chord_to_arcsec(ga["tree"].query(u_i, k=1)[0])[0])
            if d_gaia < 12.0:
                continue
            pts.append((x, y))
            ix_l.append(x); iy_l.append(y); ig_l.append(float(rng.uniform(edges[bi], edges[bi + 1])))
            placed += 1
    ix_arr = np.array(ix_l); iy_arr = np.array(iy_l); ig_arr = np.array(ig_l)

    results = {}
    configs = [
        ("ext_0.70_d0.00", 0.70, 0.70, 0.00, 0.00, 0.0),
        ("ext_0.85_d0.00", 0.85, 0.85, 0.00, 0.00, 0.0),
        ("ext_1.00_d0.00", 1.00, 1.00, 0.00, 0.00, 0.0),
        ("ext_1.20_d0.00", 1.20, 1.20, 0.00, 0.00, 0.0),
        ("ext_1.40_d0.00", 1.40, 1.40, 0.00, 0.00, 0.0),
        ("ext_1.00_d0.25", 1.00, 1.00, 0.25, 0.25, 0.0),
        ("ext_1.00_d0.50", 1.00, 1.00, 0.50, 0.50, 0.0),
        ("elong_q0.80_pa00", 1.12, 0.89, 0.00, 0.00, 0.0),
        ("elong_q0.65_pa00", 1.24, 0.81, 0.00, 0.00, 0.0),
        ("elong_q0.50_pa00", 1.41, 0.71, 0.00, 0.00, 0.0),
        ("elong_q0.65_pa45", 1.24, 0.81, 0.00, 0.00, 45.0),
        ("elong_q0.50_pa45", 1.41, 0.71, 0.00, 0.00, 45.0),
    ]
    logA, G0 = cal["logA"], cal["G0"]
    for cname, sx, sy, dx, dy, pa in configs:
        arr_inj = arr.copy()
        mod_bank = {bn: rescale_and_shift_stamp(cal["bank"][bn], sx, sy, dx, dy, pa) for bn in cal["bank"]}
        for x, y, gv in zip(ix_arr, iy_arr, ig_arr):
            bn = "bright" if gv < 14.5 else "mid"
            ap_target = 10.0 ** (logA - math.log10(1.0 + 10.0 ** max(-20.0, min(20.0, 0.4 * (gv - G0)))))
            stamp = mod_bank[bn] * float(ap_target)
            cx_i, cy_i = int(round(x)), int(round(y))
            patch = arr_inj[cy_i - PH:cy_i + PH + 1, cx_i - PH:cx_i + PH + 1]
            arr_inj[cy_i - PH:cy_i + PH + 1, cx_i - PH:cx_i + PH + 1] = np.minimum(patch + stamp, plate_max)

        m_inj = s3.fast_detect(arr_inj)
        ra_d, dec_d = wcs.p2w(m_inj["x"], m_inj["y"])
        du_d = s3.unit_vectors(ra_d, dec_d)
        ms_d = s3.chord_to_arcsec(ga["tree"].query(du_d, k=1)[0])
        db9_d = s3.chord_to_arcsec(ga["tree_b9"].query(du_d, k=1)[0]) if ga["tree_b9"] is not None else np.full(ra_d.size, 9999.0)
        fexp_d = 10.0 ** (cal["p_fw"][0] * np.log10(np.maximum(m_inj["flux"], 1.0)) + cal["p_fw"][1])
        fw_rat = m_inj["fwhm"] / np.maximum(fexp_d, 0.1)

        rec7 = rec10 = rec10_morph_fail = 0
        dt_tree = cKDTree(np.column_stack((m_inj["x"], m_inj["y"])))
        for x, y in zip(ix_arr + dx, iy_arr + dy):
            dist, idx = dt_tree.query([x, y], k=1)
            if dist > 4.0:
                continue
            ok_geo = (ms_d[idx] >= s3.GAIA_VETO_AS) and (db9_d[idx] >= s3.BRIGHT_HALO_AS)
            ok_morph = (s3.FWHM_REL_LO <= fw_rat[idx] <= s3.FWHM_REL_HI) and (m_inj["ratio"][idx] >= s3.AXIS_RATIO_MIN)
            zval = float(m_inj["z_own"][idx])
            if ok_geo and zval >= 10.0 and (not ok_morph):
                rec10_morph_fail += 1
            if ok_geo and ok_morph:
                if zval >= 7.0:
                    rec7 += 1
                if zval >= 10.0:
                    rec10 += 1
        results[cname] = {
            "scale_x": sx, "scale_y": sy, "pa_deg": pa, "dx_px": dx, "dy_px": dy, "n_injected": int(len(ix_arr)),
            "rec10_frac": round(rec10 / max(len(ix_arr), 1), 4),
            "rec7_frac": round(rec7 / max(len(ix_arr), 1), 4),
            "z10_morph_rejected": int(rec10_morph_fail),
        }
    return {"plate_id": plate_id, "G0": round(cal["G0"], 3), "star_med_fwhm_px": round(cal["star_med_fwhm"], 2), "grid": results}


def main():
    t0 = time.time()
    pilots = [
        ("a13489", ROOT / "data/dasch_pilot_pairs/fits/a13489.fits", ROOT / "data/dasch_pilot_pairs/gaia/a13489_a13487.csv"),
        ("mf20782", ROOT / "data/dasch_pilot_pairs/fits/mf20782.fits", ROOT / "data/dasch_pilot_pairs/gaia/mf20782_mf20784.csv"),
        ("mc33675", ROOT / "data/dasch_pilot_pairs/fits/mc33675.fits", ROOT / "data/dasch_pilot_pairs/gaia/mc33675_mc33676.csv"),
    ]
    per_plate = {}
    for pid, fp, gp in pilots:
        per_plate[pid] = run_plate_grid(pid, fp, gp)
        print(f"Done {pid}: 1.0x={per_plate[pid]['grid']['ext_1.00_d0.00']['rec10_frac']:.3f}, "
              f"0.7x={per_plate[pid]['grid']['ext_0.70_d0.00']['rec10_frac']:.3f}, "
              f"1.4x={per_plate[pid]['grid']['ext_1.40_d0.00']['rec10_frac']:.3f}, "
              f"d0.5px={per_plate[pid]['grid']['ext_1.00_d0.50']['rec10_frac']:.3f}", flush=True)

    # Aggregate mean across all 3 series
    keys = list(per_plate["a13489"]["grid"].keys())
    summary = {}
    for k in keys:
        r10s = [per_plate[p]["grid"][k]["rec10_frac"] for p in per_plate]
        r7s = [per_plate[p]["grid"][k]["rec7_frac"] for p in per_plate]
        mfs = [per_plate[p]["grid"][k]["z10_morph_rejected"] for p in per_plate]
        summary[k] = {
            "mean_rec10": round(float(np.mean(r10s)), 4),
            "mean_rec7": round(float(np.mean(r7s)), 4),
            "total_z10_morph_rejected_of_240": int(sum(mfs)),
        }
    out = {
        "description": "Constant-aperture-flux brief-flash PSF extent (0.7x..1.4x FWHM) and sub-pixel center (0..0.5 px) sensitivity on 3 excluded sunlit pilot plates (a, mf, mc)",
        "excluded_pilot_plates_only": True,
        "summary_3series_mean": summary,
        "per_plate": per_plate,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_path = ROOT / "outputs/pilot_psf_extent_sensitivity.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
