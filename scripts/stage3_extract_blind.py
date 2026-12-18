#!/usr/bin/env python3
"""
Stage 3 Step 3: Strictly SHADOW-BLIND Harvard DASCH DR7 Full-Resolution
(2.0 x 2.0 deg) Plate Extractor, Empirical Donor-PSF Injector, & Tier A
Same-Night Partner Veto Engine.

STRICT BLINDING GUARANTEE:
  - NEVER reads tier_b_main_sample.csv or tier_a_same_night_pairs.csv.
  - Reads ONLY data/stage3_blind/blind_plate_queue.json,
    data/stage3_blind/blind_pair_queue.json, and cached Gaia DR3 tiles.
  - Streams ONLY the compressed Rice-1 FITS rows covering the 2.0 x 2.0 deg box
    from AWS S3 into RAM (zero raw plates left on disk).
  - Atomic per-plate & per-pair JSON/NPZ checkpoints (100% resumable).
"""
import argparse, base64, concurrent.futures, gzip, hashlib, io, json, math, os, sys, threading, time, urllib.request, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from astropy.io import fits
from astropy.wcs import WCS

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
BLIND_DIR = ROOT / "data/stage3_blind"
TILE_DIR = BLIND_DIR / "gaia_tiles"
PLATE_OUT = BLIND_DIR / "plates"
STAMP_OUT = BLIND_DIR / "stamps"
PAIR_OUT = BLIND_DIR / "pairs"
for d in (PLATE_OUT, STAMP_OUT, PAIR_OUT):
    d.mkdir(parents=True, exist_ok=True)

API_KEY = os.environ.get("STARGLASS_API_KEY") or ((ROOT / ".starglass_api_key").read_text().strip() if (ROOT / ".starglass_api_key").exists() else "")
_API_LOCK = threading.Lock()
_LAST_API_CALL = 0.0
API_MIN_INTERVAL = 0.8  # polite pacing on Harvard API Gateway; S3 downloads still run fully parallel!
_EP_LIST = [
    ("https://api.starglass.cfa.harvard.edu/full/dasch/dr7/mosaic_package", True),
    ("https://api.starglass.cfa.harvard.edu/public/dasch/dr7/mosaic_package", False),
]
_PREF_EP = 0  # flips automatically if one Harvard Lambda container serves stale STS-expired S3 URLs

# Frozen constants matching preregistration_package/config/analysis_harvard_v1.json
BKG_BOX = 64
SMOOTH_SIGMA = 1.2
DETECT_SIGMA = 4.0
MIN_NPIX = 7
AP_RADIUS = 3.5
GAIA_MATCH_AS = 2.5
GAIA_VETO_AS = 5.0
BRIGHT_HALO_G = 9.0
BRIGHT_HALO_AS = 60.0
FWHM_REL_LO = 0.5
FWHM_REL_HI = 1.8
AXIS_RATIO_MIN = 0.35
PARTNER_VETO_Z = 3.5
EDGE_MARGIN = 16
DONOR_PH = 12
BOX_DEG = 2.0
INJ_PER_BIN = 20  # 13 bins (12.0..18.5 step 0.5) * 20 = 260 synthetic flashes/plate
INJ_EDGES = np.arange(12.0, 18.5 + 1e-6, 0.5)


def clip_stats(arr, sigma=3.0, iters=5):
    v = np.asarray(arr, dtype=np.float64).ravel()
    v = v[np.isfinite(v)]
    if v.size == 0:
        return 0.0, 1.0, 0
    for _ in range(iters):
        med = float(np.median(v))
        mad = float(np.median(np.abs(v - med)))
        sig = 1.4826 * mad
        if sig <= 0:
            sig = float(np.std(v))
        if sig <= 0:
            return med, 1e-6, int(v.size)
        m = np.abs(v - med) <= sigma * sig
        if int(m.sum()) == v.size or int(m.sum()) < 10:
            break
        v = v[m]
    med = float(np.median(v))
    sig = max(1.4826 * float(np.median(np.abs(v - med))), 1e-6)
    return med, sig, int(v.size)


def aperture_kernel(r=AP_RADIUS):
    rad = int(math.ceil(r))
    yy, xx = np.mgrid[-rad:rad + 1, -rad:rad + 1]
    return (np.hypot(xx, yy) <= r).astype(np.float32)


def unit_vectors(ra_deg, dec_deg):
    ra = np.radians(np.asarray(ra_deg, dtype=np.float64))
    dec = np.radians(np.asarray(dec_deg, dtype=np.float64))
    cd = np.cos(dec)
    return np.column_stack((cd * np.cos(ra), cd * np.sin(ra), np.sin(dec)))


def chord_to_arcsec(d):
    return np.degrees(2.0 * np.arcsin(np.clip(np.asarray(d) * 0.5, 0.0, 1.0))) * 3600.0


def load_gaia_for_plate(tile_ids, ra_c, dec_c, yr_pm, half_deg=1.15):
    dfs = []
    for tid in tile_ids:
        p = TILE_DIR / f"{tid}.parquet"
        if not p.exists():
            raise FileNotFoundError(f"Missing Gaia tile {tid} ({p})")
        dfs.append(pd.read_parquet(p))
    df = pd.concat(dfs, ignore_index=True)
    ra0 = df["ra"].to_numpy(dtype=np.float64)
    dec0 = df["dec"].to_numpy(dtype=np.float64)
    g = df["g"].to_numpy(dtype=np.float32)
    pmra = df["pmra"].to_numpy(dtype=np.float64)
    pmdec = df["pmdec"].to_numpy(dtype=np.float64)

    # Filter to box around (ra_c, dec_c) before propagating & building KDTree
    cosd = max(math.cos(math.radians(dec_c)), 0.1)
    dra = half_deg / cosd
    d_ra = np.abs(((ra0 - ra_c + 180.0) % 360.0) - 180.0)
    m = (d_ra <= dra) & (np.abs(dec0 - dec_c) <= half_deg)
    ra0, dec0, g, pmra, pmdec = ra0[m], dec0[m], g[m], pmra[m], pmdec[m]

    dt_yr = yr_pm - 2016.0
    cd = np.maximum(np.cos(np.radians(dec0)), 0.05)
    ra = (ra0 + (pmra * dt_yr) / (3600000.0 * cd)) % 360.0
    dec = np.clip(dec0 + (pmdec * dt_yr) / 3600000.0, -90.0, 90.0)

    tree = cKDTree(unit_vectors(ra, dec))
    mb9 = g < BRIGHT_HALO_G
    tree_b9 = cKDTree(unit_vectors(ra[mb9], dec[mb9])) if np.any(mb9) else None
    return dict(ra=ra, dec=dec, g=g, tree=tree, tree_b9=tree_b9, n_bright9=int(mb9.sum()))


def fetch_native_box(plate_id, ra_deg, dec_deg, box_deg=BOX_DEG):
    """Fetch 2.0x2.0 deg native-resolution Rice-compressed slice via AWS S3 Range GET.
    Automatically fails over between /full and /public mosaic_package endpoints if a warm
    Harvard Lambda container returns an STS-expired S3 presigned URL (HTTP 403)."""
    global _LAST_API_CALL, _PREF_EP
    last_err = None
    for attempt in range(8):
        try:
            t0 = time.time()
            with _API_LOCK:
                ep_idx = (_PREF_EP + (attempt % 2)) % 2
                ep_url, use_key = _EP_LIST[ep_idx]
                wait = API_MIN_INTERVAL - (time.time() - _LAST_API_CALL)
                if wait > 0:
                    time.sleep(wait)
                _LAST_API_CALL = time.time()
            hdrs = {"Content-Type": "application/json", "User-Agent": "LostLight-Stage3/1.0"}
            if use_key:
                hdrs["x-api-key"] = API_KEY
            req = urllib.request.Request(
                ep_url,
                data=json.dumps({"plate_id": plate_id, "binning": 1}).encode(),
                headers=hdrs,
            )
            try:
                with urllib.request.urlopen(req, timeout=30) as r:
                    mp = json.loads(r.read().decode())
            except urllib.error.HTTPError as he:
                if he.code in (404, 422):
                    return {"status": "no_mosaic", "http_code": he.code}
                if he.code in (403, 429, 500, 502, 503, 504):
                    last_err = f"mosaic HTTP {he.code}: {he.reason}"
                    time.sleep(min(30.0, 2.0 * (attempt + 1)))
                    continue
                raise

            ast = (mp.get("metadata") or {}).get("astrometry") or {}
            b01_b64 = ast.get("b01HeaderGz")
            if not b01_b64:
                return {"status": "no_wcs"}
            b01_raw = gzip.decompress(base64.b64decode(b01_b64))
            b01_sha = hashlib.sha256(b01_raw).hexdigest()
            b01_txt = b01_raw.decode("ascii", errors="ignore")
            hdr_wcs = fits.Header.fromstring(b01_txt, sep="\n")
            wcs_full = WCS(hdr_wcs)
            cx, cy = wcs_full.all_world2pix(ra_deg, dec_deg, 0)
            cx, cy = float(cx), float(cy)
            if not (np.isfinite(cx) and np.isfinite(cy)):
                return {"status": "bad_wcs_center"}
            x1p, y1p = wcs_full.all_world2pix(ra_deg, dec_deg + 0.1, 0)
            pix_per_deg = float(np.hypot(x1p - cx, y1p - cy) / 0.1)
            if not (100.0 <= pix_per_deg <= 20000.0):
                return {"status": "bad_wcs_scale", "pix_per_deg": pix_per_deg}
            half = int(round(0.5 * box_deg * pix_per_deg))

            url = mp["baseFitsUrl"]
            r1 = urllib.request.Request(url, headers={"Range": "bytes=0-262143"})
            try:
                with urllib.request.urlopen(r1, timeout=45) as resp:
                    head_bytes = resp.read()
            except urllib.error.HTTPError as s3e:
                if s3e.code == 403:
                    # Flip preferred endpoint immediately when a Harvard Lambda container serves stale STS URLs!
                    with _API_LOCK:
                        if _PREF_EP == ep_idx:
                            _PREF_EP = 1 - ep_idx
                    last_err = f"S3 HTTP 403 on ep={ep_idx} (flipped to {_PREF_EP})"
                    time.sleep(1.5 if attempt % 2 == 0 else min(30.0, 5.0 * attempt))
                    continue
                raise

            def find_hdr_end(buf, start):
                pos = start
                while pos < len(buf):
                    blk = buf[pos:pos + 2880]
                    for j in range(0, 2880, 80):
                        if blk[j:j + 8] == b"END     ":
                            return pos + 2880
                    pos += 2880
                raise ValueError("END not found")

            h1_end = find_hdr_end(head_bytes, 0)
            h2_end = find_hdr_end(head_bytes, h1_end)
            ext_hdr = fits.Header.fromstring(head_bytes[h1_end:h2_end].decode("ascii"))
            naxis1, naxis2 = int(ext_hdr["NAXIS1"]), int(ext_hdr["NAXIS2"])
            znaxis1, znaxis2 = int(ext_hdr["ZNAXIS1"]), int(ext_hdr["ZNAXIS2"])
            theap = int(ext_hdr.get("THEAP", naxis1 * naxis2))
            table_end = h2_end + naxis1 * naxis2
            if table_end > len(head_bytes):
                r1b = urllib.request.Request(url, headers={"Range": f"bytes={len(head_bytes)}-{table_end - 1}"})
                with urllib.request.urlopen(r1b, timeout=45) as resp:
                    head_bytes += resp.read()
            row_tbl = np.frombuffer(head_bytes[h2_end:table_end], dtype=">i4").reshape(naxis2, 2)

            y0 = max(0, int(round(cy)) - half)
            y1 = min(znaxis2, int(round(cy)) + half)
            x0 = max(0, int(round(cx)) - half)
            x1 = min(znaxis1, int(round(cx)) + half)
            if (y1 - y0) < 400 or (x1 - x0) < 400:
                return {"status": "out_of_bounds", "cx": cx, "cy": cy, "znaxis1": znaxis1, "znaxis2": znaxis2}

            sub_tbl = row_tbl[y0:y1].copy()
            min_off = int(sub_tbl[:, 1].min())
            max_end = int((sub_tbl[:, 1] + sub_tbl[:, 0]).max())
            heap_start = h2_end + theap
            r2 = urllib.request.Request(url, headers={"Range": f"bytes={heap_start + min_off}-{heap_start + max_end - 1}"})
            with urllib.request.urlopen(r2, timeout=240) as resp:
                heap_slice = resp.read()
            slice_sha = hashlib.sha256(heap_slice).hexdigest()

            sub_tbl[:, 1] -= min_off
            new_hdr = ext_hdr.copy()
            new_hdr["NAXIS2"] = y1 - y0
            new_hdr["ZNAXIS2"] = y1 - y0
            new_hdr["PCOUNT"] = len(heap_slice)
            if "THEAP" in new_hdr:
                new_hdr["THEAP"] = naxis1 * (y1 - y0)
            hdr_bytes = new_hdr.tostring().encode("ascii")
            if len(hdr_bytes) % 2880:
                hdr_bytes += b" " * (2880 - len(hdr_bytes) % 2880)
            data_bytes = sub_tbl.tobytes() + heap_slice
            if len(data_bytes) % 2880:
                data_bytes += b"\x00" * (2880 - len(data_bytes) % 2880)
            with fits.open(io.BytesIO(head_bytes[:h1_end] + hdr_bytes + data_bytes)) as hdul:
                crop = np.array(hdul[1].data[:, x0:x1], dtype=np.float32)

            return {
                "status": "ok",
                "crop": crop,
                "wcs_full": wcs_full,
                "x0": x0, "y0": y0, "x1": x1, "y1": y1,
                "znaxis1": znaxis1, "znaxis2": znaxis2,
                "scale_as": 3600.0 / pix_per_deg,
                "b01_sha256": b01_sha,
                "raw_slice_sha256": slice_sha,
                "range_bytes": len(heap_slice),
                "dl_sec": time.time() - t0,
            }
        except Exception as e:
            last_err = str(e)
            time.sleep(min(60.0, 4.0 * (attempt + 1)))
    return {"status": "dl_error", "error": last_err}


def fast_detect(arr):
    H, W = arr.shape
    nb_y = max(2, H // BKG_BOX)
    nb_x = max(2, W // BKG_BOX)
    cy = nb_y * BKG_BOX
    cx = nb_x * BKG_BOX
    boxes = arr[:cy, :cx].reshape(nb_y, BKG_BOX, nb_x, BKG_BOX).transpose(0, 2, 1, 3)
    bmed = ndimage.median_filter(np.median(boxes, axis=(2, 3)), size=(3, 3), mode="nearest")
    bg = ndimage.zoom(bmed, (H / nb_y, W / nb_x), order=1, mode="nearest", grid_mode=True)[:H, :W]
    resid = (arr - bg).astype(np.float32)
    smooth = ndimage.gaussian_filter(resid, SMOOTH_SIGMA, mode="reflect", truncate=3.0).astype(np.float32)
    step = 4 if max(H, W) >= 4000 else 2
    _, ns, _ = clip_stats(smooth[::step, ::step])
    labels, nlab = ndimage.label(smooth > DETECT_SIGMA * ns, structure=np.ones((3, 3), int))

    kern = aperture_kernel(AP_RADIUS)
    conv_ap = ndimage.convolve(resid, kern, mode="reflect").astype(np.float32)
    rng = np.random.default_rng(1)
    rxs = rng.uniform(EDGE_MARGIN, W - EDGE_MARGIN, size=3000).round().astype(int)
    rys = rng.uniform(EDGE_MARGIN, H - EDGE_MARGIN, size=3000).round().astype(int)
    _, sigma_ap, _ = clip_stats(conv_ap[rys, rxs])
    sigma_ap = max(sigma_ap, 1e-6)

    flat_l = labels.ravel()
    nz = flat_l > 0
    lid = flat_l[nz]
    if lid.size == 0:
        empty = np.zeros(0, dtype=np.float64)
        return dict(x=empty, y=empty, flux=empty, peak=empty, fwhm=empty, ratio=empty, pa=empty,
                    ap=empty, z_own=empty, resid=resid, conv_ap=conv_ap, sigma_ap=sigma_ap, ns=ns)
    cnt = np.bincount(lid, minlength=nlab + 1)
    keep = np.zeros(nlab + 1, dtype=bool)
    keep[1:] = cnt[1:] >= MIN_NPIX
    if not np.any(keep):
        empty = np.zeros(0, dtype=np.float64)
        return dict(x=empty, y=empty, flux=empty, peak=empty, fwhm=empty, ratio=empty, pa=empty,
                    ap=empty, z_own=empty, resid=resid, conv_ap=conv_ap, sigma_ap=sigma_ap, ns=ns)
    keep_nz = keep[lid]
    lid = lid[keep_nz]
    idx = np.flatnonzero(nz)[keep_nz]
    ys = (idx // W).astype(np.float64)
    xs = (idx % W).astype(np.float64)
    w = np.maximum(smooth.ravel()[idx].astype(np.float64), 0.0)
    rv = resid.ravel()[idx].astype(np.float64)
    ids = np.flatnonzero(keep)
    remap = np.full(nlab + 1, -1, dtype=np.int32)
    remap[ids] = np.arange(ids.size, dtype=np.int32)
    m = remap[lid]
    M = ids.size
    ws = np.bincount(m, weights=w, minlength=M)
    ok = ws > 0
    ws_s = np.where(ok, ws, 1.0)
    xc = np.bincount(m, weights=w * xs, minlength=M) / ws_s
    yc = np.bincount(m, weights=w * ys, minlength=M) / ws_s
    dx = xs - xc[m]
    dy = ys - yc[m]
    sxx = np.bincount(m, weights=w * dx * dx, minlength=M) / ws_s
    syy = np.bincount(m, weights=w * dy * dy, minlength=M) / ws_s
    sxy = np.bincount(m, weights=w * dx * dy, minlength=M) / ws_s
    tr = sxx + syy
    sq = np.sqrt(np.maximum((sxx - syy) ** 2 + 4.0 * sxy * sxy, 0.0))
    lmax = np.maximum(0.5 * (tr + sq), 0.0)
    lmin = np.maximum(0.5 * (tr - sq), 0.0)
    fwhm = 2.355 * np.sqrt(np.maximum(0.5 * (lmax + lmin), 1e-9))
    ratio = np.sqrt(lmin) / np.maximum(np.sqrt(lmax), 1e-6)
    pa = 0.5 * np.arctan2(2.0 * sxy, sxx - syy)
    flux = np.bincount(m, weights=rv, minlength=M)
    peak = np.full(M, -np.inf, dtype=np.float64)
    np.maximum.at(peak, m, rv)

    ix = np.clip(np.rint(xc).astype(int), 0, W - 1)
    iy = np.clip(np.rint(yc).astype(int), 0, H - 1)
    ap = conv_ap[iy, ix].astype(np.float64)
    z_own = ap / sigma_ap
    return dict(x=xc[ok], y=yc[ok], flux=flux[ok], peak=peak[ok], fwhm=fwhm[ok],
                ratio=ratio[ok], pa=pa[ok], ap=ap[ok], z_own=z_own[ok],
                resid=resid, conv_ap=conv_ap, sigma_ap=sigma_ap, ns=ns)


class RefinedPlateWCS:
    """SCAMP b01 WCS + residual 6-parameter tangent-plane affine correction."""
    def __init__(self, wcs_full, x0, y0, ra_c, dec_c, cx, cy):
        self.wcs_full = wcs_full
        self.x0 = x0
        self.y0 = y0
        self.ra_c = ra_c
        self.dec_c = dec_c
        self.sd = math.sin(math.radians(dec_c))
        self.cd = math.cos(math.radians(dec_c))
        self.cx = np.asarray(cx, dtype=np.float64)  # [c0, c_xi_deg, c_eta_deg] -> xi_corr (arcsec)
        self.cy = np.asarray(cy, dtype=np.float64)
        self.M = np.array([[self.cx[1] / 3600.0, self.cx[2] / 3600.0],
                           [self.cy[1] / 3600.0, self.cy[2] / 3600.0]], dtype=np.float64)
        self.iM = np.linalg.inv(self.M)

    def s2t(self, ra, dec):
        dr = np.radians(np.asarray(ra, dtype=np.float64) - self.ra_c)
        dd = np.radians(np.asarray(dec, dtype=np.float64))
        den = self.sd * np.sin(dd) + self.cd * np.cos(dd) * np.cos(dr)
        xi = np.degrees(np.cos(dd) * np.sin(dr) / den) * 3600.0
        eta = np.degrees((self.cd * np.sin(dd) - self.sd * np.cos(dd) * np.cos(dr)) / den) * 3600.0
        return xi, eta

    def t2s(self, xi, eta):
        xr = np.radians(np.asarray(xi, dtype=np.float64) / 3600.0)
        er = np.radians(np.asarray(eta, dtype=np.float64) / 3600.0)
        ra = (self.ra_c + np.degrees(np.arctan2(xr, self.cd - er * self.sd))) % 360.0
        dec = np.degrees(np.arctan2(self.sd + er * self.cd, np.hypot(self.cd - er * self.sd, xr)))
        return ra, dec

    def p2w(self, x, y):
        ra0, dec0 = self.wcs_full.all_pix2world(self.x0 + np.asarray(x, float), self.y0 + np.asarray(y, float), 0)
        xi0, eta0 = self.s2t(ra0, dec0)
        xi = self.cx[0] + self.cx[1] * (xi0 / 3600.0) + self.cx[2] * (eta0 / 3600.0)
        eta = self.cy[0] + self.cy[1] * (xi0 / 3600.0) + self.cy[2] * (eta0 / 3600.0)
        return self.t2s(xi, eta)

    def w2p(self, ra, dec):
        xi, eta = self.s2t(ra, dec)
        rhs = np.vstack((xi - self.cx[0], eta - self.cy[0]))
        orig = self.iM @ rhs
        ra0, dec0 = self.t2s(orig[0], orig[1])
        fx, fy = self.wcs_full.all_world2pix(ra0, dec0, 0)
        return fx - self.x0, fy - self.y0


def solve_refined_wcs(meas, wcs_full, x0, y0, ra_c, dec_c, ga):
    n = meas["x"].size
    if n < 30:
        return None, 0, 99.0
    ra0, dec0 = wcs_full.all_pix2world(x0 + meas["x"], y0 + meas["y"], 0)
    sd = math.sin(math.radians(dec_c))
    cd = math.cos(math.radians(dec_c))

    def s2t(ra, dec):
        dr = np.radians(np.asarray(ra, float) - ra_c)
        dd = np.radians(np.asarray(dec, float))
        den = sd * np.sin(dd) + cd * np.cos(dd) * np.cos(dr)
        return (np.degrees(np.cos(dd) * np.sin(dr) / den) * 3600.0,
                np.degrees((cd * np.sin(dd) - sd * np.cos(dd) * np.cos(dr)) / den) * 3600.0)

    dxi, deta = s2t(ra0, dec0)
    gxi, geta = s2t(ga["ra"], ga["dec"])
    Gtp = np.column_stack((gxi, geta))
    tg = cKDTree(Gtp)

    # 2D offset histogram (+/-120 arcsec) on bright stars
    gb_mask = ga["g"] < 16.5
    Gb = Gtp[gb_mask] if int(gb_mask.sum()) >= 50 else Gtp
    if Gb.shape[0] > 3000:
        Gb = Gb[np.argsort(ga["g"][gb_mask] if int(gb_mask.sum()) >= 50 else ga["g"])[:3000]]
    top_i = np.argsort(-meas["flux"])[:min(250, n)]
    Dt = np.column_stack((dxi[top_i], deta[top_i]))
    # Compute 2D histogram in chunks to keep memory tiny
    H2 = np.zeros((60, 60), dtype=np.int64)
    for k0 in range(0, Dt.shape[0], 50):
        off = (Gb[None, :, :] - Dt[k0:k0 + 50, None, :]).reshape(-1, 2)
        mo = (np.abs(off[:, 0]) < 120.0) & (np.abs(off[:, 1]) < 120.0)
        if np.any(mo):
            h, xe, ye = np.histogram2d(off[mo, 0], off[mo, 1], bins=60, range=[[-120.0, 120.0], [-120.0, 120.0]])
            H2 += h.astype(np.int64)
    if H2.max() >= 5:
        kb = np.unravel_index(H2.argmax(), H2.shape)
        ox = -120.0 + (kb[0] + 0.5) * 4.0
        oy = -120.0 + (kb[1] + 0.5) * 4.0
    else:
        ox = oy = 0.0

    Dcur = np.column_stack((dxi + ox, deta + oy))
    X = np.column_stack((np.ones(n), dxi / 3600.0, deta / 3600.0))
    cx = np.array([ox, 3600.0, 0.0], dtype=np.float64)
    cy = np.array([oy, 0.0, 3600.0], dtype=np.float64)
    for rad in (12.0, 6.0, 3.0, 2.0):
        qd, qi = tg.query(Dcur)
        m = qd < rad
        if int(m.sum()) < 20:
            break
        cx = np.linalg.lstsq(X[m], Gtp[qi[m], 0], rcond=None)[0]
        cy = np.linalg.lstsq(X[m], Gtp[qi[m], 1], rcond=None)[0]
        Dcur = np.column_stack((X @ cx, X @ cy))
    qd, _ = tg.query(Dcur)
    m2 = qd < 2.0
    n_m2 = int(m2.sum())
    med_res = float(np.median(qd[m2])) if n_m2 > 0 else 99.0
    if n_m2 < 30 or med_res >= 1.5:
        return None, n_m2, med_res
    return RefinedPlateWCS(wcs_full, x0, y0, ra_c, dec_c, cx, cy), n_m2, med_res


def calibrate_plate(meas, wcs, ga, crop_shape):
    ny, nx = crop_shape
    ra, dec = wcs.p2w(meas["x"], meas["y"])
    du = unit_vectors(ra, dec)
    gd, gi = ga["tree"].query(du, k=2)
    ms = chord_to_arcsec(gd[:, 0])
    g2 = chord_to_arcsec(gd[:, 1])
    G = ga["g"][gi[:, 0]].astype(np.float64)
    if ga["tree_b9"] is not None:
        db9 = chord_to_arcsec(ga["tree_b9"].query(du)[0])
    else:
        db9 = np.full(ra.size, 9999.0, dtype=np.float64)

    mg = (meas["x"] >= EDGE_MARGIN) & (meas["x"] <= nx - EDGE_MARGIN) & (meas["y"] >= EDGE_MARGIN) & (meas["y"] <= ny - EDGE_MARGIN)
    xy = np.column_stack((meas["x"], meas["y"]))
    dn = cKDTree(xy).query(xy, k=2)[0][:, 1] if xy.shape[0] >= 2 else np.full(xy.shape[0], 999.0)
    iso = (ms <= GAIA_MATCH_AS) & (dn > 14.0) & (g2 > 8.0) & mg & (db9 > BRIGHT_HALO_AS) & (meas["ap"] > 0) & (meas["flux"] > 0) & (meas["ratio"] >= 0.4) & (G >= 11.5) & (G <= 19.0)
    if int(iso.sum()) < 25:
        iso = (ms <= GAIA_MATCH_AS) & mg & (meas["ap"] > 0) & (meas["flux"] > 0) & (meas["ratio"] >= 0.4) & (G >= 11.5) & (G <= 19.0)
    if int(iso.sum()) < 15:
        return None, ra, dec, ms, db9, mg

    # 3-iteration 3-sigma clipped linear FWHM law
    lf = np.log10(meas["flux"][iso])
    lw = np.log10(np.maximum(meas["fwhm"][iso], 0.5))
    mk = np.ones(lf.size, dtype=bool)
    p_fw = np.array([0.33, 0.0])
    for _ in range(3):
        if int(mk.sum()) < 10:
            break
        p_fw = np.polyfit(lf[mk], lw[mk], 1)
        r_fw = lw - (p_fw[0] * lf + p_fw[1])
        _, s_fw, _ = clip_stats(r_fw[mk])
        mk = np.abs(r_fw) <= 3.0 * s_fw

    # 2-parameter H&D saturation curve via L1 Nelder-Mead
    gv = G[iso]
    lav = np.log10(meas["ap"][iso])
    init_logA = float(np.percentile(lav, 95))
    res = minimize(
        lambda th: float(np.mean(np.abs(lav - (th[0] - np.log10(1.0 + 10.0 ** np.clip(0.4 * (gv - th[1]), -20.0, 20.0)))))),
        [init_logA, 15.0],
        method="Nelder-Mead",
        options=dict(xatol=1e-5, fatol=1e-5, maxiter=2000),
    )
    logA, G0 = float(res.x[0]), float(res.x[1])
    pred = logA - np.log10(1.0 + 10.0 ** np.clip(0.4 * (gv - G0), -20.0, 20.0))
    mad = float(np.median(np.abs(lav - pred)))

    # Build 3-bin tapered 25x25 empirical donor PSF bank
    PH = DONOR_PH
    yy, xx = np.mgrid[-PH:PH + 1, -PH:PH + 1]
    rr = np.hypot(xx, yy)
    disk = rr <= AP_RADIUS
    bgr = rr >= 9.5
    taper = np.ones_like(rr, dtype=np.float32)
    mr = (rr > 9.0) & (rr < float(PH))
    taper[mr] = 0.5 * (1.0 + np.cos(math.pi * (rr[mr] - 9.0) / (float(PH) - 9.0)))
    taper[rr >= float(PH)] = 0.0

    fexp_all = 10.0 ** (p_fw[0] * np.log10(np.maximum(meas["flux"], 1.0)) + p_fw[1])
    bins = [("bright", 11.5, 14.5), ("mid", 14.5, 16.5), ("faint", 16.5, 19.0)]
    bank = {}
    bcnt = {}
    for bn, g0, g1 in bins:
        m = iso & (G >= g0) & (G < g1) & (meas["fwhm"] / fexp_all >= 0.65) & (meas["fwhm"] / fexp_all <= 1.45)
        st = []
        for idx in np.where(m)[0][:45]:
            cx_i, cy_i = int(round(meas["x"][idx])), int(round(meas["y"][idx]))
            if cx_i - PH < 0 or cx_i + PH >= nx or cy_i - PH < 0 or cy_i + PH >= ny:
                continue
            p = meas["resid"][cy_i - PH:cy_i + PH + 1, cx_i - PH:cx_i + PH + 1].astype(np.float32).copy()
            p = (p - float(np.median(p[bgr]))) * taper
            ds = float(p[disk].sum())
            if np.isfinite(ds) and ds > 1e-2:
                st.append(p / ds)
        bcnt[bn] = len(st)
        if len(st) >= 3:
            t = np.median(np.stack(st), axis=0).astype(np.float32)
            bank[bn] = t / float(t[disk].sum())
        else:
            bank[bn] = None
    pop = [b for b, _, _ in bins if bank[b] is not None]
    if not pop:
        return None, ra, dec, ms, db9, mg
    names = [b for b, _, _ in bins]
    for k, bn in enumerate(names):
        if bank[bn] is None:
            bank[bn] = bank[min(pop, key=lambda p: abs(names.index(p) - k))].copy()

    cal = dict(
        p_fw=[float(p_fw[0]), float(p_fw[1])],
        logA=logA, G0=G0, mad=mad,
        n_iso=int(iso.sum()),
        bcnt=bcnt,
        bank=bank,
        star_med_fwhm=float(np.median(meas["fwhm"][iso])),
        star_med_ratio=float(np.median(meas["ratio"][iso])),
        fexp_all=fexp_all,
    )
    return cal, ra, dec, ms, db9, mg


def ap_to_g_est(ap_val, logA, G0):
    if ap_val <= 0:
        return 25.0
    ratio = (10.0 ** logA) / ap_val - 1.0
    if ratio <= 1e-6:
        return round(G0 - 6.0, 3)
    return round(G0 + 2.5 * math.log10(ratio), 3)


def run_injections(plate_id, crop, wcs, cal, ga):
    """Inject 260 empirical donor-PSF synthetic flashes (20 per 0.5 mag bin, G=12..18.5)
    and run the EXACT SAME fast_detect + morphology + halo + Gaia veto pipeline."""
    ny, nx = crop.shape
    seed = int.from_bytes(hashlib.sha256(f"inj:{plate_id}".encode()).digest()[:8], "little")
    rng = np.random.default_rng(seed)
    PH = DONOR_PH
    pad = max(EDGE_MARGIN + PH + 4, 36)
    plate_max = float(np.percentile(crop, 99.99))

    # Draw 260 well-separated injection positions (>40 px mutual separation)
    n_tot = (len(INJ_EDGES) - 1) * INJ_PER_BIN
    ix_list, iy_list, ig_list = [], [], []
    pts = []
    for b_idx in range(len(INJ_EDGES) - 1):
        g_lo, g_hi = float(INJ_EDGES[b_idx]), float(INJ_EDGES[b_idx + 1])
        placed = 0
        tries = 0
        while placed < INJ_PER_BIN and tries < 5000:
            tries += 1
            x = float(rng.uniform(pad, nx - pad))
            y = float(rng.uniform(pad, ny - pad))
            if pts:
                d2 = min((x - px) ** 2 + (y - py) ** 2 for px, py in pts)
                if d2 < 40.0 ** 2:
                    continue
            pts.append((x, y))
            ix_list.append(x)
            iy_list.append(y)
            ig_list.append(float(rng.uniform(g_lo, g_hi)))
            placed += 1

    ix_arr = np.array(ix_list, dtype=np.float64)
    iy_arr = np.array(iy_list, dtype=np.float64)
    ig_arr = np.array(ig_list, dtype=np.float64)
    ira, idec = wcs.p2w(ix_arr, iy_arr)

    arr_inj = crop.copy()
    logA, G0 = cal["logA"], cal["G0"]
    bank = cal["bank"]
    for x, y, gv in zip(ix_arr, iy_arr, ig_arr):
        bn = "bright" if gv < 14.5 else ("mid" if gv < 16.5 else "faint")
        ap_target = 10.0 ** (logA - math.log10(1.0 + 10.0 ** max(-20.0, min(20.0, 0.4 * (gv - G0)))))
        stamp = bank[bn] * float(ap_target)
        cx_i, cy_i = int(round(x)), int(round(y))
        patch = arr_inj[cy_i - PH:cy_i + PH + 1, cx_i - PH:cx_i + PH + 1]
        arr_inj[cy_i - PH:cy_i + PH + 1, cx_i - PH:cx_i + PH + 1] = np.minimum(patch + stamp, plate_max)

    meas_inj = fast_detect(arr_inj)
    del arr_inj

    # Evaluate every detection through exact same morphology, halo, and Gaia veto
    ra_d, dec_d = wcs.p2w(meas_inj["x"], meas_inj["y"])
    du_d = unit_vectors(ra_d, dec_d) if ra_d.size else np.zeros((0, 3))
    if ra_d.size:
        ms_d = chord_to_arcsec(ga["tree"].query(du_d, k=1)[0])
        db9_d = chord_to_arcsec(ga["tree_b9"].query(du_d, k=1)[0]) if ga["tree_b9"] is not None else np.full(ra_d.size, 9999.0)
        fexp_d = 10.0 ** (cal["p_fw"][0] * np.log10(np.maximum(meas_inj["flux"], 1.0)) + cal["p_fw"][1])
        mg_d = (meas_inj["x"] >= EDGE_MARGIN) & (meas_inj["x"] <= nx - EDGE_MARGIN) & (meas_inj["y"] >= EDGE_MARGIN) & (meas_inj["y"] <= ny - EDGE_MARGIN)
        ok_d = mg_d & (ms_d > GAIA_VETO_AS) & (db9_d > BRIGHT_HALO_AS) & (meas_inj["fwhm"] / fexp_d >= FWHM_REL_LO) & (meas_inj["fwhm"] / fexp_d <= FWHM_REL_HI) & (meas_inj["ratio"] >= AXIS_RATIO_MIN)
        det_xy = np.column_stack((meas_inj["x"][ok_d], meas_inj["y"][ok_d]))
        det_z = meas_inj["z_own"][ok_d]
    else:
        det_xy = np.zeros((0, 2))
        det_z = np.zeros(0)

    tree_det = cKDTree(det_xy) if det_xy.shape[0] else None
    inj_rows = []
    curve = [dict(g_lo=float(a), g_hi=float(b), n=0, rec7=0, rec10=0, rec15=0)
             for a, b in zip(INJ_EDGES[:-1], INJ_EDGES[1:])]
    for k in range(len(ix_arr)):
        b_idx = int(np.clip(np.searchsorted(INJ_EDGES, ig_arr[k], side="right") - 1, 0, len(curve) - 1))
        z_rec = 0.0
        if tree_det is not None:
            dist, idx = tree_det.query([ix_arr[k], iy_arr[k]])
            if dist <= 3.5:
                z_rec = float(det_z[idx])
        r7 = z_rec >= 7.0
        r10 = z_rec >= 10.0
        r15 = z_rec >= 15.0
        curve[b_idx]["n"] += 1
        curve[b_idx]["rec7"] += int(r7)
        curve[b_idx]["rec10"] += int(r10)
        curve[b_idx]["rec15"] += int(r15)
        inj_rows.append({
            "ra": round(float(ira[k]), 6),
            "dec": round(float(idec[k]), 6),
            "x": round(float(ix_arr[k]), 2),
            "y": round(float(iy_arr[k]), 2),
            "g_inj": round(float(ig_arr[k]), 3),
            "z_rec": round(z_rec, 2),
            "r7": r7, "r10": r10, "r15": r15,
        })
    return curve, inj_rows


def process_plate_in_memory(pmeta, keep_for_partner=False):
    """Fetch, extract, calibrate, and inject one plate blindly.
    If keep_for_partner=True, also returns compact (wcs, conv_ap, sigma_ap) in RAM for Tier A pairing."""
    pid = pmeta["plate_id"]
    out_json = PLATE_OUT / f"{pid}.json"
    t0 = time.time()

    # Load Gaia DR3 tiles
    ga = load_gaia_for_plate(pmeta["gaia_tiles"], pmeta["ra"], pmeta["dec"], pmeta["yr_pm"], half_deg=1.15)
    # Stream 2x2 deg native box from S3
    fetched = fetch_native_box(pid, pmeta["ra"], pmeta["dec"], box_deg=BOX_DEG)
    if fetched["status"] != "ok":
        rec = {
            "plate_id": pid, "ser": pmeta["ser"], "ra": pmeta["ra"], "dec": pmeta["dec"],
            "solnum": pmeta["solnum"], "status": fetched["status"],
            "detail": {k: v for k, v in fetched.items() if k != "status"},
            "elapsed_sec": round(time.time() - t0, 2),
        }
        tmp = PLATE_OUT / f".{pid}.tmp.{os.getpid()}.json"
        tmp.write_text(json.dumps(rec, indent=1))
        os.replace(tmp, out_json)
        return rec, None

    crop = fetched["crop"]
    ny, nx = crop.shape
    meas = fast_detect(crop)
    wcs, n_m2, med_res = solve_refined_wcs(meas, fetched["wcs_full"], fetched["x0"], fetched["y0"], pmeta["ra"], pmeta["dec"], ga)
    if wcs is None:
        rec = {
            "plate_id": pid, "ser": pmeta["ser"], "ra": pmeta["ra"], "dec": pmeta["dec"],
            "solnum": pmeta["solnum"], "status": "qc_fail_wcs",
            "n_det": int(meas["x"].size), "n_m2": n_m2, "med_res_as": round(med_res, 3),
            "scale_as": round(fetched["scale_as"], 4), "shape": [ny, nx],
            "b01_sha256": fetched["b01_sha256"], "raw_slice_sha256": fetched["raw_slice_sha256"],
            "dl_sec": round(fetched["dl_sec"], 2), "elapsed_sec": round(time.time() - t0, 2),
        }
        tmp = PLATE_OUT / f".{pid}.tmp.{os.getpid()}.json"
        tmp.write_text(json.dumps(rec, indent=1))
        os.replace(tmp, out_json)
        return rec, None

    cal, ra, dec, ms, db9, mg = calibrate_plate(meas, wcs, ga, crop.shape)
    if cal is None:
        rec = {
            "plate_id": pid, "ser": pmeta["ser"], "ra": pmeta["ra"], "dec": pmeta["dec"],
            "solnum": pmeta["solnum"], "status": "qc_fail_cal",
            "n_det": int(meas["x"].size), "n_m2": n_m2, "med_res_as": round(med_res, 3),
            "b01_sha256": fetched["b01_sha256"], "raw_slice_sha256": fetched["raw_slice_sha256"],
            "elapsed_sec": round(time.time() - t0, 2),
        }
        tmp = PLATE_OUT / f".{pid}.tmp.{os.getpid()}.json"
        tmp.write_text(json.dumps(rec, indent=1))
        os.replace(tmp, out_json)
        return rec, None

    # Extract ALL Gaia-vetoed, halo-clean, point-like candidates down to z >= 7.0
    fwhm_rel = meas["fwhm"] / cal["fexp_all"]
    cand_mask = (
        mg & (ms > GAIA_VETO_AS) & (db9 > BRIGHT_HALO_AS)
        & (fwhm_rel >= FWHM_REL_LO) & (fwhm_rel <= FWHM_REL_HI)
        & (meas["ratio"] >= AXIS_RATIO_MIN) & (meas["z_own"] >= 7.0)
    )
    cands = []
    stamps_resid = []
    stamps_raw = []
    stamp_ids = []
    PH = DONOR_PH
    for cid_k, idx in enumerate(np.where(cand_mask)[0]):
        zv = float(meas["z_own"][idx])
        xv, yv = float(meas["x"][idx]), float(meas["y"][idx])
        cands.append({
            "cid": cid_k,
            "ra": round(float(ra[idx]), 6),
            "dec": round(float(dec[idx]), 6),
            "x": round(xv, 2),
            "y": round(yv, 2),
            "z": round(zv, 2),
            "ap": round(float(meas["ap"][idx]), 2),
            "flux": round(float(meas["flux"][idx]), 2),
            "peak": round(float(meas["peak"][idx]), 2),
            "fwhm": round(float(meas["fwhm"][idx]), 3),
            "fwhm_rel": round(float(fwhm_rel[idx]), 3),
            "ratio": round(float(meas["ratio"][idx]), 3),
            "pa": round(float(meas["pa"][idx]), 3),
            "g_est": ap_to_g_est(float(meas["ap"][idx]), cal["logA"], cal["G0"]),
            "gaia_as": round(float(ms[idx]), 2),
            "b9_as": round(float(db9[idx]), 1),
        })
        if zv >= 10.0:
            ix_i, iy_i = int(round(xv)), int(round(yv))
            if ix_i - PH >= 0 and ix_i + PH < nx and iy_i - PH >= 0 and iy_i + PH < ny:
                stamps_resid.append(meas["resid"][iy_i - PH:iy_i + PH + 1, ix_i - PH:ix_i + PH + 1].astype(np.float16))
                stamps_raw.append(crop[iy_i - PH:iy_i + PH + 1, ix_i - PH:ix_i + PH + 1].astype(np.float16))
                stamp_ids.append(cid_k)

    # Save candidate postage stamps (compact compressed float16)
    if stamp_ids:
        np.savez_compressed(
            STAMP_OUT / f"{pid}.npz",
            cid=np.array(stamp_ids, dtype=np.int32),
            resid=np.stack(stamps_resid),
            raw=np.stack(stamps_raw),
        )

    # Run 260 empirical donor-PSF synthetic injections
    inj_curve, inj_rows = run_injections(pid, crop, wcs, cal, ga)
    # Summary recovery across G=12..16
    b12_16 = [b for b in inj_curve if b["g_lo"] >= 12.0 and b["g_hi"] <= 16.0]
    n12_16 = sum(b["n"] for b in b12_16)
    r7_12_16 = sum(b["rec7"] for b in b12_16) / max(n12_16, 1)
    r10_12_16 = sum(b["rec10"] for b in b12_16) / max(n12_16, 1)
    r15_12_16 = sum(b["rec15"] for b in b12_16) / max(n12_16, 1)

    rec = {
        "plate_id": pid,
        "ser": pmeta["ser"],
        "ra": pmeta["ra"],
        "dec": pmeta["dec"],
        "yr_pm": pmeta["yr_pm"],
        "solnum": pmeta["solnum"],
        "status": "ok",
        "shape": [ny, nx],
        "crop_bounds": [fetched["x0"], fetched["y0"], fetched["x1"], fetched["y1"]],
        "scale_as": round(fetched["scale_as"], 4),
        "area_deg2": round((nx * fetched["scale_as"] / 3600.0) * (ny * fetched["scale_as"] / 3600.0), 4),
        "b01_sha256": fetched["b01_sha256"],
        "raw_slice_sha256": fetched["raw_slice_sha256"],
        "range_bytes": fetched["range_bytes"],
        "gaia_n": int(ga["ra"].size),
        "gaia_b9_n": ga["n_bright9"],
        "n_det": int(meas["x"].size),
        "n_m2": n_m2,
        "med_res_as": round(med_res, 3),
        "wcs_cx": [round(float(v), 6) for v in wcs.cx],
        "wcs_cy": [round(float(v), 6) for v in wcs.cy],
        "sigma_ap": round(float(meas["sigma_ap"]), 4),
        "noise_smooth": round(float(meas["ns"]), 4),
        "p_fw": [round(v, 5) for v in cal["p_fw"]],
        "logA": round(cal["logA"], 5),
        "G0": round(cal["G0"], 4),
        "sat_mad": round(cal["mad"], 4),
        "n_iso": cal["n_iso"],
        "donor_counts": cal["bcnt"],
        "star_med_fwhm_px": round(cal["star_med_fwhm"], 3),
        "star_med_ratio": round(cal["star_med_ratio"], 3),
        "n_cand_7": len(cands),
        "n_cand_10": sum(1 for c in cands if c["z"] >= 10.0),
        "n_cand_15": sum(1 for c in cands if c["z"] >= 15.0),
        "rec7_12_16": round(r7_12_16, 4),
        "rec10_12_16": round(r10_12_16, 4),
        "rec15_12_16": round(r15_12_16, 4),
        "inj_curve": inj_curve,
        "candidates": cands,
        "injections": inj_rows,
        "dl_sec": round(fetched["dl_sec"], 2),
        "elapsed_sec": round(time.time() - t0, 2),
    }

    tmp = PLATE_OUT / f".{pid}.tmp.{os.getpid()}.json"
    tmp.write_text(json.dumps(rec))
    os.replace(tmp, out_json)

    partner_ctx = None
    if keep_for_partner:
        partner_ctx = dict(wcs=wcs, conv_ap=meas["conv_ap"], sigma_ap=float(meas["sigma_ap"]), ny=ny, nx=nx)
    return rec, partner_ctx


def eval_forced_on_partner(rows, partner_ctx):
    """Evaluate forced 3.5px aperture z_partner (3x3 max around mapped position)."""
    if not rows:
        return [], 0
    ra = np.array([r["ra"] for r in rows], dtype=np.float64)
    dec = np.array([r["dec"] for r in rows], dtype=np.float64)
    xb, yb = partner_ctx["wcs"].w2p(ra, dec)
    ny, nx = partner_ctx["ny"], partner_ctx["nx"]
    conv = partner_ctx["conv_ap"]
    sig = partner_ctx["sigma_ap"]
    out = []
    n_in = 0
    for i in range(len(rows)):
        xi, yi = int(round(xb[i])), int(round(yb[i]))
        if 8 <= xi < nx - 8 and 8 <= yi < ny - 8:
            z_p = float(conv[yi - 1:yi + 2, xi - 1:xi + 2].max()) / sig
            in_fp = True
            n_in += 1
        else:
            z_p = None
            in_fp = False
        out.append({"in_fp": in_fp, "z_partner": round(z_p, 2) if z_p is not None else None})
    return out, n_in


def run_tier_a_cluster(cluster, plate_map, pair_map):
    """Process one connected component of Tier A pairs, keeping partner conv_ap in RAM so
    each plate in the cluster is downloaded AT MOST ONCE."""
    todo_pairs = [pid for pid in cluster["pairs"] if not (PAIR_OUT / f"{pid}.json").exists()]
    if not todo_pairs:
        return len(cluster["pairs"]), 0, "cached"

    # Load / fetch every plate in this cluster
    recs = {}
    ctxs = {}
    for pl in cluster["plates"]:
        rec, ctx = process_plate_in_memory(plate_map[pl], keep_for_partner=True)
        recs[pl] = rec
        ctxs[pl] = ctx

    n_ok = 0
    for pr_id in todo_pairs:
        pr = pair_map[pr_id]
        ra_rec, rb_rec = recs[pr["a"]], recs[pr["b"]]
        ca, cb = ctxs[pr["a"]], ctxs[pr["b"]]
        if ra_rec["status"] != "ok" or rb_rec["status"] != "ok" or ca is None or cb is None:
            out = {
                "pair_id": pr_id, "a": pr["a"], "b": pr["b"], "ptype": pr["ptype"],
                "status": "incomplete_pair",
                "a_status": ra_rec["status"], "b_status": rb_rec["status"],
            }
        else:
            # Bidirectional forced photometry on candidates & injections
            a_c_fp, a_c_in = eval_forced_on_partner(ra_rec["candidates"], cb)
            b_c_fp, b_c_in = eval_forced_on_partner(rb_rec["candidates"], ca)
            a_i_fp, a_i_in = eval_forced_on_partner(ra_rec["injections"], cb)
            b_i_fp, b_i_in = eval_forced_on_partner(rb_rec["injections"], ca)

            def summarize_side(cands, c_fp, injs, i_fp):
                raw_in = {7: 0, 10: 0, 15: 0}
                vet_in = {7: 0, 10: 0, 15: 0}
                c_out = []
                for c, fp in zip(cands, c_fp):
                    if not fp["in_fp"]:
                        continue
                    zp = fp["z_partner"]
                    vetted = (zp < PARTNER_VETO_Z)
                    for thr in (7, 10, 15):
                        if c["z"] >= thr:
                            raw_in[thr] += 1
                            if vetted:
                                vet_in[thr] += 1
                    c_out.append({"cid": c["cid"], "z": c["z"], "z_partner": zp, "vetted_single_epoch": vetted})
                # Injection recovery with same-night partner veto in G=12..16
                inj_n = inj_r7 = inj_r10 = inj_r7_sn = inj_r10_sn = 0
                for ij, fp in zip(injs, i_fp):
                    if not fp["in_fp"] or not (12.0 <= ij["g_inj"] <= 16.0):
                        continue
                    inj_n += 1
                    vet_ok = fp["z_partner"] < PARTNER_VETO_Z
                    if ij["r7"]:
                        inj_r7 += 1
                        if vet_ok: inj_r7_sn += 1
                    if ij["r10"]:
                        inj_r10 += 1
                        if vet_ok: inj_r10_sn += 1
                return dict(
                    raw_in_overlap=raw_in, vetted_single_epoch=vet_in,
                    inj_12_16_n=inj_n,
                    inj_12_16_rec7=round(inj_r7 / max(inj_n, 1), 4),
                    inj_12_16_rec10=round(inj_r10 / max(inj_n, 1), 4),
                    inj_12_16_rec7_sn=round(inj_r7_sn / max(inj_n, 1), 4),
                    inj_12_16_rec10_sn=round(inj_r10_sn / max(inj_n, 1), 4),
                    candidates=c_out,
                )

            sa = summarize_side(ra_rec["candidates"], a_c_fp, ra_rec["injections"], a_i_fp)
            sb = summarize_side(rb_rec["candidates"], b_c_fp, rb_rec["injections"], b_i_fp)
            out = {
                "pair_id": pr_id, "a": pr["a"], "b": pr["b"], "ptype": pr["ptype"],
                "ra": pr["ra"], "dec": pr["dec"], "sep_deg": pr["sep_deg"], "dt_min": pr["dt_min"],
                "status": "ok",
                "a_on_b": sa, "b_on_a": sb,
            }
            n_ok += 1

        tmp = PAIR_OUT / f".{pr_id}.tmp.{os.getpid()}.json"
        tmp.write_text(json.dumps(out))
        os.replace(tmp, PAIR_OUT / f"{pr_id}.json")

    ctxs.clear()
    return len(todo_pairs), n_ok, "done"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["tier_a", "tier_b", "all"], required=True)
    ap.add_argument("--workers", type=int, default=4, help="Concurrent plate/cluster workers (4-6 optimal for S3 + CPU)")
    ap.add_argument("--limit", type=int, default=0, help="Optional limit on number of clusters/plates for smoke test")
    ap.add_argument("--retry-dl-errors", action="store_true", help="Remove prior transient dl_error plate/pair checkpoints and retry them")
    args = ap.parse_args()

    if args.retry_dl_errors:
        rm_p = 0
        rm_pr = 0
        for pf in PLATE_OUT.glob("*.json"):
            try:
                if json.loads(pf.read_text()).get("status") == "dl_error":
                    pf.unlink(); rm_p += 1
            except Exception:
                pass
        for prf in PAIR_OUT.glob("*.json"):
            try:
                d = json.loads(prf.read_text())
                if d.get("status") == "incomplete_pair" and ("dl_error" in (d.get("a_status"), d.get("b_status"))):
                    prf.unlink(); rm_pr += 1
            except Exception:
                pass
        print(f"[RETRY CLEANUP] Removed {rm_p} transient dl_error plates and {rm_pr} affected pairs", flush=True)

    pq = json.loads((BLIND_DIR / "blind_plate_queue.json").read_text())
    plate_map = {p["plate_id"]: p for p in pq["plates"]}

    if args.mode in ("tier_a", "all"):
        prq = json.loads((BLIND_DIR / "blind_pair_queue.json").read_text())
        pair_map = {p["pair_id"]: p for p in prq["pairs"]}
        clusters = prq["clusters"]
        if args.limit > 0:
            clusters = clusters[:args.limit]
        todo_c = [c for c in clusters if any(not (PAIR_OUT / f"{pid}.json").exists() for pid in c["pairs"])]
        print(f"[TIER A BLIND] total_clusters={len(clusters)}, todo={len(todo_c)}, workers={args.workers}", flush=True)
        t0 = time.time()
        done_c = 0
        tot_p = 0
        tot_ok = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(run_tier_a_cluster, c, plate_map, pair_map) for c in todo_c]
            for fut in concurrent.futures.as_completed(futs):
                npairs, nok, st = fut.result()
                done_c += 1
                tot_p += npairs
                tot_ok += nok
                if done_c % 5 == 0 or done_c == len(todo_c):
                    el = time.time() - t0
                    eta = (len(todo_c) - done_c) / max(done_c / max(el, 1e-3), 1e-6)
                    print(f"  [Tier A {done_c}/{len(todo_c)} clusters] pairs={tot_p} ok={tot_ok} elapsed={el/60:.1f}m ETA={eta/60:.1f}m", flush=True)

    if args.mode in ("tier_b", "all"):
        tb_plates = [p for p in pq["plates"] if p["in_tier_b"]]
        if args.limit > 0:
            tb_plates = tb_plates[:args.limit]
        todo_p = [p for p in tb_plates if not (PLATE_OUT / f"{p['plate_id']}.json").exists()]
        print(f"[TIER B BLIND] total_plates={len(tb_plates)}, cached={len(tb_plates)-len(todo_p)}, todo={len(todo_p)}, workers={args.workers}", flush=True)
        t0 = time.time()
        done = 0
        counts = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(process_plate_in_memory, p, False): p["plate_id"] for p in todo_p}
            for fut in concurrent.futures.as_completed(futs):
                rec, _ = fut.result()
                st = rec["status"]
                counts[st] = counts.get(st, 0) + 1
                done += 1
                if done % 20 == 0 or done == len(todo_p):
                    el = time.time() - t0
                    eta = (len(todo_p) - done) / max(done / max(el, 1e-3), 1e-6)
                    print(f"  [Tier B {done}/{len(todo_p)}] {counts} elapsed={el/60:.1f}m ETA={eta/60:.1f}m", flush=True)


if __name__ == "__main__":
    main()
