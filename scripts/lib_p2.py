#!/usr/bin/env python3
"""Primary Phase-2 v2 measurement library for Lost Light Heidelberg Bruce twin plates.
Pure numpy/scipy (no astropy/photutils):
- Exact FITS BITPIX=16 signed (>i2) * BSCALE + BZERO decoding
- Per-crop Gaia DR3 affine tangent-plane astrometric solve (2D offset histogram + iterative LSQ)
- 128px box median background, 1.5px Gaussian smoothing, 4sigma/10px segmentation
- 4px aperture photometry (7sigma own + forced on twin plate)
- Flux-dependent star morphology envelope log10(FWHM) vs log10(flux)
- 2-parameter physical photographic saturation curve ap(G) = A / (1 + 10^(0.4*(G - G0)))
- 3-bin empirical donor-star PSF bank (33x33 tapered residual stamps)
- Mutual-nearest 3arcsec twin matching and 8-direction 20arcsec shifted-chance control.
All constants match outputs/preregistration_phase2_v2.json.
"""
import math, os
import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.optimize import minimize
from scipy.spatial import cKDTree

CROP = 1536
DETECT_SIGMA = 4.0
DETECT_MIN_NPIX = 10
SMOOTH_SIGMA_PX = 1.5
SMOOTH_TRUNCATE = 3.0
BKG_BOX_PX = 128
BKG_FILTER_BOXES = 3
NOISE_CLIP_SIGMA = 3.0
NOISE_CLIP_ITERS = 5
NOISE_STEP_PX = 4
APERTURE_RADIUS_PX = 4.0
AP_Z_THRESH = 7.0
RANDOM_AP_N = 4000
AP_SEED = 1
MARGIN_PX = 16
PAIR_RADIUS_ARCSEC = 3.0
GAIA_MATCH_ARCSEC = 2.0
GAIA_VETO_ARCSEC = 5.0
STAR_G_LO, STAR_G_HI = 11.0, 17.5
ISOLATION_DET_PX = 18.0
ISOLATION_GAIA_ARCSEC = 10.0
MORPH_FWHM_LO_FACTOR = 0.5
MORPH_FWHM_HI_FACTOR = 1.8
MORPH_AXIS_RATIO_MIN = 0.25
PSF_HALF_PX = 16
PSF_TAPER_INNER_PX = 12.0
PSF_BG_INNER_PX = 13.0
PSF_MAX_PER_BIN = 40
PSF_BINS = [("bright", 11.0, 13.5), ("mid", 13.5, 15.0), ("faint", 15.0, 17.5)]
INJ_N = 600
INJ_G_LO, INJ_G_HI = 11.0, 17.5
INJ_GRID_STEP = 39.0
INJ_MARGIN = 40.0
INJ_JITTER = 2.0
INJ_GAIA_MIN_ARCSEC = 6.0
INJ_DET_SEP_PX = 18.0
INJ_SEED_BASE = 20261216
INJ_SEED_STRIDE = 10007
SHIFT_ARCSEC = 20.0
SHIFT_DIRS = [0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0]
BRIGHT_G_LO, BRIGHT_G_HI = 12.0, 14.0
BIN_EDGES = np.arange(11.0, 18.0, 0.5)
ARCSEC_PER_RAD = 206264.80624709636


def parse_fits_header(path):
    b = open(path, "rb").read()
    H = {}
    found = False
    for i in range(0, len(b) - 79, 80):
        c = b[i:i + 80].decode("latin1")
        k = c[:8].strip()
        raw = c[10:80]
        if k == "END" and raw[:2] == "  ":
            found = True
            break
        if not k or k == "COMMENT":
            continue
        if raw.lstrip().startswith("'"):
            j = raw.find("'", raw.find("'") + 1)
            val = raw[:j + 1].strip()
        else:
            val = raw.split(" / ")[0].strip()
        H[k] = val
    if not found:
        raise ValueError(f"END card not found in {path}")
    return H


class LinearTANWCS:
    """Linear TAN WCS from header CRVAL/CRPIX/CD (drops extrapolated header SIP)."""
    def __init__(self, H):
        self.crval1 = float(H["CRVAL1"])
        self.crval2 = float(H["CRVAL2"])
        self.crpix1 = float(H["CRPIX1"])
        self.crpix2 = float(H["CRPIX2"])
        self.cd = np.array([[float(H["CD1_1"]), float(H["CD1_2"])],
                            [float(H["CD2_1"]), float(H["CD2_2"])]], float)
        self.icd = np.linalg.inv(self.cd)
        self.sd = math.sin(math.radians(self.crval2))
        self.cd0 = math.cos(math.radians(self.crval2))

    def pix2world(self, x, y):
        u = x + 1.0 - self.crpix1
        v = y + 1.0 - self.crpix2
        xi = self.cd[0, 0] * u + self.cd[0, 1] * v
        eta = self.cd[1, 0] * u + self.cd[1, 1] * v
        xr = math.radians(xi)
        er = math.radians(eta)
        ra = self.crval1 + math.degrees(math.atan2(xr, self.cd0 - er * self.sd))
        dec = math.degrees(math.atan2(self.sd + er * self.cd0,
                                      math.hypot(self.cd0 - er * self.sd, xr)))
        return ra % 360.0, dec

    def world2pix(self, ra, dec):
        dr = math.radians(ra - self.crval1)
        decr = math.radians(dec)
        den = self.sd * math.sin(decr) + self.cd0 * math.cos(decr) * math.cos(dr)
        xi = math.degrees(math.cos(decr) * math.sin(dr) / den)
        eta = math.degrees((self.cd0 * math.sin(decr) -
                            self.sd * math.cos(decr) * math.cos(dr)) / den)
        u, v = self.icd @ np.array([xi, eta], float)
        return float(u + self.crpix1 - 1.0), float(v + self.crpix2 - 1.0)


class AffineCropWCS:
    """Solved local tangent-plane affine WCS for a CxC crop (exact closed-form inverse)."""
    def __init__(self, ra0, dec0, x0, y0, cx, cy, info):
        self.ra0 = float(ra0)
        self.dec0 = float(dec0)
        self.x0 = float(x0)
        self.y0 = float(y0)
        self.cx = np.asarray(cx, float)  # xi_arcsec = cx[0] + cx[1]*(x_crop - C/2) + cx[2]*(y_crop - C/2)
        self.cy = np.asarray(cy, float)  # eta_arcsec = cy[0] + cy[1]*(x_crop - C/2) + cy[2]*(y_crop - C/2)
        self.M = np.array([[self.cx[1], self.cx[2]],
                           [self.cy[1], self.cy[2]]], float)
        self.iM = np.linalg.inv(self.M)
        self.sd = math.sin(math.radians(self.dec0))
        self.cd0 = math.cos(math.radians(self.dec0))
        self.info = info

    def pix2world(self, x_full, y_full):
        dx = (x_full - self.x0) - CROP * 0.5
        dy = (y_full - self.y0) - CROP * 0.5
        xi_rad = math.radians((self.cx[0] + self.cx[1] * dx + self.cx[2] * dy) / 3600.0)
        eta_rad = math.radians((self.cy[0] + self.cy[1] * dx + self.cy[2] * dy) / 3600.0)
        ra = self.ra0 + math.degrees(math.atan2(xi_rad, self.cd0 - eta_rad * self.sd))
        dec = math.degrees(math.atan2(self.sd + eta_rad * self.cd0,
                                      math.hypot(self.cd0 - eta_rad * self.sd, xi_rad)))
        return ra % 360.0, dec

    def world2pix(self, ra, dec):
        dr = math.radians(ra - self.ra0)
        decr = math.radians(dec)
        den = self.sd * math.sin(decr) + self.cd0 * math.cos(decr) * math.cos(dr)
        xi_as = math.degrees(math.cos(decr) * math.sin(dr) / den) * 3600.0
        eta_as = math.degrees((self.cd0 * math.sin(decr) -
                               self.sd * math.cos(decr) * math.cos(dr)) / den) * 3600.0
        rhs = np.array([xi_as - self.cx[0], eta_as - self.cy[0]], float)
        dx, dy = self.iM @ rhs
        return float(self.x0 + CROP * 0.5 + dx), float(self.y0 + CROP * 0.5 + dy)


def epoch_from_header(H):
    if "JD" in H:
        jd = float(H["JD"])
        return 2000.0 + (jd - 2451545.0) / 365.25
    d = H.get("DATE-OBS", "1900-01-01").strip("' ")
    y, m, dd = [float(z) for z in d.split("-")]
    return y + (m - 0.5) / 12.0


def load_block(path, rec, H):
    """Read full-width row block as FITS BITPIX=16 signed >i2 * BSCALE + BZERO."""
    bitpix = int(H.get("BITPIX", 16))
    bscale = float(H.get("BSCALE", 1.0))
    bzero = float(H.get("BZERO", 0.0))
    if bitpix != 16:
        raise ValueError(f"Expected BITPIX=16, got {bitpix}")
    nx = int(rec["nx"]); C = int(rec["C"]); x0 = int(rec["x0"])
    raw = np.fromfile(path, dtype=">i2")
    if raw.size != C * nx:
        raise ValueError(f"block size {raw.size} != {C * nx}")
    raw = raw.reshape(C, nx)
    phys = raw[:, x0:x0 + C].astype(np.float32) * bscale + bzero
    return phys


def unit_vectors(ra_deg, dec_deg):
    ra = np.radians(np.asarray(ra_deg, float)); dec = np.radians(np.asarray(dec_deg, float))
    cd = np.cos(dec)
    return np.column_stack((cd * np.cos(ra), cd * np.sin(ra), np.sin(dec)))


def _chord_to_arcsec(d):
    return 2.0 * np.arcsin(np.clip(np.asarray(d, float) * 0.5, 0.0, 1.0)) * ARCSEC_PER_RAD


def unit_sep_arcsec(u, v):
    d = np.linalg.norm(np.asarray(u, float) - np.asarray(v, float), axis=-1)
    return _chord_to_arcsec(d)


class Gaia:
    def __init__(self, csv_path):
        df = pd.read_csv(csv_path)
        self.ra = df["ra"].to_numpy(float)
        self.dec = df["dec"].to_numpy(float)
        self.g = df["phot_g_mean_mag"].to_numpy(float)
        self.pmra = df["pmra"].fillna(0.0).to_numpy(float)
        self.pmdec = df["pmdec"].fillna(0.0).to_numpy(float)
        self.bp_rp = df["bp_rp"].fillna(np.nan).to_numpy(float)
        self.epoch = 2016.0
        self._trees = {}

    def at_epoch(self, epoch):
        key = round(float(epoch), 5)
        if key not in self._trees:
            dt = key - self.epoch
            dra = self.pmra * dt / 3.6e6 / np.maximum(np.cos(np.radians(self.dec)), 1e-3)
            dec2 = self.dec + self.pmdec * dt / 3.6e6
            ra2 = (self.ra + dra) % 360.0
            u = unit_vectors(ra2, dec2)
            self._trees[key] = dict(ra=ra2, dec=dec2, unit=u, tree=cKDTree(u),
                                    g=self.g, epoch=key)
        return self._trees[key]


def background_map(arr):
    C = arr.shape[0]
    nb = C // BKG_BOX_PX
    boxes = arr.reshape(nb, BKG_BOX_PX, nb, BKG_BOX_PX).transpose(0, 2, 1, 3)
    bmed = np.median(boxes, axis=(2, 3))
    bmed = ndimage.median_filter(bmed, size=(BKG_FILTER_BOXES, BKG_FILTER_BOXES),
                                 mode="nearest")
    bg = ndimage.zoom(bmed, float(BKG_BOX_PX), order=1, mode="nearest", grid_mode=True)
    if bg.shape != (C, C):
        bg = bg[:C, :C]
    return bg


def clip_stats(vals):
    vals = np.asarray(vals, float).ravel()
    vals = vals[np.isfinite(vals)]
    for _ in range(NOISE_CLIP_ITERS):
        if vals.size < 8:
            break
        med = np.median(vals)
        sig = float(np.std(vals))
        if not (sig > 0):
            break
        keep = np.abs(vals - med) <= NOISE_CLIP_SIGMA * sig
        nv = vals[keep]
        if nv.size < 8:
            break
        vals = nv
    return float(np.median(vals)), float(np.std(vals)), int(vals.size)


def aperture_kernel(radius=APERTURE_RADIUS_PX):
    n = int(math.ceil(radius))
    y, x = np.mgrid[-n:n + 1, -n:n + 1]
    return ((x * x + y * y) <= radius * radius).astype(np.float32)


def aperture_noise_sigma(conv_ap):
    rng = np.random.default_rng(AP_SEED)
    C = conv_ap.shape[0]
    xs = rng.uniform(20, C - 20, size=RANDOM_AP_N).round().astype(int)
    ys = rng.uniform(20, C - 20, size=RANDOM_AP_N).round().astype(int)
    sums = conv_ap[ys, xs]
    _, sig, _ = clip_stats(sums)
    return max(sig, 1e-6)


def detect_sources(arr):
    """4sigma/10px smoothed detection; returns detections + residual/conv arrays."""
    bg = background_map(arr)
    resid = (arr - bg).astype(np.float32)
    smooth = ndimage.gaussian_filter(resid, SMOOTH_SIGMA_PX, mode="reflect",
                                     truncate=SMOOTH_TRUNCATE).astype(np.float32)
    _, noise_smooth, _ = clip_stats(smooth[::NOISE_STEP_PX, ::NOISE_STEP_PX])
    thresh = DETECT_SIGMA * noise_smooth
    mask = smooth > thresh
    labels, _ = ndimage.label(mask, structure=np.ones((3, 3), dtype=int))
    objs = ndimage.find_objects(labels)
    kern = aperture_kernel()
    conv_ap = ndimage.convolve(resid, kern, mode="reflect").astype(np.float32)
    sigma_ap = aperture_noise_sigma(conv_ap)
    dets = []
    for i, sl in enumerate(objs, 1):
        if sl is None:
            continue
        ys, xs = np.nonzero(labels[sl] == i)
        area = int(ys.size)
        if area < DETECT_MIN_NPIX:
            continue
        ys = ys + sl[0].start
        xs = xs + sl[1].start
        w = np.maximum(smooth[ys, xs], 0.0).astype(float)
        wsum = float(w.sum())
        if wsum <= 0:
            continue
        xc = float((w * xs).sum() / wsum)
        yc = float((w * ys).sum() / wsum)
        flux = float(resid[ys, xs].sum())
        peak = float(resid[ys, xs].max())
        dx = xs - xc; dy = ys - yc
        sxx = float((w * dx * dx).sum() / wsum)
        syy = float((w * dy * dy).sum() / wsum)
        sxy = float((w * dx * dy).sum() / wsum)
        ev = np.linalg.eigvalsh(np.array([[sxx, sxy], [sxy, syy]], float))
        smin = math.sqrt(max(float(ev[0]), 0.0)); smax = math.sqrt(max(float(ev[1]), 0.0))
        fwhm = 2.355 * math.sqrt(max((smax * smax + smin * smin) * 0.5, 1e-9))
        ratio = smin / max(smax, 1e-6)
        dets.append(dict(x=xc, y=yc, flux=flux, peak=peak, fwhm=fwhm, ratio=ratio,
                         area=area, npix=area, smax=smax, smin=smin))
    return dict(dets=dets, resid=resid, smooth=smooth, conv_ap=conv_ap,
                sigma_ap=sigma_ap, noise_smooth=noise_smooth, bg=bg)


def solve_crop_wcs(dets, H, gaia_at_epoch, x0, y0):
    """Per-crop Gaia DR3 affine astrometric solve starting from linear header TAN."""
    w0 = LinearTANWCS(H)
    ra0, dec0 = w0.pix2world(x0 + CROP * 0.5, y0 + CROP * 0.5)
    sd0 = math.sin(math.radians(dec0)); cd0 = math.cos(math.radians(dec0))

    def sky2tp(ra, dec):
        dr = np.radians(np.asarray(ra, float) - ra0)
        decr = np.radians(np.asarray(dec, float))
        den = sd0 * np.sin(decr) + cd0 * np.cos(decr) * np.cos(dr)
        xi = np.degrees(np.cos(decr) * np.sin(dr) / den) * 3600.0
        eta = np.degrees((cd0 * np.sin(decr) - sd0 * np.cos(decr) * np.cos(dr)) / den) * 3600.0
        return xi, eta

    n = len(dets)
    if n < 6:
        raise RuntimeError(f"Too few detections ({n}) to solve WCS")
    dra = np.empty(n); ddec = np.empty(n)
    for i, d in enumerate(dets):
        dra[i], ddec[i] = w0.pix2world(x0 + d["x"], y0 + d["y"])
    dxi, deta = sky2tp(dra, ddec)
    Dtp = np.column_stack((dxi, deta))

    gxi, geta = sky2tp(gaia_at_epoch["ra"], gaia_at_epoch["dec"])
    near = (np.abs(gxi) < 1200.0) & (np.abs(geta) < 1200.0) & (gaia_at_epoch["g"] < 18.0)
    Gtp = np.column_stack((gxi[near], geta[near]))
    Gg = gaia_at_epoch["g"][near]
    Gbright = Gtp[Gg < 16.0]
    if len(Gbright) < 10:
        Gbright = Gtp

    fl = np.array([d["flux"] for d in dets], float)
    top = np.argsort(-fl)[:min(180, n)]
    Dt = Dtp[top]

    best = (0, 0.0, 0.0, 0.0)
    for rot in (-0.5, 0.0, 0.5):
        c = math.cos(math.radians(rot)); s = math.sin(math.radians(rot))
        Dr = Dt @ np.array([[c, s], [-s, c]])
        off = (Gbright[None, :, :] - Dr[:, None, :]).reshape(-1, 2)
        m = (np.abs(off[:, 0]) < 250.0) & (np.abs(off[:, 1]) < 250.0)
        if not np.any(m):
            continue
        hist, xe, ye = np.histogram2d(off[m, 0], off[m, 1], bins=100, range=[[-250.0, 250.0], [-250.0, 250.0]])
        k = np.unravel_index(hist.argmax(), hist.shape)
        if int(hist[k]) > best[0]:
            best = (int(hist[k]), float(0.5 * (xe[k[0]] + xe[k[0] + 1])),
                    float(0.5 * (ye[k[1]] + ye[k[1] + 1])), float(rot))

    pk, sx, sy, rot = best
    c = math.cos(math.radians(rot)); s = math.sin(math.radians(rot))
    Dcur = Dtp @ np.array([[c, s], [-s, c]]) + np.array([sx, sy])

    px = np.array([d["x"] - CROP * 0.5 for d in dets], float)
    py = np.array([d["y"] - CROP * 0.5 for d in dets], float)
    X = np.column_stack((np.ones(n), px, py))
    tg = cKDTree(Gtp)

    cx = None; cy = None
    for rad in (15.0, 8.0, 4.0, 2.5, 2.0):
        qd, qi = tg.query(Dcur)
        m = qd < rad
        if m.sum() < 6:
            break
        cx = np.linalg.lstsq(X[m], Gtp[qi[m], 0], rcond=None)[0]
        cy = np.linalg.lstsq(X[m], Gtp[qi[m], 1], rcond=None)[0]
        Dcur = np.column_stack((X @ cx, X @ cy))

    if cx is None or cy is None:
        raise RuntimeError("Crop affine WCS solve failed to converge")

    qd, _ = tg.query(Dcur)
    m2 = qd < 2.0
    info = dict(
        ra0=float(ra0), dec0=float(dec0),
        init_peak=int(pk), init_shift_arcsec=[float(sx), float(sy)], init_rot_deg=float(rot),
        n_match_2as=int(m2.sum()), n_match_1as=int((qd < 1.0).sum()),
        med_resid_arcsec=float(np.median(qd[m2])) if np.any(m2) else None,
        cx=[float(v) for v in cx], cy=[float(v) for v in cy],
    )
    return AffineCropWCS(ra0, dec0, x0, y0, cx, cy, info)


def star_calibration(measure, wcs, gaia_at_epoch, x0, y0):
    """Calibrate flux-dependent FWHM law and 2-param photographic saturation curve ap(G)."""
    dets = measure["dets"]; conv_ap = measure["conv_ap"]
    n = len(dets)
    if n == 0:
        raise RuntimeError("no detections")
    xy = np.array([[d["x"], d["y"]] for d in dets], float)
    det_tree = cKDTree(xy)
    det_neighbor = det_tree.query(xy, k=2)[0][:, 1] if n >= 2 else np.full(n, np.inf)
    ra = np.empty(n); dec = np.empty(n)
    for i, d in enumerate(dets):
        ra[i], dec[i] = wcs.pix2world(x0 + d["x"], y0 + d["y"])
    detu = unit_vectors(ra, dec)
    kq = 2 if len(gaia_at_epoch["ra"]) >= 2 else 1
    gd, gi = gaia_at_epoch["tree"].query(detu, k=kq)
    if kq == 1:
        gd = gd[:, None]; gi = gi[:, None]
    match_sep = _chord_to_arcsec(gd[:, 0])
    gaia2_sep = _chord_to_arcsec(gd[:, 1]) if kq == 2 else np.full(n, np.inf)
    gidx = gi[:, 0]
    G = gaia_at_epoch["g"][gidx]
    margin = (xy[:, 0] >= 20) & (xy[:, 0] <= CROP - 20) & (xy[:, 1] >= 20) & (xy[:, 1] <= CROP - 20)
    flux = np.array([d["flux"] for d in dets], float)
    fwhm = np.array([d["fwhm"] for d in dets], float)
    ratio = np.array([d["ratio"] for d in dets], float)
    ap_sum = np.empty(n)
    for i, d in enumerate(dets):
        xi = int(np.clip(round(d["x"]), 0, CROP - 1)); yi = int(np.clip(round(d["y"]), 0, CROP - 1))
        ap_sum[i] = conv_ap[yi, xi]

    base = (match_sep <= GAIA_MATCH_ARCSEC) & margin & (ap_sum > 0) & (flux > 0) & (ratio >= 0.4) & \
           (G >= STAR_G_LO) & (G <= STAR_G_HI)
    iso = (det_neighbor > ISOLATION_DET_PX) & (gaia2_sep > ISOLATION_GAIA_ARCSEC)
    mask = base & iso
    ref_source = "isolated_gaia_matched_11_17.5"
    if mask.sum() < 10:
        mask = base
        ref_source = "gaia_matched_fallback_nonisolation"

    # 1. Flux-dependent FWHM relation: log10(fwhm) = a * log10(flux) + b
    if mask.sum() >= 6:
        lf = np.log10(flux[mask]); lw = np.log10(np.maximum(fwhm[mask], 0.5))
        keep = np.ones(lf.size, bool)
        for _ in range(3):
            if keep.sum() < 6:
                break
            p = np.polyfit(lf[keep], lw[keep], 1)
            r = lw[keep] - np.polyval(p, lf[keep])
            rm = np.median(r); sc = 1.4826 * np.median(np.abs(r - rm))
            if sc <= 0:
                break
            ki = np.where(keep)[0]
            keep[ki] = np.abs(r - rm) <= 3.0 * sc
        p = np.polyfit(lf[keep], lw[keep], 1)
        fwhm_slope, fwhm_intercept = float(p[0]), float(p[1])
        fwhm_scatter_dex = float(np.std(lw[keep] - np.polyval(p, lf[keep])))
        n_morph = int(keep.sum())
    else:
        fwhm_slope, fwhm_intercept = 0.0, math.log10(5.0)
        fwhm_scatter_dex = float("nan")
        n_morph = int(mask.sum())
        ref_source = "hardcoded_fallback"

    # 2. 2-parameter physical photographic saturation curve:
    #    log10(ap_sum) = logA - log10(1 + 10^(0.4 * (G - G0)))
    if mask.sum() >= 6:
        gv = G[mask]; lav = np.log10(ap_sum[mask])

        def loss(th):
            logA, G0 = th
            pred = logA - np.log10(1.0 + 10.0 ** np.clip(0.4 * (gv - G0), -20.0, 20.0))
            return float(np.mean(np.abs(lav - pred)))

        res = minimize(loss, [6.35, 14.0], method="Nelder-Mead",
                       options=dict(xatol=1e-5, fatol=1e-5, maxiter=2000))
        sat_logA, sat_G0 = float(res.x[0]), float(res.x[1])
        pred = sat_logA - np.log10(1.0 + 10.0 ** np.clip(0.4 * (gv - sat_G0), -20.0, 20.0))
        sat_mad = float(np.median(np.abs(lav - pred)))
        sat_source = "empirical_2param_saturation_l1"
        sat_n = int(mask.sum())
    else:
        sat_logA, sat_G0, sat_mad, sat_n = 6.35, 14.0, float("nan"), int(mask.sum())
        sat_source = "hardcoded_fallback"

    return dict(
        fwhm_slope=fwhm_slope, fwhm_intercept=fwhm_intercept,
        fwhm_scatter_dex=fwhm_scatter_dex, n_morph=n_morph, morph_source=ref_source,
        sat_logA=sat_logA, sat_G0=sat_G0, sat_mad_dex=sat_mad, sat_n=sat_n, sat_source=sat_source,
        match_2as_n=int((match_sep <= GAIA_MATCH_ARCSEC).sum()),
        wcs_solve=wcs.info if hasattr(wcs, "info") else None,
    )


def expected_ap_flux(star_info, G):
    g = np.asarray(G, float)
    logA = star_info["sat_logA"]; G0 = star_info["sat_G0"]
    log_ap = logA - np.log10(1.0 + 10.0 ** np.clip(0.4 * (g - G0), -20.0, 20.0))
    return 10.0 ** log_ap


def expected_fwhm(star_info, flux):
    fl = np.maximum(np.asarray(flux, float), 1.0)
    return 10.0 ** (star_info["fwhm_slope"] * np.log10(fl) + star_info["fwhm_intercept"])


def build_psf_bank(measure, wcs, gaia_at_epoch, star_info, x0, y0):
    """Build 3 magnitude-binned empirical tapered donor-star PSF templates (33x33)."""
    dets = measure["dets"]; resid = measure["resid"]
    n = len(dets)
    xy = np.array([[d["x"], d["y"]] for d in dets], float)
    det_tree = cKDTree(xy)
    det_neighbor = det_tree.query(xy, k=2)[0][:, 1] if n >= 2 else np.full(n, np.inf)
    ra = np.empty(n); dec = np.empty(n)
    for i, d in enumerate(dets):
        ra[i], dec[i] = wcs.pix2world(x0 + d["x"], y0 + d["y"])
    detu = unit_vectors(ra, dec)
    kq = 2 if len(gaia_at_epoch["ra"]) >= 2 else 1
    gd, gi = gaia_at_epoch["tree"].query(detu, k=kq)
    if kq == 1:
        gd = gd[:, None]; gi = gi[:, None]
    match_sep = _chord_to_arcsec(gd[:, 0])
    gaia2_sep = _chord_to_arcsec(gd[:, 1]) if kq == 2 else np.full(n, np.inf)
    G = gaia_at_epoch["g"][gi[:, 0]]
    fwhm = np.array([d["fwhm"] for d in dets], float)
    flux = np.array([d["flux"] for d in dets], float)
    ratio = np.array([d["ratio"] for d in dets], float)
    fexp = expected_fwhm(star_info, flux)

    H = PSF_HALF_PX
    yy, xx = np.mgrid[-H:H + 1, -H:H + 1]
    rr = np.hypot(xx, yy)
    disk = (rr <= APERTURE_RADIUS_PX)
    bg_ring = (rr >= PSF_BG_INNER_PX)
    taper = np.ones_like(rr, dtype=np.float32)
    mid_r = (rr > PSF_TAPER_INNER_PX) & (rr < float(H))
    taper[mid_r] = 0.5 * (1.0 + np.cos(math.pi * (rr[mid_r] - PSF_TAPER_INNER_PX) /
                                       (float(H) - PSF_TAPER_INNER_PX)))
    taper[rr >= float(H)] = 0.0

    cand_base = (match_sep <= GAIA_MATCH_ARCSEC) & (det_neighbor > ISOLATION_DET_PX) & \
                (gaia2_sep > ISOLATION_GAIA_ARCSEC) & (ratio >= 0.4) & (flux > 0) & \
                (fwhm / fexp >= 0.65) & (fwhm / fexp <= 1.45)

    bank = {}
    info = {}
    for bname, glo, ghi in PSF_BINS:
        m = cand_base & (G >= glo) & (G < ghi if bname != "faint" else G <= ghi)
        ids = np.where(m)[0]
        if ids.size > PSF_MAX_PER_BIN:
            midg = 0.5 * (glo + ghi)
            order = np.argsort(np.abs(G[ids] - midg) * 10.0 + xy[ids, 0] * 1e-3)
            ids = ids[order[:PSF_MAX_PER_BIN]]
        stamps = []
        for i in ids:
            cx = int(round(xy[i, 0])); cy = int(round(xy[i, 1]))
            if cx - H < 0 or cx + H >= CROP or cy - H < 0 or cy + H >= CROP:
                continue
            st = resid[cy - H:cy + H + 1, cx - H:cx + H + 1].astype(np.float32).copy()
            ped = float(np.median(st[bg_ring]))
            st = (st - ped) * taper
            dsum = float(st[disk].sum())
            if not np.isfinite(dsum) or dsum <= 1e-3:
                continue
            stamps.append(st / dsum)
        if len(stamps) >= 3:
            tmpl = np.median(np.stack(stamps), axis=0).astype(np.float32)
            tsum = float(tmpl[disk].sum())
            if abs(tsum) > 1e-6:
                tmpl /= tsum
            bank[bname] = tmpl
            info[bname] = dict(psf_n=len(stamps), psf_source="empirical_donor_median",
                               psf_sum_before_norm=tsum)
        else:
            bank[bname] = None
            info[bname] = dict(psf_n=len(stamps), psf_source="needs_neighbor_or_fallback")

    # Fill any empty bin from nearest populated empirical bin; fallback Gaussian ONLY if none populated
    populated = [b for b, _, _ in PSF_BINS if bank[b] is not None]
    any_analytic_fallback = False
    if populated:
        order_names = [b for b, _, _ in PSF_BINS]
        for idx, bname in enumerate(order_names):
            if bank[bname] is None:
                nearest = min(populated, key=lambda p: abs(order_names.index(p) - idx))
                bank[bname] = bank[nearest].copy()
                info[bname]["psf_source"] = f"empirical_neighbor_bin:{nearest}"
    else:
        any_analytic_fallback = True
        gauss = np.exp(-(rr * rr) / (2.0 * 2.0 ** 2)).astype(np.float32) * taper
        gauss /= float(gauss[disk].sum())
        for bname, _, _ in PSF_BINS:
            bank[bname] = gauss.copy()
            info[bname] = dict(psf_n=0, psf_source="gaussian_fallback_sigma2.0px")

    psf_info = dict(bins=info, any_analytic_fallback=any_analytic_fallback,
                    total_donors=int(sum(v["psf_n"] for v in info.values())))
    return bank, psf_info


def psf_bin_for_G(G):
    if G < 13.5:
        return "bright"
    if G < 15.0:
        return "mid"
    return "faint"


def morphology_ok(dets, star_info):
    ok = np.zeros(len(dets), bool)
    for i, d in enumerate(dets):
        fexp = float(expected_fwhm(star_info, d["flux"]))
        r = d["fwhm"] / max(fexp, 1e-6)
        ok[i] = (MORPH_FWHM_LO_FACTOR <= r <= MORPH_FWHM_HI_FACTOR) and (d["ratio"] >= MORPH_AXIS_RATIO_MIN)
    return ok


def analyze_plate(arr, H, gaia, x0, y0, wcs=None, star_info=None, need_cal=True, need_psf=False):
    """Full detection, Gaia affine WCS solve, star calibration, and selection on one plate crop."""
    meas = detect_sources(arr)
    dets = meas["dets"]; n = len(dets)
    plate_epoch = epoch_from_header(H)
    ga = gaia.at_epoch(plate_epoch)
    if wcs is None:
        wcs = solve_crop_wcs(dets, H, ga, x0, y0)
    if star_info is None:
        if need_cal:
            star_info = star_calibration(meas, wcs, ga, x0, y0)
        else:
            raise ValueError("star_info required when need_cal False")
    xy = np.array([[d["x"], d["y"]] for d in dets], float) if n else np.zeros((0, 2))
    margin_ok = (xy[:, 0] >= MARGIN_PX) & (xy[:, 0] <= CROP - MARGIN_PX) & \
                (xy[:, 1] >= MARGIN_PX) & (xy[:, 1] <= CROP - MARGIN_PX) if n else np.zeros(0, bool)
    ra = np.empty(n); dec = np.empty(n)
    for i, d in enumerate(dets):
        ra[i], dec[i] = wcs.pix2world(x0 + d["x"], y0 + d["y"])
    detu = unit_vectors(ra, dec) if n else np.zeros((0, 3))
    if n:
        gd, _ = ga["tree"].query(detu, k=1)
        veto_sep = _chord_to_arcsec(gd)
        veto_ok = veto_sep > GAIA_VETO_ARCSEC
    else:
        veto_ok = np.zeros(0, bool)
    conv_ap = meas["conv_ap"]; sigma_ap = meas["sigma_ap"]
    z_own = np.empty(n); ap_sum = np.empty(n)
    for i, d in enumerate(dets):
        xi = int(np.clip(round(d["x"]), 0, CROP - 1)); yi = int(np.clip(round(d["y"]), 0, CROP - 1))
        ap_sum[i] = conv_ap[yi, xi]
        z_own[i] = ap_sum[i] / sigma_ap
    morph_ok = morphology_ok(dets, star_info)
    select_ok = margin_ok & (z_own >= AP_Z_THRESH) & morph_ok & veto_ok
    sel = []
    for i in np.where(select_ok)[0]:
        d = dets[i]
        sel.append(dict(x=d["x"], y=d["y"], ra=float(ra[i]), dec=float(dec[i]),
                        unit=detu[i].copy(), z_own=float(z_own[i]), fwhm=d["fwhm"],
                        ratio=d["ratio"], ap_sum=float(ap_sum[i]), peak=d["peak"],
                        flux=d["flux"]))
    out = dict(meas=meas, star_info=star_info, epoch=plate_epoch, all_ra=ra, all_dec=dec,
               all_unit=detu, z_own=z_own, morph_ok=morph_ok, veto_ok=veto_ok,
               accepted=sel, accepted_idx=np.where(select_ok)[0], n_det=n,
               n_accepted=len(sel), sigma_ap=sigma_ap, noise_smooth=meas["noise_smooth"],
               gaia=ga, wcs=wcs, x0=x0, y0=y0)
    if need_psf:
        psf_bank, psf_info = build_psf_bank(meas, wcs, ga, star_info, x0, y0)
        out.update(psf_bank=psf_bank, psf_info=psf_info)
    return out


def match_pairs(anA, anB):
    """Mutual nearest accepted twin pairs within 3arcsec + four forced aperture >=7 sigma."""
    A = anA["accepted"]; B = anB["accepted"]
    if not A or not B:
        return []
    uA = np.stack([a["unit"] for a in A]); uB = np.stack([b["unit"] for b in B])
    tB = cKDTree(uB); tA = cKDTree(uA)
    dB, jB = tB.query(uA)
    dA, iA = tA.query(uB)
    pairs = []
    for i in range(len(A)):
        j = int(jB[i])
        if _chord_to_arcsec(dB[i]) > PAIR_RADIUS_ARCSEC:
            continue
        if int(iA[j]) != i:
            continue
        a = A[i]; b = B[j]
        bx, by = anB["wcs"].world2pix(a["ra"], a["dec"])
        bx -= anB["x0"]; by -= anB["y0"]
        ax, ay = anA["wcs"].world2pix(b["ra"], b["dec"])
        ax -= anA["x0"]; ay -= anA["y0"]
        if not (0 <= bx < CROP and 0 <= by < CROP and 0 <= ax < CROP and 0 <= ay < CROP):
            continue
        z_forced_B = float(anB["meas"]["conv_ap"][int(round(by)), int(round(bx))] / anB["sigma_ap"])
        z_forced_A = float(anA["meas"]["conv_ap"][int(round(ay)), int(round(ax))] / anA["sigma_ap"])
        if z_forced_B < AP_Z_THRESH or z_forced_A < AP_Z_THRESH:
            continue
        sep = float(unit_sep_arcsec(a["unit"], b["unit"]))
        pairs.append(dict(ia=i, ib=j, range_arcsec=sep,
                          xA=a["x"], yA=a["y"], xB=b["x"], yB=b["y"],
                          raA=a["ra"], decA=a["dec"], raB=b["ra"], decB=b["dec"],
                          unitA=a["unit"].copy(), unitB=b["unit"].copy(),
                          z_own_A=a["z_own"], z_own_B=b["z_own"],
                          z_forced_A=z_forced_A, z_forced_B=z_forced_B,
                          fwhm_A=a["fwhm"], fwhm_B=b["fwhm"],
                          ratio_A=a["ratio"], ratio_B=b["ratio"]))
    return pairs


def shifted_units(a, shift_arcsec, phi_deg):
    ra = np.array([x["ra"] for x in a], float); dec = np.array([x["dec"] for x in a], float)
    phi = math.radians(phi_deg)
    step = shift_arcsec / 3600.0
    dra = step * math.cos(phi) / np.maximum(np.cos(np.radians(dec)), 1e-6)
    ddec = step * math.sin(phi)
    return unit_vectors((ra + dra) % 360.0, dec + ddec)


def chance_fp_counts(acceptedA, acceptedB):
    """8-direction 20arcsec shift of A accepted sky positions; mutual 3arcsec matches to B accepted."""
    if not acceptedA or not acceptedB:
        return dict(mean=0.0, counts=[0] * len(SHIFT_DIRS), dirs=SHIFT_DIRS[:], shift_arcsec=SHIFT_ARCSEC)
    uB = np.stack([b["unit"] for b in acceptedB]); tB = cKDTree(uB)
    counts = []
    for phi in SHIFT_DIRS:
        su = shifted_units(acceptedA, SHIFT_ARCSEC, phi)
        tS = cKDTree(su)
        dB, jB = tB.query(su)
        dS, iS = tS.query(uB)
        c = 0
        for i in range(su.shape[0]):
            j = int(jB[i])
            if _chord_to_arcsec(dB[i]) <= PAIR_RADIUS_ARCSEC and int(iS[j]) == i:
                c += 1
        counts.append(c)
    return dict(mean=float(np.mean(counts)), counts=[int(c) for c in counts],
                dirs=SHIFT_DIRS[:], shift_arcsec=SHIFT_ARCSEC)


def make_injection_manifests(anA, anB, pair_names=None):
    """Deterministic grid injection positions on common sky; G uniform 11..17.5."""
    pair_key = pair_names[0] if pair_names else "pair"
    idx = pair_names[1] if pair_names and len(pair_names) > 1 else 0
    rng = np.random.default_rng(INJ_SEED_BASE + idx * INJ_SEED_STRIDE)
    coords = np.arange(INJ_MARGIN, CROP - INJ_MARGIN + 0.1, INJ_GRID_STEP)
    gx, gy = np.meshgrid(coords, coords, indexing="xy")
    ax = gx.ravel() + rng.uniform(-INJ_JITTER, INJ_JITTER, size=gx.size)
    ay = gy.ravel() + rng.uniform(-INJ_JITTER, INJ_JITTER, size=gy.size)
    wcsA, wcsB = anA["wcs"], anB["wcs"]
    x0A, y0A, x0B, y0B = anA["x0"], anA["y0"], anB["x0"], anB["y0"]
    ra = np.empty(ax.size); dec = np.empty(ax.size)
    bx = np.empty(ax.size); by = np.empty(ay.size)
    for k in range(ax.size):
        ra[k], dec[k] = wcsA.pix2world(x0A + ax[k], y0A + ay[k])
        xpf, ypf = wcsB.world2pix(ra[k], dec[k])
        bx[k] = xpf - x0B; by[k] = ypf - y0B
    inB = ((bx >= INJ_MARGIN - 2) & (bx <= CROP - INJ_MARGIN + 2) &
           (by >= INJ_MARGIN - 2) & (by <= CROP - INJ_MARGIN + 2))
    gaA = anA["gaia"]; gaB = anB["gaia"]
    sky_units = unit_vectors(ra, dec)
    gaia_min = np.full(ax.size, np.inf)
    for ga in (gaA, gaB):
        qd, _ = ga["tree"].query(sky_units)
        sep = _chord_to_arcsec(qd)
        gaia_min = np.minimum(gaia_min, sep)
    gaia_ok = gaia_min >= INJ_GAIA_MIN_ARCSEC
    nearest_det = np.full(ax.size, np.inf)
    for an, px, py in ((anA, ax, ay), (anB, bx, by)):
        dets = an["meas"]["dets"]
        if dets:
            t = cKDTree(np.array([[d["x"], d["y"]] for d in dets], float))
            dd, _ = t.query(np.column_stack((px, py)))
            nearest_det = np.minimum(nearest_det, dd)
    valid = inB & gaia_ok & (nearest_det > INJ_DET_SEP_PX)
    valid_idx = np.where(valid)[0]
    if valid_idx.size > INJ_N:
        pick = rng.permutation(valid_idx.size)[:INJ_N]
        sel_idx = valid_idx[pick]
    else:
        sel_idx = valid_idx.copy()
    G = rng.uniform(INJ_G_LO, INJ_G_HI, size=sel_idx.size)
    fluxA = expected_ap_flux(anA["star_info"], G)
    fluxB = expected_ap_flux(anB["star_info"], G)
    recs = []
    for n, k in enumerate(sel_idx):
        cxA = float(ax[k]); cyA = float(ay[k]); cxB = float(bx[k]); cyB = float(by[k])
        recs.append(dict(pair=pair_key, inj_index=int(n), ra=float(ra[k]), dec=float(dec[k]),
                         G=float(G[n]), psf_bin=psf_bin_for_G(float(G[n])),
                         xA_full=float(x0A + cxA), yA_full=float(y0A + cyA),
                         xB_full=float(x0B + cxB), yB_full=float(y0B + cyB),
                         xA_crop=cxA, yA_crop=cyA, xB_crop=cxB, yB_crop=cyB,
                         xA_r=int(round(cxA)), yA_r=int(round(cyA)),
                         xB_r=int(round(cxB)), yB_r=int(round(cyB)),
                         target_flux_A=float(fluxA[n]), target_flux_B=float(fluxB[n]),
                         sky_gaia_min_arcsec=float(gaia_min[k]),
                         nearest_det_px=float(nearest_det[k])))
    meta = dict(pair=pair_key, seed_base=INJ_SEED_BASE, seed=INJ_SEED_BASE + idx * INJ_SEED_STRIDE,
                n_target=INJ_N, n_valid_candidates=int(valid_idx.size), n_injected=len(recs),
                G_lo=INJ_G_LO, G_hi=INJ_G_HI, grid_step=INJ_GRID_STEP, margin=INJ_MARGIN,
                jitter=INJ_JITTER, gaia_min_arcsec=INJ_GAIA_MIN_ARCSEC, det_sep_px=INJ_DET_SEP_PX,
                fluxes_nonpositive=int(np.sum((fluxA <= 0) | (fluxB <= 0))),
                G_min=float(G.min()) if G.size else None, G_max=float(G.max()) if G.size else None)
    return recs, meta


def add_injections(arr, recs, psf_bank, plate="A"):
    """Add magnitude-binned empirical donor PSF at rounded positions, saturate at 65535."""
    img = arr.copy()
    H = PSF_HALF_PX
    key_x = f"x{plate}_r"; key_y = f"y{plate}_r"; key_f = f"target_flux_{plate}"
    for r in recs:
        cx, cy, amp = r[key_x], r[key_y], r[key_f]
        if amp <= 0:
            continue
        if cy - H < 0 or cy + H >= CROP or cx - H < 0 or cx + H >= CROP:
            continue
        bname = r.get("psf_bin", psf_bin_for_G(r["G"]))
        tmpl = psf_bank[bname]
        img[cy - H:cy + H + 1, cx - H:cx + H + 1] += float(amp) * tmpl
    np.minimum(img, 65535.0, out=img)
    return img


def recovery_labels(injs, anA_mod, anB_mod, pairs):
    """For each injection: raw detection both, accepted both, final matched pair within 3arcsec."""
    raw_units_A = anA_mod["all_unit"] if anA_mod["n_det"] else np.zeros((0, 3))
    raw_units_B = anB_mod["all_unit"] if anB_mod["n_det"] else np.zeros((0, 3))
    tRA = cKDTree(raw_units_A) if len(raw_units_A) else None
    tRB = cKDTree(raw_units_B) if len(raw_units_B) else None
    pairUA = np.stack([p["unitA"] for p in pairs]) if pairs else np.zeros((0, 3))
    pairUB = np.stack([p["unitB"] for p in pairs]) if pairs else np.zeros((0, 3))
    tPA = cKDTree(pairUA) if len(pairUA) else None
    tPB = cKDTree(pairUB) if len(pairUB) else None
    accUA = np.stack([a["unit"] for a in anA_mod["accepted"]]) if anA_mod["accepted"] else np.zeros((0, 3))
    accUB = np.stack([b["unit"] for b in anB_mod["accepted"]]) if anB_mod["accepted"] else np.zeros((0, 3))
    tAA = cKDTree(accUA) if len(accUA) else None
    tAB = cKDTree(accUB) if len(accUB) else None
    out = []
    for r in injs:
        iu = unit_vectors([r["ra"]], [r["dec"]])[0]
        detA = bool(tRA is not None and _chord_to_arcsec(tRA.query(iu)[0]) <= PAIR_RADIUS_ARCSEC)
        detB = bool(tRB is not None and _chord_to_arcsec(tRB.query(iu)[0]) <= PAIR_RADIUS_ARCSEC)
        selA = bool(tAA is not None and _chord_to_arcsec(tAA.query(iu)[0]) <= PAIR_RADIUS_ARCSEC)
        selB = bool(tAB is not None and _chord_to_arcsec(tAB.query(iu)[0]) <= PAIR_RADIUS_ARCSEC)
        rec = False
        if tPA is not None and tPB is not None and pairs:
            qdA, ia = tPA.query(iu)
            qdB, ib = tPB.query(iu)
            if _chord_to_arcsec(qdA) <= PAIR_RADIUS_ARCSEC and _chord_to_arcsec(qdB) <= PAIR_RADIUS_ARCSEC and ia == ib:
                rec = True
        out.append(dict(inj_index=r["inj_index"], G=r["G"],
                        det_both=bool(detA and detB), sel_both=bool(selA and selB),
                        recovered=bool(rec)))
    return out
