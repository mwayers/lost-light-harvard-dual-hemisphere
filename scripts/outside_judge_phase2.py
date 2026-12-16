#!/usr/bin/env python3
"""Independent outside-judge for Phase 2 v2. Standalone reimplementation (zero
import of lib_p2) reading raw block/header/Gaia files and the frozen injection
truth manifests to recompute: raw SHA-256 evidence checks, bright 12<=G<=14
recovery, full 13-bin sensitivity curve, 8-direction shifted chance FP,
held-out candidate/null counts, and agreement with primary reports."""
import argparse, hashlib, json, math, os, time, gc
import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.optimize import minimize
from scipy.spatial import cKDTree

C = 1536
SIG_DET = 4.0; MIN_NPIX = 10; SM_SIG = 1.5; SM_TRUNC = 3.0
BKG_BOX = 128; BKG_FILT = 3; NCLIP_SIG = 3.0; NCLIP_IT = 5; NSTEP = 4
AP_R = 4.0; AP_Z = 7.0; N_RAND = 4000; RAND_SEED = 1; MARGIN = 16
PAIR_AS = 3.0; GM_AS = 2.0; GV_AS = 5.0
ST_G0 = 11.0; ST_G1 = 17.5; ISO_DET = 18.0; ISO_GAIA = 10.0
MORPH_LO = 0.5; MORPH_HI = 1.8; MORPH_RAT = 0.25
PSF_H = 16; PSF_TAPER_IN = 12.0; PSF_BG_IN = 13.0; PSF_MAX = 40
PSF_BINS = [("bright", 11.0, 13.5), ("mid", 13.5, 15.0), ("faint", 15.0, 17.5)]
SHIFT_AS = 20.0; SHIFT_DIRS = [0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0]
BRIGHT0 = 12.0; BRIGHT1 = 14.0
ARAD = 206264.80624709636


def hdr_read(path):
    raw = open(path, "rb").read(); out = {}; ok = False
    for i in range(0, len(raw) - 79, 80):
        s = raw[i:i + 80].decode("latin1"); key = s[:8].strip(); body = s[10:80]
        if key == "END" and body[:2] == "  ":
            ok = True; break
        if not key or key == "COMMENT":
            continue
        b = body.strip()
        if b.startswith("'"):
            j = b.find("'", 1); val = b[:j + 1]
        else:
            val = b.split(" / ")[0].strip()
        out[key] = val
    assert ok, f"END missing in {path}"
    return out


class LinTan:
    def __init__(self, h):
        self.ra0 = float(h["CRVAL1"]); self.dec0 = float(h["CRVAL2"])
        self.x0 = float(h["CRPIX1"]); self.y0 = float(h["CRPIX2"])
        self.cd = np.array([[float(h["CD1_1"]), float(h["CD1_2"])],
                            [float(h["CD2_1"]), float(h["CD2_2"])]], float)
        self.sind = math.sin(math.radians(self.dec0)); self.cosd = math.cos(math.radians(self.dec0))

    def p2w(self, x, y):
        u = x + 1.0 - self.x0; v = y + 1.0 - self.y0
        xi = math.radians(self.cd[0, 0] * u + self.cd[0, 1] * v)
        eta = math.radians(self.cd[1, 0] * u + self.cd[1, 1] * v)
        ra = self.ra0 + math.degrees(math.atan2(xi, self.cosd - eta * self.sind))
        dec = math.degrees(math.atan2(self.sind + eta * self.cosd,
                                      math.hypot(self.cosd - eta * self.sind, xi)))
        return ra % 360.0, dec


class CropAffine:
    def __init__(self, ra0, dec0, x0, y0, cx, cy, info):
        self.ra0 = ra0; self.dec0 = dec0; self.x0 = x0; self.y0 = y0
        self.cx = np.asarray(cx, float); self.cy = np.asarray(cy, float)
        self.invM = np.linalg.inv(np.array([[self.cx[1], self.cx[2]], [self.cy[1], self.cy[2]]], float))
        self.sd = math.sin(math.radians(dec0)); self.cd = math.cos(math.radians(dec0))
        self.info = info

    def p2w(self, xf, yf):
        dx = (xf - self.x0) - C * 0.5; dy = (yf - self.y0) - C * 0.5
        xi = math.radians((self.cx[0] + self.cx[1] * dx + self.cx[2] * dy) / 3600.0)
        eta = math.radians((self.cy[0] + self.cy[1] * dx + self.cy[2] * dy) / 3600.0)
        ra = self.ra0 + math.degrees(math.atan2(xi, self.cd - eta * self.sd))
        dec = math.degrees(math.atan2(self.sd + eta * self.cd, math.hypot(self.cd - eta * self.sd, xi)))
        return ra % 360.0, dec

    def w2p(self, ra, dec):
        dr = math.radians(ra - self.ra0); dd = math.radians(dec)
        den = self.sd * math.sin(dd) + self.cd * math.cos(dd) * math.cos(dr)
        xi = math.degrees(math.cos(dd) * math.sin(dr) / den) * 3600.0
        eta = math.degrees((self.cd * math.sin(dd) - self.sd * math.cos(dd) * math.cos(dr)) / den) * 3600.0
        dx, dy = self.invM @ np.array([xi - self.cx[0], eta - self.cy[0]], float)
        return float(self.x0 + C * 0.5 + dx), float(self.y0 + C * 0.5 + dy)


def units(ra, dec):
    a = np.radians(np.asarray(ra, float)); d = np.radians(np.asarray(dec, float))
    return np.column_stack((np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)))


def chord2as(d):
    return 2.0 * np.arcsin(np.clip(np.asarray(d, float) * 0.5, 0.0, 1.0)) * ARAD


def loadgaia(path, ep):
    df = pd.read_csv(path)
    dt = ep - 2016.0
    ra = df["ra"].to_numpy(float); dec = df["dec"].to_numpy(float)
    pmra = df["pmra"].fillna(0.0).to_numpy(float); pmdec = df["pmdec"].fillna(0.0).to_numpy(float)
    ra2 = (ra + pmra * dt / 3.6e6 / np.maximum(np.cos(np.radians(dec)), 1e-3)) % 360.0
    dec2 = dec + pmdec * dt / 3.6e6
    u = units(ra2, dec2)
    return dict(ra=ra2, dec=dec2, unit=u, tree=cKDTree(u), g=df["phot_g_mean_mag"].to_numpy(float))


def plate_epoch(h):
    if "JD" in h:
        return 2000.0 + (float(h["JD"]) - 2451545.0) / 365.25
    y, m, _ = [float(z) for z in h.get("DATE-OBS", "1900-01-01").strip("' ").split("-")]
    return y + (m - 0.5) / 12.0


def loadblock(path, nx, x0, h):
    assert int(h.get("BITPIX", 16)) == 16
    bs = float(h.get("BSCALE", 1.0)); bz = float(h.get("BZERO", 0.0))
    v = np.fromfile(path, dtype=">i2").reshape(C, int(nx))
    return v[:, int(x0):int(x0) + C].astype(np.float32) * bs + bz


def clipstat(x):
    x = np.asarray(x, float).ravel(); x = x[np.isfinite(x)]
    for _ in range(NCLIP_IT):
        if x.size < 8:
            break
        m = np.median(x); s = float(np.std(x))
        if not (s > 0):
            break
        nx = x[np.abs(x - m) <= NCLIP_SIG * s]
        if nx.size < 8:
            break
        x = nx
    return float(np.median(x)), float(np.std(x))


def detect(arr):
    nb = C // BKG_BOX
    bm = np.median(arr.reshape(nb, BKG_BOX, nb, BKG_BOX).transpose(0, 2, 1, 3), axis=(2, 3))
    bm = ndimage.median_filter(bm, size=(BKG_FILT, BKG_FILT), mode="nearest")
    bg = ndimage.zoom(bm, float(BKG_BOX), order=1, mode="nearest", grid_mode=True)[:C, :C]
    res = (arr - bg).astype(np.float32)
    sm = ndimage.gaussian_filter(res, SM_SIG, mode="reflect", truncate=SM_TRUNC).astype(np.float32)
    _, ns = clipstat(sm[::NSTEP, ::NSTEP])
    lab, _ = ndimage.label(sm > SIG_DET * ns, structure=np.ones((3, 3), int))
    objs = ndimage.find_objects(lab)
    n = int(math.ceil(AP_R)); yy, xx = np.mgrid[-n:n + 1, -n:n + 1]
    kern = ((xx * xx + yy * yy) <= AP_R * AP_R).astype(np.float32)
    cap = ndimage.convolve(res, kern, mode="reflect").astype(np.float32)
    rng = np.random.default_rng(RAND_SEED)
    xs = rng.uniform(20, C - 20, size=N_RAND).round().astype(int)
    ys = rng.uniform(20, C - 20, size=N_RAND).round().astype(int)
    _, sap = clipstat(cap[ys, xs]); sap = max(sap, 1e-6)
    dets = []
    for i, sl in enumerate(objs, 1):
        if sl is None:
            continue
        ys_, xs_ = np.nonzero(lab[sl] == i)
        if ys_.size < MIN_NPIX:
            continue
        ys_ += sl[0].start; xs_ += sl[1].start
        w = np.maximum(sm[ys_, xs_], 0.0).astype(float); ws = float(w.sum())
        if ws <= 0:
            continue
        xc = float((w * xs_).sum() / ws); yc = float((w * ys_).sum() / ws)
        dx = xs_ - xc; dy = ys_ - yc
        ev = np.linalg.eigvalsh([[float((w * dx * dx).sum() / ws), float((w * dx * dy).sum() / ws)],
                                 [float((w * dx * dy).sum() / ws), float((w * dy * dy).sum() / ws)]])
        smin = math.sqrt(max(float(ev[0]), 0.0)); smax = math.sqrt(max(float(ev[1]), 0.0))
        fwhm = 2.355 * math.sqrt(max((smax * smax + smin * smin) * 0.5, 1e-9))
        dets.append(dict(x=xc, y=yc, flux=float(res[ys_, xs_].sum()), peak=float(res[ys_, xs_].max()),
                         fwhm=fwhm, ratio=smin / max(smax, 1e-6)))
    return dict(dets=dets, res=res, cap=cap, sap=sap, ns=ns)


def solve_affine(dets, h, ga, x0, y0):
    w0 = LinTan(h)
    ra0, dec0 = w0.p2w(x0 + C * 0.5, y0 + C * 0.5)
    sd = math.sin(math.radians(dec0)); cd = math.cos(math.radians(dec0))

    def s2t(ra, dec):
        dr = np.radians(np.asarray(ra, float) - ra0); dd = np.radians(np.asarray(dec, float))
        den = sd * np.sin(dd) + cd * np.cos(dd) * np.cos(dr)
        return (np.degrees(np.cos(dd) * np.sin(dr) / den) * 3600.0,
                np.degrees((cd * np.sin(dd) - sd * np.cos(dd) * np.cos(dr)) / den) * 3600.0)

    n = len(dets)
    dra = np.empty(n); ddec = np.empty(n)
    for i, d in enumerate(dets):
        dra[i], ddec[i] = w0.p2w(x0 + d["x"], y0 + d["y"])
    Dtp = np.column_stack(s2t(dra, ddec))
    gxi, geta = s2t(ga["ra"], ga["dec"])
    near = (np.abs(gxi) < 1200.0) & (np.abs(geta) < 1200.0) & (ga["g"] < 18.0)
    Gtp = np.column_stack((gxi[near], geta[near])); Gg = ga["g"][near]
    Gb = Gtp[Gg < 16.0] if (Gg < 16.0).sum() >= 10 else Gtp
    fl = np.array([d["flux"] for d in dets], float)
    Dt = Dtp[np.argsort(-fl)[:min(180, n)]]
    best = (0, 0.0, 0.0, 0.0)
    for rot in (-0.5, 0.0, 0.5):
        c_ = math.cos(math.radians(rot)); s_ = math.sin(math.radians(rot))
        Dr = Dt @ np.array([[c_, s_], [-s_, c_]])
        off = (Gb[None, :, :] - Dr[:, None, :]).reshape(-1, 2)
        m = (np.abs(off[:, 0]) < 250.0) & (np.abs(off[:, 1]) < 250.0)
        if not np.any(m):
            continue
        H2, xe, ye = np.histogram2d(off[m, 0], off[m, 1], bins=100, range=[[-250.0, 250.0], [-250.0, 250.0]])
        k = np.unravel_index(H2.argmax(), H2.shape)
        if int(H2[k]) > best[0]:
            best = (int(H2[k]), float(0.5 * (xe[k[0]] + xe[k[0] + 1])),
                    float(0.5 * (ye[k[1]] + ye[k[1] + 1])), float(rot))
    pk, sx, sy, rot = best
    c_ = math.cos(math.radians(rot)); s_ = math.sin(math.radians(rot))
    Dcur = Dtp @ np.array([[c_, s_], [-s_, c_]]) + np.array([sx, sy])
    X = np.column_stack((np.ones(n), [d["x"] - C * 0.5 for d in dets], [d["y"] - C * 0.5 for d in dets]))
    tg = cKDTree(Gtp)
    cx = cy = None
    for rad in (15.0, 8.0, 4.0, 2.5, 2.0):
        qd, qi = tg.query(Dcur); m = qd < rad
        if m.sum() < 6:
            break
        cx = np.linalg.lstsq(X[m], Gtp[qi[m], 0], rcond=None)[0]
        cy = np.linalg.lstsq(X[m], Gtp[qi[m], 1], rcond=None)[0]
        Dcur = np.column_stack((X @ cx, X @ cy))
    qd, _ = tg.query(Dcur); m2 = qd < 2.0
    return CropAffine(ra0, dec0, x0, y0, cx, cy, dict(n2=int(m2.sum()), med=float(np.median(qd[m2])) if np.any(m2) else None))


def calibrate_stars(meas, w, ga, x0, y0):
    dets = meas["dets"]; n = len(dets)
    xy = np.array([[d["x"], d["y"]] for d in dets], float)
    dn = cKDTree(xy).query(xy, k=2)[0][:, 1] if n >= 2 else np.full(n, np.inf)
    ra = np.empty(n); dec = np.empty(n)
    for i, d in enumerate(dets):
        ra[i], dec[i] = w.p2w(x0 + d["x"], y0 + d["y"])
    du = units(ra, dec)
    gd, gi = ga["tree"].query(du, k=2)
    ms = chord2as(gd[:, 0]); g2 = chord2as(gd[:, 1]); G = ga["g"][gi[:, 0]]
    fl = np.array([d["flux"] for d in dets], float)
    fw = np.array([d["fwhm"] for d in dets], float)
    rt = np.array([d["ratio"] for d in dets], float)
    ap = np.array([meas["cap"][int(np.clip(round(d["y"]), 0, C - 1)), int(np.clip(round(d["x"]), 0, C - 1))] for d in dets], float)
    mg = (xy[:, 0] >= 20) & (xy[:, 0] <= C - 20) & (xy[:, 1] >= 20) & (xy[:, 1] <= C - 20)
    base = (ms <= GM_AS) & mg & (ap > 0) & (fl > 0) & (rt >= 0.4) & (G >= ST_G0) & (G <= ST_G1)
    mask = base & (dn > ISO_DET) & (g2 > ISO_GAIA)
    if mask.sum() < 10:
        mask = base
    lf = np.log10(fl[mask]); lw = np.log10(np.maximum(fw[mask], 0.5))
    keep = np.ones(lf.size, bool)
    for _ in range(3):
        if keep.sum() < 6:
            break
        p = np.polyfit(lf[keep], lw[keep], 1)
        r = lw[keep] - np.polyval(p, lf[keep])
        rm = np.median(r); sc = 1.4826 * np.median(np.abs(r - rm))
        if sc <= 0:
            break
        ki = np.where(keep)[0]; keep[ki] = np.abs(r - rm) <= 3.0 * sc
    p = np.polyfit(lf[keep], lw[keep], 1)
    gv = G[mask]; lav = np.log10(ap[mask])
    res = minimize(lambda th: float(np.mean(np.abs(lav - (th[0] - np.log10(1.0 + 10.0 ** np.clip(0.4 * (gv - th[1]), -20, 20)))))),
                   [6.35, 14.0], method="Nelder-Mead", options=dict(xatol=1e-5, fatol=1e-5, maxiter=2000))
    return dict(f_a=float(p[0]), f_b=float(p[1]), logA=float(res.x[0]), G0=float(res.x[1]))


def exp_fwhm(sr, flux):
    return 10.0 ** (sr["f_a"] * np.log10(np.maximum(np.asarray(flux, float), 1.0)) + sr["f_b"])


def make_psf_bank(meas, w, ga, sr, x0, y0):
    dets = meas["dets"]; n = len(dets)
    xy = np.array([[d["x"], d["y"]] for d in dets], float)
    dn = cKDTree(xy).query(xy, k=2)[0][:, 1] if n >= 2 else np.full(n, np.inf)
    ra = np.empty(n); dec = np.empty(n)
    for i, d in enumerate(dets):
        ra[i], dec[i] = w.p2w(x0 + d["x"], y0 + d["y"])
    gd, gi = ga["tree"].query(units(ra, dec), k=2)
    ms = chord2as(gd[:, 0]); g2 = chord2as(gd[:, 1]); G = ga["g"][gi[:, 0]]
    fl = np.array([d["flux"] for d in dets], float)
    fw = np.array([d["fwhm"] for d in dets], float)
    rt = np.array([d["ratio"] for d in dets], float)
    fe = exp_fwhm(sr, fl)
    yy, xx = np.mgrid[-PSF_H:PSF_H + 1, -PSF_H:PSF_H + 1]
    rr = np.hypot(xx, yy); disk = rr <= AP_R; bg_ring = rr >= PSF_BG_IN
    taper = np.ones_like(rr, dtype=np.float32)
    mr = (rr > PSF_TAPER_IN) & (rr < float(PSF_H))
    taper[mr] = 0.5 * (1.0 + np.cos(math.pi * (rr[mr] - PSF_TAPER_IN) / (float(PSF_H) - PSF_TAPER_IN)))
    taper[rr >= float(PSF_H)] = 0.0
    base = (ms <= GM_AS) & (dn > ISO_DET) & (g2 > ISO_GAIA) & (rt >= 0.4) & (fl > 0) & (fw / fe >= 0.65) & (fw / fe <= 1.45)
    bank = {}; fallback = False
    for bn, g0, g1 in PSF_BINS:
        m = base & (G >= g0) & (G < g1 if bn != "faint" else G <= g1)
        ids = np.where(m)[0]
        if ids.size > PSF_MAX:
            ids = ids[np.argsort(np.abs(G[ids] - 0.5 * (g0 + g1)) * 10.0 + xy[ids, 0] * 1e-3)[:PSF_MAX]]
        st = []
        for i in ids:
            cx = int(round(xy[i, 0])); cy = int(round(xy[i, 1]))
            if cx - PSF_H < 0 or cx + PSF_H >= C or cy - PSF_H < 0 or cy + PSF_H >= C:
                continue
            p = meas["res"][cy - PSF_H:cy + PSF_H + 1, cx - PSF_H:cx + PSF_H + 1].astype(np.float32).copy()
            p = (p - float(np.median(p[bg_ring]))) * taper
            ds = float(p[disk].sum())
            if np.isfinite(ds) and ds > 1e-3:
                st.append(p / ds)
        if len(st) >= 3:
            t = np.median(np.stack(st), axis=0).astype(np.float32)
            t /= float(t[disk].sum())
            bank[bn] = t
        else:
            bank[bn] = None
    pop = [b for b, _, _ in PSF_BINS if bank[b] is not None]
    if pop:
        names = [b for b, _, _ in PSF_BINS]
        for idx, bn in enumerate(names):
            if bank[bn] is None:
                near = min(pop, key=lambda p: abs(names.index(p) - idx))
                bank[bn] = bank[near].copy()
    else:
        fallback = True
        g = np.exp(-(rr * rr) / (2.0 * 2.0 ** 2)).astype(np.float32) * taper
        g /= float(g[disk].sum())
        for bn, _, _ in PSF_BINS:
            bank[bn] = g.copy()
    return bank, fallback


def analyze(arr, h, ga_path, x0, y0, w=None, sr=None, need_psf=False):
    m = detect(arr); dets = m["dets"]; n = len(dets)
    ep = plate_epoch(h); ga = loadgaia(ga_path, ep)
    if w is None:
        w = solve_affine(dets, h, ga, x0, y0)
    if sr is None:
        sr = calibrate_stars(m, w, ga, x0, y0)
    xy = np.array([[d["x"], d["y"]] for d in dets], float) if n else np.zeros((0, 2))
    ra = np.empty(n); dec = np.empty(n)
    for i, d in enumerate(dets):
        ra[i], dec[i] = w.p2w(x0 + d["x"], y0 + d["y"])
    du = units(ra, dec) if n else np.zeros((0, 3))
    vok = (chord2as(ga["tree"].query(du, k=1)[0]) > GV_AS) if n else np.zeros(0, bool)
    acc = []
    for i, d in enumerate(dets):
        if not (MARGIN <= d["x"] <= C - MARGIN and MARGIN <= d["y"] <= C - MARGIN):
            continue
        xi = int(np.clip(round(d["x"]), 0, C - 1)); yi = int(np.clip(round(d["y"]), 0, C - 1))
        z = float(m["cap"][yi, xi] / m["sap"])
        fe = float(exp_fwhm(sr, d["flux"]))
        r = d["fwhm"] / max(fe, 1e-6)
        if z >= AP_Z and MORPH_LO <= r <= MORPH_HI and d["ratio"] >= MORPH_RAT and vok[i]:
            acc.append(dict(x=d["x"], y=d["y"], ra=float(ra[i]), dec=float(dec[i]),
                            unit=du[i].copy(), z=z))
    out = dict(m=m, w=w, sr=sr, all_u=du, nd=n, acc=acc, n_acc=len(acc), x0=x0, y0=y0)
    if need_psf:
        bank, fb = make_psf_bank(m, w, ga, sr, x0, y0)
        out["psf_bank"] = bank; out["psf_fallback"] = fb
    return out


def pair_match(a, b):
    A = a["acc"]; B = b["acc"]
    if not A or not B:
        return []
    uA = np.stack([x["unit"] for x in A]); uB = np.stack([x["unit"] for x in B])
    tB = cKDTree(uB); tA = cKDTree(uA)
    dB, jB = tB.query(uA); dA, iA = tA.query(uB)
    out = []
    for i in range(len(A)):
        j = int(jB[i])
        if chord2as(dB[i]) > PAIR_AS or int(iA[j]) != i:
            continue
        bx, by = b["w"].w2p(A[i]["ra"], A[i]["dec"]); bx -= b["x0"]; by -= b["y0"]
        ax, ay = a["w"].w2p(B[j]["ra"], B[j]["dec"]); ax -= a["x0"]; ay -= a["y0"]
        if not (0 <= bx < C and 0 <= by < C and 0 <= ax < C and 0 <= ay < C):
            continue
        zfB = float(b["m"]["cap"][int(round(by)), int(round(bx))] / b["m"]["sap"])
        zfA = float(a["m"]["cap"][int(round(ay)), int(round(ax))] / a["m"]["sap"])
        if zfB < AP_Z or zfA < AP_Z:
            continue
        out.append(dict(unitA=A[i]["unit"], unitB=B[j]["unit"]))
    return out


def chance(A, B):
    if not A or not B:
        return dict(mean=0.0, counts=[0] * len(SHIFT_DIRS))
    uB = np.stack([x["unit"] for x in B]); tB = cKDTree(uB)
    raA = np.array([x["ra"] for x in A], float); decA = np.array([x["dec"] for x in A], float)
    cnts = []
    for phi in SHIFT_DIRS:
        ph = math.radians(phi); st = SHIFT_AS / 3600.0
        su = units((raA + st * math.cos(ph) / np.maximum(np.cos(np.radians(decA)), 1e-6)) % 360.0,
                   decA + st * math.sin(ph))
        tS = cKDTree(su); dB, jB = tB.query(su); dS, iS = tS.query(uB)
        c = sum(1 for i in range(su.shape[0]) if chord2as(dB[i]) <= PAIR_AS and int(iS[int(jB[i])]) == i)
        cnts.append(c)
    return dict(mean=float(np.mean(cnts)), counts=cnts)


def add_flashes(arr, recs, bank, plate):
    img = arr.copy()
    kx, ky, kf = f"x{plate}_r", f"y{plate}_r", f"target_flux_{plate}"
    for r in recs:
        cx, cy, amp = r[kx], r[ky], r[kf]
        if amp <= 0 or cy - PSF_H < 0 or cy + PSF_H >= C or cx - PSF_H < 0 or cx + PSF_H >= C:
            continue
        bn = r.get("psf_bin") or ("bright" if r["G"] < 13.5 else ("mid" if r["G"] < 15.0 else "faint"))
        img[cy - PSF_H:cy + PSF_H + 1, cx - PSF_H:cx + PSF_H + 1] += float(amp) * bank[bn]
    np.minimum(img, 65535.0, out=img)
    return img


def recov_labels(recs, a1, b1, prs):
    tra = cKDTree(a1["all_u"]) if a1["nd"] else None
    trb = cKDTree(b1["all_u"]) if b1["nd"] else None
    taa = cKDTree(np.stack([x["unit"] for x in a1["acc"]])) if a1["acc"] else None
    tab = cKDTree(np.stack([x["unit"] for x in b1["acc"]])) if b1["acc"] else None
    tpa = cKDTree(np.stack([p["unitA"] for p in prs])) if prs else None
    tpb = cKDTree(np.stack([p["unitB"] for p in prs])) if prs else None
    out = []
    for r in recs:
        iu = units([r["ra"]], [r["dec"]])[0]
        da = bool(tra is not None and chord2as(tra.query(iu)[0]) <= PAIR_AS)
        db = bool(trb is not None and chord2as(trb.query(iu)[0]) <= PAIR_AS)
        sa = bool(taa is not None and chord2as(taa.query(iu)[0]) <= PAIR_AS)
        sb = bool(tab is not None and chord2as(tab.query(iu)[0]) <= PAIR_AS)
        rr = False
        if tpa is not None:
            qa, ja = tpa.query(iu); qb, jb = tpb.query(iu)
            rr = bool(chord2as(qa) <= PAIR_AS and chord2as(qb) <= PAIR_AS and ja == jb)
        out.append(dict(G=float(r["G"]), det=da and db, sel=sa and sb, rec=rr))
    return out


def bright_stats(labels):
    g = np.array([x["G"] for x in labels]); rec = np.array([x["rec"] for x in labels], bool)
    det = np.array([x["det"] for x in labels], bool); sel = np.array([x["sel"] for x in labels], bool)
    edges = np.arange(11.0, 17.5 + 1e-6, 0.5); curve = []
    for k in range(len(edges) - 1):
        lo, hi = edges[k], edges[k + 1]
        m = ((g >= lo) & (g < hi)) if k < 12 else ((g >= lo) & (g <= hi))
        n = int(m.sum())
        curve.append(dict(g_lo=float(lo), g_hi=float(hi), n=n, det=int(det[m].sum()),
                          sel=int(sel[m].sum()), rec=int(rec[m].sum()),
                          recovery=float(rec[m].sum() / n) if n else None))
    bm = (g >= BRIGHT0) & (g <= BRIGHT1); bn = int(bm.sum())
    return dict(n=len(labels), rec=int(rec.sum()), det=int(det.sum()), sel=int(sel.sum()),
                bright_n=bn, bright_det=int(det[bm].sum()), bright_sel=int(sel[bm].sum()),
                bright_rec=int(rec[bm].sum()), bright_rate=float(rec[bm].sum() / bn) if bn else None,
                curve=curve)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--downloaded", required=True)
    ap.add_argument("--headers-dir", required=True); ap.add_argument("--blocks-dir", required=True)
    ap.add_argument("--gaia-dir", required=True); ap.add_argument("--outdir", required=True)
    ap.add_argument("--primary-cal", required=True); ap.add_argument("--primary-ho", required=True)
    args = ap.parse_args()
    mrec = {r["pid"]: r for r in json.load(open(args.manifest))}
    dl = {r["pid"]: r for r in json.load(open(args.downloaded))}
    evidence = []
    for pid, r in mrec.items():
        p = os.path.join(args.blocks_dir, f"{pid}.bin")
        hh = hashlib.sha256()
        with open(p, "rb") as f:
            for b in iter(lambda: f.read(1 << 20), b""):
                hh.update(b)
        evidence.append(dict(pid=pid, bytes=os.path.getsize(p), expected_bytes=r["nbytes"],
                             sha=hh.hexdigest(), manifest_sha=dl[pid]["sha256"],
                             sha_match=hh.hexdigest() == dl[pid]["sha256"],
                             bytes_match=os.path.getsize(p) == r["nbytes"]))
    evidence_ok = all(e["sha_match"] and e["bytes_match"] for e in evidence)

    cal_order = [("B1732a", "B1733b"), ("B5749a", "B5750b"), ("B440a", "B441b"), ("B6086a", "B6087b")]
    edges = np.arange(11.0, 17.5 + 1e-6, 0.5)
    agg_curve = [dict(g_lo=float(x), g_hi=float(y), n=0, det=0, sel=0, rec=0) for x, y in zip(edges[:-1], edges[1:])]
    bn = br = bd = bs = tot_n = tot_rec = 0
    cal_chance = []; per_pair_cal = []; any_psf_fb = False
    for pa, pb in cal_order:
        t0 = time.time()
        gp = os.path.join(args.gaia_dir, f"{pa}_{pb}.csv")
        H = {p: hdr_read(os.path.join(args.headers_dir, f"{p}.bin")) for p in (pa, pb)}
        arr = {p: loadblock(os.path.join(args.blocks_dir, f"{p}.bin"), mrec[p]["nx"], mrec[p]["x0"], H[p]) for p in (pa, pb)}
        a0 = analyze(arr[pa], H[pa], gp, mrec[pa]["x0"], mrec[pa]["y0"], None, None, True)
        b0 = analyze(arr[pb], H[pb], gp, mrec[pb]["x0"], mrec[pb]["y0"], None, None, True)
        if a0["psf_fallback"] or b0["psf_fallback"]:
            any_psf_fb = True
        c0 = chance(a0["acc"], b0["acc"])
        recs = json.load(open(os.path.join(args.outdir, "injections", f"{pa}_{pb}.json")))["injections"]
        a1 = analyze(add_flashes(arr[pa], recs, a0["psf_bank"], "A"), H[pa], gp, mrec[pa]["x0"], mrec[pa]["y0"],
                     w=a0["w"], sr=a0["sr"], need_psf=False)
        b1 = analyze(add_flashes(arr[pb], recs, b0["psf_bank"], "B"), H[pb], gp, mrec[pb]["x0"], mrec[pb]["y0"],
                     w=b0["w"], sr=b0["sr"], need_psf=False)
        mpr = pair_match(a1, b1); labs = recov_labels(recs, a1, b1, mpr); st = bright_stats(labs)
        for k, cv in enumerate(st["curve"]):
            agg_curve[k]["n"] += cv["n"]; agg_curve[k]["det"] += cv["det"]
            agg_curve[k]["sel"] += cv["sel"]; agg_curve[k]["rec"] += cv["rec"]
        bn += st["bright_n"]; br += st["bright_rec"]; bd += st["bright_det"]; bs += st["bright_sel"]
        tot_n += st["n"]; tot_rec += st["rec"]; cal_chance.append(c0["mean"])
        per_pair_cal.append(dict(pair=f"{pa}_{pb}", bright_n=st["bright_n"], bright_rec=st["bright_rec"],
                                 bright_rate=st["bright_rate"], chance=c0["mean"],
                                 base_acc=[a0["n_acc"], b0["n_acc"]], base_pairs=len(pair_match(a0, b0)),
                                 mod_pairs=len(mpr), n_inj=len(recs), elapsed=round(time.time() - t0, 2)))
        print(f"OJ CAL {pa}_{pb} {round(time.time()-t0,2)}s bright={st['bright_rec']}/{st['bright_n']} "
              f"({st['bright_rate']:.4f}) chance={c0['mean']:.3f} pairs={len(mpr)}", flush=True)
        del arr, a0, b0, a1, b1, mpr, labs
        gc.collect()
    cal_bright_rate = br / bn if bn else None
    cal_chance_mean = float(np.mean(cal_chance)) if cal_chance else None

    ho_order = [("B1404a", "B1405b"), ("B5113a", "B5114b"), ("B1197a", "B1198b"), ("B1718a", "B1719b")]
    ho_rows = []; ho_cand_total = 0; ho_ch = []
    for pa, pb in ho_order:
        t0 = time.time()
        gp = os.path.join(args.gaia_dir, f"{pa}_{pb}.csv")
        H = {p: hdr_read(os.path.join(args.headers_dir, f"{p}.bin")) for p in (pa, pb)}
        arr = {p: loadblock(os.path.join(args.blocks_dir, f"{p}.bin"), mrec[p]["nx"], mrec[p]["x0"], H[p]) for p in (pa, pb)}
        a0 = analyze(arr[pa], H[pa], gp, mrec[pa]["x0"], mrec[pa]["y0"], None, None, False)
        b0 = analyze(arr[pb], H[pb], gp, mrec[pb]["x0"], mrec[pb]["y0"], None, None, False)
        pr = pair_match(a0, b0); c0 = chance(a0["acc"], b0["acc"])
        ho_cand_total += len(pr); ho_ch.append(c0["mean"])
        ho_rows.append(dict(pair=f"{pa}_{pb}", n_cand=len(pr), chance=c0["mean"],
                            n_acc=[a0["n_acc"], b0["n_acc"]], n_det=[a0["nd"], b0["nd"]],
                            elapsed=round(time.time() - t0, 2)))
        print(f"OJ HO {pa}_{pb} {round(time.time()-t0,2)}s acc={a0['n_acc']}/{b0['n_acc']} "
              f"cand={len(pr)} chance={c0['mean']:.3f}", flush=True)
        del arr, a0, b0, pr
        gc.collect()
    ho_chance_mean = float(np.mean(ho_ch)) if ho_ch else None

    pc = json.load(open(args.primary_cal)); ph = json.load(open(args.primary_ho))
    p_b = pc["bright"]["recovery"]; p_ch = pc["chance"]["mean"]
    d_b = abs(cal_bright_rate - p_b) if p_b is not None else None
    d_c = abs(cal_chance_mean - p_ch) if p_ch is not None else None
    pho = {r["pair"]: r for r in ph["per_pair"]}
    ho_agree = []
    for r in ho_rows:
        q = pho[r["pair"]]
        dnc = abs(r["n_cand"] - q["n_candidates"])
        dch = abs(r["chance"] - q["chance"]["mean"])
        ho_agree.append(dict(pair=r["pair"], primary_n_cand=q["n_candidates"], judge_n_cand=r["n_cand"],
                             delta_n_cand=dnc, primary_chance=q["chance"]["mean"], judge_chance=r["chance"],
                             delta_chance=dch, ok=(dnc <= 0 and dch <= 0.05)))
    agree = dict(delta_bright=d_b, delta_chance=d_c,
                 tolerance_bright=0.05, tolerance_chance=0.05,
                 bright_ok=(d_b is not None and d_b <= 0.05),
                 chance_ok=(d_c is not None and d_c <= 0.05),
                 ho=ho_agree, ho_ok=all(x["ok"] for x in ho_agree))
    j_go = (cal_bright_rate is not None and cal_bright_rate >= 0.80 and cal_chance_mean is not None
            and cal_chance_mean <= 0.50 and not any_psf_fb)
    j_pass = bool(evidence_ok and j_go and agree["bright_ok"] and agree["chance_ok"] and agree["ho_ok"])
    report = dict(
        version="v2",
        judge="outside_judge_phase2.py standalone v2 (zero lib_p2 import)",
        evidence=dict(all_raw_sha_match=evidence_ok, n_plates=len(evidence), plates=evidence),
        calibration=dict(bright_n=bn, bright_det=bd, bright_sel=bs, bright_rec=br,
                         bright_recovery=cal_bright_rate, overall_n=tot_n, overall_rec=tot_rec,
                         overall_recovery=tot_rec / tot_n if tot_n else None,
                         any_psf_analytic_fallback=any_psf_fb,
                         curve=[dict(c, recovery=c["rec"] / c["n"] if c["n"] else None,
                                     detect_rate=c["det"] / c["n"] if c["n"] else None,
                                     select_rate=c["sel"] / c["n"] if c["n"] else None)
                                for c in agg_curve],
                         chance_mean=cal_chance_mean, chance_per_pair=cal_chance,
                         per_pair=per_pair_cal),
        heldout=dict(total_candidates=ho_cand_total, chance_mean=ho_chance_mean,
                     chance_per_pair=ho_ch, per_pair=ho_rows),
        agreement=agree,
        judge_thresholds=dict(bright_recovery_min=0.80, chance_mean_max=0.50,
                              agreement_bright_abs_max=0.05, agreement_chance_abs_max=0.05),
        judge_metrics_pass=j_go, judge_full_pass=j_pass)
    json.dump(report, open(os.path.join(args.outdir, "outside_judge_report.json"), "w"), indent=1)
    print(f"OJ AGG bright {br}/{bn}={cal_bright_rate:.4f} chance={cal_chance_mean:.4f}; "
          f"agree db={d_b:.5f} dc={d_c:.5f} ho_ok={agree['ho_ok']} evidence={evidence_ok} pass={j_pass}", flush=True)


if __name__ == "__main__":
    main()
