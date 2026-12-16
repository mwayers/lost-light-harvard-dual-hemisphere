#!/usr/bin/env python3
"""Sunlit Same-Night Pilot Calibration on 8 Harvard DASCH pairs (16 FITS cutouts:
2 Boyden a+a, 3 Boyden mf+mf, 3 Oak Ridge mc+mc — 100% sunlit, Earth-shadow blind).
Measures:
  1. Sub-arcsecond Gaia DR3 astrometry & empirical 2-param saturation curve
  2. Empirical donor-PSF injection recovery (G=12..18.5) WITH same-night partner veto
     (injected flash on plate A only must be ABSENT on partner plate B: z_forced_B < 3.5)
  3. Real uncatalogued candidate count BEFORE vs AFTER same-night second-plate vetting
     (eliminating uncatalogued stars, variable stars, novae, and Gaia crowding gaps)
  4. Optical PSF sharpness / axis-ratio distribution vs surviving single-epoch candidates."""
import json, math, os, sys, time
import numpy as np
from scipy import ndimage
from scipy.optimize import minimize
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib_p2 as L

def load_fits_image(path):
    raw = open(path, "rb").read()
    end_idx = None
    for i in range(0, len(raw) - 79, 80):
        if raw[i:i + 10] == b"END       ":
            end_idx = ((i + 80 + 2879) // 2880) * 2880
            break
    H = L.parse_fits_header(path)
    nx, ny = int(H["NAXIS1"]), int(H["NAXIS2"])
    bp = int(H["BITPIX"])
    bz = float(H.get("BZERO", 0.0)); bs = float(H.get("BSCALE", 1.0))
    dt = {16: ">i2", -32: ">f4", 8: "u1", 32: ">i4"}[bp]
    arr = np.frombuffer(raw[end_idx:end_idx + nx * ny * abs(bp) // 8], dtype=dt).reshape(ny, nx).astype(np.float32) * bs + bz
    return arr, H

def detect_cutout(arr, bkg_box=64):
    H, W = arr.shape
    nb_y = max(2, H // bkg_box); nb_x = max(2, W // bkg_box)
    cy = nb_y * bkg_box; cx = nb_x * bkg_box
    boxes = arr[:cy, :cx].reshape(nb_y, bkg_box, nb_x, bkg_box).transpose(0, 2, 1, 3)
    bmed = ndimage.median_filter(np.median(boxes, axis=(2, 3)), size=(3, 3), mode="nearest")
    bg = ndimage.zoom(bmed, (H / nb_y, W / nb_x), order=1, mode="nearest", grid_mode=True)[:H, :W]
    resid = (arr - bg).astype(np.float32)
    smooth = ndimage.gaussian_filter(resid, 1.2, mode="reflect", truncate=3.0).astype(np.float32)
    _, ns, _ = L.clip_stats(smooth[::2, ::2])
    labels, _ = ndimage.label(smooth > 4.0 * ns, structure=np.ones((3, 3), int))
    objs = ndimage.find_objects(labels)
    kern = L.aperture_kernel(3.5)
    conv_ap = ndimage.convolve(resid, kern, mode="reflect").astype(np.float32)
    rng = np.random.default_rng(1)
    xs = rng.uniform(16, W - 16, size=3000).round().astype(int)
    ys = rng.uniform(16, H - 16, size=3000).round().astype(int)
    _, sigma_ap, _ = L.clip_stats(conv_ap[ys, xs])
    sigma_ap = max(sigma_ap, 1e-6)
    dets = []
    for i, sl in enumerate(objs, 1):
        if sl is None: continue
        ys_, xs_ = np.nonzero(labels[sl] == i)
        if ys_.size < 7: continue
        ys_ = ys_ + sl[0].start; xs_ = xs_ + sl[1].start
        w = np.maximum(smooth[ys_, xs_], 0.0).astype(float); ws = float(w.sum())
        if ws <= 0: continue
        xc = float((w * xs_).sum() / ws); yc = float((w * ys_).sum() / ws)
        dx = xs_ - xc; dy = ys_ - yc
        sxx = float((w*dx*dx).sum()/ws); syy = float((w*dy*dy).sum()/ws); sxy = float((w*dx*dy).sum()/ws)
        ev = np.linalg.eigvalsh([[sxx, sxy], [sxy, syy]])
        smin = math.sqrt(max(float(ev[0]), 0.0)); smax = math.sqrt(max(float(ev[1]), 0.0))
        fwhm = 2.355 * math.sqrt(max((smax*smax + smin*smin)*0.5, 1e-9))
        pa = 0.5 * math.atan2(2.0 * sxy, sxx - syy)
        dets.append(dict(x=xc, y=yc, flux=float(resid[ys_, xs_].sum()),
                         peak=float(resid[ys_, xs_].max()), fwhm=fwhm,
                         ratio=smin / max(smax, 1e-6), pa=pa))
    return dict(dets=dets, resid=resid, conv_ap=conv_ap, sigma_ap=sigma_ap, noise_smooth=ns)

class CutoutAffineWCS:
    def __init__(self, ra0, dec0, nx, ny, cx, cy):
        self.ra0 = ra0; self.dec0 = dec0; self.nx = nx; self.ny = ny
        self.cx = cx; self.cy = cy
        self.M = np.array([[cx[1], cx[2]], [cy[1], cy[2]]], float)
        self.iM = np.linalg.inv(self.M)
        self.sd = math.sin(math.radians(dec0)); self.cd = math.cos(math.radians(dec0))

    def p2w(self, x, y):
        dx = x - self.nx * 0.5; dy = y - self.ny * 0.5
        xi = math.radians((self.cx[0] + self.cx[1]*dx + self.cx[2]*dy) / 3600.0)
        eta = math.radians((self.cy[0] + self.cy[1]*dx + self.cy[2]*dy) / 3600.0)
        ra = self.ra0 + math.degrees(math.atan2(xi, self.cd - eta*self.sd))
        dec = math.degrees(math.atan2(self.sd + eta*self.cd, math.hypot(self.cd - eta*self.sd, xi)))
        return ra % 360.0, dec

    def w2p(self, ra, dec):
        dr = math.radians(ra - self.ra0); dd = math.radians(dec)
        den = self.sd * math.sin(dd) + self.cd * math.cos(dd) * math.cos(dr)
        xi = math.degrees(math.cos(dd) * math.sin(dr) / den) * 3600.0
        eta = math.degrees((self.cd * math.sin(dd) - self.sd * math.cos(dd) * math.cos(dr)) / den) * 3600.0
        dx, dy = self.iM @ np.array([xi - self.cx[0], eta - self.cy[0]], float)
        return float(self.nx * 0.5 + dx), float(self.ny * 0.5 + dy)

def solve_wcs(dets, H, ga, shape):
    ny, nx = shape
    H2 = dict(H); H2.setdefault("CD1_2", "0.0"); H2.setdefault("CD2_1", "0.0")
    w0 = L.LinearTANWCS(H2)
    ra0, dec0 = w0.pix2world(nx * 0.5, ny * 0.5)
    sd = math.sin(math.radians(dec0)); cd = math.cos(math.radians(dec0))
    def s2t(ra, dec):
        dr = np.radians(np.asarray(ra, float) - ra0); dd = np.radians(np.asarray(dec, float))
        den = sd * np.sin(dd) + cd * np.cos(dd) * np.cos(dr)
        return (np.degrees(np.cos(dd) * np.sin(dr) / den) * 3600.0,
                np.degrees((cd * np.sin(dd) - sd * np.cos(dd) * np.cos(dr)) / den) * 3600.0)
    n = len(dets)
    dra = np.empty(n); ddec = np.empty(n)
    for i, d in enumerate(dets): dra[i], ddec[i] = w0.pix2world(d["x"], d["y"])
    Dcur = np.column_stack(s2t(dra, ddec))
    gxi, geta = s2t(ga["ra"], ga["dec"])
    near = (np.abs(gxi) < 900.0) & (np.abs(geta) < 900.0) & (ga["g"] < 19.0)
    Gtp = np.column_stack((gxi[near], geta[near]))
    Gg = ga["g"][near]
    Gb = Gtp[Gg < 16.5] if (Gg < 16.5).sum() >= 20 else Gtp
    fl = np.array([d["flux"] for d in dets], float)
    Dt = Dcur[np.argsort(-fl)[:min(180, n)]]
    off = (Gb[None, :, :] - Dt[:, None, :]).reshape(-1, 2)
    mo = (np.abs(off[:, 0]) < 120.0) & (np.abs(off[:, 1]) < 120.0)
    if np.any(mo):
        H2, xe, ye = np.histogram2d(off[mo, 0], off[mo, 1], bins=60, range=[[-120.0, 120.0], [-120.0, 120.0]])
        k = np.unravel_index(H2.argmax(), H2.shape)
        Dcur = Dcur + np.array([0.5 * (xe[k[0]] + xe[k[0] + 1]), 0.5 * (ye[k[1]] + ye[k[1] + 1])])
    X = np.column_stack((np.ones(n), [d["x"] - nx*0.5 for d in dets], [d["y"] - ny*0.5 for d in dets]))
    tg = cKDTree(Gtp)
    cx = cy = None
    for rad in (12.0, 6.0, 3.0, 2.0):
        qd, qi = tg.query(Dcur); m = qd < rad
        if m.sum() < 6: break
        cx = np.linalg.lstsq(X[m], Gtp[qi[m], 0], rcond=None)[0]
        cy = np.linalg.lstsq(X[m], Gtp[qi[m], 1], rcond=None)[0]
        Dcur = np.column_stack((X @ cx, X @ cy))
    qd, _ = tg.query(Dcur); m2 = qd < 2.0
    return CutoutAffineWCS(ra0, dec0, nx, ny, cx, cy), int(m2.sum()), float(np.median(qd[m2])) if np.any(m2) else 99.0

def analyze_one(arr, H, ga, wcs=None, cal=None):
    ny, nx = arr.shape
    meas = detect_cutout(arr)
    dets = meas["dets"]; n = len(dets)
    if wcs is None:
        wcs, n_m2, med_res = solve_wcs(dets, H, ga, arr.shape)
    else:
        n_m2, med_res = None, None
    xy = np.array([[d["x"], d["y"]] for d in dets], float) if n else np.zeros((0, 2))
    ra = np.empty(n); dec = np.empty(n)
    for i, d in enumerate(dets): ra[i], dec[i] = wcs.p2w(d["x"], d["y"])
    du = L.unit_vectors(ra, dec) if n else np.zeros((0, 3))
    gd, gi = ga["tree"].query(du, k=2)
    ms = L._chord_to_arcsec(gd[:, 0]); g2 = L._chord_to_arcsec(gd[:, 1])
    G = ga["g"][gi[:, 0]]
    fl = np.array([d["flux"] for d in dets], float)
    fw = np.array([d["fwhm"] for d in dets], float)
    rt = np.array([d["ratio"] for d in dets], float)
    ap = np.array([meas["conv_ap"][int(np.clip(round(d["y"]), 0, ny-1)), int(np.clip(round(d["x"]), 0, nx-1))] for d in dets], float)
    z_own = ap / meas["sigma_ap"]
    mg = (xy[:, 0] >= 16) & (xy[:, 0] <= nx - 16) & (xy[:, 1] >= 16) & (xy[:, 1] <= ny - 16)
    if cal is None:
        dn = cKDTree(xy).query(xy, k=2)[0][:, 1]
        iso = (ms <= 2.5) & (dn > 14.0) & (g2 > 8.0) & mg & (ap > 0) & (fl > 0) & (rt >= 0.4) & (G >= 11.5) & (G <= 19.0)
        if iso.sum() < 15:
            iso = (ms <= 2.5) & mg & (ap > 0) & (fl > 0) & (rt >= 0.4) & (G >= 11.5) & (G <= 19.0)
        lf = np.log10(fl[iso]); lw = np.log10(np.maximum(fw[iso], 0.5))
        p_fw = np.polyfit(lf, lw, 1)
        gv = G[iso]; lav = np.log10(ap[iso])
        res = minimize(lambda th: float(np.mean(np.abs(lav - (th[0] - np.log10(1.0 + 10.0 ** np.clip(0.4*(gv - th[1]), -20, 20)))))),
                       [5.1, 15.5], method="Nelder-Mead", options=dict(xatol=1e-5, fatol=1e-5, maxiter=2000))
        logA, G0 = float(res.x[0]), float(res.x[1])
        mad = float(np.median(np.abs(lav - (logA - np.log10(1.0 + 10.0 ** np.clip(0.4*(gv - G0), -20, 20))))))
        # Build 3-bin donor PSF bank
        PH = 12; yy, xx = np.mgrid[-PH:PH+1, -PH:PH+1]; rr = np.hypot(xx, yy)
        disk = rr <= 3.5; bgr = rr >= 9.5
        taper = np.ones_like(rr, np.float32)
        mr = (rr > 9.0) & (rr < float(PH))
        taper[mr] = 0.5 * (1.0 + np.cos(math.pi * (rr[mr] - 9.0) / (float(PH) - 9.0)))
        taper[rr >= float(PH)] = 0.0
        fexp_iso = 10.0 ** (p_fw[0] * np.log10(np.maximum(fl, 1.0)) + p_fw[1])
        bins = [("bright", 11.5, 14.5), ("mid", 14.5, 16.5), ("faint", 16.5, 19.0)]
        bank = {}; bcnt = {}
        for bn, g0, g1 in bins:
            m = iso & (G >= g0) & (G < g1) & (fw / fexp_iso >= 0.65) & (fw / fexp_iso <= 1.45)
            st = []
            for i in np.where(m)[0][:40]:
                cx, cy = int(round(xy[i, 0])), int(round(xy[i, 1]))
                if cx - PH < 0 or cx + PH >= nx or cy - PH < 0 or cy + PH >= ny: continue
                p = meas["resid"][cy-PH:cy+PH+1, cx-PH:cx+PH+1].astype(np.float32).copy()
                p = (p - float(np.median(p[bgr]))) * taper
                ds = float(p[disk].sum())
                if np.isfinite(ds) and ds > 1e-2: st.append(p / ds)
            bcnt[bn] = len(st)
            if len(st) >= 3:
                t = np.median(np.stack(st), axis=0).astype(np.float32)
                bank[bn] = t / float(t[disk].sum())
            else:
                bank[bn] = None
        pop = [b for b, _, _ in bins if bank[b] is not None]
        names = [b for b, _, _ in bins]
        for k, bn in enumerate(names):
            if bank[bn] is None:
                bank[bn] = bank[min(pop, key=lambda p: abs(names.index(p) - k))].copy()
        cal = dict(p_fw=[float(p_fw[0]), float(p_fw[1])], logA=logA, G0=G0, mad=mad,
                   n_m2=n_m2, med_res=med_res, n_iso=int(iso.sum()), bcnt=bcnt, bank=bank,
                   star_med_ratio=float(np.median(rt[iso])))
    fexp = 10.0 ** (cal["p_fw"][0] * np.log10(np.maximum(fl, 1.0)) + cal["p_fw"][1])
    morph_ok = (fw / fexp >= 0.5) & (fw / fexp <= 1.8) & (rt >= 0.35)
    veto_ok = ms > 5.0
    return dict(meas=meas, wcs=wcs, cal=cal, xy=xy, ra=ra, dec=dec, du=du, z_own=z_own,
                morph_ok=morph_ok, veto_ok=veto_ok, mg=mg, fw=fw, fexp=fexp, rt=rt)

def main():
    manifest = json.load(open("data/dasch_pilot_pairs/manifest.json"))
    edges = np.arange(12.0, 18.5 + 1e-6, 0.5)
    agg_curve = [dict(g_lo=float(a), g_hi=float(b), n=0, rec7=0, rec10=0, rec7_sn=0, rec10_sn=0)
                 for a, b in zip(edges[:-1], edges[1:])]
    pair_results = []
    tot_raw = {7: 0, 10: 0, 15: 0}
    tot_vetted = {7: 0, 10: 0, 15: 0}
    # Separate non-truncated Gaia fields (gaia_rows < 50000) vs Galactic-plane truncated!
    tot_clean_raw = {7: 0, 10: 0, 15: 0}
    tot_clean_vet = {7: 0, 10: 0, 15: 0}
    n_clean_plates = 0

    for idx, rec in enumerate(manifest):
        t0 = time.time()
        pk = rec["pair_key"]
        gaia = L.Gaia(rec["gaia_path"])
        ga = gaia.at_epoch(rec["a_yr"])
        arrA, HA = load_fits_image(rec["a_fits"])
        arrB, HB = load_fits_image(rec["b_fits"])
        anA = analyze_one(arrA, HA, ga)
        anB = analyze_one(arrB, HB, ga)
        ny, nx = arrA.shape

        # Evaluate single-epoch candidates on BOTH A (vetted against B) and B (vetted against A)
        pair_raw = {7: 0, 10: 0, 15: 0}
        pair_vet = {7: 0, 10: 0, 15: 0}
        for host, partner in ((anA, anB), (anB, anA)):
            cand_idx = np.where(host["mg"] & host["morph_ok"] & host["veto_ok"] & (host["z_own"] >= 7.0))[0]
            for ci in cand_idx:
                z = float(host["z_own"][ci])
                px, py = partner["wcs"].w2p(float(host["ra"][ci]), float(host["dec"][ci]))
                if not (10 <= px < nx - 10 and 10 <= py < ny - 10):
                    continue
                # Forced aperture on same-night partner plate (max within 3x3 around predicted pixel to allow 1-2" jitter!)
                ixp, iyp = int(round(px)), int(round(py))
                z_partner = float(np.max(partner["meas"]["conv_ap"][iyp-1:iyp+2, ixp-1:ixp+2]) / partner["meas"]["sigma_ap"])
                # Real single-epoch flash must be ABSENT on partner plate (z_partner < 3.5 sigma)!
                is_single_epoch = (z_partner < 3.5)
                for thr in (7, 10, 15):
                    if z >= thr:
                        pair_raw[thr] += 1
                        if is_single_epoch:
                            pair_vet[thr] += 1

        for thr in (7, 10, 15):
            tot_raw[thr] += pair_raw[thr]
            tot_vetted[thr] += pair_vet[thr]
        clean_gaia = (rec["gaia_rows"] < 50000)
        if clean_gaia:
            n_clean_plates += 2
            for thr in (7, 10, 15):
                tot_clean_raw[thr] += pair_raw[thr]
                tot_clean_vet[thr] += pair_vet[thr]

        # Injection calibration on plate A ONLY (single-epoch flash present on A, absent on B!)
        rng = np.random.default_rng(20261216 + idx * 1009)
        coords = np.arange(26, nx - 26, 29.0)
        gx, gy = np.meshgrid(coords, coords, indexing="xy")
        ix = gx.ravel() + rng.uniform(-2, 2, size=gx.size)
        iy = gy.ravel() + rng.uniform(-2, 2, size=gy.size)
        ira = np.empty(ix.size); idec = np.empty(ix.size)
        bx = np.empty(ix.size); by = np.empty(ix.size)
        for k in range(ix.size):
            ira[k], idec[k] = anA["wcs"].p2w(ix[k], iy[k])
            bx[k], by[k] = anB["wcs"].w2p(ira[k], idec[k])
        iu = L.unit_vectors(ira, idec)
        gsep = L._chord_to_arcsec(ga["tree"].query(iu)[0])
        dsepA = cKDTree(anA["xy"]).query(np.column_stack((ix, iy)))[0]
        dsepB = cKDTree(anB["xy"]).query(np.column_stack((bx, by)))[0]
        inB = (bx >= 20) & (bx < nx - 20) & (by >= 20) & (by < ny - 20)
        vidx = np.where(inB & (gsep >= 6.0) & (dsepA >= 14.0) & (dsepB >= 14.0))[0]
        pick = vidx[rng.permutation(vidx.size)[:min(240, vidx.size)]]
        iG = rng.uniform(12.0, 18.5, size=pick.size)
        modA = arrA.copy()
        PH = 12; pmax = float(np.max(arrA))
        injs = []
        for ni, k in enumerate(pick):
            gv = float(iG[ni])
            amp = float(10.0 ** (anA["cal"]["logA"] - np.log10(1.0 + 10.0 ** (0.4 * (gv - anA["cal"]["G0"])))))
            bn = "bright" if gv < 14.5 else ("mid" if gv < 16.5 else "faint")
            cx, cy = int(round(ix[k])), int(round(iy[k]))
            modA[cy-PH:cy+PH+1, cx-PH:cx+PH+1] += amp * anA["cal"]["bank"][bn]
            injs.append((cx, cy, float(bx[k]), float(by[k]), gv))
        np.minimum(modA, pmax, out=modA)
        anA_mod = analyze_one(modA, HA, ga, wcs=anA["wcs"], cal=anA["cal"])
        tA = cKDTree(anA_mod["xy"])
        b_n = b_r7 = b_r7_sn = b_r10_sn = 0
        for cx, cy, bxp, byp, gv in injs:
            dd, jj = tA.query([cx, cy])
            det = (dd <= 2.5)
            r7 = bool(det and anA_mod["morph_ok"][jj] and anA_mod["z_own"][jj] >= 7.0)
            r10 = bool(det and anA_mod["morph_ok"][jj] and anA_mod["z_own"][jj] >= 10.0)
            ixp, iyp = int(round(bxp)), int(round(byp))
            zp = float(np.max(anB["meas"]["conv_ap"][iyp-1:iyp+2, ixp-1:ixp+2]) / anB["meas"]["sigma_ap"])
            sn_ok = (zp < 3.5)
            bi = min(int((gv - 12.0) / 0.5), len(agg_curve) - 1)
            agg_curve[bi]["n"] += 1
            agg_curve[bi]["rec7"] += int(r7); agg_curve[bi]["rec10"] += int(r10)
            agg_curve[bi]["rec7_sn"] += int(r7 and sn_ok); agg_curve[bi]["rec10_sn"] += int(r10 and sn_ok)
            if 12.0 <= gv <= 16.0:
                b_n += 1; b_r7 += int(r7); b_r7_sn += int(r7 and sn_ok); b_r10_sn += int(r10 and sn_ok)

        pr = dict(
            pair=pk, ptype=rec["ptype"], hemi=rec["hemi"], date=rec["a_date"],
            dt_min=rec["dt_min"], clean_gaia=clean_gaia, gaia_rows=rec["gaia_rows"],
            wcs_med_as=[round(anA["cal"]["med_res"], 3), round(anB["cal"]["med_res"], 3)],
            sat_G0=[round(anA["cal"]["G0"], 2), round(anB["cal"]["G0"], 2)],
            raw_cands_2plates=pair_raw, vetted_single_epoch_2plates=pair_vet,
            inj_n=len(injs), G12_16_rec7_sn=round(b_r7_sn / b_n, 4) if b_n else None,
            G12_16_rec10_sn=round(b_r10_sn / b_n, 4) if b_n else None,
        )
        pair_results.append(pr)
        tag = "CLEAN" if clean_gaia else "GAL_PLANE_50K"
        print(f"PAIR {pk:16s} ({rec['ptype']:5s},{rec['hemi']},{tag:13s}) wcs={pr['wcs_med_as']} "
              f"G12-16 sn_rec@7s={b_r7_sn}/{b_n}({b_r7_sn/b_n*100:.1f}%) @10s={b_r10_sn/b_n*100:.1f}% | "
              f"raw->vetted(7/10/15s): {pair_raw[7]}->{pair_vet[7]} / {pair_raw[10]}->{pair_vet[10]} / {pair_raw[15]}->{pair_vet[15]}", flush=True)

    print("\n=== SAME-NIGHT VETTING SUMMARY (PER 0.11 deg^2 CUTOUT PLATE) ===")
    print(f"  ALL 16 plates (incl 4 crowded Gal-plane): raw 7/10/15s = {tot_raw[7]}/{tot_raw[10]}/{tot_raw[15]} -> vetted = {tot_vetted[7]}/{tot_vetted[10]}/{tot_vetted[15]}")
    print(f"  CLEAN {n_clean_plates} plates (non-Gal-plane)       : raw 7/10/15s = {tot_clean_raw[7]}/{tot_clean_raw[10]}/{tot_clean_raw[15]} -> vetted = {tot_clean_vet[7]}/{tot_clean_vet[10]}/{tot_clean_vet[15]}")
    for thr in (7, 10, 15):
        red = (1.0 - tot_vetted[thr] / max(tot_raw[thr], 1)) * 100.0
        red_c = (1.0 - tot_clean_vet[thr] / max(tot_clean_raw[thr], 1)) * 100.0
        print(f"    @{thr:2d}sigma: all reduction={red:.1f}% ({tot_vetted[thr]/16:.2f}/cutout) | clean reduction={red_c:.1f}% ({tot_clean_vet[thr]/n_clean_plates:.2f}/cutout)")

    print("\n=== AGGREGATE SINGLE-EPOCH INJECTION RECOVERY (WITH SAME-NIGHT PARTNER VETO) ===")
    for c in agg_curve:
        c["rec7_sn_rate"] = round(c["rec7_sn"] / c["n"], 4) if c["n"] else None
        c["rec10_sn_rate"] = round(c["rec10_sn"] / c["n"], 4) if c["n"] else None
        print(f"  G=[{c['g_lo']:4.1f},{c['g_hi']:4.1f}]: n={c['n']:3d} rec7={c['rec7']/c['n']*100:5.1f}% "
              f"rec7+SN={c['rec7_sn']/c['n']*100:5.1f}% rec10+SN={c['rec10_sn']/c['n']*100:5.1f}%")

    out = dict(
        pairs=pair_results,
        summary_all16=dict(raw=tot_raw, vetted=tot_vetted),
        summary_clean12=dict(n_plates=n_clean_plates, raw=tot_clean_raw, vetted=tot_clean_vet),
        sensitivity_curve=agg_curve,
    )
    json.dump(out, open("outputs/dasch_same_night_pilot.json", "w"), indent=1)
    print("WROTE outputs/dasch_same_night_pilot.json")

if __name__ == "__main__":
    main()
