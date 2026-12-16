#!/usr/bin/env python3
"""Dense 180-point full-ecliptic Harvard DASCH DR7 census (6 deg lon x 3 lat: -8, 0, +8 deg)
for dual-hemisphere pre-Sputnik search:
  - Southern Hemisphere (Boyden -29.04 S / Arequipa -16.37 S): a (0.60m), adh (0.81m), mf (0.25m)
  - Northern Hemisphere (Oak Ridge +42.51 N / Cambridge +42.38 N): mc (0.40m), h (0.60m), j (0.60m, ref only)
Computes exact 21-instant topocentric AND geocentric Earth-shadow share (including solar penumbra
& Danjon 1/85 atmosphere), Sun altitude, field altitude, and same-night overlapping pairs.
Checkpoints raw API rows to data/dasch_census/raw_points.jsonl so reruns are instant."""
import hashlib, json, math, os, time, urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np

URL = "https://api.starglass.cfa.harvard.edu/public/dasch/dr7/queryexps"
TARGET_SERIES = {"a", "mc", "adh", "mf", "h", "j"}
CKPT_PATH = "data/dasch_census/raw_points.jsonl"
os.makedirs("data/dasch_census", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

RE_KM = 6371.0
RE_DANJON_KM = RE_KM * (1.0 + 1.0 / 85.0)
RGEO_KM = 42164.0
RSUN_KM = 695700.0
AU_KM = 149597870.7

# Exact site history (lat_deg, lon_deg_east, hemisphere)
def site_for(ser, yr):
    if ser == "adh":
        return -29.0383, 26.4042, "S"
    if ser in ("a", "mf"):
        if yr < 1927.5:
            return -16.3740, -71.5400, "S"
        return -29.0383, 26.4042, "S"
    if ser in ("mc", "h", "j"):
        if yr < 1932.5:
            return 42.3814, -71.1281, "N"
        return 42.5053, -71.5583, "N"
    return 42.5053, -71.5583, "N"

FOV_HALF_DEG = {"a": 3.0, "mc": 3.0, "adh": 2.4, "mf": 4.0, "h": 1.8, "j": 3.5}

def ecliptic_to_icrs(lam_deg, beta_deg):
    eps = math.radians(23.4393)
    lam = math.radians(lam_deg); bet = math.radians(beta_deg)
    x = math.cos(bet) * math.cos(lam)
    y = math.cos(bet) * math.sin(lam) * math.cos(eps) - math.sin(bet) * math.sin(eps)
    z = math.cos(bet) * math.sin(lam) * math.sin(eps) + math.sin(bet) * math.cos(eps)
    return math.degrees(math.atan2(y, x)) % 360.0, math.degrees(math.asin(max(-1.0, min(1.0, z))))

def query_point(pt):
    lam, bet = pt
    ra, dec = ecliptic_to_icrs(lam, bet)
    body = json.dumps({"ra_deg": round(ra, 4), "dec_deg": round(dec, 4),
                       "midpoint_max": "1957-10-04T00:00:00Z"}).encode("utf-8")
    req = urllib.request.Request(URL, data=body,
                                 headers={"Content-Type": "application/json", "User-Agent": "Mozilla/5.0"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=50) as r:
                arr = json.loads(r.read().decode("utf-8", errors="ignore"))
            break
        except Exception as e:
            if attempt == 3:
                return pt, [], str(e)
            time.sleep(1.5 * (attempt + 1))
    if not arr:
        return pt, [], None
    header = arr[0].split(",")
    idx = {k: i for i, k in enumerate(header)}
    kept = []
    for line in arr[1:]:
        parts = line.split(",")
        if len(parts) < 12:
            continue
        ser = parts[idx["series"]]
        if ser not in TARGET_SERIES:
            continue
        kept.append([
            ser, parts[idx["platenum"]], parts[idx["expnum"]], parts[idx["solnum"]],
            parts[idx["class"]], parts[idx["ra"]], parts[idx["dec"]],
            parts[idx["exptime"]], parts[idx["expdate"]],
            parts[idx["limMagApass"]] if "limMagApass" in idx else "",
            parts[idx["limMagAtlas"]] if "limMagAtlas" in idx else "",
            parts[idx["mosnum"]] if "mosnum" in idx else "0",
            parts[idx["scannum"]] if "scannum" in idx else "0",
        ])
    return pt, kept, None

def iso_to_jd(s):
    if not s or len(s) < 10:
        return None, None
    try:
        y = int(s[0:4]); m = int(s[5:7]); d = int(s[8:10])
        hh = int(s[11:13]) if len(s) >= 13 else 0
        mm = int(s[14:16]) if len(s) >= 16 else 0
        ss = float(s[17:].rstrip("Z")) if len(s) > 17 else 0.0
        day = d + (hh + mm / 60.0 + ss / 3600.0) / 24.0
        if m <= 2:
            y -= 1; m += 12
        A = y // 100; B = 2 - A + A // 4
        jd = int(365.25 * (y + 4716)) + int(30.6001 * (m + 1)) + day + B - 1524.5
        return jd, 2000.0 + (jd - 2451545.0) / 365.25
    except Exception:
        return None, None

def circle_overlap_fraction(r1, r2, d):
    """Fraction of circle r1 (Sun) occulted by circle r2 (Earth) at separation d."""
    if d >= r1 + r2:
        return 0.0
    if d <= abs(r2 - r1):
        return 1.0 if r2 >= r1 else (r2 * r2) / (r1 * r1)
    a1 = math.acos(max(-1.0, min(1.0, (d * d + r1 * r1 - r2 * r2) / (2 * d * r1))))
    a2 = math.acos(max(-1.0, min(1.0, (d * d + r2 * r2 - r1 * r1) / (2 * d * r2))))
    area = r1 * r1 * a1 + r2 * r2 * a2 - 0.5 * math.sqrt(max(0.0, (-d + r1 + r2) * (d + r1 - r2) * (d - r1 + r2) * (d + r1 + r2)))
    return area / (math.pi * r1 * r1)

def shadow_21_instants(jd_mid, exptime_min, ra_deg, dec_deg, lat_deg, lon_deg, fov_half_deg):
    """Exact 21-instant topocentric & geocentric GEO shadow fraction at plate center,
    plus max shadow over a 5-point cross (center + 4 corners at +-fov_half_deg*0.7) for overlap."""
    dt_days = max(exptime_min, 1.0) / 1440.0
    jds = jd_mid + np.linspace(-0.5 * dt_days, 0.5 * dt_days, 21)
    lat = math.radians(lat_deg); lon = math.radians(lon_deg)
    ra = math.radians(ra_deg); dec = math.radians(dec_deg)
    los = np.array([math.cos(dec) * math.cos(ra), math.cos(dec) * math.sin(ra), math.sin(dec)])
    # Also 4 edge vectors at +-0.7*fov_half in RA/Dec for shadow-overlap detection
    off = math.radians(fov_half_deg * 0.7)
    cosd = max(math.cos(dec), 0.1)
    edge_los = [los]
    for dr, dd in [(off / cosd, 0), (-off / cosd, 0), (0, off), (0, -off)]:
        r2, d2 = ra + dr, max(-math.pi / 2 + 1e-4, min(math.pi / 2 - 1e-4, dec + dd))
        edge_los.append(np.array([math.cos(d2) * math.cos(r2), math.cos(d2) * math.sin(r2), math.sin(d2)]))
    edge_los = np.stack(edge_los)  # (5, 3)

    s_topo_sum = 0.0; s_geo_sum = 0.0; s_edge_max = 0.0
    sun_alt_mid = 0.0; field_alt_mid = 0.0

    for k, jd in enumerate(jds):
        n = jd - 2451545.0
        L = math.radians((280.460 + 0.9856474 * n) % 360.0)
        g = math.radians((357.528 + 0.9856003 * n) % 360.0)
        lam = L + math.radians(1.915 * math.sin(g) + 0.020 * math.sin(2 * g))
        eps = math.radians(23.439 - 0.0000004 * n)
        sun = np.array([math.cos(lam), math.cos(eps) * math.sin(lam), math.sin(eps) * math.sin(lam)])
        gmst = math.radians((280.46061837 + 360.98564736629 * n) % 360.0)
        lst = gmst + lon
        obs = RE_KM * np.array([math.cos(lat) * math.cos(lst), math.cos(lat) * math.sin(lst), math.sin(lat)])
        if k == 10:
            zen = obs / RE_KM
            sun_alt_mid = math.degrees(math.asin(max(-1.0, min(1.0, float(np.dot(zen, sun))))))
            field_alt_mid = math.degrees(math.asin(max(-1.0, min(1.0, float(np.dot(zen, los))))))

        # Center topocentric
        b = float(np.dot(obs, los)); c = RE_KM * RE_KM - RGEO_KM * RGEO_KM
        t = -b + math.sqrt(b * b - c)
        P = obs + t * los
        proj = float(np.dot(P, sun))
        if proj < 0:
            perp = float(np.linalg.norm(P - proj * sun))
            # Angular radii of Sun and Earth seen from P (approx distance to Earth = RGEO)
            r_sun = RSUN_KM / AU_KM
            r_earth = RE_DANJON_KM / max(-proj, 1.0)
            sep_ang = perp / max(-proj, 1.0)
            s_topo_sum += circle_overlap_fraction(r_sun, r_earth, sep_ang)

        # Center geocentric
        Pg = RGEO_KM * los
        proj_g = float(np.dot(Pg, sun))
        if proj_g < 0:
            perp_g = float(np.linalg.norm(Pg - proj_g * sun))
            r_sun = RSUN_KM / AU_KM
            r_earth = RE_DANJON_KM / max(-proj_g, 1.0)
            sep_ang = perp_g / max(-proj_g, 1.0)
            s_geo_sum += circle_overlap_fraction(r_sun, r_earth, sep_ang)

        # 5-point field overlap check at start, mid, end (k in 0, 10, 20)
        if k in (0, 10, 20):
            bs = edge_los @ obs
            ts = -bs + np.sqrt(bs * bs - c)
            Ps = obs[None, :] + ts[:, None] * edge_los
            projs = Ps @ sun
            for p_i in range(5):
                if projs[p_i] < 0:
                    perp_i = float(np.linalg.norm(Ps[p_i] - projs[p_i] * sun))
                    r_sun = RSUN_KM / AU_KM
                    r_earth = RE_DANJON_KM / max(-float(projs[p_i]), 1.0)
                    f = circle_overlap_fraction(r_sun, r_earth, perp_i / max(-float(projs[p_i]), 1.0))
                    if f > s_edge_max:
                        s_edge_max = f

    return s_topo_sum / 21.0, s_geo_sum / 21.0, s_edge_max, sun_alt_mid, field_alt_mid

def main():
    t0 = time.time()
    pts = [(lam, bet) for lam in range(0, 360, 6) for bet in (-8.0, 0.0, 8.0)]
    done_pts = {}
    if os.path.exists(CKPT_PATH):
        with open(CKPT_PATH) as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    done_pts[tuple(rec["pt"])] = rec["rows"]
    todo = [pt for pt in pts if pt not in done_pts]
    print(f"Total grid={len(pts)}, cached={len(done_pts)}, todo={len(todo)}", flush=True)

    errors = 0
    if todo:
        with open(CKPT_PATH, "a") as fout:
            with ThreadPoolExecutor(max_workers=10) as ex:
                futs = {ex.submit(query_point, pt): pt for pt in todo}
                done_n = 0
                for f in as_completed(futs):
                    pt, rows, err = f.result()
                    done_n += 1
                    if err:
                        errors += 1
                        print(f"  ERR {pt}: {err}", flush=True)
                    else:
                        done_pts[pt] = rows
                        fout.write(json.dumps({"pt": list(pt), "rows": rows}) + "\n")
                        fout.flush()
                    if done_n % 30 == 0 or done_n == len(todo):
                        print(f"  progress {done_n}/{len(todo)} ({time.time()-t0:.1f}s, errs={errors})", flush=True)

    # Deduplicate by (series, platenum, expnum)
    unique = {}
    for rows in done_pts.values():
        for r in rows:
            key = (r[0], r[1], r[2])
            if key not in unique:
                unique[key] = r
    print(f"Deduplicated unique pre-Sputnik exposures: {len(unique)} ({time.time()-t0:.1f}s)", flush=True)

    parsed = []
    for r in unique.values():
        ser, pnum, expnum, solnum, cls, ra_s, dec_s, exp_s, expdate, limA, limAt, mosnum, scannum = r
        jd, yr = iso_to_jd(expdate)
        if jd is None or jd >= 2436115.5:
            continue
        try:
            ra = float(ra_s); dec = float(dec_s)
        except Exception:
            continue
        exptime = float(exp_s) if exp_s else 0.0
        lim = None
        for ls in (limAt, limA):
            try:
                v = float(ls)
                if 6.0 < v < 23.0:
                    lim = v; break
            except Exception:
                pass
        lat, lon, hemi = site_for(ser, yr)
        s_topo, s_geo, s_edge_max, sun_alt, field_alt = shadow_21_instants(
            jd, exptime, ra, dec, lat, lon, FOV_HALF_DEG[ser]
        )
        parsed.append(dict(
            ser=ser, hemi=hemi, plate_id=f"{ser}{int(pnum):05d}", pnum=int(pnum),
            expnum=int(expnum), solnum=int(solnum), mosnum=int(mosnum), cls=cls,
            ra=round(ra, 5), dec=round(dec, 5), exptime_min=round(exptime, 1),
            expdate=expdate, jd=round(jd, 6), yr=round(yr, 4),
            lim_mag=round(lim, 2) if lim is not None else None,
            s_topo=round(s_topo, 4), s_geo=round(s_geo, 4),
            s_edge_max=round(s_edge_max, 4),
            sun_alt=round(sun_alt, 2), field_alt=round(field_alt, 2),
            eligible_dark=bool(sun_alt < -12.0 and field_alt > 10.0),
        ))

    # Summarize per series & hemisphere
    stats = {}
    for ser in sorted(TARGET_SERIES):
        sub = [x for x in parsed if x["ser"] == ser and x["eligible_dark"]]
        if not sub: continue
        lims = [x["lim_mag"] for x in sub if x["lim_mag"] is not None]
        n_all = len(sub)
        n_sh_ov = sum(1 for x in sub if x["s_edge_max"] >= 0.05)
        n_sh_ctr = sum(1 for x in sub if x["s_topo"] >= 0.25)
        n_sh_full = sum(1 for x in sub if x["s_topo"] >= 0.75)
        # Strong parallax contrast: |s_topo - s_geo| >= 0.50!
        n_par = sum(1 for x in sub if abs(x["s_topo"] - x["s_geo"]) >= 0.50)
        n_topo_only = sum(1 for x in sub if x["s_topo"] >= 0.50 and x["s_geo"] <= 0.10)
        n_geo_only = sum(1 for x in sub if x["s_geo"] >= 0.50 and x["s_topo"] <= 0.10)
        n_30m_sh = sum(1 for x in sub if x["exptime_min"] >= 30.0 and x["s_edge_max"] >= 0.05)
        n_49_sh = sum(1 for x in sub if x["yr"] >= 1949.0 and x["s_edge_max"] >= 0.05)
        stats[ser] = dict(
            hemi=sub[0]["hemi"], n_eligible_dark=n_all,
            n_shadow_overlap=n_sh_ov, n_shadow_center_ge25=n_sh_ctr, n_shadow_full_ge75=n_sh_full,
            n_parallax_diff_ge50=n_par, n_topo_only=n_topo_only, n_geo_only=n_geo_only,
            n_30m_shadow=n_30m_sh, n_1949_57_shadow=n_49_sh,
            med_lim_mag=round(float(np.median(lims)), 2) if lims else None,
            p90_lim_mag=round(float(np.percentile(lims, 90)), 2) if lims else None,
        )
        print(f"  {ser:4s} ({sub[0]['hemi']}): dark={n_all:5d} | sh_ov={n_sh_ov:4d} (ctr>=25%={n_sh_ctr:4d}, full>=75%={n_sh_full:3d}) "
              f"| PARALLAX(|t-g|>=0.5)={n_par:3d} (topo_only={n_topo_only:3d}, geo_only={n_geo_only:3d}) "
              f"| 30m_sh={n_30m_sh:4d} | 49-57_sh={n_49_sh:3d} | lim={stats[ser]['med_lim_mag']}/{stats[ser]['p90_lim_mag']}", flush=True)

    # Same-night pairs (strictly dark eligible, <= 4h, <= 2.5 deg separation)
    by_night = {}
    for x in parsed:
        if x["eligible_dark"] and x["ser"] in ("a", "mc", "mf", "adh"):
            by_night.setdefault(int(round(x["jd"])), []).append(x)

    same_night_pairs = []
    pair_summary = {}
    for nid, lst in by_night.items():
        if len(lst) < 2: continue
        for i in range(len(lst)):
            for j in range(i + 1, len(lst)):
                a, b = lst[i], lst[j]
                if a["plate_id"] == b["plate_id"]: continue
                dt_min = abs(a["jd"] - b["jd"]) * 1440.0
                if dt_min > 240.0: continue
                dra = ((a["ra"] - b["ra"] + 180) % 360 - 180) * math.cos(math.radians(0.5 * (a["dec"] + b["dec"])))
                sep = math.hypot(dra, a["dec"] - b["dec"])
                if sep > 2.5: continue
                # Ensure same hemisphere
                if a["hemi"] != b["hemi"]: continue
                ptype = "+".join(sorted([a["ser"], b["ser"]]))
                is_sh = (a["s_edge_max"] >= 0.05) or (b["s_edge_max"] >= 0.05)
                is_sunlit = (a["s_edge_max"] == 0.0) and (b["s_edge_max"] == 0.0)
                overlap_exp = dt_min < 0.5 * (a["exptime_min"] + b["exptime_min"])
                pair_summary.setdefault(ptype, dict(total=0, shadow=0, sunlit=0, overlap_exp=0, overlap_exp_shadow=0))
                pair_summary[ptype]["total"] += 1
                if is_sh: pair_summary[ptype]["shadow"] += 1
                if is_sunlit: pair_summary[ptype]["sunlit"] += 1
                if overlap_exp:
                    pair_summary[ptype]["overlap_exp"] += 1
                    if is_sh: pair_summary[ptype]["overlap_exp_shadow"] += 1
                same_night_pairs.append(dict(
                    ptype=ptype, hemi=a["hemi"],
                    a=a["plate_id"], b=b["plate_id"],
                    a_sol=a["solnum"], b_sol=b["solnum"],
                    a_ser=a["ser"], b_ser=b["ser"],
                    ra=round(0.5 * (a["ra"] + b["ra"]), 5), dec=round(0.5 * (a["dec"] + b["dec"]), 5),
                    sep_deg=round(sep, 3), dt_min=round(dt_min, 1),
                    a_exp=a["exptime_min"], b_exp=b["exptime_min"],
                    a_lim=a["lim_mag"], b_lim=b["lim_mag"],
                    a_yr=a["yr"], b_yr=b["yr"], a_date=a["expdate"][:10],
                    a_s_topo=a["s_topo"], b_s_topo=b["s_topo"],
                    a_s_geo=a["s_geo"], b_s_geo=b["s_geo"],
                    is_shadow=is_sh, is_sunlit=is_sunlit, overlap_exp=overlap_exp,
                ))

    print("\n=== SAME-NIGHT PAIRS (<=4h, <=2.5 deg, dark-eligible, a/mc/mf/adh) ===", flush=True)
    for pt, d in sorted(pair_summary.items(), key=lambda x: -x[1]["total"]):
        print(f"  {pt:8s}: total={d['total']:4d} | shadow={d['shadow']:4d} | sunlit={d['sunlit']:4d} "
              f"| simult_overlap={d['overlap_exp']:3d} (shadow={d['overlap_exp_shadow']:3d})", flush=True)

    # Save full catalog & pairs to data/dasch_census/ and summary to outputs/
    with open("data/dasch_census/exposures_full_ecliptic.json", "w") as f:
        json.dump(parsed, f)
    with open("data/dasch_census/same_night_pairs_full_ecliptic.json", "w") as f:
        json.dump(same_night_pairs, f)
    exp_sha = hashlib.sha256(open("data/dasch_census/exposures_full_ecliptic.json", "rb").read()).hexdigest()
    pair_sha = hashlib.sha256(open("data/dasch_census/same_night_pairs_full_ecliptic.json", "rb").read()).hexdigest()

    summary = dict(
        date="2026-12-16", grid_points=len(pts), query_errors=errors,
        total_unique_pre57=len(parsed),
        exposures_sha256=exp_sha, same_night_pairs_sha256=pair_sha,
        series_stats=stats, same_night_pair_summary=pair_summary,
    )
    json.dump(summary, open("outputs/dasch_full_ecliptic_summary.json", "w"), indent=1)
    print(f"\nDONE in {time.time()-t0:.1f}s. Exposures SHA256={exp_sha[:16]}, Pairs SHA256={pair_sha[:16]}", flush=True)

if __name__ == "__main__":
    main()
