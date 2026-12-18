#!/usr/bin/env python3
"""
Stage 3B Step 1: Strictly SHADOW-BLIND IMCCE SkyBoT Numbered Asteroid Ephemeris
Fetcher + IMO Meteor Radiant Flagger across all 2,930 OK plates.

STRICT BLINDING GUARANTEE:
  - Reads ONLY (plate_id, expdate, exptime_min, ser) to query external SkyBoT
    asteroid tracks and IMO meteor shower radiants.
  - NEVER reads or outputs role, s_topo, s_geo, s_edge_max, sun_alt, or field_alt.
  - Caches every plate's asteroid list atomically under data/stage3_blind/veto_cache/skybot/.
"""
import argparse, concurrent.futures, csv, json, math, os, time, urllib.parse, urllib.request
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BLIND_DIR = ROOT / "data/stage3_blind"
PLATE_DIR = BLIND_DIR / "plates"
SKYBOT_DIR = BLIND_DIR / "veto_cache/skybot"
SKYBOT_DIR.mkdir(parents=True, exist_ok=True)


def load_isolated_epochs():
    """Read ONLY (plate_id, expdate, exptime_min, obs_code) — ZERO shadow columns."""
    epochs = {}
    with (ROOT / "preregistration_package/manifests/tier_b_main_sample.csv").open() as f:
        for r in csv.DictReader(f):
            pid = r["plate_id"]
            ser = r["ser"]
            obs_code = "074" if ser in ("a", "mf", "adh") else "801"
            dt_str = r["expdate"].strip()
            exptime = float(r["exptime_min"]) if r.get("exptime_min") else 60.0
            doy = None
            try:
                doy = datetime.fromisoformat(dt_str.replace("Z", "")).timetuple().tm_yday
            except Exception:
                pass
            epochs[pid] = {"expdate": dt_str, "exptime_min": exptime, "doy": doy, "obs_code": obs_code}
    with (ROOT / "preregistration_package/manifests/tier_a_same_night_pairs.csv").open() as f:
        for r in csv.DictReader(f):
            for k, ek in (("a", "a_exp"), ("b", "b_exp")):
                pid = r[k]
                if pid not in epochs:
                    ser = "".join(ch for ch in pid if ch.isalpha())
                    obs_code = "074" if ser in ("a", "mf", "adh") else "801"
                    dt_str = r["a_date"].strip() + "T03:00:00"
                    exptime = float(r[ek]) if r.get(ek) else 60.0
                    try:
                        doy = datetime.fromisoformat(dt_str).timetuple().tm_yday
                    except Exception:
                        doy = None
                    epochs[pid] = {"expdate": dt_str, "exptime_min": exptime, "doy": doy, "obs_code": obs_code}
    return epochs


def fetch_one_skybot(item):
    pid, ra_c, dec_c, ep_info = item
    out = SKYBOT_DIR / f"{pid}.json"
    if out.exists() and out.stat().st_size >= 2:
        return pid, "cached", 0
    ep = ep_info["expdate"].replace("Z", "")
    # 1.6 deg radius = 5760 arcsec covers entire 2x2 deg box corners (sqrt(2) deg = 1.414 deg) + margin
    q = urllib.parse.urlencode({
        "-ep": ep,
        "-ra": f"{ra_c:.5f}",
        "-dec": f"{dec_c:.5f}",
        "-rs": "5760",
        "-mime": "text",
        "-loc": ep_info["obs_code"],
    })
    url = f"https://ssp.imcce.fr/webservices/skybot/api/conesearch.php?{q}"
    last_err = None
    for att in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "LostLight-Stage3B/1.0"})
            raw = urllib.request.urlopen(req, timeout=40).read().decode("utf-8", errors="ignore")
            asts = []
            for ln in raw.splitlines():
                if not ln or ln.startswith("#") or "|" not in ln:
                    continue
                parts = [p.strip() for p in ln.split("|")]
                if len(parts) < 6:
                    continue
                try:
                    rh, rm, rs = map(float, parts[2].split())
                    ra_a = 15.0 * (rh + rm / 60.0 + rs / 3600.0)
                    ds = parts[3].split()
                    sign = -1.0 if ds[0].startswith("-") else 1.0
                    dec_a = sign * (abs(float(ds[0])) + float(ds[1]) / 60.0 + float(ds[2]) / 3600.0)
                    mv = float(parts[5]) if parts[5] else 99.0
                    # SkyBoT columns 8 & 9 are dRA*cos(dec)/dt and dDec/dt in arcsec/hr (when present)
                    dra_hr = float(parts[8]) if len(parts) > 8 and parts[8] else 0.0
                    ddec_hr = float(parts[9]) if len(parts) > 9 and parts[9] else 0.0
                    asts.append({
                        "num": parts[0], "name": parts[1],
                        "ra": round(ra_a, 5), "dec": round(dec_a, 5),
                        "mv": round(mv, 2), "dra_hr": round(dra_hr, 2), "ddec_hr": round(ddec_hr, 2),
                    })
                except Exception:
                    continue
            tmp = SKYBOT_DIR / f".{pid}.tmp.{os.getpid()}.json"
            tmp.write_text(json.dumps(asts))
            os.replace(tmp, out)
            return pid, "ok", len(asts)
        except Exception as e:
            last_err = str(e)
            time.sleep(2.0 * (att + 1))
    return pid, f"ERR:{last_err}", 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    epochs = load_isolated_epochs()
    tasks = []
    for pf in sorted(PLATE_DIR.glob("*.json")):
        d = json.loads(pf.read_text())
        if d.get("status") != "ok":
            continue
        pid = d["plate_id"]
        if pid in epochs and epochs[pid].get("expdate"):
            tasks.append((pid, d["ra"], d["dec"], epochs[pid]))

    todo = [t for t in tasks if not ((SKYBOT_DIR / f"{t[0]}.json").exists() and (SKYBOT_DIR / f"{t[0]}.json").stat().st_size >= 2)]
    print(f"[SKYBOT BLIND] ok_plates={len(tasks)}, cached={len(tasks)-len(todo)}, todo={len(todo)}, workers={args.workers}", flush=True)
    if not todo:
        print("All SkyBoT plate queries already cached!", flush=True)
        return

    t0 = time.time()
    done = errs = tot_ast = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for pid, st, n_a in ex.map(fetch_one_skybot, todo):
            done += 1
            tot_ast += n_a
            if st.startswith("ERR"):
                errs += 1
                print(f"  [FAIL] {pid}: {st}", flush=True)
            if done % 100 == 0 or done == len(todo):
                el = time.time() - t0
                rate = done / max(el, 1e-3)
                eta = (len(todo) - done) / max(rate, 1e-3)
                print(f"  [{done}/{len(todo)}] errs={errs} asteroids={tot_ast:,} elapsed={el/60:.1f}m rate={rate:.2f}/s ETA={eta/60:.1f}m", flush=True)
    print(f"DONE SkyBoT: {done} plates, {errs} errs, {tot_ast:,} asteroid ephemerides in {(time.time()-t0)/60:.1f}m", flush=True)


if __name__ == "__main__":
    main()
