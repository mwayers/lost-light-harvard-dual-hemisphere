#!/usr/bin/env python3
"""
Stage 3 Step 2: Fetch deduplicated 2x2 deg Gaia DR3 tiles (G < 21.0) into
compact Snappy Parquet files under data/stage3_blind/gaia_tiles/.
Resumable, atomic temp-file writes, multi-mirror fallback, polite concurrency.
"""
import argparse, concurrent.futures, io, json, os, sys, time, urllib.parse, urllib.request
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
QUEUE_PATH = ROOT / "data/stage3_blind/gaia_tile_queue.json"
TILE_DIR = ROOT / "data/stage3_blind/gaia_tiles"
TILE_DIR.mkdir(parents=True, exist_ok=True)

MIRRORS = [
    ("ESA", "https://gea.esac.esa.int/tap-server/tap/sync",
     "SELECT ra,dec,phot_g_mean_mag,pmra,pmdec FROM gaiadr3.gaia_source "
     "WHERE ra >= {ra_lo} AND ra < {ra_hi} AND dec >= {dec_lo} AND dec < {dec_hi} AND phot_g_mean_mag < 21.0"),
    ("ARI", "https://gaia.ari.uni-heidelberg.de/tap/sync",
     "SELECT ra,dec,phot_g_mean_mag,pmra,pmdec FROM gaiadr3.gaia_source "
     "WHERE ra >= {ra_lo} AND ra < {ra_hi} AND dec >= {dec_lo} AND dec < {dec_hi} AND phot_g_mean_mag < 21.0"),
    ("VizieR", "https://tapvizier.cds.unistra.fr/TAPVizieR/tap/sync",
     'SELECT RA_ICRS,DE_ICRS,Gmag,pmRA,pmDE FROM "I/355/gaiadr3" '
     'WHERE RA_ICRS >= {ra_lo} AND RA_ICRS < {ra_hi} AND DE_ICRS >= {dec_lo} AND DE_ICRS < {dec_hi} AND Gmag < 21.0'),
]


def fetch_one_tile(tile, mirror_order):
    tid = tile["tile_id"]
    out = TILE_DIR / f"{tid}.parquet"
    if out.exists() and out.stat().st_size > 200:
        return tid, "cached", 0, 0.0

    last_err = None
    for attempt in range(4):
        name, url, tmpl = MIRRORS[mirror_order[attempt % len(mirror_order)]]
        adql = tmpl.format(**tile)
        q = urllib.parse.urlencode({
            "REQUEST": "doQuery",
            "LANG": "ADQL",
            "FORMAT": "csv",
            "MAXREC": "500000",
            "QUERY": adql,
        })
        t0 = time.time()
        try:
            req = urllib.request.Request(f"{url}?{q}", headers={"User-Agent": "LostLight-Stage3/1.0"})
            with urllib.request.urlopen(req, timeout=90) as r:
                raw = r.read()
            df = pd.read_csv(io.BytesIO(raw))
            if df.shape[1] != 5:
                raise ValueError(f"Unexpected columns from {name}: {list(df.columns)}")
            df.columns = ["ra", "dec", "g", "pmra", "pmdec"]
            df["ra"] = df["ra"].astype(np.float64)
            df["dec"] = df["dec"].astype(np.float64)
            df["g"] = df["g"].astype(np.float32)
            df["pmra"] = df["pmra"].fillna(0.0).astype(np.float32)
            df["pmdec"] = df["pmdec"].fillna(0.0).astype(np.float32)
            tmp = TILE_DIR / f".{tid}.tmp.{os.getpid()}.parquet"
            df.to_parquet(tmp, index=False, compression="snappy")
            os.replace(tmp, out)
            return tid, f"ok:{name}", len(df), time.time() - t0
        except Exception as e:
            last_err = f"{name}:{e}"
            time.sleep(1.5 * (attempt + 1))
    return tid, f"ERR:{last_err}", 0, 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier-a-only", action="store_true", help="Fetch only Tier A tiles first")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--mirrors", default="0,1,2", help="Comma-separated mirror indices (0=ESA,1=ARI,2=VizieR)")
    args = ap.parse_args()

    qdata = json.loads(QUEUE_PATH.read_text())
    tiles = [t for t in qdata["tiles"] if (not args.tier_a_only or t["tier_a"])]
    mirror_ids = [int(x) for x in args.mirrors.split(",")]

    todo = [t for t in tiles if not ((TILE_DIR / f"{t['tile_id']}.parquet").exists() and (TILE_DIR / f"{t['tile_id']}.parquet").stat().st_size > 200)]
    print(f"Gaia tiles requested={len(tiles)}, already_cached={len(tiles)-len(todo)}, todo={len(todo)}, workers={args.workers}, mirrors={mirror_ids}", flush=True)
    if not todo:
        print("All requested Gaia tiles already cached!", flush=True)
        return

    t_start = time.time()
    done = 0
    errs = 0
    tot_rows = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {}
        for i, t in enumerate(todo):
            # Round-robin primary mirror across workers so load spreads cleanly
            order = mirror_ids[i % len(mirror_ids):] + mirror_ids[:i % len(mirror_ids)]
            futs[ex.submit(fetch_one_tile, t, order)] = t["tile_id"]
        for fut in concurrent.futures.as_completed(futs):
            tid, st, nrows, dt = fut.result()
            done += 1
            tot_rows += nrows
            if st.startswith("ERR"):
                errs += 1
                print(f"  [FAIL] {tid}: {st}", flush=True)
            if done % 25 == 0 or done == len(todo):
                elapsed = time.time() - t_start
                rate = done / max(elapsed, 1e-3)
                eta = (len(todo) - done) / max(rate, 1e-3)
                print(f"  [{done}/{len(todo)}] errs={errs} rows={tot_rows:,} elapsed={elapsed:.0f}s rate={rate:.2f} tiles/s ETA={eta/60:.1f}m", flush=True)
    print(f"DONE: {done} tiles processed, {errs} errors, {tot_rows:,} Gaia rows in {(time.time()-t_start)/60:.1f}m", flush=True)


if __name__ == "__main__":
    main()
