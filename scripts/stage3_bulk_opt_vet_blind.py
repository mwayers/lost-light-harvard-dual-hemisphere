#!/usr/bin/env python3
"""
Stage 3B Step 2: Strictly SHADOW-BLIND Bulk Optical Catalog Vetting
  1. Pan-STARRS DR2 (dec > -30 deg) via STScI MAST /crossmatch/csv (1,000 targets/POST, radius=0.001388 deg)
  2. SkyMapper DR4 (dec <= -30 deg) via spatial 2x2 deg tile cache + local cKDTree (5.0 arcsec)

Covers:
  - ALL 909,646 blinded z >= 10 sigma candidates across Tier A & Tier B (including all 53,273 Tier A vetted 10sigma)
  - Stratified passing z >= 10 sigma injected-flash controls (~50 per OK plate) to measure exact
    Pan-STARRS / SkyMapper dead-area factor on every plate.

STRICT BLINDING GUARANTEE:
  - Reads ONLY blinded Parquet catalogs and data/stage3_blind/plates/*.json.
  - NEVER reads role, s_topo, s_geo, sun_alt, or field_alt.
"""
import argparse, concurrent.futures, io, json, math, os, time, urllib.parse, urllib.request
from pathlib import Path
import numpy as np
import pandas as pd
import requests
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent
BLIND_DIR = ROOT / "data/stage3_blind"
PS1_CHUNK_DIR = BLIND_DIR / "veto_cache/ps1_chunks"
SM_TILE_DIR = BLIND_DIR / "veto_cache/skymapper_tiles"
PS1_CHUNK_DIR.mkdir(parents=True, exist_ok=True)
SM_TILE_DIR.mkdir(parents=True, exist_ok=True)

MAST_URL = "https://catalogs.mast.stsci.edu/api/v0.1/panstarrs/dr2/mean/crossmatch/csv"
SM_URL = "https://api.skymapper.nci.org.au/public/tap/sync"


def unit_vectors(ra_deg, dec_deg):
    ra = np.radians(np.asarray(ra_deg, dtype=np.float64))
    dec = np.radians(np.asarray(dec_deg, dtype=np.float64))
    cd = np.cos(dec)
    return np.column_stack((cd * np.cos(ra), cd * np.sin(ra), np.sin(dec)))


def chord_to_arcsec(d):
    return np.degrees(2.0 * np.arcsin(np.clip(np.asarray(d) * 0.5, 0.0, 1.0))) * 3600.0


def fetch_skymapper_tile(tile):
    ira, idec = tile
    tid = f"sm_{ira:03d}_{idec:+03d}"
    out = SM_TILE_DIR / f"{tid}.parquet"
    if out.exists() and out.stat().st_size > 100:
        return tid, "cached", 0
    adql = (f"SELECT raj2000,dej2000,g_psf,r_psf,i_psf FROM dr4.master "
            f"WHERE raj2000 >= {ira} AND raj2000 < {ira + 2} "
            f"AND dej2000 >= {idec} AND dej2000 < {idec + 2} "
            f"AND (g_psf < 21.5 OR r_psf < 21.5 OR i_psf < 21.5)")
    q = urllib.parse.urlencode({"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "MAXREC": "500000", "QUERY": adql})
    for att in range(4):
        try:
            req = urllib.request.Request(f"{SM_URL}?{q}", headers={"User-Agent": "LostLight-Stage3B/1.0"})
            raw = urllib.request.urlopen(req, timeout=90).read()
            df = pd.read_csv(io.BytesIO(raw))
            if len(df) == 0:
                df = pd.DataFrame(columns=["ra", "dec", "min_mag"])
            else:
                mags = df[["g_psf", "r_psf", "i_psf"]].apply(pd.to_numeric, errors="coerce")
                mags = mags.where((mags > 5.0) & (mags < 25.0))
                out_df = pd.DataFrame({
                    "ra": df["raj2000"].astype(np.float64),
                    "dec": df["dej2000"].astype(np.float64),
                    "min_mag": mags.min(axis=1).astype(np.float32),
                }).dropna(subset=["min_mag"])
                df = out_df
            tmp = SM_TILE_DIR / f".{tid}.tmp.{os.getpid()}.parquet"
            df.to_parquet(tmp, index=False, compression="snappy")
            os.replace(tmp, out)
            return tid, "ok", len(df)
        except Exception as e:
            last_err = str(e)
            time.sleep(2.0 * (att + 1))
    return tid, f"ERR:{last_err}", 0


def run_skymapper_vetting(df_south, workers=4):
    """Fetch all 2x2 deg SkyMapper DR4 tiles covering df_south (dec <= -30) and match within 5.0 arcsec."""
    if len(df_south) == 0:
        return pd.DataFrame(columns=["uid", "opt_n", "opt_min_mag", "opt_min_sep_as"])
    tiles = sorted({(int(math.floor((r % 360.0) / 2.0)) * 2, int(math.floor(d / 2.0)) * 2)
                    for r, d in zip(df_south["ra"], df_south["dec"])})
    # Include neighbor tiles near boundaries (+-0.01 deg)
    tile_set = set(tiles)
    for r, d in zip(df_south["ra"], df_south["dec"]):
        for dr in (-0.01, 0.01):
            for dd in (-0.01, 0.01):
                tile_set.add((int(math.floor(((r + dr) % 360.0) / 2.0)) * 2, int(math.floor((d + dd) / 2.0)) * 2))
    tiles = sorted(tile_set)
    print(f"[SKYMAPPER] {len(df_south):,} south rows (dec <= -30) across {len(tiles)} 2x2 deg tiles", flush=True)
    t0 = time.time()
    errs = 0
    tot_rows = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for i, (tid, st, nr) in enumerate(ex.map(fetch_skymapper_tile, tiles), 1):
            tot_rows += nr
            if st.startswith("ERR"):
                errs += 1
                print(f"  [SM FAIL] {tid}: {st}", flush=True)
            if i % 20 == 0 or i == len(tiles):
                print(f"  [SM {i}/{len(tiles)}] errs={errs} rows={tot_rows:,} elapsed={time.time()-t0:.0f}s", flush=True)

    # Load all southern SkyMapper stars into one KDTree (usually <3M stars -> <1s!)
    dfs = []
    for ira, idec in tiles:
        p = SM_TILE_DIR / f"sm_{ira:03d}_{idec:+03d}.parquet"
        if p.exists():
            d = pd.read_parquet(p)
            if len(d):
                dfs.append(d)
    if not dfs:
        return pd.DataFrame({"uid": df_south["uid"].to_numpy(), "opt_n": 0, "opt_min_mag": np.nan, "opt_min_sep_as": np.nan})
    sm = pd.concat(dfs, ignore_index=True)
    tree = cKDTree(unit_vectors(sm["ra"].to_numpy(), sm["dec"].to_numpy()))
    q_uv = unit_vectors(df_south["ra"].to_numpy(), df_south["dec"].to_numpy())
    # Chord radius for 5.0 arcsec
    r_chord = 2.0 * math.sin(math.radians(5.0 / 3600.0) * 0.5)
    hits = tree.query_ball_point(q_uv, r=r_chord)
    mags = sm["min_mag"].to_numpy(np.float32)
    sm_uv = unit_vectors(sm["ra"].to_numpy(), sm["dec"].to_numpy())

    opt_n = np.zeros(len(df_south), dtype=np.int32)
    opt_mag = np.full(len(df_south), np.nan, dtype=np.float32)
    opt_sep = np.full(len(df_south), np.nan, dtype=np.float32)
    for i, idxs in enumerate(hits):
        if idxs:
            opt_n[i] = len(idxs)
            opt_mag[i] = float(mags[idxs].min())
            d_ch = np.linalg.norm(sm_uv[idxs] - q_uv[i], axis=1).min()
            opt_sep[i] = float(chord_to_arcsec(d_ch))
    return pd.DataFrame({
        "uid": df_south["uid"].to_numpy(np.int64),
        "opt_n": opt_n,
        "opt_min_mag": opt_mag,
        "opt_min_sep_as": opt_sep,
    })


def fetch_ps1_chunk(args_tup):
    scope, idx, chunk_df = args_tup
    out = PS1_CHUNK_DIR / f"{scope}_{idx:04d}.parquet"
    if out.exists() and out.stat().st_size > 100:
        return idx, "cached", 0
    targets = [{"ra": round(float(r.ra), 6), "dec": round(float(r.dec), 6)} for r in chunk_df.itertuples()]
    uids = chunk_df["uid"].to_numpy(np.int64)
    last_err = None
    for att in range(5):
        try:
            r = requests.post(
                MAST_URL,
                json={"targets": targets, "radius": 0.001388, "resolve": False},
                headers={"User-Agent": "LostLight-Stage3B/1.0"},
                timeout=120,
            )
            if r.status_code in (429, 500, 502, 503, 504):
                last_err = f"HTTP {r.status_code}"
                time.sleep(min(45.0, 3.0 * (2 ** att)))
                continue
            r.raise_for_status()
            txt = r.text.strip()
            opt_n = np.zeros(len(uids), dtype=np.int32)
            opt_mag = np.full(len(uids), np.nan, dtype=np.float32)
            opt_sep = np.full(len(uids), np.nan, dtype=np.float32)
            if txt and "\n" in txt:
                dfm = pd.read_csv(io.StringIO(txt), usecols=["_searchID_", "dstArcSec", "nDetections", "gMeanPSFMag", "rMeanPSFMag", "iMeanPSFMag"])
                dfm = dfm[dfm["nDetections"] >= 2]
                if len(dfm):
                    mags = dfm[["gMeanPSFMag", "rMeanPSFMag", "iMeanPSFMag"]].replace(-999.0, np.nan)
                    mags = mags.where((mags > 5.0) & (mags < 25.0))
                    dfm["min_mag"] = mags.min(axis=1)
                    dfm = dfm.dropna(subset=["min_mag"])
                    if len(dfm):
                        grp = dfm.groupby("_searchID_", sort=False).agg(
                            n=("min_mag", "count"),
                            min_mag=("min_mag", "min"),
                            min_sep=("dstArcSec", "min"),
                        )
                        sids = grp.index.to_numpy(dtype=np.int64)
                        valid = (sids >= 0) & (sids < len(uids))
                        sids = sids[valid]
                        opt_n[sids] = grp["n"].to_numpy(np.int32)[valid]
                        opt_mag[sids] = grp["min_mag"].to_numpy(np.float32)[valid]
                        opt_sep[sids] = grp["min_sep"].to_numpy(np.float32)[valid]
            res = pd.DataFrame({"uid": uids, "opt_n": opt_n, "opt_min_mag": opt_mag, "opt_min_sep_as": opt_sep})
            tmp = PS1_CHUNK_DIR / f".{scope}_{idx:04d}.tmp.{os.getpid()}.parquet"
            res.to_parquet(tmp, index=False, compression="snappy")
            os.replace(tmp, out)
            return idx, "ok", int((opt_n > 0).sum())
        except Exception as e:
            last_err = str(e)
            time.sleep(min(45.0, 3.0 * (att + 1)))
    return idx, f"ERR:{last_err}", 0


def run_ps1_chunks(scope, df_north, chunk_size=1000, workers=4):
    n_chunks = (len(df_north) + chunk_size - 1) // chunk_size
    jobs = [(scope, i, df_north.iloc[i * chunk_size:(i + 1) * chunk_size]) for i in range(n_chunks)]
    todo = [j for j in jobs if not ((PS1_CHUNK_DIR / f"{scope}_{j[1]:04d}.parquet").exists() and (PS1_CHUNK_DIR / f"{scope}_{j[1]:04d}.parquet").stat().st_size > 100)]
    print(f"[PS1 {scope}] rows={len(df_north):,}, chunks={n_chunks}, cached={n_chunks-len(todo)}, todo={len(todo)}, workers={workers}", flush=True)
    t0 = time.time()
    errs = 0
    tot_hits = 0
    if todo:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            for done, (idx, st, nh) in enumerate(ex.map(fetch_ps1_chunk, todo), 1):
                tot_hits += nh
                if st.startswith("ERR"):
                    errs += 1
                    print(f"  [PS1 FAIL] {scope}_{idx:04d}: {st}", flush=True)
                if done % 20 == 0 or done == len(todo):
                    el = time.time() - t0
                    rate = done / max(el, 1e-3)
                    eta = (len(todo) - done) / max(rate, 1e-3)
                    print(f"  [PS1 {scope} {done}/{len(todo)}] errs={errs} hits={tot_hits:,} elapsed={el/60:.1f}m rate={rate:.2f} chunks/s ETA={eta/60:.1f}m", flush=True)
    # Concatenate all chunks for this scope
    parts = [pd.read_parquet(PS1_CHUNK_DIR / f"{scope}_{i:04d}.parquet") for i in range(n_chunks)
             if (PS1_CHUNK_DIR / f"{scope}_{i:04d}.parquet").exists()]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["uid", "opt_n", "opt_min_mag", "opt_min_sep_as"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--chunk-size", type=int, default=1000)
    args = ap.parse_args()

    # 1. Load ALL blinded z >= 10 candidates (909,646 rows!)
    df_all = pd.read_parquet(ROOT / "outputs/stage3_blind_candidates_full.parquet")
    c10 = df_all[df_all["z"] >= 10.0][["plate_id", "cid", "ra", "dec", "z", "g_est"]].reset_index(drop=True)
    c10["uid"] = np.arange(len(c10), dtype=np.int64)
    print(f"Loaded {len(c10):,} blinded z>=10 candidates (dec>-30: {(c10['dec']>-30).sum():,}, dec<=-30: {(c10['dec']<=-30).sum():,})", flush=True)

    # 2. Load stratified passing z>=10 injections (~50 per OK plate -> ~145k controls) to measure exact optical dead area!
    inj_rows = []
    uid_off = 10_000_000
    for pf in sorted((BLIND_DIR / "plates").glob("*.json")):
        d = json.loads(pf.read_text())
        if d.get("status") != "ok":
            continue
        pid = d["plate_id"]
        # Take up to 50 passing z>=10 injections per plate (deterministic order)
        kept = 0
        for ij in d["injections"]:
            if ij["r10"]:
                inj_rows.append((uid_off, pid, ij["ra"], ij["dec"], ij["g_inj"]))
                uid_off += 1
                kept += 1
                if kept >= 50:
                    break
    inj_df = pd.DataFrame(inj_rows, columns=["uid", "plate_id", "ra", "dec", "g_est"])
    print(f"Loaded {len(inj_df):,} passing z>=10 injection controls (dec>-30: {(inj_df['dec']>-30).sum():,}, dec<=-30: {(inj_df['dec']<=-30).sum():,})", flush=True)

    # 3. SkyMapper DR4 for all dec <= -30 (candidates + injections together!)
    sm_in = pd.concat([
        c10[c10["dec"] <= -30.0][["uid", "ra", "dec"]],
        inj_df[inj_df["dec"] <= -30.0][["uid", "ra", "dec"]],
    ], ignore_index=True)
    sm_res = run_skymapper_vetting(sm_in, workers=4)
    sm_res["opt_cat"] = "SkyMapper-DR4"

    # 4. Pan-STARRS DR2 for all dec > -30 (candidates + injections)
    ps1_c10 = run_ps1_chunks("c10", c10[c10["dec"] > -30.0][["uid", "ra", "dec"]], chunk_size=args.chunk_size, workers=args.workers)
    ps1_c10["opt_cat"] = "PS1-DR2"
    ps1_inj = run_ps1_chunks("inj10", inj_df[inj_df["dec"] > -30.0][["uid", "ra", "dec"]], chunk_size=args.chunk_size, workers=args.workers)
    ps1_inj["opt_cat"] = "PS1-DR2"

    # Combine & save raw optical match tables (strictly shadow-blind!)
    opt_cands = pd.concat([ps1_c10, sm_res[sm_res["uid"] < 10_000_000]], ignore_index=True)
    opt_injs = pd.concat([ps1_inj, sm_res[sm_res["uid"] >= 10_000_000]], ignore_index=True)

    c10_out = c10.merge(opt_cands, on="uid", how="left")
    c10_out["veto_opt"] = c10_out["opt_min_mag"].notna() & (c10_out["opt_min_mag"] < c10_out["g_est"] + 2.0)
    c10_out.to_parquet(BLIND_DIR / "opt_vet_candidates_z10.parquet", index=False, compression="snappy")

    inj_out = inj_df.merge(opt_injs, on="uid", how="left")
    inj_out["veto_opt"] = inj_out["opt_min_mag"].notna() & (inj_out["opt_min_mag"] < inj_out["g_est"] + 2.0)
    inj_out.to_parquet(BLIND_DIR / "opt_vet_injections_z10.parquet", index=False, compression="snappy")

    print(f"\n[OPT VET DONE] Candidates z>=10: {len(c10_out):,}, vetoed_opt={int(c10_out['veto_opt'].sum()):,} ({100*c10_out['veto_opt'].mean():.2f}%)")
    print(f"[OPT VET DONE] Injections z>=10: {len(inj_out):,}, vetoed_opt={int(inj_out['veto_opt'].sum()):,} ({100*inj_out['veto_opt'].mean():.2f}% optical dead area)")


if __name__ == "__main__":
    main()
