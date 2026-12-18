#!/usr/bin/env python3
"""
Stage 3 Step 1: Verify FREEZE_HARVARD_V1.json (11/11 SHA-256) and construct
strictly SHADOW-BLIND work queues for Tier A (819 pairs / 964 plates) and
Tier B (3,297 exposures / 3,293 unique plates; 3,635 unique plates total).

STRICT BLINDING GUARANTEE:
  - Strips role, s_topo, s_geo, s_edge_max, sun_alt, field_alt, and exact UTC
    time-of-night timestamps from all extraction queues.
  - Keeps ONLY yr_pm = round(yr, 2) (~3.6-day resolution, zero shadow info)
    solely for Gaia DR3 proper-motion propagation to plate epoch.
  - Deterministically shuffles processing order (seed=20261217) so execution
    order never reveals shadow vs. sunlit grouping.
"""
import csv, hashlib, json, math, random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FREEZE_PATH = ROOT / "preregistration_package/FREEZE_HARVARD_V1.json"
OUT_DIR = ROOT / "data/stage3_blind"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_freeze():
    freeze = json.loads(FREEZE_PATH.read_text())
    files = freeze["files"]
    ok = 0
    for rel, meta in files.items():
        p = ROOT / rel
        if not p.exists():
            raise FileNotFoundError(f"Missing frozen file: {rel}")
        got = sha256_file(p)
        if got != meta["sha256"]:
            raise ValueError(f"SHA-256 mismatch on {rel}: expected {meta['sha256']}, got {got}")
        ok += 1
    master_sha = sha256_file(FREEZE_PATH)
    print(f"[FREEZE VERIFIED] {ok}/{len(files)} files match | FREEZE_HARVARD_V1.json SHA-256 = {master_sha}")
    return master_sha


def gaia_tiles_for_box(ra_deg: float, dec_deg: float, half_deg: float = 1.15):
    """Return list of 2x2 deg (ira, idec) tile indices covering [ra-dra, ra+dra] x [dec-half, dec+half]."""
    cosd = max(math.cos(math.radians(dec_deg)), 0.1)
    dra = half_deg / cosd
    d0 = int(math.floor((dec_deg - half_deg) / 2.0)) * 2
    d1 = int(math.floor((dec_deg + half_deg) / 2.0)) * 2
    # Sample RA range in 0.5-deg steps to handle 0/360 wraparound cleanly
    nsteps = max(4, int(math.ceil(2.0 * dra / 0.5)) + 1)
    ras = set()
    for i in range(nsteps):
        r = (ra_deg - dra + (2.0 * dra) * i / (nsteps - 1)) % 360.0
        ras.add(int(math.floor(r / 2.0)) * 2)
    tiles = []
    for ira in sorted(ras):
        for idec in range(d0, d1 + 1, 2):
            if -90 <= idec < 90:
                tiles.append((ira, idec))
    return tiles


def main():
    master_sha = verify_freeze()

    tb_rows = list(csv.DictReader((ROOT / "preregistration_package/manifests/tier_b_main_sample.csv").open()))
    ta_rows = list(csv.DictReader((ROOT / "preregistration_package/manifests/tier_a_same_night_pairs.csv").open()))
    excl_rows = list(csv.DictReader((ROOT / "preregistration_package/manifests/tuning_pairs_excluded.csv").open()))
    excl_set = {r["plate_id"] for r in excl_rows}

    plates = {}  # plate_id -> blind metadata dict
    # Register Tier B plates (blinded)
    for r in tb_rows:
        pid = r["plate_id"]
        assert pid not in excl_set, f"Excluded pilot plate leaked into Tier B: {pid}"
        if pid not in plates:
            plates[pid] = {
                "plate_id": pid,
                "ser": r["ser"],
                "ra": round(float(r["ra"]), 5),
                "dec": round(float(r["dec"]), 5),
                "yr_pm": round(float(r["yr"]), 2),
                "solnum": int(r["solnum"]),
                "in_tier_b": True,
                "in_tier_a": False,
                "tier_b_targets": [],
            }
        # Some plates (4 of 3297) have multiple exposures -> keep unique (expnum, ra, dec)
        plates[pid]["tier_b_targets"].append({
            "expnum": int(r["expnum"]),
            "solnum": int(r["solnum"]),
            "ra": round(float(r["ra"]), 5),
            "dec": round(float(r["dec"]), 5),
        })

    # Register Tier A pairs (blinded) + any Tier A partner plates not in Tier B
    pairs = []
    for idx, r in enumerate(ta_rows):
        pa, pb = r["a"], r["b"]
        assert pa not in excl_set and pb not in excl_set, f"Excluded pilot plate in Tier A: {pa}, {pb}"
        ra_p = round(float(r["ra"]), 5)
        dec_p = round(float(r["dec"]), 5)
        yr_pm = round(float(r["a_yr"]), 2)
        for pid, sol_k in ((pa, "a_sol"), (pb, "b_sol")):
            if pid not in plates:
                ser = "".join(ch for ch in pid if ch.isalpha())
                plates[pid] = {
                    "plate_id": pid,
                    "ser": ser,
                    "ra": ra_p,
                    "dec": dec_p,
                    "yr_pm": yr_pm,
                    "solnum": int(r[sol_k]),
                    "in_tier_b": False,
                    "in_tier_a": True,
                    "tier_b_targets": [],
                }
            else:
                plates[pid]["in_tier_a"] = True
        pairs.append({
            "pair_id": f"P{idx:04d}",
            "a": pa,
            "b": pb,
            "ptype": r["ptype"],
            "a_sol": int(r["a_sol"]),
            "b_sol": int(r["b_sol"]),
            "ra": ra_p,
            "dec": dec_p,
            "yr_pm": yr_pm,
            "sep_deg": round(float(r["sep_deg"]), 4),
            "dt_min": round(float(r["dt_min"]), 2),
        })

    # Build connected components of Tier A pairs so each plate in Tier A is downloaded ONCE!
    adj = defaultdict(set)
    for pr in pairs:
        adj[pr["a"]].add(pr["b"])
        adj[pr["b"]].add(pr["a"])
    visited = set()
    clusters = []
    for pid in sorted(adj.keys()):
        if pid in visited:
            continue
        comp = []
        stack = [pid]
        while stack:
            u = stack.pop()
            if u in visited:
                continue
            visited.add(u)
            comp.append(u)
            stack.extend(sorted(adj[u] - visited))
        comp_set = set(comp)
        comp_pairs = [pr["pair_id"] for pr in pairs if pr["a"] in comp_set and pr["b"] in comp_set]
        clusters.append({"plates": sorted(comp), "pairs": comp_pairs})

    # Deterministic blinded shuffle
    rng = random.Random(20261217)
    plate_list = list(plates.values())
    rng.shuffle(plate_list)
    rng.shuffle(pairs)
    rng.shuffle(clusters)

    # Enumerate Gaia DR3 2x2 deg tiles for Tier A vs Full (Tier A + Tier B)
    tiles_ta = set()
    tiles_all = set()
    for p in plate_list:
        tlist = gaia_tiles_for_box(p["ra"], p["dec"], half_deg=1.15)
        p["gaia_tiles"] = [f"t_{ira:03d}_{idec:+03d}" for ira, idec in tlist]
        for t in tlist:
            tiles_all.add(t)
            if p["in_tier_a"]:
                tiles_ta.add(t)
    for pr in pairs:
        tlist = gaia_tiles_for_box(pr["ra"], pr["dec"], half_deg=1.15)
        pr["gaia_tiles"] = [f"t_{ira:03d}_{idec:+03d}" for ira, idec in tlist]
        for t in tlist:
            tiles_ta.add(t)
            tiles_all.add(t)

    tile_list_ta = [{"tile_id": f"t_{ira:03d}_{idec:+03d}", "ra_lo": ira, "ra_hi": ira + 2,
                     "dec_lo": idec, "dec_hi": idec + 2, "tier_a": True}
                    for ira, idec in sorted(tiles_ta)]
    tile_list_all = [{"tile_id": f"t_{ira:03d}_{idec:+03d}", "ra_lo": ira, "ra_hi": ira + 2,
                      "dec_lo": idec, "dec_hi": idec + 2, "tier_a": ((ira, idec) in tiles_ta)}
                     for ira, idec in sorted(tiles_all)]

    (OUT_DIR / "blind_plate_queue.json").write_text(json.dumps({
        "freeze_master_sha256": master_sha,
        "blinding_mode": "STRICT_NO_SHADOW_LABELS_NO_TIMESTAMPS",
        "shuffle_seed": 20261217,
        "n_unique_plates": len(plate_list),
        "n_tier_a_plates": sum(1 for p in plate_list if p["in_tier_a"]),
        "n_tier_b_plates": sum(1 for p in plate_list if p["in_tier_b"]),
        "plates": plate_list,
    }, indent=1))

    (OUT_DIR / "blind_pair_queue.json").write_text(json.dumps({
        "freeze_master_sha256": master_sha,
        "n_pairs": len(pairs),
        "n_clusters": len(clusters),
        "max_cluster_plates": max(len(c["plates"]) for c in clusters),
        "pairs": pairs,
        "clusters": clusters,
    }, indent=1))

    (OUT_DIR / "gaia_tile_queue.json").write_text(json.dumps({
        "n_tiles_tier_a": len(tile_list_ta),
        "n_tiles_all": len(tile_list_all),
        "tiles": tile_list_all,
    }, indent=1))

    print(f"Built blind queues in {OUT_DIR}:")
    print(f"  Unique plates: {len(plate_list)} (Tier A: {sum(p['in_tier_a'] for p in plate_list)}, Tier B: {sum(p['in_tier_b'] for p in plate_list)})")
    print(f"  Tier A pairs:  {len(pairs)} grouped into {len(clusters)} connected clusters (max cluster size = {max(len(c['plates']) for c in clusters)} plates)")
    print(f"  Gaia 2x2 tiles: {len(tile_list_ta)} for Tier A, {len(tile_list_all)} for Full (Tier A + Tier B)")


if __name__ == "__main__":
    main()
