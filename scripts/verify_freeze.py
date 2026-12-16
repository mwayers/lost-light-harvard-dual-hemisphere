#!/usr/bin/env python3
"""Verify SHA-256 integrity of preregistration_package/FREEZE_HARVARD_V1.json,
zero tuning-plate leakage into blinded main manifests, and |b| >= 10 deg cut."""
import csv, hashlib, json, sys

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def main():
    frz_path = "preregistration_package/FREEZE_HARVARD_V1.json"
    frz = json.load(open(frz_path))
    frz_sha = sha256_file(frz_path)
    print(f"FREEZE_HARVARD_V1.json SHA-256: {frz_sha}")
    ok = True
    for p, info in frz["files"].items():
        actual = sha256_file(p)
        match = (actual == info["sha256"])
        if not match:
            ok = False
        print(f"  [{'OK' if match else 'FAIL'}] {p} ({actual[:16]}...)")

    excl = {r["plate_id"] for r in csv.DictReader(open("preregistration_package/manifests/tuning_pairs_excluded.csv"))}
    tb = list(csv.DictReader(open("preregistration_package/manifests/tier_b_main_sample.csv")))
    ta = list(csv.DictReader(open("preregistration_package/manifests/tier_a_same_night_pairs.csv")))
    leak_b = len(excl & {r["plate_id"] for r in tb})
    leak_a = len(excl & ({r["a"] for r in ta} | {r["b"] for r in ta}))
    min_b_tb = min(abs(float(r["gal_b"])) for r in tb)
    min_b_ta = min(abs(float(r["gal_b"])) for r in ta)
    print(f"\nTier B rows: {len(tb)} | tuning_leak={leak_b} | min|b|={min_b_tb:.2f} deg")
    print(f"Tier A rows: {len(ta)} | tuning_leak={leak_a} | min|b|={min_b_ta:.2f} deg")
    if not (ok and leak_b == 0 and leak_a == 0 and min_b_tb >= 10.0 and min_b_ta >= 10.0):
        sys.exit(1)
    print("\nALL FREEZE CHECKS PASSED.")

if __name__ == "__main__":
    main()
