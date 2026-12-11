#!/usr/bin/env python3
"""Summarize mb_run.py output: geomean / worst per policy vs the first policy.

DO NOT MERGE: benchmark support for the ds_read2_b64 gating prototype.

Metric: per-wave cycle ratio at <= 2 workgroups/CU (wall time there is
dominated by launch overhead), wall-time ratio otherwise; straight-line
(--noloop) points always use wall time.
"""
import json
import math
import sys


def metric(r, p):
    noloop = "--noloop" in r["gen"]
    return r["res"][p]["ratio" if noloop or r["waves"] > 2 else "wave_ratio"]


def main():
    for path in sys.argv[1:]:
        try:
            rows = [json.loads(l) for l in open(path) if l.strip()]
        except FileNotFoundError:
            continue
        if not rows:
            continue
        pols = list(rows[0]["res"])
        print(f"== {path}: {len(rows)} points, {rows[0].get('mcpu')} wave{rows[0].get('wave')}, baseline '{pols[0]}'")
        for p in pols[1:]:
            v = [metric(r, p) for r in rows]
            g = math.exp(sum(map(math.log, v)) / len(v))
            print(f"  {p:10s} geomean {100 * (g - 1):+6.1f}%  points worse than +5%: {sum(x > 1.05 for x in v):2d}"
                  f"  worst {100 * (max(v) - 1):+6.1f}%  best {100 * (min(v) - 1):+6.1f}%")
        print("  per point (% vs baseline; r2 = read2 left in the loop):")
        for r in rows:
            cells = " ".join(f"{p}={100 * (metric(r, p) - 1):+6.1f}(r2={r['res'][p]['r2']})" for p in pols[1:])
            print(f"    {r['gen']:62s} w={r['waves']:<3d} {cells}")


if __name__ == "__main__":
    main()
