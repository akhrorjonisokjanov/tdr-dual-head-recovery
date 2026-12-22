"""
gap_diag.py  --  Why do O2M-only misses fail the gate?  (decides how option B should be designed)

For every one-to-one miss whose only matching candidate is in the one-to-many head (O2M-only group), while running
TDR exactly as in tdr_pilot.py, it records:
  gap      : frames since TDR last reported this pedestrian (1 = reported at t-1, i.e. gate-eligible),
             or 'never' if TDR has not reported this pedestrian at any earlier frame of the sequence
  vis      : MOT visibility of the ground-truth box (column 9 of gt.txt)
  height   : ground-truth box height in pixels
and prints, per dataset, how the O2M-only misses distribute over gap, visibility and height,
plus the share a longer gate history (last reported within N frames) could reach.

Usage (same folder as tdr_pilot.py):
  python gap_diag.py --cache cache_two_heads\\yolo26l --mot17 datasets\\MOT17\\train --mot20 datasets\\MOT20\\train
"""

import argparse
import csv
import os
from collections import Counter, defaultdict

import numpy as np

from tdr_pilot import (C, C_LOW, EVAL_IOU, SEQS17, SEQS20, assign, candidates, iou, load_cache, load_gt, step)

GAP_BINS = [(1, 1, "1 (gate-eligible)"), (2, 3, "2-3"), (4, 5, "4-5"), (6, 10, "6-10"), (11, 30, "11-30"),
            (31, 10 ** 9, ">30")]
VIS_BINS = [(0.0, 0.25, "<0.25"), (0.25, 0.5, "0.25-0.5"), (0.5, 0.75, "0.5-0.75"), (0.75, 1.01, ">=0.75")]
H_BINS = [(0, 50, "<50px"), (50, 100, "50-100px"), (100, 200, "100-200px"), (200, 10 ** 9, ">=200px")]


def binname(v, bins):
    for lo, hi, name in bins:
        if lo <= v <= hi if bins is GAP_BINS else lo <= v < hi:
            return name
    return "?"


def load_vis_h(path):
    g = np.loadtxt(path, delimiter=",", ndmin=2)
    return {(int(r[0]), int(r[1])): (float(r[8]), float(r[5])) for r in g}


def diag_seq(cache, n, gt, vis_h):
    prev, last_seen, rows = [], {}, []
    for f in range(1, n + 1):
        o2o, o2m = cache[f"o2o_{f}"], cache[f"o2m_{f}"][:, :5]
        D = o2o[o2o[:, 4] > C]
        src = o2m[o2m[:, 4] >= C_LOW]
        out = step(prev, D, candidates(D, src), recover=True)
        ids, G, _ = gt.get(f, (np.zeros(0, int), np.zeros((0, 4)), np.zeros((0, 4))))
        if len(G):
            hit = {i for i, _ in assign(iou(G, D[:, :4]), EVAL_IOU)} if len(D) else set()
            band = o2o[(o2o[:, 4] >= C_LOW) & (o2o[:, 4] <= C)]
            a_o2o = (iou(G, band[:, :4]) >= EVAL_IOU).any(1) if len(band) else np.zeros(len(G), bool)
            a_o2m = (iou(G, src[:, :4]) >= EVAL_IOU).any(1) if len(src) else np.zeros(len(G), bool)
            for gi, gid in enumerate(ids):
                if gi in hit or a_o2o[gi] or not a_o2m[gi]:
                    continue                                   # keep O2M-only misses
                gap = f - last_seen[gid] if gid in last_seen else None
                v, h = vis_h.get((f, int(gid)), (np.nan, np.nan))
                rows.append((gap, v, h))
            B = np.array([o.b for o in out], np.float32).reshape(-1, 4)
            for gi, _ in assign(iou(G, B), EVAL_IOU):
                last_seen[ids[gi]] = f
        prev = out
    return rows


def report(title, rows):
    n = len(rows)
    print(f"\n=== {title}: {n} O2M-only misses ===")
    if n == 0:
        return
    gaps = Counter("never" if g is None else binname(g, GAP_BINS) for g, _, _ in rows)
    print("frames since last reported by TDR:")
    for name in [b[2] for b in GAP_BINS] + ["never"]:
        print(f"  {name:18s} {gaps[name]:8d}  {gaps[name] / n:6.1%}")
    reach = {N: sum(1 for g, _, _ in rows if g is not None and g <= N) / n for N in (1, 3, 5, 10, 30)}
    print("reachable by a gate that looks back N frames: " + "  ".join(f"N={k}: {v:.1%}" for k, v in reach.items()))
    for label, idx, bins in (("visibility", 1, VIS_BINS), ("height", 2, H_BINS)):
        c_all = Counter(binname(r[idx], bins) for r in rows)
        c_never = Counter(binname(r[idx], bins) for r in rows if r[0] is None)
        print(f"{label}:  (all O2M-only | never reported)")
        for name in [b[2] for b in bins]:
            print(f"  {name:10s} {c_all[name] / n:6.1%} | {c_never[name] / max(sum(c_never.values()), 1):6.1%}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--mot17", default="datasets/MOT17/train")
    ap.add_argument("--mot20", default="datasets/MOT20/train")
    ap.add_argument("--seqs", nargs="*", default=None)
    args = ap.parse_args()
    seqs = args.seqs or SEQS17 + SEQS20
    by_ds, per_seq = defaultdict(list), {}
    for seq in seqs:
        root = args.mot17 if seq.startswith("MOT17") else args.mot20
        cpath = os.path.join(args.cache, f"{seq}.npz")
        if not os.path.exists(cpath):
            print(f"[skip] {cpath}")
            continue
        n, cache = load_cache(cpath)
        gpath = os.path.join(root, seq, "gt", "gt.txt")
        rows = diag_seq(cache, n, load_gt(gpath), load_vis_h(gpath))
        per_seq[seq] = rows
        by_ds["MOT17" if seq.startswith("MOT17") else "MOT20"].extend(rows)
        never = sum(1 for g, _, _ in rows if g is None)
        print(f"{seq:14s} O2M-only misses {len(rows):7d} | gate-eligible {sum(1 for g, _, _ in rows if g == 1):6d}"
              f" | never reported {never:7d}")
    for ds in ("MOT17", "MOT20"):
        report(ds, by_ds[ds])
    with open("gap_diag_per_sequence.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["seq", "o2m_only_misses"] + [b[2] for b in GAP_BINS] + ["never"])
        for s, rows in per_seq.items():
            c = Counter("never" if g is None else binname(g, GAP_BINS) for g, _, _ in rows)
            w.writerow([s, len(rows)] + [c[b[2]] for b in GAP_BINS] + [c["never"]])
    print("\nWrote gap_diag_per_sequence.csv")


if __name__ == "__main__":
    main()
