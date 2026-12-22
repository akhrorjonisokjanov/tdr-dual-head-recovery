"""
tdr_cov.py  --  Coverage mode of extended TDR, with a selection rule fixed before the test split is run.

Metrics added to those of tdr_pilot.evaluate:
  EF_det   : fragment error over the trajectories that the raw one-to-one output (O2O, c = 0.25) detects in at
             least one frame. Every method is scored on this same set, so a method is not penalized for starting
             to detect pedestrians that O2O never detected (plain E_F scores such never-detected trajectories as 0).
  EF_never : fragment error over the remaining trajectories (never detected by O2O)  -- diagnostic only
  COV      : share of trajectories (length >= 3) detected in at least one frame
  DR       : mean per-trajectory detection rate (as before)

Rule B (coverage mode; fixed 2026-11-09 before any extended configuration is run on the test split):
  on the design split, among (N, k) in {1,3,5,10} x {off,3,5,10} with
     mean P     >= mean P of TDR (N=1, k=off) - 0.02
     mean AP50  >= mean AP50 of TDR
     mean EF_det <= mean EF_det of TDR
  choose the highest mean DR; ties -> smaller N, then larger k.  If no setting qualifies, report TDR.
The chosen setting is then run ONCE on the test split.

Usage:
  python tdr_cov.py --cache cache_two_heads\\yolo26l --mot17 datasets\\MOT17\\train --mot20 datasets\\MOT20\\train --design MOT17 --test MOT20
"""

import argparse
import csv
import itertools
from collections import defaultdict

import numpy as np
from scipy.stats import wilcoxon

from tdr_ext import K_GRID, N_GRID, load_split, run_ext
from tdr_pilot import EVAL_IOU, assign, evaluate, iou, remove_distractors, run


def statuses(outputs, gt, n):
    """gt id -> list of detected flags (same matching and distractor removal as evaluate())."""
    st = defaultdict(list)
    for f in range(1, n + 1):
        B, S, kinds = outputs.get(f, (np.zeros((0, 4)), np.zeros(0), []))
        ids, G, dis = gt.get(f, (np.zeros(0, int), np.zeros((0, 4)), np.zeros((0, 4))))
        B = B[remove_distractors(B, dis)]
        det = {i for i, _ in assign(iou(G, B), EVAL_IOU)}
        for gi, gid in enumerate(ids):
            st[gid].append(gi in det)
    return {g: np.array(v) for g, v in st.items() if len(v) >= 3}


def ef(vs):
    return float(np.mean([np.sum(v[1:] != v[:-1]) / (len(v) - 1) for v in vs])) if vs else float("nan")


def score(outputs, gt, n, o2o_seen):
    m = evaluate(outputs, gt, n)
    st = statuses(outputs, gt, n)
    m["EF_det"] = ef([v for g, v in st.items() if g in o2o_seen])
    m["EF_never"] = ef([v for g, v in st.items() if g not in o2o_seen])
    m["COV"] = float(np.mean([v.any() for v in st.values()]))
    return m


def o2o_seen_ids(n, c, g):
    st = statuses(run(c, n, g, "O2O"), g, n)
    return {gid for gid, v in st.items() if v.any()}


def mean(res, key):
    return float(np.nanmean([r[key] for r in res.values()]))


KEYS = ["EF", "EF_det", "EF_never", "DR", "COV", "AP50", "AP75", "P", "R", "added", "added_P"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--mot17", default="datasets/MOT17/train")
    ap.add_argument("--mot20", default="datasets/MOT20/train")
    ap.add_argument("--design", default="MOT17", choices=["MOT17", "MOT20"])
    ap.add_argument("--test", default="MOT20", choices=["MOT17", "MOT20"])
    ap.add_argument("--design_only", action="store_true", help="stop after the design sweep (no test run)")
    args = ap.parse_args()
    assert args.design != args.test

    D = load_split(args, args.design)
    seen = {s: o2o_seen_ids(n, c, g) for s, (n, c, g) in D.items()}
    print(f"=== design sweep on {args.design}: TDR-ext (O2M source) ===")
    print(f"{'N':>3s}{'k':>4s}" + "".join(f"{k:>9s}" for k in KEYS))
    sweep = {}
    for N, k in itertools.product(N_GRID, K_GRID):
        res = {s: score(run_ext(c, n, "O2M", N, k), g, n, seen[s]) for s, (n, c, g) in D.items()}
        sweep[(N, k)] = res
        print(f"{N:3d}{(k if k else '-'):>4}" + "".join(
            f"{mean(res, x):9.4f}" if x != "added" else f"{mean(res, x):9.0f}" for x in KEYS))
    with open(f"cov_design_{args.design}.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["N", "k"] + KEYS)
        for (N, k), res in sweep.items():
            w.writerow([N, k] + [mean(res, x) for x in KEYS])

    base = sweep[(1, 0)]
    print(f"\nE_F split for TDR on {args.design}: all {mean(base, 'EF'):.4f} | O2O-detected trajectories "
          f"{mean(base, 'EF_det'):.4f} | never detected by O2O {mean(base, 'EF_never'):.4f}")
    ok = [c for c in sweep if mean(sweep[c], "P") >= mean(base, "P") - 0.02
          and mean(sweep[c], "AP50") >= mean(base, "AP50") and mean(sweep[c], "EF_det") <= mean(base, "EF_det")]
    chosen = sorted(ok, key=lambda c: (-round(mean(sweep[c], "DR"), 6), c[0], -c[1]))[0] if ok else (1, 0)
    N_, k_ = chosen
    print(f"RULE B -> qualifying settings: {sorted(ok)}")
    print(f"RULE B -> chosen N={N_}, k={k_ if k_ else 'off'}")
    if args.design_only:
        return

    T = load_split(args, args.test)
    tseen = {s: o2o_seen_ids(n, c, g) for s, (n, c, g) in T.items()}
    print(f"\n=== held-out test on {args.test}, frozen N={N_}, k={k_ if k_ else 'off'} (run once) ===")
    methods = {
        "O2O": lambda n, c, g: run(c, n, g, "O2O"),
        "TDR": lambda n, c, g: run_ext(c, n, "O2M", 1, 0),
        "SG-O2O-cov": lambda n, c, g: run_ext(c, n, "O2O", N_, k_),
        "TDR-cov": lambda n, c, g: run_ext(c, n, "O2M", N_, k_),
    }
    R = {m: {s: score(fn(n, c, g), g, n, tseen[s]) for s, (n, c, g) in T.items()} for m, fn in methods.items()}
    print(f"{'method':12s}" + "".join(f"{k:>9s}" for k in KEYS))
    for m in methods:
        print(f"{m:12s}" + "".join(f"{mean(R[m], k):9.4f}" if k != "added" else f"{mean(R[m], k):9.0f}"
                                   for k in KEYS))
    seqs = list(T)
    lower_better = {"EF", "EF_det"}
    for a, b in (("TDR-cov", "SG-O2O-cov"), ("TDR-cov", "TDR"), ("TDR-cov", "O2O")):
        print(f"\n{a} - {b}  (n = {len(seqs)}; with n = 4 the smallest two-sided p is 0.125)")
        for k in ("EF", "EF_det", "DR", "COV", "AP50", "AP75", "P", "R"):
            x = np.array([R[a][s][k] for s in seqs])
            y = np.array([R[b][s][k] for s in seqs])
            d = x - y
            p = wilcoxon(x, y).pvalue if np.any(d != 0) else float("nan")
            nb = int((d < 0).sum()) if k in lower_better else int((d > 0).sum())
            print(f"  d{k:7s} {d.mean():+.4f}   p = {p:.3f}   better on {nb}/{len(seqs)}")
    with open(f"cov_test_{args.test}_from_{args.design}.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["seq", "method"] + KEYS)
        for m in methods:
            for s in seqs:
                w.writerow([s, m] + [R[m][s][k] for k in KEYS])


if __name__ == "__main__":
    main()
