"""
revision3.py  --  failure types, common candidate budget, statistics. Existing caches only, no forward pass.

  [A] failure types of added boxes for SG-O2O and TDR, per dataset (MOT17 / MOT20 / DanceTrack):
        correct-same    : matches the pedestrian the lost box was matched to in the previous frame
        correct-switch  : matches a different pedestrian (link to a neighbour)
        duplicate       : IoU >= 0.5 with a pedestrian already matched by another output box
        poor-loc        : best IoU with any pedestrian in [0.3, 0.5)
        background      : best IoU < 0.3
        lost-box-unmatched: the lost box itself matched no pedestrian at t-1 (a chain that started from a false box)
      plus the length distribution of chains of consecutive false recoveries, and
      "new coverage": pedestrians matched by the full output but not by the one-to-one detections D_t alone
      (how many ground-truth instances the added boxes newly cover; TP attribution)
  [B] common candidate budget: both sources limited to the same number of candidates per frame (k)
  [C] statistics: TDR - SG-O2O frozen and at the MOT matched-P c_low 0.08:
      number of non-zero differences, Wilcoxon, sign test, and the same without MOT20-05 (MOT only)
  [D] per-sequence CSV: revision3_perseq_<cache>.csv (EF, EF_det, coverage, AP50, AP75, P, R) for the main methods

Usage:
  python revision3.py --cache cache_two_heads\\yolo26l  --dataset mot
  python revision3.py --cache cache_two_heads\\yolov10l --dataset mot
  python revision3.py --cache cache_dance\\yolo26l  --dataset dance --root datasets\\DanceTrack\\val\\val
  python revision3.py --cache cache_dance\\yolov10l --dataset dance --root datasets\\DanceTrack\\val\\val
"""

import argparse
import csv
import glob
import os
import warnings
from collections import defaultdict

import numpy as np
from scipy.stats import binomtest, wilcoxon

from tdr_pilot import (C, C_LOW, EVAL_IOU, R_MAX, SEQS17, SEQS20, TAU, THETA_DUP, Box, assign, candidates, evaluate,
                       iou, load_cache, load_gt, remove_distractors)
from revision2 import run2, traj_diag

warnings.filterwarnings("ignore", category=RuntimeWarning)
CATS = ("correct-same", "correct-switch", "duplicate", "poor-loc", "background", "lost-box-unmatched")


def recover_step(prev, D, Q):
    """manuscript steps 1-7 (as tdr_pilot.step), returning the output and, for every recovered
    box, the index of the lost box it came from"""
    out = [Box(d[:4], d[4]) for d in D]
    src = [None] * len(out)
    P = np.array([p.b for p in prev], np.float32).reshape(-1, 4)
    matched = {i for i, _ in assign(iou(P, D[:, :4]) if len(D) else np.zeros((len(P), 0)), TAU)}
    L = [i for i in range(len(prev)) if i not in matched and prev[i].r < R_MAX]
    if len(L) and Q is not None and len(Q):
        ious = iou(P[L], Q[:, :4])
        pairs = assign(ious, TAU)
        pairs.sort(key=lambda p: (-Q[p[1], 4], -ious[p[0], p[1]], p[1]))
        kept = []
        for li, qj in pairs:
            if all(iou(Q[qj:qj + 1, :4], Q[k:k + 1, :4])[0, 0] < THETA_DUP for _, k in kept):
                kept.append((li, qj))
        for li, qj in kept:
            out.append(Box(Q[qj, :4], Q[qj, 4], prev[L[li]].r + 1, 0, "rec"))
            src.append(L[li])
    return out, src


def run_typed(cache, n, gt, method, k_budget=None, c_low=C_LOW):
    cats, chains = defaultdict(int), defaultdict(int)
    newcov = [0, 0]                                   # newly covered GT instances, added boxes
    prev, prev_gt, prev_fprun = [], {}, []
    outputs = {}
    for f in range(1, n + 1):
        o2o, o2m = cache[f"o2o_{f}"], cache[f"o2m_{f}"]
        D = o2o[o2o[:, 4] > C]
        srcb = o2o[(o2o[:, 4] >= c_low) & (o2o[:, 4] <= C)] if method == "SG-O2O" else o2m[o2m[:, 4] >= c_low, :5]
        Q = candidates(D, srcb)
        if k_budget is not None and Q is not None:
            Q = Q[:k_budget]
        out, src = recover_step(prev, D, Q)
        B = np.array([o.b for o in out], np.float32).reshape(-1, 4)
        ids, G, dis = gt.get(f, (np.zeros(0, int), np.zeros((0, 4)), np.zeros((0, 4))))
        keep = remove_distractors(B, dis)
        idx = np.where(keep)[0]
        pairs = assign(iou(G, B[idx]), EVAL_IOU)
        box2gt = {int(idx[j]): int(ids[i]) for i, j in pairs}
        matched_gt = {i for i, _ in pairs}
        dpairs = assign(iou(G, D[:, :4]), EVAL_IOU) if len(D) else []
        newcov[0] += len(matched_gt - {i for i, _ in dpairs})
        I = iou(B, G) if len(B) and len(G) else np.zeros((len(B), len(G)))
        fprun = [0] * len(out)
        for b, s in enumerate(src):
            if s is None or not keep[b]:
                continue
            newcov[1] += 1
            if b in box2gt:
                cat = "correct-same" if prev_gt.get(s) == box2gt[b] else (
                    "lost-box-unmatched" if s not in prev_gt else "correct-switch")
            else:
                best = I[b].max() if I.shape[1] else 0.0
                if best >= EVAL_IOU:
                    cat = "duplicate"
                elif best >= 0.3:
                    cat = "poor-loc"
                else:
                    cat = "background"
                fprun[b] = (prev_fprun[s] if s < len(prev_fprun) else 0) + 1
            cats[cat] += 1
        for s_i, r in enumerate(prev_fprun):
            if r and not any(src[b] == s_i and fprun[b] for b in range(len(out))):
                chains[min(r, 5)] += 1
        prev, prev_gt, prev_fprun = out, box2gt, fprun
        outputs[f] = (B, np.array([o.s for o in out], np.float32), [o.kind for o in out])
    for r in prev_fprun:
        if r:
            chains[min(r, 5)] += 1
    return outputs, cats, chains, newcov


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--dataset", choices=["mot", "dance"], required=True)
    ap.add_argument("--mot17", default="datasets/MOT17/train")
    ap.add_argument("--mot20", default="datasets/MOT20/train")
    ap.add_argument("--root", default=None)
    args = ap.parse_args()
    tag = os.path.basename(os.path.normpath(args.cache))
    data = {}
    if args.dataset == "mot":
        for s in SEQS17 + SEQS20:
            p = os.path.join(args.cache, f"{s}.npz")
            if os.path.exists(p):
                n, cc = load_cache(p)
                data[s] = (n, cc, load_gt(os.path.join(args.mot17 if s.startswith("MOT17") else args.mot20, s, "gt", "gt.txt")))
    else:
        for p in sorted(glob.glob(os.path.join(args.cache, "*.npz"))):
            s = os.path.splitext(os.path.basename(p))[0]
            g = os.path.join(args.root, s, "gt", "gt.txt")
            if os.path.exists(g):
                n, cc = load_cache(p)
                data[s] = (n, cc, load_gt(g))
    seqs = list(data)
    group = lambda s: "MOT17" if s.startswith("MOT17") else ("MOT20" if s.startswith("MOT20") else "DanceTrack")
    print(f"revision3 | {tag} | {len(seqs)} sequences")

    print("\n[A] added boxes by type (pooled per dataset); chains of consecutive false recoveries; new coverage")
    for m in ("SG-O2O", "TDR"):
        agg = defaultdict(lambda: defaultdict(int))
        ch = defaultdict(lambda: defaultdict(int))
        nc = defaultdict(lambda: [0, 0])
        for s, (n, cc, g) in data.items():
            _, cats, chains, newcov = run_typed(cc, n, g, m)
            for k, v in cats.items():
                agg[group(s)][k] += v
            for k, v in chains.items():
                ch[group(s)][k] += v
            nc[group(s)][0] += newcov[0]
            nc[group(s)][1] += newcov[1]
        for ds in agg:
            tot = sum(agg[ds].values())
            print(f"  {m:7s} {ds:10s} added {tot:6d} | " + "  ".join(f"{k} {100 * agg[ds][k] / max(tot, 1):5.1f}%" for k in CATS))
            print(f"  {'':7s} {'':10s} false chains by length 1/2/3/4/5+: " +
                  " / ".join(str(ch[ds][k]) for k in range(1, 6)) +
                  f" | GT newly covered by added boxes {nc[ds][0]} (vs {nc[ds][1]} added)")

    print("\n[B] common candidate budget per frame (same k for both sources), mean over sequences")
    print(f"  {'k':>5s} {'source':7s} {'EF':>8s} {'P':>8s} {'R':>8s} {'added':>8s} {'addP':>8s}")
    for k in (3, 10, 30, None):
        for m in ("SG-O2O", "TDR"):
            R = [evaluate(run_typed(cc, n, g, m, k_budget=k)[0], g, n) for s, (n, cc, g) in data.items()]
            print(f"  {str(k):>5s} {m:7s} {np.mean([r['EF'] for r in R]):8.4f} {np.mean([r['P'] for r in R]):8.4f} "
                  f"{np.mean([r['R'] for r in R]):8.4f} {np.sum([r['added'] for r in R]):8.0f} "
                  f"{np.nanmean([r['added_P'] for r in R]):8.4f}")

    print("\n[C] TDR - SG-O2O: non-zero differences, Wilcoxon, sign test")
    tdr = {s: evaluate(run_typed(cc, n, g, "TDR")[0], g, n) for s, (n, cc, g) in data.items()}
    for lab, cl in (("frozen c_low 0.10", 0.10), ("c_low 0.08 (matched P on MOT)", 0.08)):
        sg = {s: evaluate(run_typed(cc, n, g, "SG-O2O", c_low=cl)[0], g, n) for s, (n, cc, g) in data.items()}
        for sub, ss in (("all", seqs), ("without MOT20-05", [s for s in seqs if s != "MOT20-05"])):
            if sub != "all" and len(ss) == len(seqs):
                continue
            for key in ("EF", "AP50", "P"):
                d = np.array([tdr[s][key] - sg[s][key] for s in ss])
                nz = int((d != 0).sum())
                pw = wilcoxon(d).pvalue if nz else float("nan")
                better = int((d < 0).sum()) if key == "EF" else int((d > 0).sum())
                worse = int((d > 0).sum()) if key == "EF" else int((d < 0).sum())
                ps = binomtest(better, better + worse).pvalue if better + worse else float("nan")
                print(f"  {lab:30s} {sub:17s} d{key:5s} {d.mean():+.4f}  n {len(ss)}  non-zero {nz}  "
                      f"Wilcoxon p {pw:.4f}  sign test p {ps:.4f}  TDR better {better}/{len(ss)}")

    print("\n[D] per-sequence CSV")
    fn = f"revision3_perseq_{args.dataset}_{tag}.csv"
    with open(fn, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["sequence", "method", "EF", "EF_det", "coverage", "AP50", "AP75", "P", "R"])
        for m in ("O2O", "SG-O2O", "TDR", "O2M+NMS"):
            for s, (n, cc, g) in data.items():
                o, _ = run2(cc, n, m)
                r = evaluate({f: v[:3] for f, v in o.items()}, g, n)
                d, _ = traj_diag(o, g, n)
                w.writerow([s, m, r["EF"], d["EF_det"], d["COV"], r["AP50"], r["AP75"], r["P"], r["R"]])
    print(f"  wrote {fn}")


if __name__ == "__main__":
    main()
