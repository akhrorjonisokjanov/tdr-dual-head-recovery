"""
ablation.py  --  Section VI-F (component ablation, recovery budget) and VI-G (sensitivity, density).

TDR is re-implemented here with every parameter exposed; with the defaults it must reproduce tdr_pilot's TDR
exactly (checked at start-up on the first sequence).

Ablations (defaults otherwise):
  - gate          : every candidate of Q_t is emitted (de-duplicated among themselves), no temporal gate
  - de-duplication: step 6 removed
  elig. after     : assignment over all lost x candidate pairs, IoU >= tau and budget checked afterwards
Sweeps (one parameter at a time):
  tau in {0.2, 0.3, 0.4, 0.5}, c_low in {0.05, 0.10, 0.15}, theta_dup in {0.4, 0.5, 0.6}, K in {300, 1000, 3000},
  r_max in {1, 2, 3, 5, 7, 10, 15}
Density: E_F reduction of TDR vs O2O on MOT17 vs MOT20.

Usage:
  python ablation.py --cache cache_two_heads\\yolo26l --mot17 datasets\\MOT17\\train --mot20 datasets\\MOT20\\train
"""

import argparse
import csv
import os

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import wilcoxon

from tdr_pilot import (BIG, C, SEQS17, SEQS20, Box, assign, evaluate, iou, load_cache, load_gt, run)

DEF = dict(tau=0.30, c_low=0.10, theta=0.50, K=1000, r_max=5, gate=True, dedup=True, elig_before=True)


def cands(D, src, K, theta):
    if len(src) == 0:
        return src
    src = src[np.argsort(-src[:, 4], kind="stable")[:K]]
    if len(D):
        src = src[iou(src[:, :4], D[:, :4]).max(1) < theta]
    return src


def dedup_rows(Q, theta):
    if len(Q) == 0:
        return []
    order = np.argsort(-Q[:, 4], kind="stable")
    keep = []
    for i in order:
        if not keep or iou(Q[i:i + 1, :4], Q[keep, :4]).max() < theta:
            keep.append(int(i))
    return keep


def tdr_step(prev, D, Q, p):
    out = [Box(d[:4], d[4]) for d in D]
    P = np.array([q.b for q in prev], np.float32).reshape(-1, 4)
    cont = {i for i, _ in assign(iou(P, D[:, :4]) if len(D) else np.zeros((len(P), 0)), p["tau"])}
    lost = [i for i in range(len(prev)) if i not in cont]
    if not p["gate"]:
        if len(Q):
            for j in dedup_rows(Q, p["theta"]):
                out.append(Box(Q[j, :4], Q[j, 4], 1, 0, "rec"))
        return out
    if p["elig_before"]:
        L = [i for i in lost if prev[i].r < p["r_max"]]
        if not L or not len(Q):
            return out
        ious = iou(P[L], Q[:, :4])
        pairs = assign(ious, p["tau"])
    else:
        L = lost
        if not L or not len(Q):
            return out
        ious = iou(P[L], Q[:, :4])
        r, c = linear_sum_assignment(-ious)               # plain IoU-maximizing assignment, no threshold
        pairs = [(i, j) for i, j in zip(r, c) if ious[i, j] >= p["tau"] and prev[L[i]].r < p["r_max"]]
    pairs.sort(key=lambda q: (-Q[q[1], 4], -ious[q[0], q[1]], q[1]))
    kept = []
    for li, qj in pairs:
        if not p["dedup"] or all(iou(Q[qj:qj + 1, :4], Q[k:k + 1, :4])[0, 0] < p["theta"] for _, k in kept):
            kept.append((li, qj))
    for li, qj in kept:
        out.append(Box(Q[qj, :4], Q[qj, 4], prev[L[li]].r + 1, 0, "rec"))
    return out


def run_tdr(cache, n, p):
    prev, outputs = [], {}
    for f in range(1, n + 1):
        o2o, o2m = cache[f"o2o_{f}"], cache[f"o2m_{f}"][:, :5]
        D = o2o[o2o[:, 4] > C]
        Q = cands(D, o2m[o2m[:, 4] >= p["c_low"]], p["K"], p["theta"])
        out = tdr_step(prev, D, Q, p)
        outputs[f] = (np.array([o.b for o in out], np.float32).reshape(-1, 4),
                      np.array([o.s for o in out], np.float32), [o.kind for o in out])
        prev = out
    return outputs


def mean(res, k):
    return float(np.nanmean([r[k] for r in res.values()]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--mot17", default="datasets/MOT17/train")
    ap.add_argument("--mot20", default="datasets/MOT20/train")
    ap.add_argument("--seqs", nargs="*", default=None)
    args = ap.parse_args()
    tag = os.path.basename(os.path.normpath(args.cache))
    data = {}
    for s in args.seqs or SEQS17 + SEQS20:
        p = os.path.join(args.cache, f"{s}.npz")
        if os.path.exists(p):
            n, c = load_cache(p)
            data[s] = (n, c, load_gt(os.path.join(args.mot17 if s.startswith("MOT17") else args.mot20, s, "gt",
                                                  "gt.txt")))
    seqs = list(data)

    s0 = seqs[0]
    n, c, g = data[s0]
    ok = abs(evaluate(run_tdr(c, n, DEF), g, n)["EF"] - evaluate(run(c, n, g, "TDR"), g, n)["EF"]) < 1e-12
    print(f"detector cache: {tag} | sequences: {len(seqs)} | defaults reproduce tdr_pilot TDR on {s0}: {ok}")

    configs = [("TDR (default)", {})]
    configs += [("- gate", {"gate": False}), ("- de-duplication", {"dedup": False}),
                ("eligibility after assignment", {"elig_before": False})]
    configs += [(f"tau={v}", {"tau": v}) for v in (0.2, 0.4, 0.5)]
    configs += [(f"c_low={v}", {"c_low": v}) for v in (0.05, 0.15)]
    configs += [(f"theta_dup={v}", {"theta": v}) for v in (0.4, 0.6)]
    configs += [(f"K={v}", {"K": v}) for v in (300, 3000)]
    configs += [(f"r_max={v}", {"r_max": v}) for v in (1, 2, 3, 7, 10, 15)]

    R = {}
    keys = ["EF", "DR", "AP50", "AP75", "P", "R", "added"]
    print(f"\n{'setting':30s}" + "".join(f"{k:>9s}" for k in keys))
    for name, ch in configs:
        p = dict(DEF, **ch)
        R[name] = {s: evaluate(run_tdr(c, n, p), g, n) for s, (n, c, g) in data.items()}
        print(f"{name:30s}" + "".join(f"{mean(R[name], k):9.4f}" if k != "added" else f"{mean(R[name], k):9.0f}"
                                      for k in keys))

    base = R["TDR (default)"]
    print("\nAblations vs TDR (paired over sequences, uncorrected):")
    for name in ("- gate", "- de-duplication", "eligibility after assignment"):
        print(f"  {name}")
        for k in ("EF", "AP50", "P"):
            x = np.array([R[name][s][k] for s in seqs])
            y = np.array([base[s][k] for s in seqs])
            d = x - y
            pv = wilcoxon(x, y).pvalue if np.any(d != 0) else float("nan")
            print(f"    d{k:5s} {d.mean():+.4f}   p = {pv:.4f}")

    sweep = [nm for nm, _ in configs[4:]]
    span = {k: max(abs(mean(R[nm], k) - mean(base, k)) for nm in sweep if not nm.startswith("r_max"))
            for k in ("EF", "AP50")}
    print(f"\nSensitivity (tau, c_low, theta_dup, K one at a time): max |dE_F| {span['EF']:.4f}, "
          f"max |dAP50| {span['AP50']:.4f}")

    O = {s: evaluate(run(c, n, g, "O2O"), g, n) for s, (n, c, g) in data.items()}
    for ds in ("MOT17", "MOT20"):
        ss = [s for s in seqs if s.startswith(ds)]
        if ss:
            o = np.mean([O[s]["EF"] for s in ss])
            t = np.mean([base[s]["EF"] for s in ss])
            print(f"Density: {ds} E_F O2O {o:.4f} -> TDR {t:.4f}  (relative reduction {(o - t) / o:.1%})")

    with open(f"ablation_{tag}.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["setting"] + keys)
        for name, _ in configs:
            w.writerow([name] + [mean(R[name], k) for k in keys])


if __name__ == "__main__":
    main()
