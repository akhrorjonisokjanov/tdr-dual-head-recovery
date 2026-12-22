"""
tdr_ext.py  --  Extended TDR: previous-frame gate + history gate (N) + persistence gate (k),
with a design/test split fixed BEFORE looking at test results.

Gates (all causal, no training, no full-frame NMS):
  history gate     : a lost object is remembered for up to N frames after it was last reported; a candidate can
                     recover it if IoU(remembered box, candidate) >= tau.  N = 1 is the original TDR gate.
  persistence gate : candidates not used by the history gate are de-duplicated, linked frame to frame
                     (IoU >= tau), and emitted once they have persisted for k consecutive frames (k = 0: off).
The candidate source is the one-to-many head (TDR-ext) or the one-to-one band [c_low, c) (SG-O2O-ext), with the
same rules and parameters, so the primary comparison still isolates the candidate source.

Protocol:
  design : sweep N in {1,3,5,10} x k in {off,3,5,10} on the design split (TDR-ext only).
  rule   : among settings with mean AP50 >= mean AP50 of TDR (N=1, k=off), choose the lowest mean E_F;
           ties -> smaller N, then larger k.
  test   : run the chosen setting once on the test split for O2O, TDR, SG-O2O-ext, TDR-ext, and report
           paired Wilcoxon tests per sequence.
Usage:
  python tdr_ext.py --cache cache_two_heads\\yolo26l --mot17 datasets\\MOT17\\train --mot20 datasets\\MOT20\\train --design MOT17 --test MOT20
  (then the reverse direction: --design MOT20 --test MOT17)
"""

import argparse
import csv
import itertools
import os
from collections import defaultdict

import numpy as np
from scipy.stats import wilcoxon

from tdr_pilot import (C, C_LOW, R_MAX, SEQS17, SEQS20, TAU, THETA_DUP, Box, assign, candidates, evaluate, iou,
                       load_cache, load_gt, run)

N_GRID = [1, 3, 5, 10]
K_GRID = [0, 3, 5, 10]      # 0 = persistence gate off


def dedup(Q):
    if len(Q) == 0:
        return Q
    Q = Q[np.argsort(-Q[:, 4], kind="stable")]
    keep = []
    for i in range(len(Q)):
        if not keep or iou(Q[i:i + 1, :4], Q[keep, :4]).max() < THETA_DUP:
            keep.append(i)
    return Q[keep]


def run_ext(cache, n, source, N, k):
    """Returns frame -> (boxes, scores, kinds). kinds: det / rec / seed."""
    prev = []                      # Box list reported at t-1
    memory = []                    # [box(4,), age (frames since last reported), r]
    prevU, prevP = np.zeros((0, 5), np.float32), np.zeros(0, int)
    outputs = {}
    for f in range(1, n + 1):
        o2o, o2m = cache[f"o2o_{f}"], cache[f"o2m_{f}"][:, :5]
        D = o2o[o2o[:, 4] > C]
        src = o2m[o2m[:, 4] >= C_LOW] if source == "O2M" else o2o[(o2o[:, 4] >= C_LOW) & (o2o[:, 4] <= C)]
        Q = candidates(D, src)
        out = [Box(d[:4], d[4]) for d in D]

        # lost set: previous output not continued by D (age 1) + remembered boxes (age 2..N)
        P = np.array([p.b for p in prev], np.float32).reshape(-1, 4)
        cont = {i for i, _ in assign(iou(P, D[:, :4]), TAU)} if len(D) and len(P) else set()
        lost = [(prev[i].b, 1, prev[i].r) for i in range(len(prev)) if i not in cont]
        if len(D) and memory:
            MB = np.array([m[0] for m in memory], np.float32)
            redet = {i for i, _ in assign(iou(MB, D[:, :4]), TAU)}
            memory = [m for i, m in enumerate(memory) if i not in redet]
        lost += [(m[0], m[1] + 1, m[2]) for m in memory if m[1] + 1 <= N]
        L = [x for x in lost if x[2] < R_MAX]

        used = set()
        if L and len(Q):
            LB = np.array([x[0] for x in L], np.float32)
            ious = iou(LB, Q[:, :4])
            pairs = assign(ious, TAU)
            pairs.sort(key=lambda p: (-Q[p[1], 4], -ious[p[0], p[1]], p[1]))
            kept = []
            for li, qj in pairs:
                if all(iou(Q[qj:qj + 1, :4], Q[kk:kk + 1, :4])[0, 0] < THETA_DUP for _, kk in kept):
                    kept.append((li, qj))
            for li, qj in kept:
                out.append(Box(Q[qj, :4], Q[qj, 4], L[li][2] + 1, 0, "rec"))
                used.add(li)
        # memory after this frame: lost and not recovered, still within N
        memory = [[L[i][0], L[i][1], L[i][2]] for i in range(len(L)) if i not in used and L[i][1] < N]

        # persistence gate on candidates not used above
        if k > 0 and len(Q):
            rec = np.array([o.b for o in out if o.kind == "rec"], np.float32).reshape(-1, 4)
            U = Q if len(rec) == 0 else Q[iou(Q[:, :4], rec).max(1) < THETA_DUP]
            U = dedup(U)
            Pp = np.ones(len(U), int)
            if len(U) and len(prevU):
                for i, j in assign(iou(U[:, :4], prevU[:, :4]), TAU):
                    Pp[i] = prevP[j] + 1
            for i in np.where(Pp >= k)[0]:
                out.append(Box(U[i, :4], U[i, 4], 1, 0, "seed"))
            prevU, prevP = U, Pp
        # drop memory entries now covered by an output box
        if memory and out:
            OB = np.array([o.b for o in out], np.float32)
            MB = np.array([m[0] for m in memory], np.float32)
            memory = [m for i, m in enumerate(memory) if iou(MB[i:i + 1], OB).max() < TAU]

        outputs[f] = (np.array([o.b for o in out], np.float32).reshape(-1, 4),
                      np.array([o.s for o in out], np.float32), [o.kind for o in out])
        prev = out
    return outputs


def load_split(args, split):
    seqs = SEQS17 if split == "MOT17" else SEQS20
    root = args.mot17 if split == "MOT17" else args.mot20
    data = {}
    for s in seqs:
        n, cache = load_cache(os.path.join(args.cache, f"{s}.npz"))
        data[s] = (n, cache, load_gt(os.path.join(root, s, "gt", "gt.txt")))
    return data


def mean(res, key):
    return float(np.nanmean([r[key] for r in res.values()]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--mot17", default="datasets/MOT17/train")
    ap.add_argument("--mot20", default="datasets/MOT20/train")
    ap.add_argument("--design", default="MOT17", choices=["MOT17", "MOT20"])
    ap.add_argument("--test", default="MOT20", choices=["MOT17", "MOT20"])
    args = ap.parse_args()
    assert args.design != args.test

    # ---------------- design sweep ----------------
    D = load_split(args, args.design)
    print(f"=== design sweep on {args.design} (TDR-ext, O2M source) ===")
    print(f"{'N':>3s}{'k':>4s}{'EF':>9s}{'AP50':>8s}{'AP75':>8s}{'P':>8s}{'R':>8s}{'added_P':>9s}")
    sweep = {}
    for N, k in itertools.product(N_GRID, K_GRID):
        res = {s: evaluate(run_ext(c, n, "O2M", N, k), g, n) for s, (n, c, g) in D.items()}
        sweep[(N, k)] = res
        print(f"{N:3d}{(k if k else '-'):>4}{mean(res, 'EF'):9.4f}{mean(res, 'AP50'):8.4f}{mean(res, 'AP75'):8.4f}"
              f"{mean(res, 'P'):8.4f}{mean(res, 'R'):8.4f}{mean(res, 'added_P'):9.3f}")
    base_ap = mean(sweep[(1, 0)], "AP50")
    ok = [cfg for cfg in sweep if mean(sweep[cfg], "AP50") >= base_ap]
    N_, k_ = sorted(ok, key=lambda c: (round(mean(sweep[c], "EF"), 6), c[0], -c[1]))[0]
    print(f"\nRULE -> chosen N={N_}, k={k_ if k_ else 'off'}  (AP50 >= TDR's {base_ap:.4f}, lowest E_F)")
    with open(f"ext_design_{args.design}.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["N", "k", "EF", "AP50", "AP75", "P", "R", "added_P"])
        for (N, k), res in sweep.items():
            w.writerow([N, k] + [mean(res, x) for x in ("EF", "AP50", "AP75", "P", "R", "added_P")])

    # ---------------- held-out test, run once ----------------
    T = load_split(args, args.test)
    print(f"\n=== held-out test on {args.test} with frozen N={N_}, k={k_ if k_ else 'off'} ===")
    methods = {
        "O2O": lambda n, c, g: run(c, n, g, "O2O"),
        "TDR": lambda n, c, g: run_ext(c, n, "O2M", 1, 0),
        "SG-O2O-ext": lambda n, c, g: run_ext(c, n, "O2O", N_, k_),
        "TDR-ext": lambda n, c, g: run_ext(c, n, "O2M", N_, k_),
    }
    R = {m: {s: evaluate(fn(n, c, g), g, n) for s, (n, c, g) in T.items()} for m, fn in methods.items()}
    keys = ["EF", "DR", "AP50", "AP75", "P", "R", "added", "added_P"]
    print(f"{'method':12s}" + "".join(f"{k:>9s}" for k in keys))
    for m in methods:
        print(f"{m:12s}" + "".join(f"{mean(R[m], k):9.4f}" if k != "added" else f"{mean(R[m], k):9.0f}" for k in keys))

    seqs = list(T)

    def paired(a, b, k):
        x = np.array([R[a][s][k] for s in seqs])
        y = np.array([R[b][s][k] for s in seqs])
        d = x - y
        p = wilcoxon(x, y).pvalue if np.any(d != 0) else float("nan")
        better = int((d < 0).sum()) if k == "EF" else int((d > 0).sum())
        return d.mean(), p, better

    for a, b in (("TDR-ext", "SG-O2O-ext"), ("TDR-ext", "TDR"), ("TDR-ext", "O2O")):
        print(f"\n{a} - {b}  (n = {len(seqs)} sequences; with n = 4 the smallest two-sided p is 0.125)")
        for k in ("EF", "AP50", "AP75", "P", "R"):
            md, p, nb = paired(a, b, k)
            print(f"  d{k:5s} {md:+.4f}   p = {p:.3f}   better on {nb}/{len(seqs)}")
    with open(f"ext_test_{args.test}_from_{args.design}.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["seq", "method"] + keys)
        for m in methods:
            for s in seqs:
                w.writerow([s, m] + [R[m][s][k] for k in keys])


if __name__ == "__main__":
    main()
