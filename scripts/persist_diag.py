"""
persist_diag.py  --  Can a PERSISTENCE gate reach the O2M-only misses that the previous-frame gate cannot,
and at what precision?  (design input for the extended TDR; run on MOT17 for design, MOT20 is held out)

Part A (reach). For every O2M-only one-to-one miss while running TDR (as in gap_diag.py), it records
  run : number of consecutive frames up to and including t in which the one-to-many head had a candidate
        matching this pedestrian (score >= c_low, IoU >= 0.5)
grouped by the gap category of gap_diag.py (gate-eligible / 2-10 / >10 / never).

Part B (cost). Every frame, the one-to-many candidates that TDR's previous-frame gate did NOT use are
de-duplicated among themselves (score order, IoU >= theta_dup) and linked to the previous frame's de-duplicated
candidates (IoU >= tau, cardinality-first), which gives each candidate a persistence count p (frames in a row).
For each p and score band it reports how many such candidates exist and what fraction matches a pedestrian
(IoU >= 0.5, after distractor removal): the precision a persistence gate with threshold k would add.

Usage:
  python persist_diag.py --cache cache_two_heads\\yolo26l --mot17 datasets\\MOT17\\train --mot20 datasets\\MOT20\\train --split MOT17
  (--split MOT17 | MOT20 | all; design decisions use MOT17 only)
"""

import argparse
import csv
import os
from collections import defaultdict

import numpy as np

from tdr_pilot import (C, C_LOW, EVAL_IOU, SEQS17, SEQS20, TAU, THETA_DUP, assign, candidates, iou, load_cache,
                       load_gt, remove_distractors, step)

RUN_BINS = [(1, 1, "1"), (2, 2, "2"), (3, 4, "3-4"), (5, 9, "5-9"), (10, 10 ** 9, "10+")]
P_BINS = [(1, 1, "1"), (2, 2, "2"), (3, 4, "3-4"), (5, 9, "5-9"), (10, 10 ** 9, "10+")]
S_BINS = [(C_LOW, C, f"[{C_LOW},{C})"), (C, 1.01, f">={C}")]


def b(v, bins):
    for lo, hi, name in bins:
        if lo <= v <= hi:
            return name
    return "?"


def gap_cat(gap):
    if gap is None:
        return "never"
    return "1 (gate)" if gap == 1 else "2-10" if gap <= 10 else ">10"


def dedup(Q):
    if len(Q) == 0:
        return Q
    Q = Q[np.argsort(-Q[:, 4], kind="stable")]
    keep = []
    for i in range(len(Q)):
        if not keep or iou(Q[i:i + 1, :4], Q[keep, :4]).max() < THETA_DUP:
            keep.append(i)
    return Q[keep]


def diag_seq(cache, n, gt):
    prev, last_seen = [], {}
    run = defaultdict(int)                 # gid -> consecutive frames with a matching O2M candidate
    reach = defaultdict(lambda: defaultdict(int))
    prevQ, prevP = np.zeros((0, 5), np.float32), np.zeros(0, int)
    cost = defaultdict(lambda: [0, 0])     # (p_bin, s_bin) -> [n, tp]
    for f in range(1, n + 1):
        o2o, o2m = cache[f"o2o_{f}"], cache[f"o2m_{f}"][:, :5]
        D = o2o[o2o[:, 4] > C]
        src = o2m[o2m[:, 4] >= C_LOW]
        Q = candidates(D, src)
        log = {}
        out = step(prev, D, Q, recover=True, log=log)
        ids, G, dis = gt.get(f, (np.zeros(0, int), np.zeros((0, 4)), np.zeros((0, 4))))

        # ---- Part A
        m_o2m = (iou(G, src[:, :4]) >= EVAL_IOU).any(1) if len(G) and len(src) else np.zeros(len(G), bool)
        for gi, gid in enumerate(ids):
            run[gid] = run[gid] + 1 if m_o2m[gi] else 0
        if len(G):
            hit = {i for i, _ in assign(iou(G, D[:, :4]), EVAL_IOU)} if len(D) else set()
            band = o2o[(o2o[:, 4] >= C_LOW) & (o2o[:, 4] <= C)]
            a_o2o = (iou(G, band[:, :4]) >= EVAL_IOU).any(1) if len(band) else np.zeros(len(G), bool)
            for gi, gid in enumerate(ids):
                if gi in hit or a_o2o[gi] or not m_o2m[gi]:
                    continue
                gap = f - last_seen[gid] if gid in last_seen else None
                reach[gap_cat(gap)][b(run[gid], RUN_BINS)] += 1

        # ---- Part B: candidates not used by the previous-frame gate
        rec = np.array([o.b for o in out if o.kind == "rec"], np.float32).reshape(-1, 4)
        U = Q if len(rec) == 0 or len(Q) == 0 else Q[iou(Q[:, :4], rec).max(1) < THETA_DUP]
        U = dedup(U)
        P = np.ones(len(U), int)
        if len(U) and len(prevQ):
            for i, j in assign(iou(U[:, :4], prevQ[:, :4]), TAU):
                P[i] = prevP[j] + 1
        if len(U):
            keep = remove_distractors(U[:, :4], dis)
            tp = (iou(U[:, :4], G).max(1) >= EVAL_IOU) if len(G) else np.zeros(len(U), bool)
            for k in range(len(U)):
                if keep[k]:
                    c = cost[(b(P[k], P_BINS), b(U[k, 4], S_BINS))]
                    c[0] += 1
                    c[1] += int(tp[k])
        prevQ, prevP = U, P

        B = np.array([o.b for o in out], np.float32).reshape(-1, 4)
        for gi, _ in assign(iou(G, B), EVAL_IOU) if len(G) else []:
            last_seen[ids[gi]] = f
        prev = out
    return reach, cost


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--mot17", default="datasets/MOT17/train")
    ap.add_argument("--mot20", default="datasets/MOT20/train")
    ap.add_argument("--split", default="MOT17", choices=["MOT17", "MOT20", "all"])
    args = ap.parse_args()
    seqs = {"MOT17": SEQS17, "MOT20": SEQS20, "all": SEQS17 + SEQS20}[args.split]

    R = defaultdict(lambda: defaultdict(int))
    K = defaultdict(lambda: [0, 0])
    frames_total = 0
    for seq in seqs:
        root = args.mot17 if seq.startswith("MOT17") else args.mot20
        n, cache = load_cache(os.path.join(args.cache, f"{seq}.npz"))
        frames_total += n
        reach, cost = diag_seq(cache, n, load_gt(os.path.join(root, seq, "gt", "gt.txt")))
        for g, d in reach.items():
            for k, v in d.items():
                R[g][k] += v
        for k, v in cost.items():
            K[k][0] += v[0]
            K[k][1] += v[1]
        print(f"{seq} done")

    cats = ["1 (gate)", "2-10", ">10", "never"]
    print(f"\n=== Part A ({args.split}): O2M-only misses by consecutive O2M support (run length) ===")
    print(f"{'gap \\ run':12s}" + "".join(f"{x[2]:>8s}" for x in RUN_BINS) + f"{'total':>9s}")
    for g in cats:
        tot = sum(R[g].values())
        print(f"{g:12s}" + "".join(f"{R[g][x[2]]:8d}" for x in RUN_BINS) + f"{tot:9d}")
    allm = sum(sum(R[g].values()) for g in cats)
    for k in (2, 3, 5):
        reach_k = sum(R[g][x[2]] for g in cats for x in RUN_BINS if x[0] >= k)
        print(f"run >= {k}: {reach_k / max(allm, 1):.1%} of O2M-only misses "
              f"(of which not gate-eligible: {sum(R[g][x[2]] for g in cats[1:] for x in RUN_BINS if x[0] >= k)})")

    print(f"\n=== Part B ({args.split}): candidates NOT used by the previous-frame gate, by persistence p ===")
    print(f"{'p':6s}{'score':>14s}{'count':>10s}{'per frame':>11s}{'precision':>11s}")
    rows = []
    for p in P_BINS:
        for s in S_BINS:
            nn, tp = K[(p[2], s[2])]
            rows.append([args.split, p[2], s[2], nn, tp])
            print(f"{p[2]:6s}{s[2]:>14s}{nn:10d}{nn / max(frames_total, 1):11.2f}"
                  f"{(tp / nn if nn else float('nan')):11.3f}")
    print("\nGate at persistence >= k (all scores):")
    for k in (2, 3, 5, 10):
        nn = sum(K[(p[2], s[2])][0] for p in P_BINS if p[0] >= k for s in S_BINS)
        tp = sum(K[(p[2], s[2])][1] for p in P_BINS if p[0] >= k for s in S_BINS)
        print(f"  k={k:2d}: {nn / max(frames_total, 1):6.2f} added/frame, precision {tp / max(nn, 1):.3f}")
    print("Reference: TDR's previous-frame recoveries had precision 0.664 (pilot, all 11 sequences).")
    with open(f"persist_diag_{args.split}.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["split", "persistence", "score", "count", "tp"])
        w.writerows(rows)


if __name__ == "__main__":
    main()
