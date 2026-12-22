"""
revision4.py  --  evaluation-order, annotation-gap and translation sensitivity. Existing caches only, no forward pass.

  [A] evaluation-order sensitivity (MOT): the manuscript removes every output box that overlaps a distractor
      at IoU >= 0.5 before matching. Variant "ped-first": pedestrians are matched first (same cardinality-first
      matching at IoU 0.5) and only the still-unmatched boxes that overlap a distractor are removed.
      Also counts, per method, the output boxes that overlap both a distractor and an evaluated pedestrian.
  [B] annotation-gap sensitivity: fragment error with trajectories split wherever the annotated frames of a
      pedestrian are not consecutive (segments of >= 3 frames), and the number of switches counted across a gap.
  [C] translation compensation on the same pairs: for every correct candidate that reaches the overlap
      check under TDR, whether IoU(l, q) >= tau holds without and with the TDR-T shift of the lost box l
      (same pairs, same denominator), plus TDR-T run as a full method (E_F, AP50, P, R).
  Every variant reports O2O, SG-O2O, TDR, O2M+NMS means and the paired TDR - SG-O2O differences
  (Wilcoxon, sign test) at frozen settings. Per-sequence values: revision4_perseq_<dataset>_<cache>.csv

Usage:
  python revision4.py --cache cache_two_heads\\yolo26l  --dataset mot
  python revision4.py --cache cache_two_heads\\yolov10l --dataset mot
  python revision4.py --cache cache_dance\\yolo26l  --dataset dance --root datasets\\DanceTrack\\val\\val
  python revision4.py --cache cache_dance\\yolov10l --dataset dance --root datasets\\DanceTrack\\val\\val
"""

import argparse
import csv
import glob
import os
import warnings
from collections import defaultdict

import numpy as np
from scipy.stats import binomtest, wilcoxon

from tdr_pilot import (C, C_LOW, EVAL_IOU, R_MAX, SEQS17, SEQS20, TAU, Box, ap_voc, assign, candidates, greedy_tp,
                       iou, load_cache, load_gt, step)
from revision2 import run2

warnings.filterwarnings("ignore", category=RuntimeWarning)
METHODS = ("O2O", "SG-O2O", "TDR", "O2M+NMS")


# ---------------------------------------------------------------- evaluation with both variants
def evaluate4(outputs, gt, n, order="dis-first"):
    """same metrics as tdr_pilot.evaluate; order: 'dis-first' (manuscript) or 'ped-first' (variant).
    Also returns E_F with trajectories split at annotation gaps, the number of switches across gaps,
    and the number of output boxes overlapping both a distractor and an evaluated pedestrian."""
    status = defaultdict(list)                                    # gid -> [(frame, detected)]
    tp = npred = ngt = both = 0
    frames_preds = {}
    for f in range(1, n + 1):
        B, S, _ = outputs.get(f, (np.zeros((0, 4)), np.zeros(0), []))
        ids, G, dis = gt.get(f, (np.zeros(0, int), np.zeros((0, 4)), np.zeros((0, 4))))
        ondis = (iou(B, dis).max(1) >= EVAL_IOU) if len(B) and len(dis) else np.zeros(len(B), bool)
        onped = (iou(B, G).max(1) >= EVAL_IOU) if len(B) and len(G) else np.zeros(len(B), bool)
        both += int((ondis & onped).sum())
        if order == "dis-first":
            keep = ~ondis
            Bk, Sk = B[keep], S[keep]
            pairs = assign(iou(G, Bk), EVAL_IOU) if len(G) and len(Bk) else []
        else:
            pairs0 = assign(iou(G, B), EVAL_IOU) if len(G) and len(B) else []
            matched = {j for _, j in pairs0}
            keep = np.array([(j in matched) or not ondis[j] for j in range(len(B))], bool)
            idx = np.where(keep)[0]
            remap = {int(j): k for k, j in enumerate(idx)}
            Bk, Sk = B[keep], S[keep]
            pairs = [(i, remap[j]) for i, j in pairs0]
        frames_preds[f] = (Bk, Sk)
        det = {i for i, _ in pairs}
        for gi, gid in enumerate(ids):
            status[gid].append((f, gi in det))
        tp += len(pairs)
        npred += len(Bk)
        ngt += len(G)
    ef, ef_split, across = [], [], 0
    for v in status.values():
        fr = np.array([a for a, _ in v]); d = np.array([b for _, b in v])
        if len(d) >= 3:
            ef.append(np.sum(d[1:] != d[:-1]) / (len(d) - 1))
        gap = np.where(np.diff(fr) > 1)[0]
        across += int(np.sum(d[gap] != d[gap + 1]))
        for seg in np.split(d, gap + 1):
            if len(seg) >= 3:
                ef_split.append(np.sum(seg[1:] != seg[:-1]) / (len(seg) - 1))
    gtd = {f: (gt[f][0], gt[f][1]) for f in gt}
    s50, t50 = greedy_tp(frames_preds, gtd, 0.5)
    return dict(EF=float(np.mean(ef)), EF_split=float(np.mean(ef_split)), across=across,
                AP50=ap_voc(s50, t50, ngt), P=tp / max(npred, 1), R=tp / max(ngt, 1), both=both)


# ---------------------------------------------------------------- translation compensation
def shift_for(prev, D):
    """median displacement of matched (previous output, current detection) centers (as remaining.shift_for)"""
    P = np.array([p.b for p in prev], np.float32).reshape(-1, 4)
    pairs = assign(iou(P, D[:, :4]), TAU) if len(P) and len(D) else []
    if len(pairs) < 3:
        return np.zeros(2, np.float32)
    cp = np.array([(P[i, :2] + P[i, 2:]) / 2 for i, _ in pairs])
    cd = np.array([(D[j, :2] + D[j, 2:4]) / 2 for _, j in pairs])
    return np.median(cd - cp, axis=0).astype(np.float32)


def run_tdr_t(c, n):
    prev, out_all = [], {}
    for f in range(1, n + 1):
        o2o, o2m = c[f"o2o_{f}"], c[f"o2m_{f}"][:, :5]
        D = o2o[o2o[:, 4] > C]
        d = shift_for(prev, D)
        moved = [Box(p.b + np.r_[d, d], p.s, p.r, p.a, p.kind) for p in prev]
        out = step(moved, D, candidates(D, o2m[o2m[:, 4] >= C_LOW]), recover=True)
        out_all[f] = (np.array([o.b for o in out], np.float32).reshape(-1, 4), np.array([o.s for o in out], np.float32),
                      [o.kind for o in out])
        prev = out
    return out_all


def same_pairs(c, n, g):
    """TDR run; for every pedestrian missed by D_t whose box in the previous TDR output is lost (unshifted lost set,
    within budget) and that has a correct one-to-many candidate in Q_t: does the overlap check pass without shift,
    and with the TDR-T shift applied to that same lost box?  Returns (pairs, pass_plain, pass_shift, only_plain,
    only_shift)."""
    prev, prev_match = [], {}
    a = p0 = p1 = o0 = o1 = 0
    for f in range(1, n + 1):
        o2o, o2m = c[f"o2o_{f}"], c[f"o2m_{f}"][:, :5]
        D = o2o[o2o[:, 4] > C]
        Q = candidates(D, o2m[o2m[:, 4] >= C_LOW])
        P = np.array([p.b for p in prev], np.float32).reshape(-1, 4)
        cont = {i for i, _ in assign(iou(P, D[:, :4]), TAU)} if len(P) and len(D) else set()
        L = {i for i in range(len(prev)) if i not in cont and prev[i].r < R_MAX}
        d = shift_for(prev, D)
        out = step(prev, D, Q, recover=True)
        ids, G, _ = g.get(f, (np.zeros(0, int), np.zeros((0, 4)), np.zeros((0, 4))))
        if len(G) and len(Q):
            hit = {i for i, _ in assign(iou(G, D[:, :4]), EVAL_IOU)} if len(D) else set()
            for gi, gid in enumerate(ids):
                if gi in hit or gid not in prev_match or prev_match[gid] not in L:
                    continue
                qm = iou(G[gi:gi + 1], Q[:, :4])[0] >= EVAL_IOU
                if not qm.any():
                    continue
                l = P[prev_match[gid]:prev_match[gid] + 1]
                ok0 = bool((iou(l, Q[qm, :4])[0] >= TAU).any())
                ok1 = bool((iou(l + np.r_[d, d], Q[qm, :4])[0] >= TAU).any())
                a += 1; p0 += ok0; p1 += ok1; o0 += ok0 and not ok1; o1 += ok1 and not ok0
        B = np.array([o.b for o in out], np.float32).reshape(-1, 4)
        prev_match = {ids[i]: j for i, j in assign(iou(G, B), EVAL_IOU)} if len(G) and len(B) else {}
        prev = out
    return a, p0, p1, o0, o1


# ---------------------------------------------------------------- statistics
def paired(x, y, key, lower_better):
    d = np.array([x[s][key] - y[s][key] for s in x])
    nz = int((d != 0).sum())
    pw = wilcoxon(d).pvalue if nz else float("nan")
    better = int((d < 0).sum()) if lower_better else int((d > 0).sum())
    worse = int((d > 0).sum()) if lower_better else int((d < 0).sum())
    ps = binomtest(better, better + worse).pvalue if better + worse else float("nan")
    return f"d{key:8s} {d.mean():+.4f}  non-zero {nz:2d}/{len(d)}  Wilcoxon p {pw:.4f}  sign p {ps:.4f}  TDR better {better}/{len(d)}"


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
            gp = os.path.join(args.root, s, "gt", "gt.txt")
            if os.path.exists(gp):
                n, cc = load_cache(p)
                data[s] = (n, cc, load_gt(gp))
    print(f"revision4 | {tag} | {args.dataset} | {len(data)} sequences")

    outs = {m: {s: {f: v[:3] for f, v in run2(cc, n, m)[0].items()} for s, (n, cc, g) in data.items()} for m in METHODS}
    outs["TDR-T"] = {s: run_tdr_t(cc, n) for s, (n, cc, g) in data.items()}
    R = {o: {m: {s: evaluate4(outs[m][s], data[s][2], data[s][0], o) for s in data} for m in outs}
         for o in ("dis-first", "ped-first")}

    for o in ("dis-first", "ped-first"):
        print(f"\n[A/B] evaluation order: {o}  (dis-first = manuscript)")
        print(f"  {'method':8s} {'EF':>8s} {'EF_split':>9s} {'AP50':>8s} {'P':>8s} {'R':>8s} {'both':>7s} {'across':>7s}")
        for m in outs:
            r = R[o][m]
            print(f"  {m:8s} {np.mean([r[s]['EF'] for s in r]):8.4f} {np.mean([r[s]['EF_split'] for s in r]):9.4f} "
                  f"{np.mean([r[s]['AP50'] for s in r]):8.4f} {np.mean([r[s]['P'] for s in r]):8.4f} "
                  f"{np.mean([r[s]['R'] for s in r]):8.4f} {sum(r[s]['both'] for s in r):7d} {sum(r[s]['across'] for s in r):7d}")
        for key, lb in (("EF", True), ("EF_split", True), ("AP50", False), ("P", False)):
            print("  TDR - SG-O2O  " + paired(R[o]["TDR"], R[o]["SG-O2O"], key, lb))
        for key, lb in (("EF", True), ("AP50", False), ("P", False)):
            print("  TDR-T - TDR   " + paired(R[o]["TDR-T"], R[o]["TDR"], key, lb))

    print("\n[C] translation compensation on the same (lost box, correct candidate) pairs, TDR run")
    print(f"  {'sequence':14s} {'pairs':>7s} {'pass':>7s} {'pass+shift':>11s} {'only plain':>11s} {'only shift':>11s}")
    tot = np.zeros(5, int)
    for s, (n, cc, g) in data.items():
        r = np.array(same_pairs(cc, n, g)); tot += r
        print(f"  {s:14s} {r[0]:7d} {r[1]:7d} {r[2]:11d} {r[3]:11d} {r[4]:11d}")
    print(f"  {'pooled':14s} {tot[0]:7d} {tot[1]:7d} {tot[2]:11d} {tot[3]:11d} {tot[4]:11d}")

    fn = f"revision4_perseq_{args.dataset}_{tag}.csv"
    with open(fn, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["order", "sequence", "method", "EF", "EF_split", "AP50", "P", "R", "both", "across"])
        for o in R:
            for m in R[o]:
                for s, r in R[o][m].items():
                    w.writerow([o, s, m] + [f"{r[k]:.6f}" for k in ("EF", "EF_split", "AP50", "P", "R")] + [r["both"], r["across"]])
    print(f"\nwrote {fn}")


if __name__ == "__main__":
    main()
