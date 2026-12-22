"""
diag3.py  --  additional diagnostics of seed precision and candidate quality.

Part 1  seed precision under the EVALUATION matching
        persist_diag.py measured the precision of persistent candidates with any-overlap matching (a candidate
        counts as correct if it overlaps ANY pedestrian at IoU >= 0.5). Here the extended method itself is run
        (tdr_ext.run_ext, N = 1, k in {3, 5, 10}) and its emitted boxes are matched to ground truth exactly as in
        evaluate(): distractor removal, then cardinality-first one-to-one assignment at IoU 0.5 over ALL output
        boxes of the frame. Reported per kind (rec = previous-frame recovery, seed = persistence gate):
        pooled precision and per-sequence mean precision, MOT17 and MOT20 separately.

Part 2  identity-level view of the O2M-only misses (same definition as gap_diag.py, TDR run as in tdr_pilot)
        - distinct pedestrians (ground-truth ids) that have at least one O2M-only miss
        - how many of them TDR never reports at any frame of the sequence, and how many are never reported
          before their first O2M-only miss
        - lengths of runs of consecutive O2M-only-miss frames per pedestrian
        plus the instance-level gap / visibility / height tables of gap_diag.py (so they exist for both detectors).

Usage:
  python diag3.py --cache cache_two_heads\\yolo26l
  python diag3.py --cache cache_two_heads\\yolov10l
"""

import argparse
import os
from collections import Counter, defaultdict

import numpy as np

from tdr_pilot import (C, C_LOW, EVAL_IOU, SEQS17, SEQS20, assign, candidates, iou, load_cache, load_gt,
                       remove_distractors, step)
from tdr_ext import run_ext
from gap_diag import load_vis_h, report

RUN_BINS = [(1, 1, "1"), (2, 4, "2-4"), (5, 9, "5-9"), (10, 29, "10-29"), (30, 10 ** 9, ">=30")]


def kind_precision(outputs, gt, n):
    tp, cnt = Counter(), Counter()
    for f in range(1, n + 1):
        B, S, K = outputs[f]
        ids, G, dis = gt.get(f, (np.zeros(0, int), np.zeros((0, 4)), np.zeros((0, 4))))
        keep = np.where(remove_distractors(B, dis))[0]
        matched = {int(keep[j]) for _, j in assign(iou(G, B[keep]), EVAL_IOU)} if len(keep) else set()
        for j in keep:
            cnt[K[j]] += 1
            tp[K[j]] += int(j) in matched
    return tp, cnt


def part1(data):
    print("\n=== Part 1: precision of emitted boxes under the evaluation matching (N = 1) ===")
    for k in (3, 5, 10):
        for ds in ("MOT17", "MOT20"):
            pooled_tp, pooled_n, per = Counter(), Counter(), defaultdict(list)
            for s, (n, c, g, _) in data.items():
                if not s.startswith(ds):
                    continue
                tp, cnt = kind_precision(run_ext(c, n, "O2M", 1, k), g, n)
                pooled_tp.update(tp)
                pooled_n.update(cnt)
                for kd in ("rec", "seed"):
                    if cnt[kd]:
                        per[kd].append(tp[kd] / cnt[kd])
            line = f"  k={k:2d} {ds}: "
            for kd in ("rec", "seed"):
                pp = pooled_tp[kd] / pooled_n[kd] if pooled_n[kd] else float("nan")
                ps = np.mean(per[kd]) if per[kd] else float("nan")
                nf = sum(v[0] for s, v in data.items() if s.startswith(ds))
                line += (f"{kd}: n {pooled_n[kd]:7d} ({pooled_n[kd] / nf:5.2f}/frame) pooled P {pp:.3f}"
                         f" per-seq mean P {ps:.3f}   ")
            print(line)


def diag_ids(cache, n, gt, vis_h):
    """gap_diag.diag_seq with the ground-truth id and frame kept, plus the frames at which TDR reports each id"""
    prev, last_seen, rows, reported = [], {}, [], defaultdict(list)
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
                    continue
                gap = f - last_seen[gid] if gid in last_seen else None
                v, h = vis_h.get((f, int(gid)), (np.nan, np.nan))
                rows.append((int(gid), f, gap, v, h))
            B = np.array([o.b for o in out], np.float32).reshape(-1, 4)
            for gi, _ in assign(iou(G, B), EVAL_IOU):
                last_seen[ids[gi]] = f
                reported[int(ids[gi])].append(f)
        prev = out
    return rows, reported


def binname(v):
    for lo, hi, name in RUN_BINS:
        if lo <= v <= hi:
            return name


def part2(data):
    print("\n=== Part 2: O2M-only misses at pedestrian (identity) level ===")
    inst = defaultdict(list)
    for ds in ("MOT17", "MOT20"):
        n_ids = never_any = never_before = 0
        runs = []
        for s, (n, c, g, vh) in data.items():
            if not s.startswith(ds):
                continue
            rows, reported = diag_ids(c, n, g, vh)
            inst[ds] += [(gap, v, h) for _, _, gap, v, h in rows]
            by_id = defaultdict(list)
            for gid, f, *_ in rows:
                by_id[gid].append(f)
            n_ids += len(by_id)
            for gid, fr in by_id.items():
                if not reported.get(gid):
                    never_any += 1
                if not reported.get(gid) or min(reported[gid]) > min(fr):
                    never_before += 1
                fr = sorted(fr)
                r = 1
                for a, b in zip(fr, fr[1:]):
                    if b == a + 1:
                        r += 1
                    else:
                        runs.append(r)
                        r = 1
                runs.append(r)
        print(f"\n  {ds}: {len(inst[ds])} O2M-only misses from {n_ids} distinct pedestrians "
              f"({len(inst[ds]) / max(n_ids, 1):.1f} per pedestrian)")
        print(f"    never reported by TDR at any frame: {never_any} ({never_any / max(n_ids, 1):.1%}); "
              f"not reported before their first O2M-only miss: {never_before} ({never_before / max(n_ids, 1):.1%})")
        cr = Counter(binname(r) for r in runs)
        print(f"    runs of consecutive O2M-only-miss frames: {len(runs)} runs, median length "
              f"{np.median(runs) if runs else float('nan'):.0f}; " +
              "  ".join(f"{nm}: {cr[nm] / max(len(runs), 1):.1%}" for _, _, nm in RUN_BINS))
        print(f"    share of O2M-only misses lying in runs >= 5 frames: "
              f"{sum(r for r in runs if r >= 5) / max(sum(runs), 1):.1%}")
    for ds in ("MOT17", "MOT20"):
        report(ds + " (instance level, as gap_diag.py)", inst[ds])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--mot17", default="datasets/MOT17/train")
    ap.add_argument("--mot20", default="datasets/MOT20/train")
    ap.add_argument("--seqs", nargs="*", default=None)
    args = ap.parse_args()
    data = {}
    for s in args.seqs or SEQS17 + SEQS20:
        p = os.path.join(args.cache, f"{s}.npz")
        if not os.path.exists(p):
            print(f"[skip] {p}")
            continue
        n, c = load_cache(p)
        gp = os.path.join(args.mot17 if s.startswith("MOT17") else args.mot20, s, "gt", "gt.txt")
        data[s] = (n, c, load_gt(gp), load_vis_h(gp))
    print(f"detector cache: {os.path.basename(os.path.normpath(args.cache))} | sequences: {len(data)}")
    part1(data)
    part2(data)


if __name__ == "__main__":
    main()
