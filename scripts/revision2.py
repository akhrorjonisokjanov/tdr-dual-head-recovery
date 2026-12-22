"""
revision2.py  --  trajectory diagnostics, controlled O2M+NMS comparison, suppression recount, MOT-fixed thresholds.
Uses ONLY the existing two-head caches (no new forward pass) and the evaluation of tdr_pilot.py.

  [A] main methods with the extra trajectory diagnostics:
        EF, EF_det (trajectories detected at least once), coverage (share of trajectories detected at least once),
        DR, AP50, AP75, AP50 with the VOC matching rule (sensitivity), P, R,
        mean longest internal gap (frames; a run of misses with detections on both sides),
        share of internal gaps of 1-2 / 3-5 / >5 frames, and for added boxes the precision by age.
      methods: O2O, SG-O2O, TDR,
               O2M+NMS (library path: best class = person), O2M+NMS-person (controlled: person score of every
               anchor, the same candidate pool as TDR, greedy NMS IoU 0.7, cap 300)
  [B] paired tests: TDR vs O2M+NMS-person at matched precision and recall
      (threshold grid 0.05..0.50, gap = comparator - TDR, matched if |gap| <= 0.005), cap-hit rate of the NMS paths
  [C] suppression recount with one boundary s > c on both sides (Section III-E):
      GT instances with a candidate (person score > c, IoU >= 0.5) -> still with best class person -> after
      library NMS; and after the controlled person NMS
  [D] (DanceTrack only) comparator thresholds fixed in advance (from MOT) instead of matched on DanceTrack

Usage (from the repository folder):
  python revision2.py --cache cache_two_heads\\yolo26l  --dataset mot
  python revision2.py --cache cache_two_heads\\yolov10l --dataset mot
  python revision2.py --cache cache_dance\\yolo26l  --dataset dance --root datasets\\DanceTrack\\val\\val --fixed 0.08 0.20 0.21
  python revision2.py --cache cache_dance\\yolov10l --dataset dance --root datasets\\DanceTrack\\val\\val --fixed 0.08 0.19 0.22
  (--fixed = SG-O2O c_low at matched P, O2M+NMS c at matched P, O2M+NMS c at matched R, as selected on MOT, Table IV)
Paste the whole console output back.
"""

import argparse
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)
import glob
import os
from collections import defaultdict

import numpy as np

import tdr_pilot as tp
from tdr_pilot import (C, C_LOW, EVAL_IOU, SEQS17, SEQS20, Box, assign, candidates, evaluate, iou, load_cache,
                       load_gt, remove_distractors, step)
from stats_fix import GAP_OK, compare, holm, skip_comparisons

NMS_IOU, CAP = 0.7, 300
GRID = [round(x, 2) for x in np.arange(0.05, 0.5001, 0.01)]


# ---------------------------------------------------------------- methods (keep the age of every added box)
def nms_person(o2m, iou_thr=NMS_IOU, cap=CAP):
    """greedy NMS on the person score of every anchor (score >= 0.05 already), at most `cap` boxes"""
    if len(o2m) == 0:
        return o2m[:, :5], False
    a = o2m[np.argsort(-o2m[:, 4], kind="stable"), :5]
    keep, alive = [], np.ones(len(a), bool)
    for i in range(len(a)):
        if not alive[i]:
            continue
        keep.append(i)
        if len(keep) == cap:
            break
        alive[i + 1:] &= iou(a[i:i + 1, :4], a[i + 1:, :4])[0] < iou_thr
    return a[keep], len(keep) == cap


def run2(cache, n, method):
    """returns outputs frame -> (B, S, kinds, ages) and the number of frames whose NMS output hit the cap"""
    prev, out_all, caphit = [], {}, 0
    for f in range(1, n + 1):
        o2o, o2m = cache[f"o2o_{f}"], cache[f"o2m_{f}"]
        D = o2o[o2o[:, 4] > C]
        if method == "O2O":
            out = [Box(d[:4], d[4]) for d in D]
        elif method == "O2M+NMS":
            d = cache[f"o2m_nms_{f}"]
            caphit += len(d) >= CAP
            out = [Box(x[:4], x[4]) for x in d[d[:, 4] > C]]
        elif method.startswith("O2M+NMS-person"):
            d, hit = nms_person(o2m)
            caphit += hit
            out = [Box(x[:4], x[4]) for x in d[d[:, 4] > C]]
        else:
            src = o2o[(o2o[:, 4] >= C_LOW) & (o2o[:, 4] <= C)] if method == "SG-O2O" else o2m[o2m[:, 4] >= C_LOW, :5]
            out = step(prev, D, candidates(D, src), recover=True)
        out_all[f] = (np.array([o.b for o in out], np.float32).reshape(-1, 4), np.array([o.s for o in out], np.float32),
                      [o.kind for o in out], [o.r if o.kind == "rec" else 0 for o in out])
        prev = out
    return out_all, caphit


def nms_person_at(cache, n, c):
    o = {}
    for f in range(1, n + 1):
        d, _ = nms_person(cache[f"o2m_{f}"])
        d = d[d[:, 4] > c]
        o[f] = (d[:, :4], d[:, 4], [], [])
    return o


# ---------------------------------------------------------------- extra diagnostics
def voc_ap50(outputs, gt, n):
    """VOC rule: each detection goes to its highest-IoU GT; if that GT is taken, the detection is a false positive"""
    allp, ngt = [], 0
    for f in range(1, n + 1):
        B, S = outputs[f][0], outputs[f][1]
        ids, G, dis = gt.get(f, (np.zeros(0, int), np.zeros((0, 4)), np.zeros((0, 4))))
        keep = remove_distractors(B, dis)
        B, S = B[keep], S[keep]
        ngt += len(G)
        if len(B) and len(G):
            I = iou(B, G)
            allp += [(S[i], f, int(I[i].argmax()), float(I[i].max())) for i in range(len(B))]
        else:
            allp += [(S[i], f, -1, 0.0) for i in range(len(B))]
    allp.sort(key=lambda x: -x[0])
    used, tps = set(), np.zeros(len(allp))
    for k, (s, f, j, v) in enumerate(allp):
        if v >= EVAL_IOU and (f, j) not in used:
            used.add((f, j))
            tps[k] = 1
    return tp.ap_voc(np.array([a[0] for a in allp]), tps, ngt)


def traj_diag(outputs, gt, n):
    status = defaultdict(list)
    add_age = defaultdict(lambda: [0, 0])                       # age -> [added, correct]
    for f in range(1, n + 1):
        B, S, kinds, ages = outputs[f]
        ids, G, dis = gt.get(f, (np.zeros(0, int), np.zeros((0, 4)), np.zeros((0, 4))))
        keep = remove_distractors(B, dis)
        B = B[keep]
        kinds = [k for k, m in zip(kinds, keep) if m]
        ages = [a for a, m in zip(ages, keep) if m]
        pairs = assign(iou(G, B), EVAL_IOU)
        det = {i for i, _ in pairs}
        mp = {j for _, j in pairs}
        for gi, gid in enumerate(ids):
            status[gid].append(gi in det)
        for j, (k, a) in enumerate(zip(kinds, ages)):
            if k != "det":
                add_age[a][0] += 1
                add_age[a][1] += j in mp
    ef_det, cov, longest, gaps = [], [], [], []
    for v in status.values():
        if len(v) < 3:
            continue
        v = np.array(v)
        cov.append(v.any())
        if not v.any():
            continue
        ef_det.append(np.sum(v[1:] != v[:-1]) / (len(v) - 1))
        idx = np.where(v)[0]
        inner = v[idx[0]:idx[-1] + 1]
        runs, r = [], 0
        for x in inner:
            if not x:
                r += 1
            elif r:
                runs.append(r)
                r = 0
        gaps += runs
        longest.append(max(runs) if runs else 0)
    g = np.array(gaps) if gaps else np.zeros(0)
    return dict(EF_det=float(np.mean(ef_det)), COV=float(np.mean(cov)), LONG=float(np.mean(longest)),
                G12=float(np.mean(g <= 2)) if len(g) else np.nan, G35=float(np.mean((g >= 3) & (g <= 5))) if len(g) else np.nan,
                G6=float(np.mean(g > 5)) if len(g) else np.nan, NGAP=len(g)), add_age


def pr_only(outputs, gt, n):
    r = evaluate({f: v[:3] for f, v in outputs.items()}, gt, n)
    return r["P"], r["R"]


# ---------------------------------------------------------------- suppression recount (one boundary s > c)
def recount(cache, n, gt):
    c = defaultdict(int)
    for f in range(1, n + 1):
        ids, G, dis = gt.get(f, (np.zeros(0, int), np.zeros((0, 4)), np.zeros((0, 4))))
        if len(G) == 0:
            continue
        o2m = cache[f"o2m_{f}"]
        a = o2m[o2m[:, 4] > C]
        if len(a) == 0:
            continue
        m_any = (iou(G, a[:, :4]) >= EVAL_IOU)
        has = m_any.any(1)
        best = a[:, 5] == 0
        has_best = (m_any & best[None, :]).any(1)
        lib = cache[f"o2m_nms_{f}"]
        lib = lib[lib[:, 4] > C]
        has_lib = (iou(G, lib[:, :4]) >= EVAL_IOU).any(1) if len(lib) else np.zeros(len(G), bool)
        pn, _ = nms_person(o2m)
        pn = pn[pn[:, 4] > C]
        has_pn = (iou(G, pn[:, :4]) >= EVAL_IOU).any(1) if len(pn) else np.zeros(len(G), bool)
        c["with candidate (person score > c)"] += int(has.sum())
        c["  lost by class selection (best class not person)"] += int((has & ~has_best).sum())
        c["  lost by library NMS after class selection"] += int((has_best & ~has_lib).sum())
        c["  lost by library path in total"] += int((has & ~has_lib).sum())
        c["  lost by person-score NMS (controlled)"] += int((has & ~has_pn).sum())
    return c


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--dataset", choices=["mot", "dance"], required=True)
    ap.add_argument("--mot17", default="datasets/MOT17/train")
    ap.add_argument("--mot20", default="datasets/MOT20/train")
    ap.add_argument("--root", default=None, help="DanceTrack folder holding the sequences")
    ap.add_argument("--fixed", nargs=3, type=float, default=None,
                    help="MOT-selected thresholds: SG-O2O c_low (matched P), O2M+NMS c (matched P), O2M+NMS c (matched R)")
    args = ap.parse_args()
    tag = os.path.basename(os.path.normpath(args.cache))
    data = {}
    if args.dataset == "mot":
        for s in SEQS17 + SEQS20:
            root = args.mot17 if s.startswith("MOT17") else args.mot20
            p = os.path.join(args.cache, f"{s}.npz")
            if os.path.exists(p):
                n, cc = load_cache(p)
                data[s] = (n, cc, load_gt(os.path.join(root, s, "gt", "gt.txt")))
    else:
        for p in sorted(glob.glob(os.path.join(args.cache, "*.npz"))):
            s = os.path.splitext(os.path.basename(p))[0]
            g = os.path.join(args.root, s, "gt", "gt.txt")
            if os.path.exists(g):
                n, cc = load_cache(p)
                data[s] = (n, cc, load_gt(g))
    seqs = list(data)
    print(f"revision2 | {tag} | {args.dataset} | {len(seqs)} sequences | {sum(v[0] for v in data.values())} frames")

    methods = ["O2O", "SG-O2O", "TDR", "O2M+NMS", "O2M+NMS-person"]
    outs, caps = {}, {}
    for m in methods:
        outs[m], caps[m] = {}, 0
        for s, (n, cc, g) in data.items():
            o, h = run2(cc, n, m)
            outs[m][s] = o
            caps[m] += h
    E, X, AGE = {}, {}, {}
    for m in methods:
        E[m], X[m], AGE[m] = {}, {}, defaultdict(lambda: [0, 0])
        for s, (n, cc, g) in data.items():
            r = evaluate({f: v[:3] for f, v in outs[m][s].items()}, g, n)
            r["AP50voc"] = voc_ap50(outs[m][s], g, n)
            d, aa = traj_diag(outs[m][s], g, n)
            r.update(d)
            E[m][s] = r
            for k, v in aa.items():
                AGE[m][k][0] += v[0]
                AGE[m][k][1] += v[1]

    nfr = sum(v[0] for v in data.values())
    print("\n[A] mean over sequences")
    cols = ("EF", "EF_det", "COV", "DR", "AP50", "AP75", "AP50voc", "P", "R", "LONG", "G12", "G35", "G6")
    print(f"  {'method':16s}" + "".join(f"{k:>9s}" for k in cols) + "  cap-hit frames")
    for m in methods:
        print(f"  {m:16s}" + "".join(f"{np.nanmean([E[m][s][k] for s in seqs]):9.4f}" for k in cols) +
              (f"  {caps[m]}/{nfr}" if m.startswith("O2M") else ""))
    print("\n  added boxes by age (pooled): age: added / precision")
    for m in ("SG-O2O", "TDR"):
        print(f"  {m:10s} " + "  ".join(f"{a}: {v[0]} / {v[1] / max(v[0], 1):.3f}" for a, v in sorted(AGE[m].items())))

    rng = np.random.default_rng(0)
    rows = []
    print("\n[B] paired comparisons (Wilcoxon over sequences, uncorrected; Holm over the two E_F tests below)")
    pe = {}
    # advance the bootstrap stream past two comparisons not reported in the article, so that the intervals below
    # reproduce the run reported in the article exactly
    skip_comparisons(rng, len(seqs), 2)
    tP = np.mean([E["TDR"][s]["P"] for s in seqs])
    tR = np.mean([E["TDR"][s]["R"] for s in seqs])
    grid = {}
    for c in GRID:
        o = {s: nms_person_at(cc, n, c) for s, (n, cc, g) in data.items()}
        grid[c] = (np.mean([pr_only(o[s], data[s][2], data[s][0])[0] for s in seqs]),
                   np.mean([pr_only(o[s], data[s][2], data[s][0])[1] for s in seqs]), o)
    for lab, idx, tgt in (("matched P", 0, tP), ("matched R", 1, tR)):
        c = min(grid, key=lambda v: abs(grid[v][idx] - tgt))
        gap = grid[c][idx] - tgt
        o = grid[c][2]
        Ec = {}
        for s, (n, cc, g) in data.items():
            r = evaluate({f: v[:3] for f, v in o[s].items()}, g, n)
            Ec[s] = r
        pe[f"TDR-NMSperson {lab}"] = compare("TDR - O2M+NMS-person",
                                              f"{lab} c={c:.2f} gap {gap:+.4f} {'MATCHED' if abs(gap) <= GAP_OK else 'NOT matched'}",
                                              E["TDR"], Ec, seqs, rng, rows)["EF"]
    ks = list(pe)
    for k, hp in zip(ks, holm([pe[k] for k in ks])):
        print(f"    {k:28s} raw p {pe[k]:.4f}  Holm p {hp:.4f}")

    print("\n[C] suppression recount, one boundary (score > c) on both sides, pooled")
    tot = defaultdict(int)
    for s, (n, cc, g) in data.items():
        for k, v in recount(cc, n, g).items():
            tot[k] += v
    base = max(tot["with candidate (person score > c)"], 1)
    for k, v in tot.items():
        print(f"  {k:52s} {v:9d}  ({100 * v / base:.2f}%)")

    if args.dataset == "dance" and args.fixed:
        cl, cP, cR = args.fixed
        print(f"\n[D] comparator thresholds fixed from MOT (c_low {cl:.2f}; O2M+NMS c {cP:.2f} / {cR:.2f})")
        from remaining import run_timed
        from stats_fix import nms_outputs
        sg = {s: evaluate(run_timed("SG-O2O", cc, n, g, c_low=cl)[0], g, n) for s, (n, cc, g) in data.items()}
        pf = {}
        pf["SG fixed"] = compare("TDR - SG-O2O", f"MOT-fixed c_low {cl:.2f}, P gap "
                                 f"{np.mean([sg[s]['P'] for s in seqs]) - tP:+.4f}", E["TDR"], sg, seqs, rng, rows)["EF"]
        for lab, c, key, tgt in (("P", cP, "P", tP), ("R", cR, "R", tR)):
            nm = {s: evaluate(nms_outputs(cc, n, c), g, n) for s, (n, cc, g) in data.items()}
            pf[f"NMS fixed {lab}"] = compare("TDR - O2M+NMS", f"MOT-fixed c {c:.2f}, {lab} gap "
                                             f"{np.mean([nm[s][key] for s in seqs]) - tgt:+.4f}", E["TDR"], nm, seqs, rng, rows)["EF"]
        ks = list(pf)
        for k, hp in zip(ks, holm([pf[k] for k in ks])):
            print(f"    {k:20s} raw p {pf[k]:.4f}  Holm p {hp:.4f}")


if __name__ == "__main__":
    main()
