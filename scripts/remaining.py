"""
remaining.py  --  further analyses computed from the existing cache.

Parts (run all, or one with --what):
  matched   : TDR vs O2M+NMS at matched precision and matched recall; TDR vs SG-O2O at matched precision
  suppress  : pedestrians that lose every matching one-to-many candidate to NMS (Section III-E)
  quality   : precision and IoU of added boxes by age, score interleaving, score-replacement counterfactual
  reference : O2O at c = 0.10, ByteTrack and BoT-SORT (relaxed input 0.10), per-frame overhead of every method
  motion    : per-sequence scene motion, temporal rejection rate, TDR-T (translation compensation)

All methods read the same cache and are evaluated with tdr_pilot.evaluate.
Usage:
  python remaining.py --cache cache_two_heads\\yolo26l --mot17 datasets\\MOT17\\train --mot20 datasets\\MOT20\\train
  python remaining.py ... --what matched          (one part only)
Outputs: printed summary + remaining_<part>_<detector>.csv
"""

import argparse
import configparser
import csv
import glob
import os
import time
from collections import defaultdict

import cv2
import numpy as np
from scipy.stats import spearmanr, wilcoxon

from tdr_pilot import (C, C_LOW, EVAL_IOU, R_MAX, SEQS17, SEQS20, TAU, Box, assign, candidates, evaluate,
                       hysteresis_dets, iou, load_cache, load_gt, remove_distractors, run, step)

GAP_OK = 0.005   # largest precision/recall gap still labeled "matched" (manuscript V-D, placeholder value)


# ------------------------------------------------------------------ helpers
def roots(args, seq):
    return args.mot17 if seq.startswith("MOT17") else args.mot20


def load_all(args, seqs):
    data = {}
    for s in seqs:
        p = os.path.join(args.cache, f"{s}.npz")
        if not os.path.exists(p):
            print(f"[skip] {p}")
            continue
        n, cache = load_cache(p)
        data[s] = (n, cache, load_gt(os.path.join(roots(args, s), s, "gt", "gt.txt")))
    return data


def pack(out):
    return (np.array([o.b for o in out], np.float32).reshape(-1, 4), np.array([o.s for o in out], np.float32),
            [o.kind for o in out])


def pr_light(outputs, gt, n):
    """precision and recall exactly as evaluate(), without AP (fast, for operating-point sweeps)"""
    tp = npred = ngt = 0
    for f in range(1, n + 1):
        B, S, _ = outputs.get(f, (np.zeros((0, 4)), np.zeros(0), []))
        ids, G, dis = gt.get(f, (np.zeros(0, int), np.zeros((0, 4)), np.zeros((0, 4))))
        B = B[remove_distractors(B, dis)]
        tp += len(assign(iou(G, B), EVAL_IOU))
        npred += len(B)
        ngt += len(G)
    return tp / max(npred, 1), tp / max(ngt, 1)


def mean(d, k):
    return float(np.nanmean([v[k] for v in d.values()]))


def paired(A, B, seqs, keys=("EF", "AP50", "AP75", "P", "R")):
    rows = []
    for k in keys:
        x = np.array([A[s][k] for s in seqs])
        y = np.array([B[s][k] for s in seqs])
        d = x - y
        p = wilcoxon(x, y).pvalue if np.any(d != 0) else float("nan")
        nb = int((d < 0).sum()) if k == "EF" else int((d > 0).sum())
        rows.append((k, d.mean(), p, nb))
        print(f"    d{k:5s} {d.mean():+.4f}   p = {p:.4f}   better on {nb}/{len(seqs)}")
    return rows


# ------------------------------------------------------------------ method runner with timing
class Dets:
    """Results-like object for the Ultralytics trackers."""

    def __init__(self, xyxy, conf):
        self.xyxy = np.asarray(xyxy, np.float32).reshape(-1, 4)
        self.conf = np.asarray(conf, np.float32).reshape(-1)
        self.cls = np.zeros(len(self.conf), np.float32)

    @property
    def xywh(self):
        b = self.xyxy
        return np.c_[(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2, b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]]

    def __len__(self):
        return len(self.conf)

    def __getitem__(self, m):
        return Dets(self.xyxy[m], self.conf[m])


def make_tracker(kind):
    from ultralytics.utils import ROOT, YAML, IterableSimpleNamespace
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.trackers.bot_sort import BOTSORT
    cfg = IterableSimpleNamespace(**YAML.load(ROOT / "cfg" / "trackers" / f"{kind}.yaml"))
    return BYTETracker(cfg) if kind == "bytetrack" else BOTSORT(cfg)


def shift_for(prev, D):
    """median displacement of matched (previous output, current detection) centers: global translation estimate"""
    P = np.array([p.b for p in prev], np.float32).reshape(-1, 4)
    pairs = assign(iou(P, D[:, :4]), TAU) if len(P) and len(D) else []
    if len(pairs) < 3:
        return np.zeros(2, np.float32)
    cp = np.array([(P[i, :2] + P[i, 2:]) / 2 for i, _ in pairs])
    cd = np.array([(D[j, :2] + D[j, 2:4]) / 2 for _, j in pairs])
    return np.median(cd - cp, axis=0).astype(np.float32)


def step_T(prev, D, Q, recover):
    """tdr_pilot.step with lost boxes shifted by the estimated global translation before the gate"""
    d = shift_for(prev, D)
    moved = [Box(p.b + np.r_[d, d], p.s, p.r, p.a, p.kind) for p in prev]
    return step(moved, D, Q, recover)


def run_timed(method, cache, n, gt, img_dir=None, c_low=C_LOW):
    """Same logic as tdr_pilot.run for the shared methods, plus trackers, O2O@0.10, TDR-T.
    Returns outputs and the list of per-frame update times (seconds), detector excluded."""
    prev, outputs, times = [], {}, []
    trk = make_tracker("bytetrack" if method == "ByteTrack" else "botsort") if method in ("ByteTrack",
                                                                                         "BoT-SORT") else None
    frames = sorted(glob.glob(os.path.join(img_dir, "*.jpg"))) if method == "BoT-SORT" else None
    for f in range(1, n + 1):
        o2o, o2m = cache[f"o2o_{f}"], cache[f"o2m_{f}"][:, :5]
        img = cv2.imread(frames[f - 1]) if frames else None
        t0 = time.perf_counter()
        D = o2o[o2o[:, 4] > C]
        if method == "O2O":
            out = [Box(d[:4], d[4]) for d in D]
        elif method == "O2O@0.10":
            out = [Box(d[:4], d[4]) for d in o2o[o2o[:, 4] > 0.10]]
        elif method in ("ByteTrack", "BoT-SORT"):
            x = o2o[o2o[:, 4] >= 0.10]
            res = trk.update(Dets(x[:, :4], x[:, 4]), img)
            out = [Box(r[:4], r[5]) for r in res] if len(res) else []
        elif method == "Hysteresis":
            Dh, low = hysteresis_dets(prev, o2o)
            out = step(prev, Dh, None, recover=False)
            for o, m in zip(out, list(low) + [False] * (len(out) - len(low))):
                if m:
                    o.kind = "hyst"
        else:  # SG-O2O, TDR, TDR-T
            src = o2o[(o2o[:, 4] >= c_low) & (o2o[:, 4] <= C)] if method.startswith("SG") else o2m[o2m[:, 4] >= c_low]
            Q = candidates(D, src)
            out = (step_T if method == "TDR-T" else step)(prev, D, Q, recover=True)
        times.append(time.perf_counter() - t0)
        outputs[f] = pack(out)
        prev = out
    return outputs, times


# ------------------------------------------------------------------ parts
def part_matched(data, tag):
    seqs = list(data)
    print("\n=== matched operating points ===")
    TDR = {s: evaluate(run(c, n, g, "TDR"), g, n) for s, (n, c, g) in data.items()}
    tP, tR = mean(TDR, "P"), mean(TDR, "R")
    print(f"TDR (frozen) mean P {tP:.4f}, mean R {tR:.4f}")

    # O2M+NMS: sweep c on the cached NMS output (stored down to 0.05)
    sweep = {}
    for c in np.round(np.arange(0.05, 0.501, 0.01), 2):
        pr = {s: pr_light({f: (cc[f"o2m_nms_{f}"][cc[f"o2m_nms_{f}"][:, 4] > c][:, :4],
                               cc[f"o2m_nms_{f}"][cc[f"o2m_nms_{f}"][:, 4] > c][:, 4], [])
                           for f in range(1, n + 1)}, g, n) for s, (n, cc, g) in data.items()}
        sweep[c] = (np.mean([v[0] for v in pr.values()]), np.mean([v[1] for v in pr.values()]))
    rows = []
    for label, idx, target in (("matched precision", 0, tP), ("matched recall", 1, tR)):
        c_star = min(sweep, key=lambda c: abs(sweep[c][idx] - target))
        gap = sweep[c_star][idx] - target
        ok = abs(gap) <= GAP_OK
        print(f"\n  O2M+NMS {label}: c = {c_star:.2f}, gap {gap:+.4f} -> {'MATCHED' if ok else 'NOT matched (report curves)'}")
        M = {s: evaluate({f: (cc[f"o2m_nms_{f}"][cc[f"o2m_nms_{f}"][:, 4] > c_star][:, :4],
                              cc[f"o2m_nms_{f}"][cc[f"o2m_nms_{f}"][:, 4] > c_star][:, 4], [])
                          for f in range(1, n + 1)}, g, n) for s, (n, cc, g) in data.items()}
        print(f"  TDR - O2M+NMS(c={c_star:.2f}):")
        for k, md, p, nb in paired(TDR, M, seqs):
            rows.append(["TDR - O2M+NMS", label, c_star, gap, k, md, p, nb])

    # SG-O2O: candidates are low-scored O2O boxes; lower c_low admits more of them
    print("\n  SG-O2O c_low search for TDR's precision:")
    best = None
    for cl in (0.10, 0.09, 0.08, 0.07, 0.06, 0.05, 0.12, 0.15):
        outs = {s: run_timed("SG-O2O", c, n, g, c_low=cl)[0] for s, (n, c, g) in data.items()}
        p = np.mean([pr_light(outs[s], data[s][2], data[s][0])[0] for s in seqs])
        print(f"    c_low = {cl:.2f}: mean P {p:.4f} (gap {p - tP:+.4f})")
        if best is None or abs(p - tP) < abs(best[1] - tP):
            best = (cl, p, outs)
    cl, p, outs = best
    gap = p - tP
    print(f"  SG-O2O matched precision: c_low = {cl:.2f}, gap {gap:+.4f} -> {'MATCHED' if abs(gap) <= GAP_OK else 'NOT matched'}")
    S = {s: evaluate(outs[s], data[s][2], data[s][0]) for s in seqs}
    print("  TDR - SG-O2O(matched P):")
    for k, md, pv, nb in paired(TDR, S, seqs):
        rows.append(["TDR - SG-O2O", "matched precision", cl, gap, k, md, pv, nb])
    with open(f"remaining_matched_{tag}.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["comparison", "setting", "threshold", "gap", "metric", "mean_diff", "p", "better_on"])
        w.writerows(rows)
    with open(f"remaining_o2mnms_sweep_{tag}.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["c", "mean_P", "mean_R"])
        for c, (pp, rr) in sweep.items():
            w.writerow([c, pp, rr])


def part_suppress(data, tag):
    print("\n=== objects lost to suppression (same one-to-many candidates, before vs after NMS) ===")
    tot = defaultdict(lambda: [0, 0])
    for s, (n, c, g) in data.items():
        ds = "MOT17" if s.startswith("MOT17") else "MOT20"
        for f in range(1, n + 1):
            if f not in g or len(g[f][1]) == 0:
                continue
            G = g[f][1]
            raw = c[f"o2m_{f}"][:, :5]
            raw = raw[raw[:, 4] >= C]
            nm = c[f"o2m_nms_{f}"]
            nm = nm[nm[:, 4] > C]
            had = (iou(G, raw[:, :4]) >= EVAL_IOU).any(1) if len(raw) else np.zeros(len(G), bool)
            kept = (iou(G, nm[:, :4]) >= EVAL_IOU).any(1) if len(nm) else np.zeros(len(G), bool)
            tot[ds][0] += int(had.sum())
            tot[ds][1] += int((had & ~kept).sum())
    with open(f"remaining_suppress_{tag}.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["dataset", "objects_with_candidate", "lost_to_nms", "share"])
        for ds, (a, b) in tot.items():
            print(f"  {ds}: {b} of {a} pedestrians with a matching candidate (score >= {C}) lost all of them to NMS"
                  f" ({b / max(a, 1):.2%})")
            w.writerow([ds, a, b, b / max(a, 1)])


def match_info(outputs, gt, n):
    """per frame: kept-index list after distractor removal and {output index: IoU with matched GT}"""
    info = {}
    for f in range(1, n + 1):
        B, S, K = outputs[f]
        ids, G, dis = gt.get(f, (np.zeros(0, int), np.zeros((0, 4)), np.zeros((0, 4))))
        keep = np.where(remove_distractors(B, dis))[0]
        I = iou(G, B[keep])
        info[f] = (keep, {int(keep[j]): float(I[i, j]) for i, j in assign(I, EVAL_IOU)})
    return info


def part_quality(data, tag):
    print("\n=== added boxes: precision and IoU by age, score interleaving ===")
    rows = []
    for m in ("TDR", "SG-O2O", "Hysteresis"):
        by_age = defaultdict(lambda: [0, 0, 0.0])  # n, tp, sum IoU
        above_c = n_add = 0
        ranks = []
        for s, (n, c, g) in data.items():
            prev, outs = [], {}
            ages = {}
            for f in range(1, n + 1):
                o2o, o2m = c[f"o2o_{f}"], c[f"o2m_{f}"][:, :5]
                D = o2o[o2o[:, 4] > C]
                if m == "Hysteresis":
                    Dh, low = hysteresis_dets(prev, o2o)
                    out = step(prev, Dh, None, recover=False)
                    for o, lw in zip(out, list(low) + [False] * (len(out) - len(low))):
                        if lw:
                            o.kind, o.r = "hyst", 1
                else:
                    src = o2o[(o2o[:, 4] >= C_LOW) & (o2o[:, 4] <= C)] if m == "SG-O2O" else o2m[o2m[:, 4] >= C_LOW]
                    out = step(prev, D, candidates(D, src), recover=True)
                outs[f] = pack(out)
                ages[f] = [o.r for o in out]
                prev = out
            info = match_info(outs, g, n)
            all_scores = np.concatenate([outs[f][1] for f in outs]) if outs else np.zeros(0)
            srt = np.sort(all_scores)
            for f in outs:
                keep, mt = info[f]
                for j in keep:
                    if outs[f][2][j] == "det":
                        continue
                    a = min(int(ages[f][j]), 5)
                    st = by_age[a]
                    st[0] += 1
                    if j in mt:
                        st[1] += 1
                        st[2] += mt[j]
                    sc = outs[f][1][j]
                    n_add += 1
                    above_c += sc > C
                    ranks.append(100.0 * (1 - np.searchsorted(srt, sc) / max(len(srt), 1)))
        line = " | ".join(f"age {a}{'+' if a == 5 else ''}: P {v[1] / max(v[0], 1):.3f}, IoU {v[2] / max(v[1], 1):.3f}"
                          for a, v in sorted(by_age.items()))
        print(f"  {m:10s} {line}")
        print(f"  {'':10s} added {n_add}, score > {C}: {above_c / max(n_add, 1):.1%}, "
              f"mean percentile rank {np.mean(ranks) if ranks else float('nan'):.1f} (100 = lowest score)")
        for a, v in sorted(by_age.items()):
            rows.append([m, a, v[0], v[1], v[1] / max(v[0], 1), v[2] / max(v[1], 1)])

    # counterfactual: recovered TDR boxes get the median one-to-one detection score of their sequence
    diffs = []
    for s, (n, c, g) in data.items():
        outs = run(c, n, g, "TDR")
        det_scores = np.concatenate([outs[f][1][[k == "det" for k in outs[f][2]]] for f in outs])
        med = float(np.median(det_scores)) if len(det_scores) else C
        cf = {f: (B, np.where(np.array([k != "det" for k in K]), med, S).astype(np.float32), K)
              for f, (B, S, K) in outs.items()}
        diffs.append(evaluate(cf, g, n)["AP50"] - evaluate(outs, g, n)["AP50"])
    print(f"\n  counterfactual (TDR recovered boxes scored at the sequence median detection score): "
          f"mean AP50 change {np.mean(diffs):+.4f}")
    with open(f"remaining_quality_{tag}.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["method", "age", "added", "tp", "precision", "mean_iou_matched"])
        w.writerows(rows)
        w.writerow(["counterfactual_AP50_change", np.mean(diffs)])


def part_reference(data, tag, args):
    print("\n=== reference methods and per-frame overhead (CPU, update call only) ===")
    methods = ["O2O@0.10", "ByteTrack", "BoT-SORT", "Hysteresis", "SG-O2O", "TDR"]
    R, T = {}, {}
    for m in methods:
        R[m], med = {}, []
        for s, (n, c, g) in data.items():
            outs, ts = run_timed(m, c, n, g, img_dir=os.path.join(roots(args, s), s, "img1"))
            R[m][s] = evaluate(outs, g, n)
            med.append(np.median(ts) * 1000)
        T[m] = float(np.median(med))
        print(f"  {m:15s} EF {mean(R[m], 'EF'):.4f}  DR {mean(R[m], 'DR'):.3f}  AP50 {mean(R[m], 'AP50'):.4f}  "
              f"AP75 {mean(R[m], 'AP75'):.4f}  P {mean(R[m], 'P'):.3f}  R {mean(R[m], 'R'):.3f}  "
              f"overhead {T[m]:.3f} ms")
    # consistency check against tdr_pilot.run
    s0 = next(iter(data))
    n, c, g = data[s0]
    same = abs(evaluate(run(c, n, g, "TDR"), g, n)["EF"] - R["TDR"][s0]["EF"]) < 1e-9
    print(f"  (check: TDR here equals tdr_pilot TDR on {s0}: {same})")
    with open(f"remaining_reference_{tag}.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        keys = ["EF", "DR", "AP50", "AP75", "P", "R"]
        w.writerow(["method"] + keys + ["overhead_ms_median"])
        for m in methods:
            w.writerow([m] + [mean(R[m], k) for k in keys] + [T[m]])


def scene_motion(gt, root, seq):
    """median per-frame displacement of ground-truth pedestrian centers, in % of the image diagonal"""
    ini = configparser.ConfigParser()
    ini.read(os.path.join(root, seq, "seqinfo.ini"))
    w, h = int(ini["Sequence"]["imWidth"]), int(ini["Sequence"]["imHeight"])
    diag = (w ** 2 + h ** 2) ** 0.5
    vals = []
    frames = sorted(gt)
    for f0, f1 in zip(frames[:-1], frames[1:]):
        if f1 != f0 + 1:
            continue
        a = {i: (b[:2] + b[2:]) / 2 for i, b in zip(gt[f0][0], gt[f0][1])}
        d = [np.linalg.norm((b[:2] + b[2:]) / 2 - a[i]) for i, b in zip(gt[f1][0], gt[f1][1]) if i in a]
        if d:
            vals.append(np.median(d))
    return 100 * float(np.median(vals)) / diag if vals else float("nan")


def part_motion(data, tag, args):
    print("\n=== camera / scene motion ===")
    O = {s: evaluate(run(c, n, g, "O2O"), g, n) for s, (n, c, g) in data.items()}
    rows = []
    print(f"  {'seq':14s}{'motion %':>9s}{'rej TDR':>9s}{'rej TDR-T':>10s}"
          f"{'dAP TDR':>9s}{'TDR-T':>8s}")
    for s, (n, c, g) in data.items():
        mo = scene_motion(g, roots(args, s), s)
        rej = {}
        for m in ("TDR",):
            log = defaultdict(lambda: defaultdict(int))
            run(c, n, g, m, stage_log=log)
            a = log["O2M only"]["4_within_budget"] + log["Both"]["4_within_budget"]
            b = log["O2M only"]["5_passes_overlap"] + log["Both"]["5_passes_overlap"]
            rej[m] = (a - b) / a if a else float("nan")
        rej["TDR-T"] = rejection_T(c, n, g)
        ap = {m: evaluate(run_timed(m, c, n, g)[0], g, n)["AP50"] - O[s]["AP50"] for m in ("TDR", "TDR-T")}
        rows.append([s, mo, rej["TDR"], rej["TDR-T"], ap["TDR"], ap["TDR-T"]])
        print(f"  {s:14s}{mo:9.3f}{rej['TDR']:9.3%}{rej['TDR-T']:10.3%}"
              f"{ap['TDR']:+9.4f}{ap['TDR-T']:+8.4f}")
    r = np.array([x[1:] for x in rows], float)
    ok = ~np.isnan(r[:, 1])
    if ok.sum() >= 4:
        rho, p = spearmanr(r[ok, 0], r[ok, 1])
        print(f"  Spearman(motion, TDR temporal rejection) = {rho:.3f} (p = {p:.3f}, n = {int(ok.sum())})")
    with open(f"remaining_motion_{tag}.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["seq", "scene_motion_pct_diag", "rej_TDR", "rej_TDR_T", "dAP50_TDR", "dAP50_TDR_T"])
        w.writerows(rows)


def rejection_T(c, n, g):
    """temporal rejection rate for TDR-T, counted like stage 4 -> 5 of tdr_pilot (O2M-only + Both)"""
    prev, prev_match = [], {}
    a = b = 0
    for f in range(1, n + 1):
        o2o, o2m = c[f"o2o_{f}"], c[f"o2m_{f}"][:, :5]
        D = o2o[o2o[:, 4] > C]
        src = o2m[o2m[:, 4] >= C_LOW]
        Q = candidates(D, src)
        d = shift_for(prev, D)
        moved = [Box(p.b + np.r_[d, d], p.s, p.r, p.a, p.kind) for p in prev]
        P = np.array([p.b for p in moved], np.float32).reshape(-1, 4)
        cont = {i for i, _ in assign(iou(P, D[:, :4]), TAU)} if len(P) and len(D) else set()
        L = {i for i in range(len(moved)) if i not in cont and moved[i].r < R_MAX}
        out = step(moved, D, Q, recover=True)
        ids, G, _ = g.get(f, (np.zeros(0, int), np.zeros((0, 4)), np.zeros((0, 4))))
        if len(G):
            hit = {i for i, _ in assign(iou(G, D[:, :4]), EVAL_IOU)} if len(D) else set()
            for gi, gid in enumerate(ids):
                if gi in hit or gid not in prev_match or prev_match[gid] not in L or not len(Q):
                    continue
                qm = iou(G[gi:gi + 1], Q[:, :4])[0] >= EVAL_IOU
                if not qm.any():
                    continue
                a += 1
                if (iou(P[prev_match[gid]:prev_match[gid] + 1], Q[qm, :4])[0] >= TAU).any():
                    b += 1
        B = np.array([o.b for o in out], np.float32).reshape(-1, 4)
        prev_match = {ids[i]: j for i, j in assign(iou(G, B), EVAL_IOU)} if len(G) else {}
        prev = out
    return (a - b) / a if a else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--mot17", default="datasets/MOT17/train")
    ap.add_argument("--mot20", default="datasets/MOT20/train")
    ap.add_argument("--what", default="all", choices=["all", "matched", "suppress", "quality", "reference", "motion"])
    ap.add_argument("--seqs", nargs="*", default=None)
    args = ap.parse_args()
    tag = os.path.basename(os.path.normpath(args.cache))
    data = load_all(args, args.seqs or SEQS17 + SEQS20)
    print(f"detector cache: {tag} | sequences: {len(data)}")
    t0 = time.time()
    if args.what in ("all", "suppress"):
        part_suppress(data, tag)
    if args.what in ("all", "quality"):
        part_quality(data, tag)
    if args.what in ("all", "motion"):
        part_motion(data, tag, args)
    if args.what in ("all", "matched"):
        part_matched(data, tag)
    if args.what in ("all", "reference"):
        part_reference(data, tag, args)
    print(f"\ndone in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
