"""
tdr_pilot.py  --  TDR pilot, step 2b/3: Table III stage counts and TDR vs SG-O2O at frozen settings.

Reads the cache written by cache_two_heads.py and MOT ground truth, runs
  O2O      : one-to-one output, score > 0.25 (the detector as deployed)
  SG-O2O   : the TDR recovery rules with ONE-TO-ONE candidates (c_low <= s < c)
  TDR      : the TDR recovery rules with ONE-TO-MANY candidates (s >= c_low)
  optional : Hysteresis, O2M+NMS  (--all)
and reports, per sequence and as the mean over sequences:
  E_F, per-trajectory detection rate, AP50, AP75, precision, recall, precision of added boxes,
  plus the Table III stage counts for every one-to-one miss (four availability groups).

Evaluation (manuscript Section V-C): pedestrian class (1) with conf flag 1; predictions matching a
distractor (classes 2, 7, 8, 12) at IoU >= 0.5 are removed first; per-frame one-to-one matching that first
maximizes the number of pairs with IoU >= 0.5 and then total IoU; trajectories shorter than 3 frames excluded.

Usage:
  python tdr_pilot.py --cache cache_two_heads/yolo26l --mot17 datasets\\MOT17\\train --mot20 datasets\\MOT20\\train
  add --all for the extra methods, --seqs MOT17-02-DPM ... to restrict.
"""

import argparse
import csv
import os
from collections import defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import wilcoxon

# ---------------- parameters (manuscript Section IV-F, frozen) ----------------
C = 0.25          # output threshold
C_LOW = 0.10      # low threshold
TAU = 0.30        # temporal association IoU
THETA_DUP = 0.50  # duplicate IoU
R_MAX = 5         # recovery budget (placeholder [5] in the manuscript)
K = 1000          # top-K one-to-many candidates
EVAL_IOU = 0.50
DISTRACTORS = {2, 7, 8, 12}
BIG = 1e6

SEQS17 = ["MOT17-02-DPM", "MOT17-04-DPM", "MOT17-05-DPM", "MOT17-09-DPM", "MOT17-10-DPM", "MOT17-11-DPM",
          "MOT17-13-DPM"]
SEQS20 = ["MOT20-01", "MOT20-02", "MOT20-03", "MOT20-05"]


# ---------------- geometry and assignment ----------------
def iou(a, b):
    """a (n,4), b (m,4) xyxy -> (n,m)"""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), np.float32)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(rb - lt, 0, None)
    inter = wh[..., 0] * wh[..., 1]
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + bb[None, :] - inter + 1e-9)


def assign(ious, thr, eligible=None):
    """Cardinality-first one-to-one assignment: maximize #pairs with IoU >= thr (and eligible), then total IoU.
    Returns list of (i, j)."""
    if ious.size == 0:
        return []
    ok = ious >= thr if eligible is None else (ious >= thr) & eligible
    if not ok.any():
        return []
    cost = np.where(ok, 1.0 - ious, BIG)
    r, c = linear_sum_assignment(cost)
    return [(i, j) for i, j in zip(r, c) if ok[i, j]]


# ---------------- data ----------------
def load_gt(path):
    """-> dict frame -> (ped_ids (n,), ped_boxes (n,4), distractor_boxes (m,4))"""
    g = np.loadtxt(path, delimiter=",", ndmin=2)
    out = {}
    for f in np.unique(g[:, 0]).astype(int):
        r = g[g[:, 0] == f]
        xyxy = np.c_[r[:, 2], r[:, 3], r[:, 2] + r[:, 4], r[:, 3] + r[:, 5]]
        ped = (r[:, 7] == 1) & (r[:, 6] == 1)
        dis = np.isin(r[:, 7], list(DISTRACTORS))
        out[f] = (r[ped, 1].astype(int), xyxy[ped].astype(np.float32), xyxy[dis].astype(np.float32))
    return out


def load_cache(path):
    z = np.load(path)
    n = int(str(z["meta"][0]).split("frames ")[1])
    return n, {k: z[k] for k in z.files if k != "meta"}


# ---------------- methods ----------------
class Box:
    __slots__ = ("b", "s", "r", "a", "kind")

    def __init__(self, b, s, r=0, a=0, kind="det"):
        self.b, self.s, self.r, self.a, self.kind = b, s, r, a, kind


def candidates(D, src):
    """Q_t: score filter already applied by caller; top-K by score, then duplicate filter against D."""
    if len(src) == 0:
        return src
    src = src[np.argsort(-src[:, 4], kind="stable")[:K]]
    if len(D):
        src = src[iou(src[:, :4], D[:, :4]).max(1) < THETA_DUP]
    return src


def step(prev, D, Q, recover, log=None):
    """One frame. prev: list[Box]; D: (n,5) detections to keep; Q: (q,5) candidates or None.
    Implements manuscript Section IV-B (steps 1-7)."""
    out = [Box(d[:4], d[4]) for d in D]
    P = np.array([p.b for p in prev], np.float32).reshape(-1, 4)
    matched_prev = {i for i, _ in assign(iou(P, D[:, :4]) if len(D) else np.zeros((len(P), 0)), TAU)}
    lost = [i for i in range(len(prev)) if i not in matched_prev]
    L = [i for i in lost if prev[i].r < R_MAX]                       # step 2: budget before assignment
    recovered_prev = set()
    if recover and len(L) and Q is not None and len(Q):
        LB = P[L]
        ious = iou(LB, Q[:, :4])
        pairs = assign(ious, TAU)                                     # steps 4-5: eligibility before assignment
        # step 6: de-duplicate by score desc, ties: IoU with lost box desc, then candidate index
        pairs.sort(key=lambda p: (-Q[p[1], 4], -ious[p[0], p[1]], p[1]))
        kept = []
        for li, qj in pairs:
            if all(iou(Q[qj:qj + 1, :4], Q[k:k + 1, :4])[0, 0] < THETA_DUP for _, k in kept):
                kept.append((li, qj))
        for li, qj in kept:                                           # step 7
            pi = L[li]
            out.append(Box(Q[qj, :4], Q[qj, 4], prev[pi].r + 1, 0, "rec"))
            recovered_prev.add(pi)
    if log is not None:
        log["L"], log["P"] = L, P
    return out


def hysteresis_dets(prev, o2o):
    """Detections >= C always; C_LOW <= s < C only if overlapping a box emitted in the previous frame (IoU >= TAU,
    cardinality-first). Returns (n,5) and a mask of which rows are low-score admissions."""
    hi = o2o[o2o[:, 4] > C]
    lo = o2o[(o2o[:, 4] >= C_LOW) & (o2o[:, 4] <= C)]
    P = np.array([p.b for p in prev], np.float32).reshape(-1, 4)
    keep = [j for _, j in assign(iou(P, lo[:, :4]), TAU)] if len(lo) and len(P) else []
    D = np.concatenate([hi, lo[keep]]) if len(keep) else hi
    return D, np.r_[np.zeros(len(hi), bool), np.ones(len(keep), bool)]


# ---------------- evaluation ----------------
def remove_distractors(boxes, dis):
    if len(boxes) == 0 or len(dis) == 0:
        return np.ones(len(boxes), bool)
    return iou(boxes, dis).max(1) < EVAL_IOU


def ap_voc(scores, tps, n_gt):
    if n_gt == 0 or len(scores) == 0:
        return 0.0
    o = np.argsort(-scores, kind="stable")
    tp = np.cumsum(tps[o])
    fp = np.cumsum(1 - tps[o])
    rec = tp / n_gt
    prec = tp / np.maximum(tp + fp, 1e-9)
    mrec = np.r_[0, rec, 1]
    mpre = np.r_[0, prec, 0]
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def greedy_tp(frames_preds, gt, thr):
    """VOC-style: detections in descending score; each matched to the unmatched GT of highest IoU in its frame."""
    allp = [(s, f, i) for f, (B, S) in frames_preds.items() for i, s in enumerate(S)]
    allp.sort(key=lambda x: -x[0])
    used = defaultdict(set)
    tps = np.zeros(len(allp))
    for n, (s, f, i) in enumerate(allp):
        if f not in gt or len(gt[f][1]) == 0:
            continue
        ious = iou(frames_preds[f][0][i:i + 1], gt[f][1])[0]
        ious[list(used[f])] = -1
        j = int(ious.argmax())
        if ious[j] >= thr:
            used[f].add(j)
            tps[n] = 1
    return np.array([a[0] for a in allp]), tps


def evaluate(outputs, gt, n_frames):
    """outputs: frame -> (boxes (n,4), scores (n,), kinds list). Returns metrics dict."""
    status = defaultdict(list)            # gt id -> list of detected flags over its annotated frames
    tp = npred = ngt = 0
    added_tp = added_n = 0
    frames_preds = {}
    for f in range(1, n_frames + 1):
        B, S, kinds = outputs.get(f, (np.zeros((0, 4)), np.zeros(0), []))
        ids, G, dis = gt.get(f, (np.zeros(0, int), np.zeros((0, 4)), np.zeros((0, 4))))
        keep = remove_distractors(B, dis)
        B, S, kinds = B[keep], S[keep], [k for k, m in zip(kinds, keep) if m]
        frames_preds[f] = (B, S)
        pairs = assign(iou(G, B), EVAL_IOU)
        det = {i for i, _ in pairs}
        for gi, gid in enumerate(ids):
            status[gid].append(gi in det)
        tp += len(pairs)
        npred += len(B)
        ngt += len(G)
        matched_pred = {j for _, j in pairs}
        for j, k in enumerate(kinds):
            if k != "det":
                added_n += 1
                added_tp += j in matched_pred
    ef, dr = [], []
    for v in status.values():
        if len(v) < 3:
            continue
        v = np.array(v)
        ef.append(np.sum(v[1:] != v[:-1]) / (len(v) - 1))
        dr.append(v.mean())
    gtd = {f: (gt[f][0], gt[f][1]) for f in gt}
    s50, t50 = greedy_tp(frames_preds, gtd, 0.5)
    s75, t75 = greedy_tp(frames_preds, gtd, 0.75)
    return dict(EF=np.mean(ef), DR=np.mean(dr), AP50=ap_voc(s50, t50, ngt), AP75=ap_voc(s75, t75, ngt),
                P=tp / max(npred, 1), R=tp / max(ngt, 1),
                added=added_n, added_P=(added_tp / added_n) if added_n else float("nan"))


# ---------------- running a method over a sequence (+ Table III logging) ----------------
def run(cache, n_frames, gt, method, stage_log=None):
    prev, outputs = [], {}
    prev_match = {}                         # gt id -> index in prev output (method's own previous output)
    for f in range(1, n_frames + 1):
        o2o, o2m = cache[f"o2o_{f}"], cache[f"o2m_{f}"][:, :5]
        D = o2o[o2o[:, 4] > C]
        kinds_override = None
        if method == "O2O":
            out = [Box(d[:4], d[4]) for d in D]
        elif method == "O2M+NMS":
            d = cache[f"o2m_nms_{f}"]
            out = [Box(x[:4], x[4]) for x in d[d[:, 4] > C]]
        elif method == "Hysteresis":
            Dh, low = hysteresis_dets(prev, o2o)
            out = step(prev, Dh, None, recover=False)
            kinds_override = ["hyst" if m else "det" for m in low]
        else:
            src = None
            if method.startswith("SG-O2O"):
                src = o2o[(o2o[:, 4] >= C_LOW) & (o2o[:, 4] <= C)]
            elif method.startswith("TDR"):
                src = o2m[o2m[:, 4] >= C_LOW]
            Q = candidates(D, src) if src is not None else None
            log = {}
            out = step(prev, D, Q, recover=src is not None, log=log)
            if stage_log is not None and src is not None:
                stage_log_frame(stage_log, f, gt, o2o, o2m, D, src, Q, prev, prev_match, log, out)
        B = np.array([o.b for o in out], np.float32).reshape(-1, 4)
        S = np.array([o.s for o in out], np.float32)
        kinds = [o.kind for o in out]
        if kinds_override is not None:
            kinds[:len(kinds_override)] = kinds_override
        outputs[f] = (B, S, kinds)
        # method's own matching to GT, used as "reported at t-1" by the next frame's stage log
        ids, G, dis = gt.get(f, (np.zeros(0, int), np.zeros((0, 4)), np.zeros((0, 4))))
        prev_match = {ids[i]: j for i, j in assign(iou(G, B), EVAL_IOU)}
        prev = out
    return outputs


def stage_log_frame(S, f, gt, o2o, o2m, D, src, Q, prev, prev_match, log, out):
    """Table III: for each GT pedestrian missed by D_t, classify by availability (same rules for both heads:
    score band + IoU with GT) and count the cumulative stages for this method's candidate source."""
    if f not in gt:
        return
    ids, G, dis = gt[f]
    if len(G) == 0:
        return
    hit = {i for i, _ in assign(iou(G, D[:, :4]), EVAL_IOU)} if len(D) else set()
    band = o2o[(o2o[:, 4] >= C_LOW) & (o2o[:, 4] <= C)]
    m2 = o2m[o2m[:, 4] >= C_LOW]
    a_o2o = (iou(G, band[:, :4]) >= EVAL_IOU).any(1) if len(band) else np.zeros(len(G), bool)
    a_o2m = (iou(G, m2[:, :4]) >= EVAL_IOU).any(1) if len(m2) else np.zeros(len(G), bool)
    Bout = np.array([o.b for o in out], np.float32).reshape(-1, 4)
    now = {i for i, _ in assign(iou(G, Bout), EVAL_IOU)}
    L, P = log.get("L", []), log.get("P", np.zeros((0, 4)))
    for gi in range(len(G)):
        if gi in hit:
            continue
        grp = {(True, False): "O2O only", (False, True): "O2M only", (True, True): "Both",
               (False, False): "Neither"}[(bool(a_o2o[gi]), bool(a_o2m[gi]))]
        st = S[grp]
        st["misses"] += 1
        # stage 1: available in THIS method's source
        avail = (iou(G[gi:gi + 1], src[:, :4])[0] >= EVAL_IOU) if len(src) else np.zeros(0, bool)
        if not avail.any():
            continue
        st["1_available"] += 1
        # stage 2: g reported by the method's own output at t-1
        if ids[gi] not in prev_match:
            continue
        st["2_gate_eligible"] += 1
        li_prev = prev_match[ids[gi]]
        # stage 3: a matching candidate survives top-K and the duplicate filter
        qm = (iou(G[gi:gi + 1], Q[:, :4])[0] >= EVAL_IOU) if Q is not None and len(Q) else np.zeros(0, bool)
        if not qm.any():
            continue
        st["3_survives_filters"] += 1
        # stage 4: the previous box is lost and within budget (in L_t)
        if li_prev not in L:
            continue
        st["4_within_budget"] += 1
        # stage 5: temporal overlap IoU(l, q) >= tau for a matching candidate
        ov = iou(P[li_prev:li_prev + 1], Q[qm, :4])[0]
        if not (ov >= TAU).any():
            continue
        st["5_passes_overlap"] += 1
        # stage 6: reported now
        if gi in now:
            st["6_recovered"] += 1


STAGES = ["misses", "1_available", "2_gate_eligible", "3_survives_filters", "4_within_budget",
          "5_passes_overlap", "6_recovered"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True, help="folder with <seq>.npz from cache_two_heads.py")
    ap.add_argument("--mot17", default="datasets/MOT17/train")
    ap.add_argument("--mot20", default="datasets/MOT20/train")
    ap.add_argument("--seqs", nargs="*", default=None)
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()

    methods = ["O2O", "SG-O2O", "TDR"]
    if args.all:
        methods += ["Hysteresis", "O2M+NMS"]
    seqs = args.seqs or SEQS17 + SEQS20

    per_seq = defaultdict(dict)
    stages = {m: defaultdict(lambda: defaultdict(int)) for m in ("SG-O2O", "TDR")}
    stages_by_ds = {m: {"MOT17": defaultdict(lambda: defaultdict(int)), "MOT20": defaultdict(lambda: defaultdict(int))}
                    for m in ("SG-O2O", "TDR")}
    for seq in seqs:
        root = args.mot17 if seq.startswith("MOT17") else args.mot20
        cpath = os.path.join(args.cache, f"{seq}.npz")
        if not os.path.exists(cpath):
            print(f"[skip] {cpath} missing")
            continue
        n, cache = load_cache(cpath)
        gt = load_gt(os.path.join(root, seq, "gt", "gt.txt"))
        for m in methods:
            log = defaultdict(lambda: defaultdict(int)) if m in ("SG-O2O", "TDR") else None
            outputs = run(cache, n, gt, m, stage_log=log)
            per_seq[seq][m] = evaluate(outputs, gt, n)
            if log is not None:
                ds = "MOT17" if seq.startswith("MOT17") else "MOT20"
                for g, d in log.items():
                    for k, v in d.items():
                        stages[m][g][k] += v
                        stages_by_ds[m][ds][g][k] += v
        r = per_seq[seq]
        print(f"{seq:14s} " + " | ".join(f"{m} EF {r[m]['EF']:.4f} AP50 {r[m]['AP50']:.3f}" for m in methods))

    done = [s for s in seqs if s in per_seq]
    keys = ["EF", "DR", "AP50", "AP75", "P", "R", "added", "added_P"]
    print(f"\n=== mean over {len(done)} sequences ===")
    print(f"{'method':16s}" + "".join(f"{k:>10s}" for k in keys))
    with open("pilot_per_sequence.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["seq", "method"] + keys)
        for s in done:
            for m in methods:
                w.writerow([s, m] + [per_seq[s][m][k] for k in keys])
    for m in methods:
        vals = [np.nanmean([per_seq[s][m][k] for s in done]) for k in keys]
        print(f"{m:16s}" + "".join(f"{v:10.4f}" if k != "added" else f"{v:10.0f}" for k, v in zip(keys, vals)))


    def paired(a, b, k):
        x = np.array([per_seq[s][a][k] for s in done])
        y = np.array([per_seq[s][b][k] for s in done])
        d = x - y
        p = wilcoxon(x, y).pvalue if len(done) >= 6 and np.any(d != 0) else float("nan")
        return d.mean(), p, int((d < 0).sum() if k == "EF" else (d > 0).sum())

    print("\n=== primary comparison 1: TDR - SG-O2O (frozen settings, uncorrected p) ===")
    for k in ["EF", "AP50", "AP75", "P", "R"]:
        md, p, nb = paired("TDR", "SG-O2O", k)
        print(f"  d{k:5s} {md:+.4f}   p = {p:.4f}   TDR better on {nb}/{len(done)}")

    print("\n=== Table III (pooled over sequences) ===")
    with open("pilot_table3.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["scope", "source", "group"] + STAGES)
        for scope, src_tbl in [("all", stages)] + [(ds, {m: stages_by_ds[m][ds] for m in stages_by_ds})
                                                     for ds in ("MOT17", "MOT20")]:
            tot = sum(src_tbl["TDR"][g]["misses"] for g in src_tbl["TDR"])
            if scope == "all":
                print(f"one-to-one misses: {tot}")
            for m, srcname in (("SG-O2O", "O2O"), ("TDR", "O2M")):
                for g in ("O2O only", "O2M only", "Both", "Neither"):
                    d = src_tbl[m][g]
                    w.writerow([scope, srcname, g] + [d[k] for k in STAGES])
                    if scope == "all" and d["misses"]:
                        share = d["misses"] / max(tot, 1)
                        s = " -> ".join(f"{d[k]}" for k in STAGES[1:])
                        print(f"  [{srcname} source] {g:9s} {share:6.1%} of misses | stages 1..6: {s}")
    print("\nWrote pilot_per_sequence.csv and pilot_table3.csv")
    print("Read Table III per source: O2O-only and Both rows under the O2O source; O2M-only and Both under O2M.")
    print("Temporal rejection = (4_within_budget - 5_passes_overlap) / 4_within_budget.")


if __name__ == "__main__":
    main()
