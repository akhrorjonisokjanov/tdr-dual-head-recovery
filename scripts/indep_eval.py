"""
indep_eval.py  --  evaluation on independent footage (DanceTrack validation split), run ONCE.

Protocol (fixed before any DanceTrack result is seen; nothing is tuned on DanceTrack):
  - data      : all sequences of the DanceTrack validation split (public ground truth, MOT-format gt.txt with
                frame, id, x, y, w, h, 1, 1, 1). Every annotated dancer counts as a pedestrian; there are no
                distractor classes. Visibility is not annotated, so no visibility analysis.
  - detectors : YOLO26-L and YOLOv10-L, same weights, caches built with cache_two_heads.py exactly as for MOT.
  - parameters: all frozen at the MOT values (c 0.25, c_low 0.10, tau 0.3, theta_dup 0.5, r_max 5, K 1000,
                matched operating points with GAP_OK 0.005 on the same grids).
  - methods   : O2O, O2M+NMS, SG-O2O, TDR.
  - primary family (Holm over the E_F tests, per detector), the same four comparisons as on MOT:
        TDR - SG-O2O (frozen), TDR - SG-O2O (matched P),
        TDR - O2M+NMS (matched P), TDR - O2M+NMS (matched R)
    plus, reported separately: TDR - O2O (frozen).
  - statistics: Wilcoxon signed-rank over sequences, bootstrap 95% CI (as stats_fix.py).

Usage:
  python cache_two_heads.py --weights yolo26l.pt  --mot_root datasets\\DanceTrack\\val --out cache_dance
  python cache_two_heads.py --weights yolov10l.pt --mot_root datasets\\DanceTrack\\val --out cache_dance
  python indep_eval.py --cache cache_dance\\yolo26l  --root datasets\\DanceTrack\\val
  python indep_eval.py --cache cache_dance\\yolov10l --root datasets\\DanceTrack\\val
"""

import argparse
import csv
import glob
import os
import time

import numpy as np

from tdr_pilot import evaluate, load_cache, load_gt, run
from remaining import run_timed
from stats_fix import GAP_OK, compare, ev, holm, nms_outputs, pick, pr_mean, skip_comparisons

METHODS = ("O2O", "O2M+NMS", "SG-O2O", "TDR")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--root", required=True, help="folder holding the DanceTrack sequences (each with gt/gt.txt)")
    args = ap.parse_args()
    tag = os.path.basename(os.path.normpath(args.cache))
    data = {}
    for p in sorted(glob.glob(os.path.join(args.cache, "*.npz"))):
        s = os.path.splitext(os.path.basename(p))[0]
        g = os.path.join(args.root, s, "gt", "gt.txt")
        if not os.path.exists(g):
            print(f"[skip] no ground truth for {s}")
            continue
        n, c = load_cache(p)
        data[s] = (n, c, load_gt(g))
    seqs = list(data)
    rng = np.random.default_rng(0)
    t0 = time.time()
    print(f"independent footage | detector cache: {tag} | sequences: {len(seqs)} | frames: "
          f"{sum(v[0] for v in data.values())}")

    outs = {m: {s: run(c, n, g, m) for s, (n, c, g) in data.items()} for m in METHODS}
    E = {m: ev(o, data) for m, o in outs.items()}
    keys = ("EF", "DR", "AP50", "AP75", "P", "R")
    print(f"\n  {'method':14s}" + "".join(f"{k:>8s}" for k in keys))
    for m, R in E.items():
        print(f"  {m:14s}" + "".join(f"{np.nanmean([R[s][k] for s in seqs]):8.4f}" for k in keys))

    rows, efp = [], {}
    efp["TDR-SG frozen"] = compare("TDR - SG-O2O", "frozen", E["TDR"], E["SG-O2O"], seqs, rng, rows)["EF"]
    PR = {m: pr_mean(outs[m], data) for m in ("TDR",)}
    G = {}
    for cl in np.round(np.arange(0.05, 0.2501, 0.01), 2):
        o = {s: run_timed("SG-O2O", c, n, g, c_low=float(cl))[0] for s, (n, c, g) in data.items()}
        G[float(cl)] = (*pr_mean(o, data), o)
    cl, gap = pick({k: v[:2] for k, v in G.items()}, 0, PR["TDR"][0])
    efp["TDR-SG matched P"] = compare("TDR - SG-O2O", f"matched P c_low={cl:.2f} gap {gap:+.4f} "
                                      f"{'MATCHED' if abs(gap) <= GAP_OK else 'NOT matched'}",
                                      E["TDR"], ev(G[cl][2], data), seqs, rng, rows)["EF"]
    # advance the bootstrap stream past a comparison not reported in the article, so that the intervals below
    # reproduce the run reported in the article exactly
    skip_comparisons(rng, len(seqs), 1)
    Gn = {}
    for c in np.round(np.arange(0.05, 0.501, 0.01), 2):
        Gn[float(c)] = pr_mean({s: nms_outputs(cc, n, float(c)) for s, (n, cc, g) in data.items()}, data)
    for label, idx in (("matched P", 0), ("matched R", 1)):
        c, gap = pick(Gn, idx, PR["TDR"][idx])
        M = {s: evaluate(nms_outputs(cc, n, c), g, n) for s, (n, cc, g) in data.items()}
        efp[f"TDR-O2M+NMS {label}"] = compare("TDR - O2M+NMS", f"{label} c={c:.2f} gap {gap:+.4f} "
                                              f"{'MATCHED' if abs(gap) <= GAP_OK else 'NOT matched'}",
                                              E["TDR"], M, seqs, rng, rows)["EF"]
    names = list(efp)
    print("\n  Holm over the four primary E_F tests:")
    for k, a in zip(names, holm([efp[k] for k in names])):
        print(f"    {k:26s} raw p {efp[k]:.4f}  Holm p {a:.4f}")
        rows.append(dict(comparison="HOLM primary (independent footage)", setting=k, metric="EF",
                         p_wilcox=efp[k], holm=a))
    print("\n  Reported separately (uncorrected):")
    compare("TDR - O2O", "frozen", E["TDR"], E["O2O"], seqs, rng, rows)

    cols = ["comparison", "setting", "metric", "mean_diff", "ci_lo", "ci_hi", "p_wilcox", "p_zsplit", "holm",
            "better_on", "ties", "n"]
    with open(f"indep_eval_{tag}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, cols)
        w.writeheader()
        w.writerows(rows)
    with open(f"indep_eval_per_seq_{tag}.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["method", "sequence"] + list(keys))
        for m, R in E.items():
            for s in seqs:
                w.writerow([m, s] + [R[s][k] for k in keys])
    print(f"\ndone in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
