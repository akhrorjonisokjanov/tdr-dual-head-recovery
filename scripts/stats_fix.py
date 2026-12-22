"""
stats_fix.py  --  statistics of the primary comparisons, computed from the existing caches.

What it adds (nothing here changes TDR or any setting):
  1. Full SG-O2O c_low grid 0.05..0.25 in steps of 0.01 (the grid Section V-D promised), for SG-O2O.
  2. Matched operating points for every candidate-source comparison:
        TDR      vs SG-O2O      at matched precision and at matched recall
        TDR      vs O2M+NMS     at matched precision and at matched recall (c grid 0.05..0.50, as before)
     "matched" = |gap| <= GAP_OK (0.005); otherwise the comparison is printed as NOT matched.
  3. For every comparison and metric: mean paired difference, paired bootstrap 95% CI over sequences
     (percentile, B = 10,000, seed 0), Wilcoxon signed-rank p with zero_method "wilcox" (SciPy default, drops zero
     differences) and "zsplit" (keeps them), and the number of sequences on which TDR is better.
  4. Holm correction over the E_F tests, for the two families of manuscript Section V-G:
        family P4  = the four primary E_F tests (frozen TDR-SG, matched-P TDR-SG,
                     matched-P and matched-R TDR - O2M+NMS)
        family P5  = P4 + matched-R TDR-SG
  5. Holm over the three component ablations (gate, de-duplication, eligibility after assignment), per metric.

Usage (one detector per call, same cache folders as before):
  python stats_fix.py --cache cache_two_heads\\yolo26l
  python stats_fix.py --cache cache_two_heads\\yolov10l
Writes stats_fix_<tag>.csv and stats_fix_grid_<tag>.csv.
"""

import argparse
import csv
import os
import time

import numpy as np
from scipy.stats import wilcoxon

from tdr_pilot import SEQS17, SEQS20, evaluate, run
from remaining import load_all, pr_light, run_timed
from ablation import DEF, run_tdr

GAP_OK = 0.005
KEYS = ("EF", "AP50", "AP75", "P", "R")
B_BOOT = 10_000


def holm(pvals):
    """Holm-adjusted p-values (monotone), NaN kept as NaN."""
    p = np.array(pvals, float)
    ok = ~np.isnan(p)
    adj = np.full_like(p, np.nan)
    idx = np.where(ok)[0][np.argsort(p[ok])]
    m, run_max = len(idx), 0.0
    for r, i in enumerate(idx):
        run_max = max(run_max, (m - r) * p[i])
        adj[i] = min(1.0, run_max)
    return adj


def wil(x, y, zm):
    d = x - y
    if not np.any(d != 0):
        return float("nan")
    return float(wilcoxon(x, y, zero_method=zm).pvalue)


def skip_comparisons(rng, n, k):
    """Advance rng by k comparisons (one bootstrap draw per metric in KEYS each)."""
    for _ in range(k * len(KEYS)):
        rng.integers(0, n, size=(B_BOOT, n))


def boot_ci(d, rng):
    idx = rng.integers(0, len(d), size=(B_BOOT, len(d)))
    m = d[idx].mean(1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


def compare(name, setting, A, Bm, seqs, rng, rows):
    print(f"\n  {name} [{setting}]")
    out = {}
    for k in KEYS:
        x = np.array([A[s][k] for s in seqs])
        y = np.array([Bm[s][k] for s in seqs])
        d = x - y
        lo, hi = boot_ci(d, rng)
        pw, pz = wil(x, y, "wilcox"), wil(x, y, "zsplit")
        nb = int((d < 0).sum()) if k == "EF" else int((d > 0).sum())
        nz = int((d == 0).sum())
        print(f"    d{k:5s} {d.mean():+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  p(wilcox) {pw:.4f}  "
              f"p(zsplit) {pz:.4f}  better {nb}/{len(seqs)}  ties {nz}")
        rows.append(dict(comparison=name, setting=setting, metric=k, mean_diff=d.mean(), ci_lo=lo, ci_hi=hi,
                         p_wilcox=pw, p_zsplit=pz, better_on=nb, ties=nz, n=len(seqs)))
        out[k] = pw
    return out


def ev(outs, data):
    return {s: evaluate(outs[s], data[s][2], data[s][0]) for s in outs}


def pr_mean(outs, data):
    v = [pr_light(outs[s], data[s][2], data[s][0]) for s in outs]
    return float(np.mean([a for a, _ in v])), float(np.mean([b for _, b in v]))


def nms_outputs(cc, n, c):
    o = {}
    for f in range(1, n + 1):
        d = cc[f"o2m_nms_{f}"]
        d = d[d[:, 4] > c]
        o[f] = (d[:, :4], d[:, 4], [])
    return o


def pick(grid, idx, target):
    c = min(grid, key=lambda v: abs(grid[v][idx] - target))
    return c, grid[c][idx] - target


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--mot17", default="datasets/MOT17/train")
    ap.add_argument("--mot20", default="datasets/MOT20/train")
    ap.add_argument("--seqs", nargs="*", default=None)
    args = ap.parse_args()
    tag = os.path.basename(os.path.normpath(args.cache))
    data = load_all(args, args.seqs or SEQS17 + SEQS20)
    seqs = list(data)
    rng = np.random.default_rng(0)
    t0 = time.time()
    print(f"detector cache: {tag} | sequences: {len(seqs)} | GAP_OK {GAP_OK} | bootstrap B={B_BOOT}, seed 0")

    # frozen methods
    frozen = {}
    for m in ("TDR", "SG-O2O"):
        frozen[m] = {s: run(c, n, g, m) for s, (n, c, g) in data.items()}
    E = {m: ev(o, data) for m, o in frozen.items()}
    PR = {m: pr_mean(o, data) for m, o in frozen.items()}
    for m in E:
        print(f"  {m:12s} mean P {PR[m][0]:.4f}  mean R {PR[m][1]:.4f}  E_F {np.mean([E[m][s]['EF'] for s in seqs]):.4f}")

    # SG grids (0.05 .. 0.25 step 0.01)
    grid_rows, G = [], {}
    for meth in ("SG-O2O",):
        G[meth] = {}
        print(f"\n  {meth} c_low grid:")
        for cl in np.round(np.arange(0.05, 0.2501, 0.01), 2):
            outs = {s: run_timed(meth, c, n, g, c_low=float(cl))[0] for s, (n, c, g) in data.items()}
            p, r = pr_mean(outs, data)
            G[meth][float(cl)] = (p, r, outs)
            print(f"    c_low {cl:.2f}: P {p:.4f}  R {r:.4f}")
            grid_rows.append([meth, cl, p, r])

    # O2M+NMS grid (0.05 .. 0.50 step 0.01)
    Gn = {}
    for c in np.round(np.arange(0.05, 0.501, 0.01), 2):
        outs = {s: nms_outputs(cc, n, float(c)) for s, (n, cc, g) in data.items()}
        Gn[float(c)] = pr_mean(outs, data)
        grid_rows.append(["O2M+NMS", c, *Gn[float(c)]])

    rows, ef_p = [], {}

    def matched(label, ref, grid_name, idx):
        target = PR[ref][idx]
        g = {k: v[:2] for k, v in G[grid_name].items()}
        cl, gap = pick(g, idx, target)
        ok = abs(gap) <= GAP_OK
        setting = f"{label} c_low={cl:.2f} gap {gap:+.4f} {'MATCHED' if ok else 'NOT matched'}"
        return setting, ev(G[grid_name][cl][2], data)

    # 1 frozen TDR - SG
    ef_p["TDR-SG frozen"] = compare("TDR - SG-O2O", "frozen", E["TDR"], E["SG-O2O"], seqs, rng, rows)["EF"]
    # 2 matched P / R TDR - SG
    st, M = matched("matched P", "TDR", "SG-O2O", 0)
    ef_p["TDR-SG matched P"] = compare("TDR - SG-O2O", st, E["TDR"], M, seqs, rng, rows)["EF"]
    st, M = matched("matched R", "TDR", "SG-O2O", 1)
    ef_p["TDR-SG matched R (new)"] = compare("TDR - SG-O2O", st, E["TDR"], M, seqs, rng, rows)["EF"]
    # advance the bootstrap stream past three comparisons not reported in the article, so that the intervals below
    # reproduce the run reported in the article exactly
    skip_comparisons(rng, len(seqs), 3)
    # 3 TDR - O2M+NMS matched P / R
    for label, idx in (("matched P", 0), ("matched R", 1)):
        c, gap = pick(Gn, idx, PR["TDR"][idx])
        M = {s: evaluate(nms_outputs(cc, n, c), g, n) for s, (n, cc, g) in data.items()}
        st = f"{label} c={c:.2f} gap {gap:+.4f} {'MATCHED' if abs(gap) <= GAP_OK else 'NOT matched'}"
        ef_p[f"TDR-O2M+NMS {label}"] = compare("TDR - O2M+NMS", st, E["TDR"], M, seqs, rng, rows)["EF"]

    P4 = ["TDR-SG frozen", "TDR-SG matched P", "TDR-O2M+NMS matched P", "TDR-O2M+NMS matched R"]
    P5 = P4 + ["TDR-SG matched R (new)"]
    for fam, names in (("P4 (primary family)", P4), ("P5 (P4 + matched-R TDR-SG)", P5)):
        adj = holm([ef_p[k] for k in names])
        print(f"\n  Holm over E_F, family {fam}:")
        for k, a in zip(names, adj):
            print(f"    {k:34s} raw p {ef_p[k]:.4f}  Holm p {a:.4f}")
            rows.append(dict(comparison=f"HOLM {fam}", setting=k, metric="EF", p_wilcox=ef_p[k], holm=a))

    # 4 ablation family
    print("\n  Ablations vs TDR, Holm over the three ablations per metric:")
    base = ev({s: run_tdr(c, n, DEF) for s, (n, c, g) in data.items()}, data)
    abl = {nm: ev({s: run_tdr(c, n, dict(DEF, **ch)) for s, (n, c, g) in data.items()}, data)
           for nm, ch in (("- gate", {"gate": False}), ("- de-duplication", {"dedup": False}),
                          ("eligibility after assignment", {"elig_before": False}))}
    for k in ("EF", "AP50", "P"):
        ps = []
        for nm, R in abl.items():
            x = np.array([R[s][k] for s in seqs]); y = np.array([base[s][k] for s in seqs])
            ps.append(wil(x, y, "wilcox"))
        for (nm, R), p, a in zip(abl.items(), ps, holm(ps)):
            d = np.array([R[s][k] - base[s][k] for s in seqs])
            lo, hi = boot_ci(d, rng)
            print(f"    {nm:30s} d{k:5s} {d.mean():+.4f}  CI [{lo:+.4f}, {hi:+.4f}]  p {p:.4f}  Holm {a:.4f}")
            rows.append(dict(comparison=f"ABLATION {nm}", setting="vs TDR default", metric=k, mean_diff=d.mean(),
                             ci_lo=lo, ci_hi=hi, p_wilcox=p, holm=a, n=len(seqs)))

    cols = ["comparison", "setting", "metric", "mean_diff", "ci_lo", "ci_hi", "p_wilcox", "p_zsplit", "holm",
            "better_on", "ties", "n"]
    with open(f"stats_fix_{tag}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, cols)
        w.writeheader()
        w.writerows(rows)
    with open(f"stats_fix_grid_{tag}.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["method", "threshold", "mean_P", "mean_R"])
        w.writerows(grid_rows)
    print(f"\ndone in {(time.time() - t0) / 60:.1f} min -> stats_fix_{tag}.csv, stats_fix_grid_{tag}.csv")


if __name__ == "__main__":
    main()
