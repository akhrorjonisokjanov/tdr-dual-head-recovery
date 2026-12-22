"""
check_final.py  --  do the timed (conv-BN fused) models make the same recovery decisions as the evaluated
(unfused) model?  Compares the FINAL outputs O_t, not only detections and candidates.

For every frame of the given sequences (first --max_frames frames, state reset at each sequence start):
  unfused model (accuracy experiments)            -> one-to-one rows + one-to-many anchors, processed exactly as in
                                                     cache_two_heads.py (person class, score >= 0.05)
  fused model, one-to-many branch kept (TDR deployment, Table VII)
  fused model, standard (SG-O2O deployment, Table VII)
and runs TDR (unfused vs fused-kept) and SG-O2O (unfused vs fused-standard) with the same update code
(tdr_pilot.step / candidates). Per frame it compares the final outputs: number of boxes, number of recovered
boxes, recovery counts r, and box/score differences of paired boxes. If ground truth exists (<seq>/gt/gt.txt),
it also evaluates both runs on the same frames (E_F, AP50, precision, recall) and prints the differences.

Usage:
  python check_final.py --weights yolo26l.pt --seq_dirs datasets\\MOT17\\train\\MOT17-02-DPM datasets\\MOT20\\train\\MOT20-02 --max_frames 600
  (repeat with yolov10l.pt)
"""

import argparse
import glob
import os

import cv2
import numpy as np
import torch
import ultralytics
from ultralytics import YOLO
from ultralytics.utils import ops

from cache_two_heads import load_unfused
from latency2 import build
from tdr_pilot import C, C_LOW, assign, candidates, evaluate, iou, load_gt, step

PERSON = 0
SAVE_CONF = 0.05


def to_np(t):
    return t.detach().float().cpu().numpy()


@torch.no_grad()
def heads(net, x, im, fused, want_o2m=True):
    """-> (o2o rows (n,5) person score>=0.05, o2m anchors (A,5) person score>=0.05), image coordinates."""
    if fused:
        out = net(x)
        y = (out[0] if isinstance(out, (tuple, list)) else out)[0]
        o2m = net.model[-1]._inference(out[1]["one2many"])[0] if want_o2m else None
    else:
        y, preds = net(x)
        y = y[0]
        o2m = net.model[-1]._inference(preds["one2many"])[0]
    keep = (y[:, 5] == PERSON) & (y[:, 4] >= SAVE_CONF)
    b = y[keep].clone()
    b[:, :4] = ops.scale_boxes(x.shape[2:], b[:, :4], im.shape)
    o2o = to_np(b[:, :5])
    if o2m is None:
        return o2o, None
    boxes, ps = o2m[:4].T, o2m[4 + PERSON]
    sel = ps >= SAVE_CONF
    bb = ops.scale_boxes(x.shape[2:], boxes[sel].clone(), im.shape)
    return o2o, np.concatenate([to_np(bb), to_np(ps[sel])[:, None]], 1).astype(np.float32)


def tdr_step(prev, o2o, o2m, method):
    D = o2o[o2o[:, 4] > C]
    src = o2m[o2m[:, 4] >= C_LOW] if method == "TDR" else o2o[(o2o[:, 4] >= C_LOW) & (o2o[:, 4] <= C)]
    return step(prev, D, candidates(D, src), recover=True)


def compare(a, b):
    """a, b: list[Box]. -> dict of differences."""
    A = np.array([o.b for o in a], np.float32).reshape(-1, 4)
    B = np.array([o.b for o in b], np.float32).reshape(-1, 4)
    pairs = assign(iou(A, B), 0.5) if len(A) and len(B) else []
    dbox = max([float(np.abs(A[i] - B[j]).max()) for i, j in pairs], default=0.0)
    dscore = max([abs(float(a[i].s) - float(b[j].s)) for i, j in pairs], default=0.0)
    rec_a = sorted(o.r for o in a if o.kind == "rec")
    rec_b = sorted(o.r for o in b if o.kind == "rec")
    kinds_differ = any(a[i].kind != b[j].kind or a[i].r != b[j].r for i, j in pairs)
    return dict(n_diff=len(a) != len(b) or len(pairs) != len(a), rec_diff=rec_a != rec_b or kinds_differ,
                dbox=dbox, dscore=dscore, n_rec=len(rec_a))


def outputs_of(seq_out):
    return {f: (np.array([o.b for o in out], np.float32).reshape(-1, 4), np.array([o.s for o in out], np.float32),
                [o.kind for o in out]) for f, out in seq_out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="yolo26l.pt")
    ap.add_argument("--seq_dirs", nargs="+", required=True)
    ap.add_argument("--max_frames", type=int, default=600)
    args = ap.parse_args()
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"ultralytics {ultralytics.__version__} | torch {torch.__version__} | device {device} | TF32 off")

    pre = YOLO(args.weights)
    unf = load_unfused(args.weights, device)
    fk = build(args.weights, device, True)        # TDR deployment: fused, one-to-many branch kept
    fs = build(args.weights, device, False)       # standard deployment: fused, branch removed
    for sd in args.seq_dirs:
        frames = sorted(glob.glob(os.path.join(sd, "img1", "*.jpg")))[: args.max_frames]
        pre.predict(cv2.imread(frames[0]), imgsz=640, device=device, verbose=False)
        prev = {k: [] for k in ("TDR-u", "TDR-f", "SG-u", "SG-f")}
        outs = {k: {} for k in prev}
        stats = {m: dict(n_diff=0, rec_diff=0, dbox=0.0, dscore=0.0, n_rec=0, first=None) for m in ("TDR", "SG-O2O")}
        for f, path in enumerate(frames, start=1):
            im = cv2.imread(path)
            x = pre.predictor.preprocess([im])
            o2o_u, o2m_u = heads(unf, x, im, fused=False)
            o2o_k, o2m_k = heads(fk, x, im, fused=True)
            o2o_s, _ = heads(fs, x, im, fused=True, want_o2m=False)
            for key, o2o, o2m, meth in (("TDR-u", o2o_u, o2m_u, "TDR"), ("TDR-f", o2o_k, o2m_k, "TDR"),
                                        ("SG-u", o2o_u, None, "SG-O2O"), ("SG-f", o2o_s, None, "SG-O2O")):
                prev[key] = tdr_step(prev[key], o2o, o2m, meth)
                outs[key][f] = prev[key]
            for m, a, b in (("TDR", "TDR-u", "TDR-f"), ("SG-O2O", "SG-u", "SG-f")):
                c = compare(outs[a][f], outs[b][f])
                s = stats[m]
                s["n_diff"] += c["n_diff"]
                s["rec_diff"] += c["rec_diff"]
                s["dbox"] = max(s["dbox"], c["dbox"])
                s["dscore"] = max(s["dscore"], c["dscore"])
                s["n_rec"] += c["n_rec"]
                if (c["n_diff"] or c["rec_diff"]) and s["first"] is None:
                    s["first"] = f
        print(f"\n=== {os.path.basename(sd)}: {len(frames)} frames ===")
        gt_path = os.path.join(sd, "gt", "gt.txt")
        gt = None
        if os.path.exists(gt_path):
            gt = {k: v for k, v in load_gt(gt_path).items() if k <= len(frames)}
        for m, a, b in (("TDR", "TDR-u", "TDR-f"), ("SG-O2O", "SG-u", "SG-f")):
            s = stats[m]
            print(f"  {m:6s} unfused vs fused: frames with different box count {s['n_diff']}, frames with different "
                  f"recoveries or r {s['rec_diff']}, first differing frame {s['first']}, recovered boxes (unfused) "
                  f"{s['n_rec']}, max box diff {s['dbox']:.4f} px, max score diff {s['dscore']:.6f}")
            if gt is not None:
                eu = evaluate(outputs_of(outs[a]), gt, len(frames))
                ef = evaluate(outputs_of(outs[b]), gt, len(frames))
                print(f"         unfused  EF {eu['EF']:.4f}  AP50 {eu['AP50']:.4f}  P {eu['P']:.4f}  R {eu['R']:.4f}")
                print(f"         fused    EF {ef['EF']:.4f}  AP50 {ef['AP50']:.4f}  P {ef['P']:.4f}  R {ef['R']:.4f}")
                print(f"         diff     dEF {ef['EF'] - eu['EF']:+.4f}  dAP50 {ef['AP50'] - eu['AP50']:+.4f}  "
                      f"dP {ef['P'] - eu['P']:+.4f}  dR {ef['R'] - eu['R']:+.4f}")


if __name__ == "__main__":
    main()
