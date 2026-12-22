"""
check_fused.py  --  is the model that was TIMED the same as the model that was EVALUATED?

All accuracy results come from the unfused model of cache_two_heads.py. Latency (latency.py) was measured on
conv-BN fused models: the standard deployment (fuse() also removes the one-to-many branch) and TDR's deployment
(conv-BN fused, one-to-many branch kept). This script runs all three on the same frames (full FP32, TF32 off) and
compares, per frame:
  one-to-one output   : person rows with score >= 0.05, paired by IoU (Hungarian), count mismatches, max box and
                        score differences, and how often the set {score > 0.25} differs
  one-to-many output  : person score and box of every anchor (same anchor order), max differences, and how often
                        the candidate set {score >= 0.10} differs
Usage:
  python check_fused.py --weights yolo26l.pt --seq_dirs datasets\\MOT17\\train\\MOT17-02-DPM datasets\\MOT20\\train\\MOT20-02 --max_frames 600
  (same for yolov10l.pt)
"""

import argparse
import glob
import os

import cv2
import numpy as np
import torch
import ultralytics
from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO
from ultralytics.utils import ops

from cache_two_heads import load_unfused
from latency import build

PERSON = 0


def iou(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(br - tl, 0, None), 2)
    area = lambda x: np.prod(x[:, 2:] - x[:, :2], 1)
    return inter / (area(a)[:, None] + area(b)[None] - inter + 1e-9)


def o2o_rows(y, x, im):
    d = y[(y[:, 5] == PERSON) & (y[:, 4] >= 0.05)].clone()
    d[:, :4] = ops.scale_boxes(x.shape[2:], d[:, :4], im.shape)
    return d[:, :5].cpu().numpy()


def cmp_o2o(a, b, st):
    if len(a) != len(b):
        st["o2o_count_mismatch"] += 1
    if len(a) and len(b):
        I = iou(a[:, :4], b[:, :4])
        r, c = linear_sum_assignment(-I)
        st["o2o_box"] = max(st["o2o_box"], float(np.abs(a[r, :4] - b[c, :4]).max()))
        st["o2o_conf"] = max(st["o2o_conf"], float(np.abs(a[r, 4] - b[c, 4]).max()))
    if (a[:, 4] > 0.25).sum() != (b[:, 4] > 0.25).sum():
        st["o2o_set_diff_frames"] += 1


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--seq_dirs", nargs="+", required=True)
    ap.add_argument("--max_frames", type=int, default=600)
    args = ap.parse_args()
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"ultralytics {ultralytics.__version__} | torch {torch.__version__} | device {device} | TF32 off | "
          f"{os.path.basename(args.weights)}")
    unf = load_unfused(args.weights, device)
    fk = build(args.weights, device, keep_o2m=True)      # TDR deployment
    fs = build(args.weights, device, keep_o2m=False)     # standard deployment
    pre = YOLO(args.weights)
    for sd in args.seq_dirs:
        frames = sorted(glob.glob(os.path.join(sd, "img1", "*.jpg")))[: args.max_frames]
        pre.predict(cv2.imread(frames[0]), imgsz=640, device=device, verbose=False)
        st = {k: 0 for k in ("o2o_count_mismatch", "o2o_set_diff_frames", "o2m_set_diff_frames")}
        st.update(o2o_box=0.0, o2o_conf=0.0, o2m_box=0.0, o2m_conf=0.0)
        st2 = dict(st)
        for f in frames:
            im = cv2.imread(f)
            x = pre.predictor.preprocess([im])
            yu, pu = unf(x)
            ok = fk(x)
            os_ = fs(x)
            yk = ok[0] if isinstance(ok, (tuple, list)) else ok
            ys = os_[0] if isinstance(os_, (tuple, list)) else os_
            a = o2o_rows(yu[0], x, im)
            cmp_o2o(a, o2o_rows(yk[0], x, im), st)       # unfused vs TDR deployment
            cmp_o2o(a, o2o_rows(ys[0], x, im), st2)      # unfused vs standard deployment
            mu = unf.model[-1]._inference(pu["one2many"])[0]
            mk = fk.model[-1]._inference(ok[1]["one2many"])[0]
            st["o2m_conf"] = max(st["o2m_conf"], float((mu[4 + PERSON] - mk[4 + PERSON]).abs().max()))
            st["o2m_box"] = max(st["o2m_box"], float((mu[:4] - mk[:4]).abs().max()))
            if int((mu[4 + PERSON] >= 0.10).sum()) != int((mk[4 + PERSON] >= 0.10).sum()) or \
                    bool(((mu[4 + PERSON] >= 0.10) != (mk[4 + PERSON] >= 0.10)).any()):
                st["o2m_set_diff_frames"] += 1
        n = len(frames)
        print(f"\n=== {os.path.basename(sd)}: {n} frames ===")
        print(f"  unfused vs TDR deployment (fused, one-to-many kept):")
        print(f"    one-to-one : count mismatch {st['o2o_count_mismatch']}/{n} frames | max box diff "
              f"{st['o2o_box']:.4f} px | max score diff {st['o2o_conf']:.6f} | frames where #{{score>0.25}} differs "
              f"{st['o2o_set_diff_frames']}")
        print(f"    one-to-many: max box diff {st['o2m_box']:.4f} px (input scale) | max person-score diff "
              f"{st['o2m_conf']:.6f} | frames where the set {{score>=0.10}} differs {st['o2m_set_diff_frames']}")
        print(f"  unfused vs standard deployment (fused, one-to-many removed):")
        print(f"    one-to-one : count mismatch {st2['o2o_count_mismatch']}/{n} frames | max box diff "
              f"{st2['o2o_box']:.4f} px | max score diff {st2['o2o_conf']:.6f} | frames where #{{score>0.25}} "
              f"differs {st2['o2o_set_diff_frames']}")


if __name__ == "__main__":
    main()
