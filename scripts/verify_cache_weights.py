"""
verify_cache_weights.py  --  Is the current yolov10l.pt the file that built the MOT caches?

The file was re-downloaded after the caches were built, so its hash cannot be compared with the old file directly
(unless an old copy still exists; see part 1). Part 2 answers the question from the caches themselves:
it re-runs the current weights on the first N frames of cached sequences with the same code and settings
as cache_two_heads.py and compares with the stored arrays. Same weights -> identical counts and differences
at floating-point noise level (about 1e-3 px or less). Different weights -> different counts and differences of
many pixels.

Usage (from the repository folder):
  python verify_cache_weights.py --weights yolov10l.pt --cache cache_two_heads\\yolov10l ^
      --seq_dirs datasets\\MOT17\\train\\MOT17-02-DPM datasets\\MOT20\\train\\MOT20-02 --frames 50
"""

import argparse
import glob
import hashlib
import os
import time

import cv2
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO
from ultralytics.utils import ops

from cache_two_heads import PERSON, SAVE_CONF, both_heads, load_unfused, to_np


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def max_box_diff(a, b):
    """pair rows by Hungarian on L1 box distance; return max |difference| over box and score columns"""
    if len(a) == 0 or len(b) == 0:
        return 0.0
    cost = np.abs(a[:, None, :4] - b[None, :, :4]).sum(2)
    r, c = linear_sum_assignment(cost)
    return float(np.abs(a[r, :5] - b[c, :5]).max())


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--cache", required=True, help="folder with <seq>.npz built by cache_two_heads.py")
    ap.add_argument("--seq_dirs", nargs="+", required=True)
    ap.add_argument("--frames", type=int, default=50)
    ap.add_argument("--search", default=None, help="optional folder to search for other copies of the weight file")
    args = ap.parse_args()
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("=== 1. weight file ===")
    st = os.stat(args.weights)
    print(f"  {args.weights}: {st.st_size} bytes | modified {time.ctime(st.st_mtime)} | SHA-256 {sha256(args.weights)}")
    if args.search:
        name = os.path.basename(args.weights)
        for p in glob.glob(os.path.join(args.search, "**", name), recursive=True):
            if os.path.abspath(p) != os.path.abspath(args.weights):
                s = os.stat(p)
                print(f"  other copy {p}: {s.st_size} bytes | modified {time.ctime(s.st_mtime)} | SHA-256 {sha256(p)}")

    print("\n=== 2. re-run current weights against the stored caches ===")
    net = load_unfused(args.weights, device)
    pre = YOLO(args.weights)
    worst = 0.0
    mism = 0
    for sd in args.seq_dirs:
        seq = os.path.basename(os.path.normpath(sd))
        cp = os.path.join(args.cache, f"{seq}.npz")
        z = np.load(cp)
        print(f"  cache {cp}: modified {time.ctime(os.stat(cp).st_mtime)} | meta {z['meta'][0]}")
        frames = sorted(glob.glob(os.path.join(sd, "img1", "*.jpg")))[: args.frames]
        pre.predict(cv2.imread(frames[0]), imgsz=640, device=device, verbose=False)
        cnt_o2o = cnt_o2m = 0
        d_o2o = d_o2m = 0.0
        for k, f in enumerate(frames, start=1):
            im = cv2.imread(f)
            x = pre.predictor.preprocess([im])
            o2o, o2m = both_heads(net, x)
            keep = (o2o[:, 5] == PERSON) & (o2o[:, 4] >= SAVE_CONF)
            b = o2o[keep].clone()
            b[:, :4] = ops.scale_boxes(x.shape[2:], b[:, :4], im.shape)
            a_o2o = to_np(b[:, :5])
            boxes, ps = o2m[:4].T, o2m[4 + PERSON]
            sel = ps >= SAVE_CONF
            bb = ops.scale_boxes(x.shape[2:], boxes[sel].clone(), im.shape)
            a_o2m = np.concatenate([to_np(bb), to_np(ps[sel])[:, None]], 1)
            c_o2o, c_o2m = z[f"o2o_{k}"], z[f"o2m_{k}"][:, :5]
            cnt_o2o += int(len(a_o2o) != len(c_o2o))
            cnt_o2m += int(len(a_o2m) != len(c_o2m))
            d_o2o = max(d_o2o, max_box_diff(a_o2o, c_o2o))
            d_o2m = max(d_o2m, max_box_diff(a_o2m, c_o2m))
        n = len(frames)
        print(f"  {seq}, {n} frames: one-to-one count differs in {cnt_o2o}/{n} frames, max diff {d_o2o:.5f} | "
              f"one-to-many count differs in {cnt_o2m}/{n} frames, max diff {d_o2m:.5f}")
        worst = max(worst, d_o2o)
        mism += cnt_o2o

    print("\n=== verdict ===")
    if mism == 0 and worst < 0.05:
        print("  SAME MODEL: the current file reproduces the cached outputs (differences at floating-point level).")
    else:
        print("  DIFFERENT OUTPUTS: the current file does not reproduce the caches; report this before submission.")


if __name__ == "__main__":
    main()
