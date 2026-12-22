"""
env_info.py  --  hardware, software and data facts reported in the manuscript.

  1. hardware and software versions (CPU, RAM, GPU, CUDA, cuDNN, torch, ultralytics, numpy, scipy, opencv)
  2. SHA-256 of the weight files
  3. input tensor shape after the library's predict() preprocessing, for one MOT17, MOT20 and DanceTrack frame
  4. ground-truth density (boxes per frame): all rows, and pedestrians kept by the evaluation (class 1, flag 1)
  5. per-dataset added-box precision of TDR (per-sequence mean, as in tdr_cov.py), both detectors

Usage:
  python env_info.py --weights yolo26l.pt yolov10l.pt --caches cache_two_heads\\yolo26l cache_two_heads\\yolov10l --dance datasets\\DanceTrack\\val\\val
"""

import argparse
import glob
import hashlib
import os
import platform
import subprocess

import cv2
import numpy as np
import scipy
import torch
import ultralytics
from ultralytics import YOLO

from tdr_pilot import SEQS17, SEQS20, evaluate, load_cache, load_gt, run


def cpu_name():
    try:
        if platform.system() == "Windows":
            out = subprocess.run(["powershell", "-NoProfile", "-Command",
                                  "(Get-CimInstance Win32_Processor).Name; "
                                  "[math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory/1GB,1)"],
                                 capture_output=True, text=True, timeout=30).stdout.strip().splitlines()
            return out[0].strip(), out[1].strip() + " GB"
    except Exception as e:
        return f"unknown ({e})", "unknown"
    return platform.processor(), "unknown"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def density(root, seqs):
    allr = ped = frames = 0
    for s in seqs:
        g = np.loadtxt(os.path.join(root, s, "gt", "gt.txt"), delimiter=",", ndmin=2)
        n = len(glob.glob(os.path.join(root, s, "img1", "*.jpg")))
        frames += n
        allr += len(g)
        ped += int(((g[:, 7] == 1) & (g[:, 6] == 1)).sum()) if g.shape[1] > 7 else len(g)
    return frames, allr / frames, ped / frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", nargs="+", required=True)
    ap.add_argument("--caches", nargs="+", required=True)
    ap.add_argument("--mot17", default="datasets/MOT17/train")
    ap.add_argument("--mot20", default="datasets/MOT20/train")
    ap.add_argument("--dance", default=None)
    args = ap.parse_args()

    cpu, ram = cpu_name()
    print("=== 1. environment ===")
    print(f"  OS {platform.platform()} | Python {platform.python_version()}")
    print(f"  CPU {cpu} | RAM {ram}")
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        print(f"  GPU {p.name} | {p.total_memory / 2 ** 30:.1f} GB | CUDA (torch build) {torch.version.cuda} | "
              f"cuDNN {torch.backends.cudnn.version()}")
    print(f"  torch {torch.__version__} | ultralytics {ultralytics.__version__} | numpy {np.__version__} | "
          f"scipy {scipy.__version__} | opencv {cv2.__version__}")
    print(f"  torch defaults: cudnn.allow_tf32 {torch.backends.cudnn.allow_tf32} | "
          f"cuda.matmul.allow_tf32 {torch.backends.cuda.matmul.allow_tf32}")

    print("\n=== 2. weights ===")
    for w in args.weights:
        print(f"  {w}: {os.path.getsize(w)} bytes | SHA-256 {sha256(w)}")

    print("\n=== 3. input tensor shape after predict() preprocessing ===")
    pre = YOLO(args.weights[0])
    ex = [("MOT17", os.path.join(args.mot17, SEQS17[0])), ("MOT20", os.path.join(args.mot20, SEQS20[0]))]
    if args.dance:
        ex.append(("DanceTrack", os.path.join(args.dance, sorted(os.listdir(args.dance))[0])))
    for name, sd in ex:
        f = sorted(glob.glob(os.path.join(sd, "img1", "*.jpg")))[0]
        im = cv2.imread(f)
        pre.predict(im, imgsz=640, verbose=False)
        x = pre.predictor.preprocess([im])
        print(f"  {name} ({os.path.basename(sd)}): image {im.shape[1]}x{im.shape[0]} -> tensor {tuple(x.shape)}")

    print("\n=== 4. ground-truth density (boxes per frame) ===")
    for name, root, seqs in (("MOT17 train (7 DPM seqs)", args.mot17, SEQS17), ("MOT20 train", args.mot20, SEQS20)):
        fr, a, pd = density(root, seqs)
        print(f"  {name}: {fr} frames | all rows {a:.1f} | pedestrians kept by the evaluation {pd:.1f}")
    if args.dance:
        ds = sorted(d for d in os.listdir(args.dance) if os.path.isdir(os.path.join(args.dance, d)))
        fr, a, pd = density(args.dance, ds)
        print(f"  DanceTrack val ({len(ds)} seqs): {fr} frames | all rows {a:.1f} | persons {pd:.1f}")

    print("\n=== 5. TDR added-box precision per dataset (per-sequence mean and pooled) ===")
    for cdir in args.caches:
        tag = os.path.basename(os.path.normpath(cdir))
        for name, root, seqs in (("MOT17", args.mot17, SEQS17), ("MOT20", args.mot20, SEQS20)):
            ps, tp_n = [], [0, 0]
            for s in seqs:
                n, c = load_cache(os.path.join(cdir, f"{s}.npz"))
                g = load_gt(os.path.join(root, s, "gt", "gt.txt"))
                r = evaluate(run(c, n, g, "TDR"), g, n)
                if r["added"]:
                    ps.append(r["added_P"])
                    tp_n[0] += r["added_P"] * r["added"]
                    tp_n[1] += r["added"]
            print(f"  {tag} {name}: per-sequence mean {np.mean(ps):.4f} | pooled {tp_n[0] / max(tp_n[1], 1):.4f} | "
                  f"added boxes {tp_n[1]:.0f}")


if __name__ == "__main__":
    main()
