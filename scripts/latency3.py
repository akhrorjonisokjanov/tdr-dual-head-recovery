"""
latency3.py  --  latency2.py with the O2M+NMS deployment added (same-condition latency of all compared deployments). Section VI-J: end-to-end batch-1 latency of the standard one-to-one deployment vs. TDR's deployment.

Deployments (both conv-BN fused, full FP32 with TF32 off, as in all experiments):
  O2O : the standard deployment. DetectionModel.fuse() also removes the one-to-many branch (Detect.fuse()).
  O2M+NMS : native one-to-many deployment: conv-BN fused with head.end2end = False, so only the one-to-many
        branch is computed, followed by the library NMS (conf c = 0.25, IoU 0.7, max 300, person class),
        i.e., the O2M+NMS baseline at its frozen threshold. On the first frame the script checks that its boxes
        equal those of the path used for the accuracy cache (decoded one-to-many output of the same pass + NMS).
  TDR : conv-BN fused but the one-to-many branch KEPT (fuse is called with head.end2end temporarily False, so
        Detect.fuse() is skipped), plus one-to-many decoding, score filter, device-to-host transfer, and the TDR
        update on the CPU.
Each frame is timed from the BGR image to the final boxes (preprocessing, forward, post-processing, association),
with CUDA synchronized. 50 warm-up frames, then every frame of the given sequences, repeated 3 times.
Reports median and 95th percentile, plus the share of each stage for TDR.

Usage:
  python latency3.py --weights yolo26l.pt --seq_dirs datasets\\MOT17\\train\\MOT17-02-DPM datasets\\MOT20\\train\\MOT20-02 --max_frames 600
"""

import argparse
import glob
import os
import time

import cv2
import numpy as np
import torch
import ultralytics
from ultralytics import YOLO
from ultralytics.utils import nms, ops

from tdr_pilot import C, C_LOW, Box, candidates, step

PERSON = 0


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def build_o2m_native(weights, device):
    net = YOLO(weights).model.to(device).eval()
    head = net.model[-1]
    head.end2end = False          # one-to-many branch only; fuse() keeps it
    net.fuse(verbose=False)
    assert head.cv2 is not None
    for p in net.parameters():
        p.requires_grad_(False)
    return net


O2M_CONF = [C]


def o2m_nms(p, x, im):
    d = nms.non_max_suppression(p, O2M_CONF[0], 0.7, None, False, max_det=300, nc=0)[0]
    d = d[d[:, 5] == PERSON]
    d[:, :4] = ops.scale_boxes(x.shape[2:], d[:, :4], im.shape)
    return d[:, :5].cpu().numpy()


def build(weights, device, keep_o2m):
    net = YOLO(weights).model.to(device).eval()
    head = net.model[-1]
    if keep_o2m:
        head.end2end = False      # DetectionModel.fuse() skips Detect.fuse() -> one2many branch stays
        net.fuse(verbose=False)
        head.end2end = True
        assert head.cv2 is not None, "one-to-many branch was removed"
    else:
        net.fuse(verbose=False)
        assert head.cv2 is None, "standard deployment should not keep the one-to-many branch"
    for p in net.parameters():
        p.requires_grad_(False)
    return net


@torch.no_grad()
def run_seq(mode, net, pre, frames, device, warmup):
    prev, times, parts = [], [], {"pre": [], "forward": [], "post": [], "assoc": []}
    head = net.model[-1]
    for k, f in enumerate(frames):
        im = cv2.imread(f)                       # disk read excluded from timing
        sync()
        t0 = time.perf_counter()
        x = pre.predictor.preprocess([im])
        sync()
        t1 = time.perf_counter()
        out = net(x)
        sync()
        t2 = time.perf_counter()
        if mode == "O2M+NMS":
            p = out[0] if isinstance(out, (tuple, list)) else out      # (1, 4+nc, A), xywh, sigmoid
            D = o2m_nms(p, x, im)
            sync()
            t3 = time.perf_counter()
            t4 = t3
            if k >= warmup:
                times.append(t4 - t0); parts["pre"].append(t1 - t0); parts["forward"].append(t2 - t1)
                parts["post"].append(t3 - t2); parts["assoc"].append(0.0)
            continue
        y = out[0] if isinstance(out, (tuple, list)) else out
        y = y[0]
        d = y[y[:, 4] > C]
        d = d[d[:, 5] == PERSON]
        d[:, :4] = ops.scale_boxes(x.shape[2:], d[:, :4], im.shape)
        D = d[:, :5].cpu().numpy()
        Q = None
        if mode == "SG-O2O":                                       # low-scored one-to-one rows of the same output
            lo = y[(y[:, 4] >= C_LOW) & (y[:, 4] <= C) & (y[:, 5] == PERSON)].clone()
            lo[:, :4] = ops.scale_boxes(x.shape[2:], lo[:, :4], im.shape)
            Q = lo[:, :5].cpu().numpy()
        if mode == "TDR":
            o2m = head._inference(out[1]["one2many"])[0]          # (4+nc, A), xyxy, sigmoid
            ps = o2m[4 + PERSON]
            sel = ps >= C_LOW
            b = ops.scale_boxes(x.shape[2:], o2m[:4].T[sel].clone(), im.shape)
            Q = torch.cat([b, ps[sel][:, None]], 1).cpu().numpy()
        sync()
        t3 = time.perf_counter()
        if mode in ("TDR", "SG-O2O"):
            prev = step(prev, D, candidates(D, Q), recover=True)
        t4 = time.perf_counter()
        if k >= warmup:
            times.append(t4 - t0)
            parts["pre"].append(t1 - t0)
            parts["forward"].append(t2 - t1)
            parts["post"].append(t3 - t2)
            parts["assoc"].append(t4 - t3)
    return times, parts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="yolo26l.pt")
    ap.add_argument("--seq_dirs", nargs="+", required=True)
    ap.add_argument("--max_frames", type=int, default=600)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--o2m_conf", type=float, default=None, help="score threshold of the O2M+NMS deployment (default: c = 0.25)")
    args = ap.parse_args()
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.o2m_conf is not None:
        O2M_CONF[0] = args.o2m_conf
    print(f"O2M+NMS threshold: {O2M_CONF[0]}")
    print(f"ultralytics {ultralytics.__version__} | torch {torch.__version__} | device {device} | TF32 off")

    pre = YOLO(args.weights)
    nets = {"O2O": build(args.weights, device, False), "TDR": build(args.weights, device, True)}
    nets["SG-O2O"] = nets["O2O"]                 # SG-O2O runs on the standard deployment (one-to-many removed)
    nets["O2M+NMS"] = build_o2m_native(args.weights, device)
    for sd in args.seq_dirs:
        frames = sorted(glob.glob(os.path.join(sd, "img1", "*.jpg")))[: args.max_frames + args.warmup]
        pre.predict(cv2.imread(frames[0]), imgsz=640, device=device, verbose=False)   # build predictor
        print(f"\n=== {os.path.basename(sd)}: {len(frames) - args.warmup} timed frames x {args.reps} repetitions ===")
        with torch.no_grad():                    # equivalence check of the native O2M+NMS path, first frame
            im = cv2.imread(frames[0]); x = pre.predictor.preprocess([im])
            pn = nets["O2M+NMS"](x); pn = pn[0] if isinstance(pn, (tuple, list)) else pn
            a = o2m_nms(pn, x, im)
            out = nets["TDR"](x); o2m = nets["TDR"].model[-1]._inference(out[1]["one2many"])
            q = o2m.clone(); q[:, :4] = ops.xyxy2xywh(q[:, :4].transpose(1, 2)).transpose(1, 2)
            b = o2m_nms(q, x, im)
            same = a.shape == b.shape and (a.size == 0 or np.abs(a - b).max() < 1e-2)
            print(f"  O2M+NMS native path check: {len(a)} vs {len(b)} boxes, "
                  f"max diff {np.abs(a - b).max() if a.shape == b.shape and a.size else 'n/a'} -> {'OK' if same else 'MISMATCH'}")
        for mode in ("O2O", "SG-O2O", "TDR", "O2M+NMS"):
            all_t, all_p = [], {k: [] for k in ("pre", "forward", "post", "assoc")}
            for _ in range(args.reps):
                t, p = run_seq(mode, nets[mode], pre, frames, device, args.warmup)
                all_t += t
                for k in all_p:
                    all_p[k] += p[k]
            t = np.array(all_t) * 1000
            parts = "  ".join(f"{k} {np.median(np.array(v) * 1000):.2f}" for k, v in all_p.items())
            print(f"  {mode:8s} median {np.median(t):6.2f} ms  p95 {np.percentile(t, 95):6.2f} ms  "
                  f"mean {t.mean():6.2f}  var {t.var():6.3f} ms^2   | stage medians (ms): {parts}")


if __name__ == "__main__":
    main()
