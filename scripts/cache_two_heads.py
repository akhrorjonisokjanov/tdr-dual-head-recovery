"""
cache_two_heads.py  --  TDR pilot, step 2a: cache both heads on MOT sequences (one forward pass per frame).

For every frame it stores, in ORIGINAL image coordinates:
  o2o      : one-to-one predictions of class person with score >= SAVE_CONF  [x1,y1,x2,y2,score]
             (from the head's top-300, i.e. exactly what the deployed detector could report)
  o2m      : one-to-many anchors whose PERSON score >= SAVE_CONF, before any NMS  [x1,y1,x2,y2,score,best_cls]
             best_cls = argmax class of that anchor, so the library NMS path (best class only) can be reproduced
  o2m_nms  : library one-to-many path on the same pass: best-class NMS at conf 0.05, IoU 0.7, max 300,
             then person only [x1,y1,x2,y2,score]  (sweepable later down to 0.05 without re-running)
Saved as one .npz per sequence: frame k -> keys o2o_k, o2m_k, o2m_nms_k, plus meta.

Usage:
  python cache_two_heads.py --weights yolo26l.pt --mot_root datasets\\MOT17\\train --seqs MOT17-02-DPM
  python cache_two_heads.py --weights yolo26l.pt --mot_root datasets\\MOT20\\train --seqs MOT20-01 MOT20-02
  (omit --seqs to run every sequence folder under --mot_root; images are read from <seq>/img1/*.jpg)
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

SAVE_CONF = 0.05   # lowest score kept in the cache (c_low sweeps go down to 0.05)
NMS_IOU = 0.7      # library default
PERSON = 0


def load_unfused(weights, device):
    net = YOLO(weights).model.to(device).eval()
    for p in net.parameters():
        p.requires_grad_(False)
    h = net.model[-1]
    if not (getattr(h, "end2end", False) and h.cv2 is not None and hasattr(h, "one2one_cv2")):
        raise SystemExit("Checkpoint does not expose both heads. Run check_two_heads.py first.")
    return net


@torch.no_grad()
def both_heads(net, x):
    y, preds = net(x)                                   # end2end eval: (o2o top-k, raw preds)
    o2m = net.model[-1]._inference(preds["one2many"])   # (1, 4+nc, A), xyxy, sigmoid
    return y[0], o2m[0]


def to_np(t):
    return t.detach().float().cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="yolo26l.pt")
    ap.add_argument("--mot_root", required=True)
    ap.add_argument("--seqs", nargs="*", default=None)
    ap.add_argument("--out", default="cache_two_heads")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tag = os.path.splitext(os.path.basename(args.weights))[0]
    out_dir = os.path.join(args.out, tag)
    os.makedirs(out_dir, exist_ok=True)

    net = load_unfused(args.weights, device)
    pre = YOLO(args.weights)                       # only used for its exact predict() preprocessing
    seqs = args.seqs or sorted(d for d in os.listdir(args.mot_root) if os.path.isdir(os.path.join(args.mot_root, d)))

    for seq in seqs:
        frames = sorted(glob.glob(os.path.join(args.mot_root, seq, "img1", "*.jpg")))
        if not frames:
            print(f"[skip] no frames in {seq}")
            continue
        pre.predict(cv2.imread(frames[0]), imgsz=640, half=False, device=device, verbose=False)  # build predictor
        store, t0 = {}, time.time()
        n_o2o = n_o2m = 0
        for k, f in enumerate(frames, start=1):    # MOT frame ids start at 1
            im = cv2.imread(f)
            x = pre.predictor.preprocess([im])
            o2o, o2m = both_heads(net, x)

            # O2O: person rows of the head's top-300
            keep = (o2o[:, 5] == PERSON) & (o2o[:, 4] >= SAVE_CONF)
            b = o2o[keep].clone()
            b[:, :4] = ops.scale_boxes(x.shape[2:], b[:, :4], im.shape)
            store[f"o2o_{k}"] = to_np(b[:, :5])

            # O2M raw: person score per anchor, before NMS
            boxes, cls = o2m[:4].T, o2m[4:].T              # (A,4) xyxy, (A,nc)
            ps = cls[:, PERSON]
            sel = ps >= SAVE_CONF
            bb = boxes[sel].clone()
            bb = ops.scale_boxes(x.shape[2:], bb, im.shape)
            store[f"o2m_{k}"] = np.concatenate(
                [to_np(bb), to_np(ps[sel])[:, None], to_np(cls[sel].argmax(1))[:, None]], 1).astype(np.float32)

            # O2M library path on the same pass: xywh -> best-class NMS -> person
            p = o2m.clone()[None]
            p[:, :4] = ops.xyxy2xywh(p[:, :4].transpose(1, 2)).transpose(1, 2)
            d = nms.non_max_suppression(p, SAVE_CONF, NMS_IOU, None, False, max_det=300, nc=0)[0]
            d = d[d[:, 5] == PERSON]
            d[:, :4] = ops.scale_boxes(x.shape[2:], d[:, :4], im.shape)
            store[f"o2m_nms_{k}"] = to_np(d[:, :5])

            n_o2o += len(store[f"o2o_{k}"])
            n_o2m += len(store[f"o2m_{k}"])

        store["meta"] = np.array([f"{seq}|{tag}|ultralytics {ultralytics.__version__}|save_conf {SAVE_CONF}|"
                                  f"frames {len(frames)}"])
        path = os.path.join(out_dir, f"{seq}.npz")
        np.savez_compressed(path, **store)
        print(f"{seq}: {len(frames)} frames, {time.time() - t0:.0f}s | mean per frame: "
              f"O2O {n_o2o / len(frames):.1f}, O2M anchors {n_o2m / len(frames):.1f} (score >= {SAVE_CONF}) -> {path}")


if __name__ == "__main__":
    main()
