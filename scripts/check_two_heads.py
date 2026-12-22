"""
check_two_heads.py  --  TDR pilot, step 1: verify the two heads of a dual-head detector.

What it checks, on N COCO val2017 images:
  (i)  O2O: the one-to-one output read from the UNFUSED model reproduces model.predict() (fused, normal path).
  (ii) O2M: the one-to-many output decoded from the SAME forward pass reproduces the library's
       one-to-many inference path (head.end2end = False), both before NMS (raw tensors) and after NMS.
It also counts person-class candidates in each head, as a first look at candidate availability.

Why the unfused model: in ultralytics 8.4.138, predict() loads the model through AutoBackend with fuse=True,
and DetectionModel.fuse() calls Detect.fuse(), which sets cv2 = cv3 = None (removes the one-to-many head).
So the one-to-many output only exists if the model is NOT fused.

Usage:
  python check_two_heads.py --weights yolo26l.pt --images datasets\\coco\\images\\val2017 --n 100
Output:
  printed summary + check_two_heads_<weights>.csv (one row per image)
"""

import argparse
import csv
import glob
import os

import cv2
import numpy as np
import torch
import ultralytics
from ultralytics import YOLO
from ultralytics.utils import nms, ops

CONF = 0.25      # output threshold c
CONF_LOW = 0.10  # low threshold c_low (candidate availability preview)
NMS_IOU = 0.7    # library default (cfg/default.yaml: iou: 0.7)
PERSON = 0       # COCO class index


def load_unfused(weights, device):
    """Load the raw DetectionModel without fusing, so the one-to-many branch stays."""
    net = YOLO(weights).model.to(device).eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net


def describe_head(net):
    h = net.model[-1]
    print("=" * 70)
    print(f"ultralytics {ultralytics.__version__} | torch {torch.__version__}")
    print(f"head type      : {type(h).__name__}")
    print(f"end2end        : {getattr(h, 'end2end', None)}")
    print(f"nc / reg_max   : {h.nc} / {h.reg_max}   nl={h.nl}   stride={h.stride.tolist()}")
    print(f"one2many (cv2/cv3) present : {h.cv2 is not None and h.cv3 is not None}")
    print(f"one2one  (one2one_cv2/cv3) : {hasattr(h, 'one2one_cv2') and hasattr(h, 'one2one_cv3')}")
    print(f"max_det        : {h.max_det}")
    print("=" * 70)
    ok = getattr(h, "end2end", False) and h.cv2 is not None and hasattr(h, "one2one_cv2")
    if not ok:
        raise SystemExit("This checkpoint does not expose both heads in eval mode. Stop here and report the lines above.")


@torch.no_grad()
def o2o_and_o2m_same_pass(net, x):
    """One forward pass of the end2end model. Returns
    o2o: (1, max_det, 6) [x1,y1,x2,y2,conf,cls] in letterbox coords (top-k already applied by the head)
    o2m: (1, 4+nc, A) decoded one-to-many, boxes in xyxy (decode uses xyxy when end2end=True), scores sigmoid
    """
    y, preds = net(x)
    head = net.model[-1]
    o2m = head._inference(preds["one2many"])
    return y, o2m


@torch.no_grad()
def o2m_library_path(net_o2m, x):
    """Library's one-to-many path: end2end=False -> head decodes one2many as xywh, then NMS as in predict()."""
    y, _ = net_o2m(x)  # (1, 4+nc, A) xywh, sigmoid scores
    return y


def run_nms(pred_xywh):
    return nms.non_max_suppression(pred_xywh, CONF, NMS_IOU, None, False, max_det=300, nc=0, end2end=False)[0]


def sort_by_conf(t):
    return t[t[:, 4].argsort(descending=True)] if len(t) else t


def compare(a, b):
    """a, b: (n,6) tensors. Boxes are paired one-to-one by IoU (Hungarian), not by sort order, so one extra box
    near the threshold cannot shift every later pair. Returns
    (count_a, count_b, max_box_diff, max_conf_diff, class_mismatch, unmatched_confs)."""
    from scipy.optimize import linear_sum_assignment
    if len(a) == 0 or len(b) == 0:
        rest = torch.cat([a[:, 4], b[:, 4]]).tolist()
        return len(a), len(b), 0.0, 0.0, 0, rest
    ious = ops.box_iou(a[:, :4], b[:, :4]).cpu().numpy()
    r, c = linear_sum_assignment(-ious)
    keep = ious[r, c] > 0.5
    r, c = r[keep], c[keep]
    box = (a[r, :4] - b[c, :4]).abs().max().item() if len(r) else 0.0
    conf = (a[r, 4] - b[c, 4]).abs().max().item() if len(r) else 0.0
    cls = int((a[r, 5] != b[c, 5]).sum().item())
    ua = [a[i, 4].item() for i in range(len(a)) if i not in set(r)]
    ub = [b[j, 4].item() for j in range(len(b)) if j not in set(c)]
    return len(a), len(b), box, conf, cls, ua + ub


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="yolo26l.pt")
    ap.add_argument("--images", default="datasets/coco/images/val2017")
    ap.add_argument("--n", type=int, default=100)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    files = sorted(glob.glob(os.path.join(args.images, "*.jpg")))[: args.n]
    if not files:
        raise SystemExit(f"No .jpg found in {args.images}")

    net = load_unfused(args.weights, device)            # end2end=True: gives O2O and O2M in one pass
    describe_head(net)
    net_o2m = load_unfused(args.weights, device)        # library O2M path
    net_o2m.end2end = False
    pred_model = YOLO(args.weights)                     # normal predict() path (fused)

    rows = []
    for i, f in enumerate(files):
        im = cv2.imread(f)
        res = pred_model.predict(im, conf=CONF, iou=NMS_IOU, imgsz=640, half=False, device=device, verbose=False)[0]
        x = pred_model.predictor.preprocess([im])       # exact tensor predict() used

        y, o2m = o2o_and_o2m_same_pass(net, x)

        # (i) O2O extracted vs predict()
        ext = y[0][y[0][:, 4] > CONF].clone()
        ext[:, :4] = ops.scale_boxes(x.shape[2:], ext[:, :4], im.shape)
        ref = torch.cat([res.boxes.xyxy, res.boxes.conf[:, None], res.boxes.cls[:, None]], 1)
        n_ref, n_ext, d_box, d_conf, d_cls = compare(ref, ext)

        # (ii) O2M raw tensors: same-pass decode (xyxy) vs library path (xywh)
        lib = o2m_library_path(net_o2m, x)
        mine = o2m.clone()
        mine[:, :4] = ops.xyxy2xywh(mine[:, :4].transpose(1, 2)).transpose(1, 2)
        raw_diff = (mine - lib).abs().max().item()

        # (ii) after NMS
        m_lib, m_mine, m_box, m_conf, m_cls = compare(run_nms(lib), run_nms(mine))

        # candidate availability preview (person class, pre-NMS / pre-threshold)
        o2m_person = o2m[0, 4 + PERSON]
        o2o_conf, o2o_cls = y[0][:, 4], y[0][:, 5]
        rows.append(dict(
            image=os.path.basename(f),
            o2o_predict=n_ref, o2o_extracted=n_ext, o2o_max_box_px=round(d_box, 4),
            o2o_max_conf=round(d_conf, 6), o2o_cls_mismatch=d_cls,
            o2m_raw_max_diff=round(raw_diff, 6),
            o2m_nms_library=m_lib, o2m_nms_samepass=m_mine, o2m_nms_max_box=round(m_box, 4),
            person_o2o_band=int(((o2o_cls == PERSON) & (o2o_conf >= CONF_LOW) & (o2o_conf < CONF)).sum()),
            person_o2o_out=int(((o2o_cls == PERSON) & (o2o_conf > CONF)).sum()),
            person_o2m_ge_low=int((o2m_person >= CONF_LOW).sum()),
        ))
        if (i + 1) % 20 == 0:
            print(f"  {i + 1}/{len(files)} images")

    out = f"check_two_heads_{os.path.splitext(os.path.basename(args.weights))[0]}.csv"
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    def col(k):
        return np.array([r[k] for r in rows], dtype=float)

    cnt_mismatch = int((col("o2o_predict") != col("o2o_extracted")).sum())
    nms_mismatch = int((col("o2m_nms_library") != col("o2m_nms_samepass")).sum())
    print("\n--- (i) O2O extracted (unfused) vs predict() (fused) ---")
    print(f"images with different box count : {cnt_mismatch} / {len(rows)}")
    print(f"max box diff (px)               : {col('o2o_max_box_px').max():.4f}")
    print(f"max conf diff                   : {col('o2o_max_conf').max():.6f}")
    print(f"class mismatches                : {int(col('o2o_cls_mismatch').sum())}")
    print("\n--- (ii) O2M same-pass decode vs library one-to-many path ---")
    print(f"max raw tensor diff (pre-NMS)   : {col('o2m_raw_max_diff').max():.6f}")
    print(f"images with different NMS count : {nms_mismatch} / {len(rows)}")
    print(f"max box diff after NMS (px)     : {col('o2m_nms_max_box').max():.4f}")
    print("\n--- person candidates per image (mean) ---")
    print(f"O2O output (> {CONF})              : {col('person_o2o_out').mean():.2f}")
    print(f"O2O band [{CONF_LOW}, {CONF})           : {col('person_o2o_band').mean():.2f}")
    print(f"O2M anchors >= {CONF_LOW} (pre-NMS)    : {col('person_o2m_ge_low').mean():.2f}")
    print(f"\nPASS guide: count mismatches 0 (or only boxes with conf within ~1e-3 of {CONF}),")
    print("box diff < 0.5 px, O2M raw diff < 1e-3.  CSV ->", out)


if __name__ == "__main__":
    main()
