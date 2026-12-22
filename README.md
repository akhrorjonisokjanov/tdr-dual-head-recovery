# Temporally-Gated Dual-Head Recovery (TDR)

Code for the article *Temporally-Gated Dual-Head Recovery: Reusing the One-to-Many Head to Reduce Fragmentation of NMS-Free Object Detectors in Video*.

TDR runs on dual-head detectors (YOLO26-L, YOLOv10-L). It reports the one-to-one output and, for a box that was reported in the previous frame and is now missing, adds back a one-to-many candidate that overlaps the lost box. It needs no training and no full-frame NMS.

## Data

The datasets are not redistributed here. Download them from the official sources:

| Dataset | Split used | Source | License |
|---|---|---|---|
| MOT17 | train (7 sequences, DPM folders) | https://motchallenge.net/data/MOT17/ | CC BY-NC-SA 3.0 |
| MOT20 | train (4 sequences) | https://motchallenge.net/data/MOT20/ | CC BY-NC-SA 3.0 |
| DanceTrack | val (25 sequences) | https://github.com/DanceTrack/DanceTrack | annotations CC BY 4.0; videos for non-commercial research only |

Expected layout (any root can be passed on the command line):

```
datasets/MOT17/train/MOT17-02-DPM/{img1,gt/gt.txt,seqinfo.ini}
datasets/MOT20/train/MOT20-01/...
datasets/DanceTrack/val/dancetrack0004/...
```

## Weights

`yolo26l.pt` and `yolov10l.pt` are the pretrained COCO checkpoints released by Ultralytics; the library downloads them by name. `env_info.py` prints the SHA-256 of the files used.

## Environment

```
pip install -r requirements.txt
```

All experiments use full FP32 with TF32 disabled. Latency was measured on an NVIDIA RTX 3060.

## Pipeline

All analysis scripts after step 2 read only the cached head outputs, so no further forward pass is needed.

```
cd scripts

# 1. verify that both heads are read correctly (COCO val2017 images)
python check_two_heads.py --weights yolo26l.pt --images datasets/coco/images/val2017

# 2. cache both heads (one forward pass per frame), per detector and dataset
python cache_two_heads.py --weights yolo26l.pt  --mot_root datasets/MOT17/train --out cache_two_heads
python cache_two_heads.py --weights yolo26l.pt  --mot_root datasets/MOT20/train --out cache_two_heads
python cache_two_heads.py --weights yolo26l.pt  --mot_root datasets/DanceTrack/val --out cache_dance
#    (repeat with yolov10l.pt; for MOT17, --seqs MOT17-02-DPM MOT17-04-DPM ... limits caching to the 7 DPM folders)

# 3. main results and statistics (MOT17 + MOT20)
python tdr_pilot.py  --cache cache_two_heads/yolo26l --mot17 datasets/MOT17/train --mot20 datasets/MOT20/train --all
python stats_fix.py  --cache cache_two_heads/yolo26l --mot17 datasets/MOT17/train --mot20 datasets/MOT20/train
python revision2.py  --cache cache_two_heads/yolo26l --dataset mot --mot17 datasets/MOT17/train --mot20 datasets/MOT20/train
python remaining.py  --cache cache_two_heads/yolo26l --mot17 datasets/MOT17/train --mot20 datasets/MOT20/train

# 4. independent footage (DanceTrack val), thresholds fixed from MOT
python indep_eval.py --cache cache_dance/yolo26l --root datasets/DanceTrack/val
python revision2.py  --cache cache_dance/yolo26l --dataset dance --root datasets/DanceTrack/val --fixed 0.08 0.20 0.21

# 5. latency (end-to-end, batch 1) and fused/unfused checks
python latency3.py   --weights yolo26l.pt --seq_dirs datasets/MOT17/train/MOT17-02-DPM datasets/MOT20/train/MOT20-02 --max_frames 600
python check_final.py --weights yolo26l.pt --seq_dirs datasets/MOT17/train/MOT17-02-DPM datasets/MOT20/train/MOT20-02 --max_frames 600
```

Each script documents its options and outputs in its header.

## Scripts

| Script | Content |
|---|---|
| `check_two_heads.py` | Checks that the one-to-one and one-to-many outputs read from one forward pass reproduce the library's own inference paths |
| `cache_two_heads.py` | Caches both heads per frame (person class, score ≥ 0.05) and the library one-to-many NMS output |
| `tdr_pilot.py` | TDR, SG-O2O, O2O, hysteresis and O2M+NMS at frozen settings; evaluation (E_F, detection rate, AP50, AP75, P, R); stage counts of Table III |
| `stats_fix.py` | Primary comparisons (Table IV): matched operating points, paired bootstrap 95% CIs, Wilcoxon tests, Holm families P4 and P5; component ablations |
| `remaining.py` | Matched comparisons, NMS suppression counts, quality of added boxes, reference methods and per-frame overhead, scene motion and translation compensation |
| `revision2.py`, `revision3.py`, `revision4.py` | Trajectory diagnostics, O2M+NMS on the same person-score candidate pool, failure types of added boxes, evaluation-order sensitivity, MOT-fixed thresholds on DanceTrack |
| `ablation.py` | Component ablation, recovery budget, sensitivity and density |
| `tdr_ext.py`, `tdr_cov.py` | Extended gates (history N, persistence k) with selection rules fixed on the design split |
| `gap_diag.py`, `persist_diag.py`, `diag3.py` | Diagnostics of misses that only the one-to-many head covers |
| `indep_eval.py` | Evaluation on the DanceTrack validation split (Table VIII) |
| `latency.py`, `latency2.py`, `latency3.py` | End-to-end latency, Runs 1 to 4 of Table VII |
| `check_fused.py`, `check_final.py` | Timed (conv-BN fused) vs evaluated (unfused) models: detections, candidates and final outputs |
| `env_info.py`, `verify_cache_weights.py` | Hardware/software versions, weight hashes, check that the caches match the weights |

## License

AGPL-3.0, the license of the Ultralytics library these scripts use. See `LICENSE`.

## Citation

Archived on Zenodo: https://doi.org/10.5281/zenodo.25517800 (all versions). Citation metadata is in `CITATION.cff`. If you use this code, please also cite the article.
