# Multi-Camera Person Re-ID

Track people across several cameras and give each person one global ID.

Pipeline:

1. Detect people in each camera (YOLO11).
2. Track them inside each camera (BoostTrack by default, ByteTrack optional).
3. Extract appearance embeddings (OSNet).
4. Match tracks across cameras to assign global IDs.

Evaluated on the WILDTRACK and CHIRLA datasets with IDF1.

Status: work in progress.

## Setup

GPU work runs on an Ubuntu machine with an NVIDIA GPU (tested on a GTX 1650, CUDA 12.6 wheels).

```bash
git clone https://github.com/umidjontursunovhbai/multi-camera-person-reid.git
cd multi-camera-person-reid
scripts/setup_ubuntu.sh          # uv, Python 3.11 venv, CUDA PyTorch, deps
scripts/setup_ubuntu.sh --data   # same, plus WILDTRACK into data/wildtrack/
.venv/bin/pytest
```

Data layout after `--data`:

```
data/wildtrack/Wildtrack_dataset/
  Image_subsets/C1..C7/   400 annotated frames per camera
  annotations_positions/  one JSON per frame
  calibrations/           intrinsic and extrinsic camera params
```

## Dataset and license

WILDTRACK is from EPFL CVLab: https://www.epfl.ch/labs/cvlab/data/data-wildtrack/.
It is for research use only. Cite the authors if you use it:
Chavdarova et al., "WILDTRACK: A Multi-camera HD Dataset for Dense Unscripted Pedestrian Detection", CVPR 2018.
The dataset is not part of this repo (`data/` is gitignored).

## Per-camera tracking

YOLO11s (person class only) detects people, and BoostTrack (BoxMOT) links them into tracks inside each camera. BoostTrack uses OSNet x1_0 appearance features, `det_thresh` 0.3 and `use_cmc` False. ByteTrack is still available: set `tracker:` in `configs/wildtrack.yaml` or pass `--tracker`.

```bash
.venv/bin/python scripts/run_tracking.py --config configs/wildtrack.yaml
```

Tracks go to `outputs/tracks/<cam>.txt` in MOT format: `frame, id, x, y, w, h, conf, -1, -1, -1`.
The frame number is the WILDTRACK file number (0, 5, 10, ...).

Speed on a GTX 1650 (FP32, 1920x1080 at imgsz 1280, 401 frames per camera):

| Camera | BoostTrack FPS | ByteTrack FPS |
|---|---|---|
| C1 | 5.4 | 9.9 |
| C2 | 5.3 | 11.5 |
| C3 | 4.5 | 10.6 |
| C4 | 5.6 | 10.9 |
| C5 | 5.0 | 10.9 |
| C6 | 5.1 | 11.2 |
| C7 | 5.2 | 11.1 |

Per-camera IDF1 and ID switches (`outputs/tracks_area`, per-camera ids):

| Camera | IDF1 ByteTrack | IDF1 BoostTrack | Switches ByteTrack | Switches BoostTrack |
|---|---|---|---|---|
| C1 | 0.310 | 0.439 | 369 | 138 |
| C2 | 0.391 | 0.507 | 561 | 163 |
| C3 | 0.319 | 0.483 | 767 | 126 |
| C4 | 0.302 | 0.390 | 195 | 32 |
| C5 | 0.539 | 0.611 | 306 | 48 |
| C6 | 0.354 | 0.438 | 251 | 99 |
| C7 | 0.527 | 0.601 | 95 | 44 |

Total ID switches drop from 3403 to 1388. ByteTrack uses motion only, so it swaps identities when people occlude each other. A swapped track also blocks cross-camera merging: two same-camera tracks that overlap in time cannot share a global id, so the wrong half of a swapped track keeps its owner from merging.

Track IDs are per camera and still fragment a lot, because WILDTRACK frames are 5 apart. Cross-camera matching comes next.

| C1 | C4 | C7 |
|---|---|---|
| ![C1](assets/tracks_C1.jpg) | ![C4](assets/tracks_C4.jpg) | ![C7](assets/tracks_C7.jpg) |

## Cross-camera matching

Steps:

1. For each track, OSNet (x1_0 by default, set by `reid_model` in the config) makes an embedding: the mean over up to 10 crops.
2. Greedy average-linkage clustering on cosine similarity merges tracks into global ids.
3. Two tracks from the same camera that overlap in time can never merge (cannot-link). Same-camera fragments that do not overlap may merge.

```bash
.venv/bin/python scripts/run_matching.py --config configs/wildtrack.yaml
# optional: --threshold 0.65, or --sweep 0.5,0.6,0.65,0.7
```

Outputs: embeddings in `outputs/embeddings/<cam>.npz`, global tracks in `outputs/global_tracks/<cam>.txt` (MOT format, global ids).

Threshold sweep (GT has 313 persons; without cross-camera linking, multi-camera IDF1 is 0.133):

| Threshold | Global IDs | Multi-camera IDF1 |
|---|---|---|
| 0.40 | 119 | 0.153 |
| 0.50 | 119 | 0.153 |
| 0.55 | 121 | 0.154 |
| 0.60 | 130 | 0.156 |
| 0.65 | 159 | 0.163 |
| 0.70 | 206 | 0.162 |
| 0.80 | 417 | 0.148 |

IDF1 per camera at 0.65:

| C1 | C2 | C3 | C4 | C5 | C6 | C7 | Multi-camera |
|---|---|---|---|---|---|---|---|
| 0.268 | 0.244 | 0.259 | 0.230 | 0.333 | 0.269 | 0.454 | 0.163 |

### Ground-plane geometry

The WILDTRACK calibrations project each box's foot point to the ground plane. Median error vs GT is 0.09 m over 42,721 boxes (using `intrinsic_zero`).

```bash
# keep detections inside the 12x36 m annotated area (+0.5 m margin); writes outputs/tracks_area
.venv/bin/python -m reid.area_filter --config configs/wildtrack.yaml
# match with the geometry gate
.venv/bin/python -m reid.match --config configs/wildtrack.yaml --tracks-dir outputs/tracks_area \
  --reid-model osnet_x1_0_msmt17.pt --geo --threshold 0.80
```

Gate: for two tracks from different cameras that overlap in time, the median ground distance over shared frames decides. Below 1.0 m the pair gets +0.3 similarity (default `--geo-boost` 0.3, with `match_threshold` 0.75); above 2.5 m it is a cannot-link. Tune with `--geo-near`, `--geo-far` and `--geo-boost`.

### Ablation

Multi-camera IDF1 on WILDTRACK (313 GT persons):

| Setup | Best threshold | Global IDs | IDF1 |
|---|---|---|---|
| No cross-camera linking | - | - | 0.133 |
| OSNet x0_25 | 0.65 | 159 | 0.163 |
| OSNet x1_0 | 0.80 | 425 | 0.169 |
| + area filter (x1_0) | 0.75 | 303 | 0.215 |
| + area filter + geometry (x0_25) | 0.65 | 241 | 0.223 |
| + area filter + geometry (x1_0) | 0.80 | 436 | 0.261 |
| + BoostTrack tracker, geo boost 0.3 | 0.75 | 849 | 0.435 |

The threshold sweep and per-camera table above are for OSNet x0_25 without the area filter or geometry.

Limits:
- BoostTrack runs at about half the speed of ByteTrack (about 5 FPS per camera).
- Matching still under-merges: 849 global ids vs 313 persons.
- Detection recall dropped on C2 to C6 with BoostTrack, likely because `min_hits` needs several hits and WILDTRACK frames are 5 apart.
- Thresholds were tuned on the same GT they are scored on (no separate split).

Next steps: better detection recall (C1, C6, and C2-C6 after the tracker change), and fewer cross-camera fragments (849 global ids vs 313 persons).

## CHIRLA

CHIRLA is a real office with 7 cameras. The same 6-13 people per recording walk between rooms, leave and come back, so it tests re-identification better than WILDTRACK, where most people walk through once.

Put a recording's files in `data/chirla/videos/seq_XXX/` and `data/chirla/annotations/seq_XXX/` (`camera_N_<time>.avi` and `.json`), then:

```bash
.venv/bin/python scripts/prepare_chirla.py --recording seq_004   # every 3rd frame (10 FPS) as jpg
.venv/bin/python scripts/run_tracking.py --config configs/chirla.yaml --recording seq_004
.venv/bin/python scripts/run_matching.py --config configs/chirla.yaml --recording seq_004
```

Results go to `outputs/tracks/seq_004` and `outputs/global_tracks/seq_004`. Only the sampled frames are scored. `--geo` does not work here, because CHIRLA has no camera calibration.

Multi-camera IDF1. Both columns use the same tracks, only the linking differs:

| Recording | People | Baseline IDF1 | Baseline IDs | Crop-set linking IDF1 | Crop-set linking IDs | Recall | Precision |
|---|---|---|---|---|---|---|---|
| seq_002 (tuned on) | 9 | 0.586 | 30 | 0.749 | 12 | 0.815 | 0.938 |
| seq_004 (tuned on) | 8 | 0.592 | 94 | 0.876 | 21 | 0.896 | 0.946 |
| seq_000 (check) | 8 | 0.666 | 58 | 0.858 | 18 | 0.919 | 0.933 |
| seq_026 (check) | 10 | 0.574 | 112 | 0.693 | 26 | 0.814 | 0.945 |

The baseline is the WILDTRACK method and settings: `--linking mean --threshold 0.75`. No setting was tuned on the two check recordings.

Crop-set linking (`linking: sets` in the config, `src/reid/link.py`):

1. Keep up to 40 crops per track. Two tracks are as similar as their 5 best-matching crops, in both directions.
2. Cluster the long tracks (20 boxes or more) first, then give each short piece to the most similar cluster.
3. Two tracks of one camera that overlap for more than 20 frames, or more than 20% of the shorter one, are two people.

The threshold of 0.6 is low: clusters mostly stop growing because of rule 3. This fits a closed office, and needs a new check in places with many short visits.

To watch the result, `scripts/make_chirla_video.py` draws all 7 cameras in one video, with a panel of the ids seen so far. Give it several folders of global tracks to compare them:

```bash
.venv/bin/python scripts/make_chirla_video.py --recording seq_004 --start 841 --seconds 75 --still 1816 \
    --tracks-dir <old tracks folder> outputs/global_tracks/seq_004 --title "Old linking" "New linking"
```

IDF1 per camera with crop-set linking:

| Recording | C1 | C2 | C3 | C4 | C5 | C6 | C7 |
|---|---|---|---|---|---|---|---|
| seq_002 | 0.114 | 0.963 | 0.833 | 0.855 | - | - | - |
| seq_004 | 0.825 | 0.913 | 0.945 | 0.928 | 0.784 | 0.847 | 0.927 |
| seq_000 | 0.688 | 0.937 | 0.914 | 0.827 | 0.928 | 0.648 | 0.774 |
| seq_026 | 0.674 | 0.896 | 0.797 | 0.830 | 0.714 | 0.851 | 0.873 |

In seq_002 nobody walks past C5, C6 and C7. The low C1 score there is one person who sits still, half hidden by a door frame.

Tracking speed on seq_004 is 12.5-16.9 FPS per camera (GTX 1650, 1080x720 frames at imgsz 1280).

CHIRLA is by its authors under CC-BY 4.0 and is not part of this repo. Cite them if you use it:
Dominguez-Dager, Escalona, Gomez-Donoso, Cazorla, "CHIRLA: Comprehensive High-resolution Identification and Re-identification for Large-scale Analysis", 2025, https://arxiv.org/abs/2502.06681.
