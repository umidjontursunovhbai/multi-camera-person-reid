# Multi-Camera Person Re-ID

Track people across several cameras and give each person one global ID.

Pipeline:

1. Detect people in each camera (YOLO11).
2. Track them inside each camera (ByteTrack / BoT-SORT).
3. Extract appearance embeddings (OSNet).
4. Match tracks across cameras to assign global IDs.

Evaluated on the WILDTRACK dataset with IDF1.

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

YOLO11s (person class only) detects people, and ByteTrack (BoxMOT) links them into tracks inside each camera.

```bash
.venv/bin/python scripts/run_tracking.py --config configs/wildtrack.yaml
```

Tracks go to `outputs/tracks/<cam>.txt` in MOT format: `frame, id, x, y, w, h, conf, -1, -1, -1`.
The frame number is the WILDTRACK file number (0, 5, 10, ...).

Speed on a GTX 1650 (FP32, 1920x1080 at imgsz 1280, 401 frames per camera):

| Camera | FPS | Track IDs |
|---|---|---|
| C1 | 9.9 | 146 |
| C2 | 11.5 | 195 |
| C3 | 10.6 | 187 |
| C4 | 10.9 | 136 |
| C5 | 10.9 | 171 |
| C6 | 11.2 | 125 |
| C7 | 11.1 | 135 |

Track IDs are per camera and still fragment a lot, because WILDTRACK frames are 5 apart. Cross-camera matching comes next.

| C1 | C4 | C7 |
|---|---|---|
| ![C1](assets/tracks_C1.jpg) | ![C4](assets/tracks_C4.jpg) | ![C7](assets/tracks_C7.jpg) |
