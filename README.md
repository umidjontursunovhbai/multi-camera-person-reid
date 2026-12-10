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
