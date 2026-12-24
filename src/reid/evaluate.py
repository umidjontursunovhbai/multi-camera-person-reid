"""MOT identity metrics (IDF1 etc.) for WILDTRACK and CHIRLA, per camera and across cameras."""

from __future__ import annotations

import json
from pathlib import Path

import motmetrics as mm
import numpy as np
import pandas as pd

from reid.config import Config, load_config
from reid.embed import read_mot

CAMS = ("C1", "C2", "C3", "C4", "C5", "C6", "C7")
IMG_W, IMG_H = 1920, 1080
METRICS = ["idf1", "idp", "idr", "recall", "precision", "num_switches"]

# A frame's detections: (ids, xyxy boxes)
Frame = tuple[np.ndarray, np.ndarray]


def _empty() -> Frame:
    return np.zeros(0, dtype=np.int64), np.zeros((0, 4), dtype=np.float64)


def load_gt(ann_dir: str | Path, cams: tuple[str, ...] = CAMS) -> dict[str, dict[int, Frame]]:
    """Read WILDTRACK annotations_positions/*.json into per-camera, per-frame boxes."""
    gt: dict[str, dict[int, Frame]] = {c: {} for c in cams}
    for path in sorted(Path(ann_dir).glob("*.json")):
        frame = int(path.stem)
        per_cam: dict[int, tuple[list, list]] = {i: ([], []) for i in range(len(cams))}
        for person in json.loads(path.read_text()):
            pid = int(person["personID"])
            for v in person["views"]:
                vi = int(v["viewNum"])
                if vi not in per_cam:
                    continue
                box = [v["xmin"], v["ymin"], v["xmax"], v["ymax"]]
                if all(c == -1 for c in box):
                    continue  # person not visible in this view
                x1, x2 = np.clip([box[0], box[2]], 0, IMG_W)
                y1, y2 = np.clip([box[1], box[3]], 0, IMG_H)
                if x2 <= x1 or y2 <= y1:
                    continue
                per_cam[vi][0].append(pid)
                per_cam[vi][1].append([x1, y1, x2, y2])
        for vi, cam in enumerate(cams):
            ids, boxes = per_cam[vi]
            gt[cam][frame] = (
                np.asarray(ids, dtype=np.int64),
                np.asarray(boxes, dtype=np.float64).reshape(-1, 4),
            )
    return gt


def chirla_camera_file(folder: str | Path, cam: str, suffix: str) -> Path:
    """The one CHIRLA file of a camera: C1 -> <folder>/camera_1_<time><suffix>."""
    found = sorted(Path(folder).glob(f"camera_{cam.removeprefix('C')}_*{suffix}"))
    if len(found) != 1:
        raise FileNotFoundError(f"expected one camera_{cam.removeprefix('C')}_*{suffix} in {folder}, found {len(found)}")
    return found[0]


def is_sampled(frame: int, step: int) -> bool:
    """True for the 1-based frames we use: 1, 1 + step, 1 + 2 * step, ..."""
    return (frame - 1) % step == 0


def load_chirla_gt(ann_dir: str | Path, cams: tuple[str, ...] = CAMS, step: int = 3) -> dict[str, dict[int, Frame]]:
    """Read one CHIRLA recording (camera_N_<time>.json) into per-camera boxes of the sampled frames.

    Each file maps a 1-based frame number to a list of {"id", "BboxP": [x1, y1, x2, y2]}.
    Frames without people are kept, so false boxes on them count.
    """
    gt: dict[str, dict[int, Frame]] = {}
    for cam in cams:
        labels = json.loads(chirla_camera_file(ann_dir, cam, ".json").read_text())
        gt[cam] = {
            int(f): (
                np.asarray([p["id"] for p in people], dtype=np.int64),
                np.asarray([p["BboxP"] for p in people], dtype=np.float64).reshape(-1, 4),
            )
            for f, people in labels.items() if is_sampled(int(f), step)
        }
    return gt


def load_config_gt(cfg: Config, cams: tuple[str, ...] = CAMS) -> dict[str, dict[int, Frame]]:
    """Ground truth for the dataset named in the config."""
    if cfg.dataset == "chirla":
        return load_chirla_gt(cfg.annotations, cams, cfg.frame_step)
    return load_gt(cfg.annotations, cams)


def load_hyp(path: str | Path) -> dict[int, Frame]:
    """Read a MOT txt file (frame,id,x,y,w,h,...) into per-frame (ids, xyxy)."""
    data = read_mot(path)
    out: dict[int, Frame] = {}
    frames = data[:, 0].astype(np.int64)
    for f in np.unique(frames):
        rows = data[frames == f]
        xyxy = rows[:, 2:6].copy()
        xyxy[:, 2:] += xyxy[:, :2]
        out[int(f)] = (rows[:, 1].astype(np.int64), xyxy)
    return out


def iou_dist(a: np.ndarray, b: np.ndarray, max_dist: float = 0.5) -> np.ndarray:
    """1 - IoU between xyxy boxes, NaN where 1 - IoU > max_dist (no match allowed)."""
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        iou = np.where(union > 0, inter / union, 0.0)
    dist = 1.0 - iou
    dist[dist > max_dist] = np.nan
    return dist


def per_camera_hyp_ids_to_global(hyps: dict[str, dict[int, Frame]]) -> dict[str, dict[int, Frame]]:
    """Make per-camera track ids unique across cameras (no cross-camera linking)."""
    out: dict[str, dict[int, Frame]] = {}
    for ci, cam in enumerate(sorted(hyps)):
        off = ci * 100000
        out[cam] = {f: (ids + off, boxes) for f, (ids, boxes) in hyps[cam].items()}
    return out


def _update(acc: mm.MOTAccumulator, g: Frame, h: Frame, frameid: int) -> None:
    acc.update(g[0], h[0], iou_dist(g[1], h[1]), frameid=frameid)


def evaluate(
    gt: dict[str, dict[int, Frame]], hyps: dict[str, dict[int, Frame]]
) -> pd.DataFrame:
    """IDF1 and friends per camera, plus one 'multi-camera' row over all cameras.

    Only frames with GT are scored. The multi-camera row needs hyp ids that are
    global across cameras.
    """
    accs, names = [], []
    # Each camera gets its own block of frame numbers in the multi-camera row.
    stride = 1 + max((f for frames in gt.values() for f in frames), default=0)
    multi = mm.MOTAccumulator(auto_id=False)
    for ci, cam in enumerate(sorted(gt)):
        acc = mm.MOTAccumulator(auto_id=False)
        cam_hyp = hyps.get(cam, {})
        for frame in sorted(gt[cam]):
            g = gt[cam][frame]
            h = cam_hyp.get(frame, _empty())
            _update(acc, g, h, frame)
            _update(multi, g, h, frame + ci * stride)
        accs.append(acc)
        names.append(cam)
    accs.append(multi)
    names.append("multi-camera")
    mh = mm.metrics.create()
    return mh.compute_many(accs, metrics=METRICS, names=names)


def main() -> None:
    import argparse

    p = argparse.ArgumentParser(description="Evaluate MOT tracks against the dataset's GT")
    p.add_argument("--config", default="configs/wildtrack.yaml")
    p.add_argument("--recording", help="CHIRLA recording, e.g. seq_004 (default: config)")
    p.add_argument("--ann-dir", help="labels folder (default: config)")
    p.add_argument("--tracks-dir", help="default: outputs/tracks, plus /<recording> for CHIRLA")
    p.add_argument("--per-camera-ids", action="store_true",
                   help="offset ids per camera (no-linking baseline)")
    args = p.parse_args()
    cfg = load_config(args.config, args.recording)
    if args.ann_dir:
        cfg.annotations = Path(args.ann_dir)
    gt = load_config_gt(cfg)
    tracks_dir = Path(args.tracks_dir) if args.tracks_dir else cfg.output_dir("tracks")
    hyps = {c: load_hyp(tracks_dir / f"{c}.txt") for c in CAMS}
    if args.per_camera_ids:
        hyps = per_camera_hyp_ids_to_global(hyps)
    print(evaluate(gt, hyps).round(4).to_string())


if __name__ == "__main__":
    main()
