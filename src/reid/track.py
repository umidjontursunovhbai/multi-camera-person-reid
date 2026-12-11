"""Per-camera person detection (YOLO11) and tracking (BoostTrack or ByteTrack via BoxMOT)."""

import time
from pathlib import Path

import cv2
import numpy as np


def write_mot(rows, path: str | Path) -> None:
    """Write tracks as MOT txt: frame, id, x, y, w, h, conf, -1, -1, -1."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for frame, tid, x, y, w, h, conf in rows:
            f.write(f"{int(frame)},{int(tid)},{x:.2f},{y:.2f},{w:.2f},{h:.2f},{conf:.4f},-1,-1,-1\n")


def frame_paths(cam_dir: str | Path) -> list[Path]:
    return sorted(Path(cam_dir).glob("*.png")) + sorted(Path(cam_dir).glob("*.jpg"))


TRACKERS = ("boosttrack", "bytetrack")


def make_tracker(name: str = "boosttrack", det_thresh: float = 0.3,
                 reid_model: str = "osnet_x1_0_msmt17.pt", device=0):
    """Build a BoxMOT tracker.

    boosttrack uses appearance (OSNet ReID) to keep identities through
    occlusions; bytetrack is motion only. Cameras are static, so camera
    motion compensation is off. det_thresh applies to boosttrack only.
    """
    import boxmot

    if name == "bytetrack":
        return boxmot.ByteTrack()
    if name == "boosttrack":
        # FP32: GTX 16xx cards give NaN outputs in FP16.
        reid = boxmot.ReIDConfig(model=str(Path("weights") / reid_model), device=f"cuda:{device}",
                                 precision="fp32", allow_download=False)
        return boxmot.BoostTrack(boxmot.BoostTrackConfig(det_thresh=det_thresh, use_cmc=False), reid=reid)
    raise ValueError(f"unknown tracker {name!r}, expected one of {TRACKERS}")


def track_camera(cam_dir, detector, conf: float = 0.3, imgsz: int = 1280, device=0, on_frame=None,
                 tracker: str = "boosttrack", det_thresh: float = 0.3, reid_model: str = "osnet_x1_0_msmt17.pt"):
    """Detect and track people in one camera's frames.

    Returns (rows, fps). Frame index is the number in the file name.
    on_frame(frame_idx, image, tracks) is called for each frame if given.
    """
    # FP32: GTX 16xx cards give NaN boxes in FP16.
    tracker = make_tracker(tracker, det_thresh, reid_model, device)
    rows = []
    paths = frame_paths(cam_dir)
    start = time.perf_counter()
    for p in paths:
        img = cv2.imread(str(p))
        res = detector.predict(img, classes=[0], conf=conf, imgsz=imgsz, device=device, half=False, verbose=False)[0]
        b = res.boxes
        dets = np.concatenate(
            [b.xyxy.cpu().numpy(), b.conf.cpu().numpy()[:, None], b.cls.cpu().numpy()[:, None]], axis=1
        ) if len(b) else np.empty((0, 6))
        tracks = np.asarray(tracker.update(dets, img))
        idx = int(p.stem)
        for t in tracks:
            x1, y1, x2, y2, tid, c = t[:6]
            rows.append((idx, tid, x1, y1, x2 - x1, y2 - y1, c))
        if on_frame:
            on_frame(idx, img, tracks)
    fps = len(paths) / (time.perf_counter() - start)
    return rows, fps


def draw_tracks(img, tracks):
    for t in tracks:
        x1, y1, x2, y2, tid = map(int, t[:5])
        color = tuple(int(c) for c in np.random.default_rng(tid).integers(60, 255, 3))
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)
        cv2.putText(img, str(tid), (x1, max(y1 - 8, 20)), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
    return img
