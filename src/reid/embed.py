"""Appearance embeddings per track (OSNet via BoxMOT ReID)."""

from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

MIN_SIDE = 20  # px; smaller crops give noisy features


def read_mot(path: str | Path) -> np.ndarray:
    """Read a MOT txt file as a float array (N, 10). Empty file gives (0, 10)."""
    if not Path(path).read_text().strip():
        return np.empty((0, 10))
    return np.loadtxt(path, delimiter=",", ndmin=2)


def make_encoder(reid_model: str, device: str = "cuda:0"):
    """Build the BoxMOT ReID encoder. Weights live in weights/<reid_model>."""
    # FP32: GTX 16xx cards give NaN features in FP16.
    from boxmot.reid.core.runtime import ReID

    return ReID(weights=Path("weights") / reid_model, device=device, half=False)


def frame_image_path(cam_dir: str | Path, frame: int) -> Path:
    p = Path(cam_dir) / f"{frame:08d}.png"
    return p if p.exists() else p.with_suffix(".jpg")


def pick_even(n: int, k: int) -> np.ndarray:
    """Up to k indices spread evenly over range(n)."""
    if n <= k:
        return np.arange(n)
    return np.unique(np.linspace(0, n - 1, k).round().astype(int))


def embed_crops(cam_dir, mot_rows: np.ndarray, encoder, max_per_track: int) -> dict[int, np.ndarray]:
    """Appearance features (k, D) of up to max_per_track crops per track id, in time order.

    Picks up to max_per_track boxes spread over each track's life, clips them
    to the image and skips boxes under MIN_SIDE px. Each image is read once.
    """
    if len(mot_rows) == 0:
        return {}
    first = cv2.imread(str(frame_image_path(cam_dir, int(mot_rows[0, 0]))))
    img_h, img_w = first.shape[:2]

    x1 = np.clip(mot_rows[:, 2], 0, img_w)
    y1 = np.clip(mot_rows[:, 3], 0, img_h)
    x2 = np.clip(mot_rows[:, 2] + mot_rows[:, 4], 0, img_w)
    y2 = np.clip(mot_rows[:, 3] + mot_rows[:, 5], 0, img_h)
    ok = (x2 - x1 >= MIN_SIDE) & (y2 - y1 >= MIN_SIDE)
    boxes = np.stack([x1, y1, x2, y2], axis=1)

    # frame -> list of (tid, box)
    by_frame = defaultdict(list)
    for tid in np.unique(mot_rows[ok, 1]).astype(int):
        idx = np.flatnonzero(ok & (mot_rows[:, 1] == tid))
        idx = idx[np.argsort(mot_rows[idx, 0])]
        for i in idx[pick_even(len(idx), max_per_track)]:
            by_frame[int(mot_rows[i, 0])].append((tid, boxes[i]))

    feats = defaultdict(list)
    for frame, items in sorted(by_frame.items()):
        img = cv2.imread(str(frame_image_path(cam_dir, frame)))
        xyxy = np.array([b for _, b in items], dtype=np.float32)
        out = np.asarray(encoder(img, xyxy), dtype=np.float32)
        for (tid, _), f in zip(items, out):
            feats[tid].append(f)
    return {tid: np.stack(fs) for tid, fs in feats.items()}


def embed_tracks(cam_dir, mot_rows: np.ndarray, encoder, max_per_track: int = 10) -> dict[int, np.ndarray]:
    """Mean L2-normalized appearance feature per track id, see embed_crops."""
    emb = {}
    for tid, fs in embed_crops(cam_dir, mot_rows, encoder, max_per_track).items():
        m = np.mean(fs, axis=0)
        emb[tid] = (m / (np.linalg.norm(m) + 1e-12)).astype(np.float32)
    return emb


def save_embeddings(path: str | Path, emb: dict[int, np.ndarray]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ids = np.array(sorted(emb), dtype=np.int64)
    feats = np.stack([emb[i] for i in ids]).astype(np.float32) if len(ids) else np.empty((0, 512), np.float32)
    np.savez(path, ids=ids, feats=feats)


def load_embeddings(path: str | Path) -> dict[int, np.ndarray]:
    data = np.load(path)
    return {int(i): f for i, f in zip(data["ids"], data["feats"])}


def save_crops(path: str | Path, crops: dict[int, np.ndarray]) -> None:
    """Like save_embeddings, with one row per crop: the track id repeats."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tids = sorted(crops)
    ids = np.repeat(np.array(tids, dtype=np.int64), [len(crops[t]) for t in tids])
    feats = np.concatenate([crops[t] for t in tids]).astype(np.float32) if tids else np.empty((0, 512), np.float32)
    np.savez(path, ids=ids, feats=feats)


def load_crops(path: str | Path) -> dict[int, np.ndarray]:
    data = np.load(path)
    ids, feats = data["ids"], data["feats"]
    return {int(t): feats[ids == t] for t in np.unique(ids)}
