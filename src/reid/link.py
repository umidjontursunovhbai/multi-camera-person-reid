"""Link tracks by comparing sets of crops, in two passes: long tracks first, then short pieces.

Used when the config says `linking: sets`. It only looks at the tracks and their crops, never at labels.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from reid.match import Key, average_linkage, number_clusters

# Box and frame limits were chosen at 10 FPS (CHIRLA frame_step 3).
TOP_CROPS = 5  # crops of each track that must agree with the other track
MIN_LONG = 20  # boxes; shorter tracks wait for the second pass
MAX_SHARED = 20  # frames; one person may have two boxes this long when the tracker overlaps two tracks
MAX_SHARED_PART = 0.2  # and never for more than this part of the shorter track


@dataclass
class CropTrack:
    cam: str
    frames: np.ndarray  # frame number of every box
    crops: np.ndarray  # (k, D) L2-normalized crop features, k can be 0


def crop_tracks(cam: str, rows: np.ndarray, crops: dict[int, np.ndarray]) -> dict[Key, CropTrack]:
    """One CropTrack per (cam, tid) from MOT rows and per-track crop features."""
    out: dict[Key, CropTrack] = {}
    for tid in np.unique(rows[:, 1]).astype(int):
        f = crops.get(int(tid), np.zeros((0, 1), np.float32))
        f = f / (np.linalg.norm(f, axis=1, keepdims=True) + 1e-12)
        out[(cam, int(tid))] = CropTrack(cam, rows[rows[:, 1] == tid, 0].astype(np.int64), f)
    return out


def set_similarity(crops: list[np.ndarray], top: int = TOP_CROPS) -> np.ndarray:
    """Similarity of every pair of non-empty crop sets.

    Each crop looks for its best match in the other set. The mean over the `top`
    best-matching crops, averaged over both directions, is the similarity. So two
    tracks match when they share some views, even if most crops differ.
    """
    n = len(crops)
    if n == 0:
        return np.zeros((0, 0))
    everything = np.concatenate(crops)
    starts = np.cumsum([0] + [len(c) for c in crops[:-1]])
    one_way = np.zeros((n, n))
    for i, c in enumerate(crops):
        best = np.maximum.reduceat(c @ everything.T, starts, axis=1)  # (crops of i, tracks)
        one_way[i] = np.sort(best, axis=0)[-top:].mean(axis=0)
    return (one_way + one_way.T) / 2


def shared_frames(tracks: list[CropTrack]) -> np.ndarray:
    """Number of frames in which both tracks of a pair have a box in the same camera, else 0."""
    n = len(tracks)
    shared = np.zeros((n, n), dtype=np.int64)
    for i in range(n):
        for j in range(i + 1, n):
            a, b = tracks[i], tracks[j]
            if a.cam == b.cam and a.frames.min() <= b.frames.max() and b.frames.min() <= a.frames.max():
                shared[i, j] = shared[j, i] = len(np.intersect1d(a.frames, b.frames))
    return shared


def link_tracks(tracks: dict[Key, CropTrack], threshold: float, min_long: int = MIN_LONG,
                max_shared: int = MAX_SHARED) -> dict[Key, int]:
    """Global id per track.

    Pass 1 clusters tracks with at least `min_long` boxes (average linkage).
    Pass 2 gives each shorter track, longest first, to the most similar cluster.
    Two tracks of one camera that share more than `max_shared` frames, or more than
    MAX_SHARED_PART of the shorter track, are two people.
    Pairs or clusters below `threshold` stay apart. Tracks without crops keep their own id.
    """
    keys = sorted(tracks)
    usable = [k for k in keys if len(tracks[k].crops)]
    rep = {k: k for k in keys}
    if usable:
        items = [tracks[k] for k in usable]
        length = np.array([len(t.frames) for t in items])
        sim = set_similarity([t.crops for t in items])
        shared = shared_frames(items)
        shorter = np.minimum(length[:, None], length[None, :])
        cannot = (shared > max_shared) | (shared > MAX_SHARED_PART * shorter)
        long = np.flatnonzero(length >= min_long)
        clusters = [long[c].tolist() for c in
                    average_linkage(sim[np.ix_(long, long)], cannot[np.ix_(long, long)], threshold)]
        short = np.flatnonzero(length < min_long)
        for i in short[np.argsort(-length[short], kind="stable")]:
            scores = [-np.inf if cannot[i, c].any() else np.average(sim[i, c], weights=length[c]) for c in clusters]
            best = int(np.argmax(scores)) if scores else -1
            if best >= 0 and scores[best] >= threshold:
                clusters[best].append(int(i))
            else:
                clusters.append([int(i)])
        for c in clusters:
            first = min(usable[i] for i in c)
            for i in c:
                rep[usable[i]] = first
    return number_clusters(rep)
