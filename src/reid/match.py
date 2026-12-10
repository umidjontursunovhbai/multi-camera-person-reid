"""Cross-camera track matching: cluster per-camera tracks into global identities."""

from __future__ import annotations

import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from reid.embed import load_embeddings, read_mot

Key = tuple[str, int]  # (camera, per-camera track id)


@dataclass
class Track:
    cam: str
    tid: int
    first: int  # first frame
    last: int  # last frame
    n: int  # number of rows (boxes)
    emb: np.ndarray | None  # L2-normalized embedding, None if no usable crop


def tracks_from_rows(cam: str, rows: np.ndarray, emb: dict[int, np.ndarray]) -> dict[Key, Track]:
    """Track info per (cam, tid) from MOT rows and per-track embeddings."""
    out: dict[Key, Track] = {}
    if len(rows) == 0:
        return out
    tids = rows[:, 1].astype(int)
    for tid in np.unique(tids):
        frames = rows[tids == tid, 0]
        out[(cam, int(tid))] = Track(cam, int(tid), int(frames.min()), int(frames.max()),
                                     len(frames), emb.get(int(tid)))
    return out


def load_tracks(tracks_dir: str | Path, emb_dir: str | Path, cams) -> dict[Key, Track]:
    tracks: dict[Key, Track] = {}
    for cam in cams:
        rows = read_mot(Path(tracks_dir) / f"{cam}.txt")
        tracks.update(tracks_from_rows(cam, rows, load_embeddings(Path(emb_dir) / f"{cam}.npz")))
    return tracks


def cluster_tracks(tracks: dict[Key, Track], threshold: float, min_len: int = 3) -> dict[Key, int]:
    """Greedy average-linkage clustering on cosine similarity.

    Merges the most similar pair of clusters while their average similarity is
    >= threshold. Two clusters never merge if they hold two tracks of the same
    camera whose frame ranges overlap. Tracks with fewer than min_len rows (or no
    embedding) keep their own id. Returns (cam, tid) -> global id in 0..K-1,
    numbered by each cluster's smallest key.
    """
    keys = sorted(tracks)
    elig = [k for k in keys if tracks[k].n >= min_len and tracks[k].emb is not None]
    m = len(elig)
    parent = {k: k for k in keys}  # cluster representative per key

    if m > 1:
        X = np.stack([tracks[k].emb for k in elig]).astype(np.float64)
        S = X @ X.T  # sum of pairwise similarities between clusters
        size = np.ones(m)
        cams = np.array([tracks[k].cam for k in elig])
        first = np.array([tracks[k].first for k in elig])
        last = np.array([tracks[k].last for k in elig])
        cannot = (cams[:, None] == cams[None, :]) & (first[:, None] <= last[None, :]) & (
            first[None, :] <= last[:, None])
        active = np.ones(m, dtype=bool)
        members = [[i] for i in range(m)]

        A = S / np.outer(size, size)
        A[cannot] = -np.inf
        np.fill_diagonal(A, -np.inf)
        while True:
            flat = int(np.argmax(A))
            i, j = divmod(flat, m)
            if not A[i, j] >= threshold:
                break
            if j < i:
                i, j = j, i
            # merge j into i
            S[i] += S[j]
            S[:, i] = S[i]
            size[i] += size[j]
            cannot[i] |= cannot[j]
            cannot[:, i] = cannot[i]
            members[i] += members[j]
            members[j] = []
            active[j] = False
            row = S[i] / (size[i] * size)
            row[cannot[i] | ~active] = -np.inf
            row[i] = -np.inf
            A[i] = row
            A[:, i] = row
            A[j] = -np.inf
            A[:, j] = -np.inf
        for i in np.flatnonzero(active):
            rep = min(elig[t] for t in members[i])
            for t in members[i]:
                parent[elig[t]] = rep

    reps = sorted(set(parent.values()))
    gid = {r: g for g, r in enumerate(reps)}
    return {k: gid[parent[k]] for k in keys}


def write_global_tracks(tracks_dir: str | Path, mapping: dict[Key, int], out_dir: str | Path,
                        cams=None) -> None:
    """Rewrite tracks_dir/<cam>.txt to out_dir/<cam>.txt with global ids."""
    from reid.track import write_mot

    tracks_dir = Path(tracks_dir)
    if cams is None:
        cams = sorted(p.stem for p in tracks_dir.glob("*.txt"))
    for cam in cams:
        rows = read_mot(tracks_dir / f"{cam}.txt")
        out = [(r[0], mapping[(cam, int(r[1]))], r[2], r[3], r[4], r[5], r[6]) for r in rows]
        write_mot(out, Path(out_dir) / f"{cam}.txt")


def ensure_embeddings(cfg, tracks_dir: Path, emb_dir: Path, device: str) -> None:
    """Compute outputs/embeddings/<cam>.npz for cameras that miss it."""
    from reid.embed import embed_tracks, make_encoder, save_embeddings

    encoder = None
    for cam, cam_dir in cfg.cameras.items():
        path = emb_dir / f"{cam}.npz"
        if path.exists():
            continue
        if encoder is None:
            encoder = make_encoder(cfg.reid_model, device)
        t0 = time.time()
        emb = embed_tracks(cam_dir, read_mot(tracks_dir / f"{cam}.txt"), encoder)
        save_embeddings(path, emb)
        print(f"{cam}: {len(emb)} track embeddings in {time.time() - t0:.1f}s")


def _evaluate(gt, tracks_dir: Path, mapping, cams, out_dir: Path):
    from reid.evaluate import evaluate, load_hyp

    write_global_tracks(tracks_dir, mapping, out_dir, cams)
    hyps = {c: load_hyp(out_dir / f"{c}.txt") for c in cams}
    return evaluate(gt, hyps)


def main() -> None:
    import argparse

    import yaml

    from reid.config import load_config
    from reid.evaluate import CAMS, load_gt

    p = argparse.ArgumentParser(description="Cluster per-camera tracks into global ids")
    p.add_argument("--config", default="configs/wildtrack.yaml")
    p.add_argument("--threshold", type=float, help="cosine similarity to merge (default: config)")
    p.add_argument("--sweep", help="comma-separated thresholds; prints multi-camera IDF1 per value")
    p.add_argument("--min-len", type=int, default=3)
    p.add_argument("--tracks-dir", default="outputs/tracks")
    p.add_argument("--emb-dir", default="outputs/embeddings")
    p.add_argument("--out-dir", default="outputs/global_tracks")
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()

    cfg = load_config(args.config)
    ann_dir = yaml.safe_load(Path(args.config).read_text()).get(
        "annotations", "data/wildtrack/Wildtrack_dataset/annotations_positions")
    tracks_dir, emb_dir = Path(args.tracks_dir), Path(args.emb_dir)
    cams = [c for c in CAMS if c in cfg.cameras]

    ensure_embeddings(cfg, tracks_dir, emb_dir, args.device)
    tracks = load_tracks(tracks_dir, emb_dir, cams)
    gt = load_gt(ann_dir, tuple(cams))
    n_gt = len({int(i) for cam in gt.values() for ids, _ in cam.values() for i in ids})
    print(f"{len(tracks)} tracks, {n_gt} GT persons")

    if args.sweep:
        print(f"{'threshold':>9} {'global_ids':>10} {'idf1':>7} {'secs':>6}")
        with tempfile.TemporaryDirectory() as tmp:
            for th in [float(x) for x in args.sweep.split(",")]:
                t0 = time.time()
                mapping = cluster_tracks(tracks, th, args.min_len)
                secs = time.time() - t0
                df = _evaluate(gt, tracks_dir, mapping, cams, Path(tmp))
                k = len(set(mapping.values()))
                print(f"{th:>9.3f} {k:>10d} {df.loc['multi-camera', 'idf1']:>7.4f} {secs:>6.2f}")
        return

    th = cfg.match_threshold if args.threshold is None else args.threshold
    t0 = time.time()
    mapping = cluster_tracks(tracks, th, args.min_len)
    print(f"threshold {th}: {len(set(mapping.values()))} global ids, clustering {time.time() - t0:.2f}s")
    df = _evaluate(gt, tracks_dir, mapping, cams, Path(args.out_dir))
    print(df.round(4).to_string())


if __name__ == "__main__":
    main()
