"""Cross-camera track matching: cluster per-camera tracks into global identities."""

from __future__ import annotations

import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from reid.embed import load_embeddings, read_mot

if TYPE_CHECKING:
    from reid.geometry import Camera

Key = tuple[str, int]  # (camera, per-camera track id)


@dataclass
class Track:
    cam: str
    tid: int
    first: int  # first frame
    last: int  # last frame
    n: int  # number of rows (boxes)
    emb: np.ndarray | None  # L2-normalized embedding, None if no usable crop
    ground: dict[int, np.ndarray] | None = None  # frame -> foot point (x, y) in meters


@dataclass
class GeoGate:
    """Ground-plane rule for cross-camera pairs that share frames.

    Median foot-point distance over shared frames: below `near` adds `boost` to
    the pair's similarity, above `far` forbids the pair. Pairs with fewer than
    `min_shared` shared frames keep plain appearance similarity.
    """

    near: float = 1.0
    far: float = 2.5
    boost: float = 0.3
    min_shared: int = 3


def tracks_from_rows(cam: str, rows: np.ndarray, emb: dict[int, np.ndarray],
                     camera: Camera | None = None) -> dict[Key, Track]:
    """Track info per (cam, tid) from MOT rows and per-track embeddings.

    With a camera, each track also gets its per-frame ground foot points.
    """
    out: dict[Key, Track] = {}
    if len(rows) == 0:
        return out
    ground_xy = None
    if camera is not None:
        from reid.geometry import foot_to_ground

        x, y, w, h = rows[:, 2], rows[:, 3], rows[:, 4], rows[:, 5]
        ground_xy = foot_to_ground(camera, np.column_stack([x, y, x + w, y + h]))
    tids = rows[:, 1].astype(int)
    for tid in np.unique(tids):
        sel = tids == tid
        frames = rows[sel, 0]
        ground = None
        if ground_xy is not None:
            ground = {int(f): xy for f, xy in zip(frames, ground_xy[sel])}
        out[(cam, int(tid))] = Track(cam, int(tid), int(frames.min()), int(frames.max()),
                                     len(frames), emb.get(int(tid)), ground)
    return out


def load_tracks(tracks_dir: str | Path, emb_dir: str | Path, cams,
                calibrations: dict[str, Camera] | None = None) -> dict[Key, Track]:
    tracks: dict[Key, Track] = {}
    for cam in cams:
        rows = read_mot(Path(tracks_dir) / f"{cam}.txt")
        camera = calibrations[cam] if calibrations is not None else None
        tracks.update(tracks_from_rows(cam, rows, load_embeddings(Path(emb_dir) / f"{cam}.npz"),
                                       camera))
    return tracks


def ground_distance(a: Track, b: Track, min_shared: int = 3) -> float | None:
    """Median ground distance (m) over frames both tracks cover; None if fewer than min_shared."""
    if a.ground is None or b.ground is None:
        return None
    shared = a.ground.keys() & b.ground.keys()
    if len(shared) < min_shared:
        return None
    pa = np.array([a.ground[f] for f in shared])
    pb = np.array([b.ground[f] for f in shared])
    return float(np.median(np.linalg.norm(pa - pb, axis=1)))


def _geo_adjust(trks: list[Track], geo: GeoGate) -> tuple[np.ndarray, np.ndarray]:
    """Pairwise similarity boost and cannot-link mask from the ground-plane gate."""
    m = len(trks)
    boost = np.zeros((m, m))
    far = np.zeros((m, m), dtype=bool)
    for i in range(m):
        for j in range(i + 1, m):
            a, b = trks[i], trks[j]
            if a.cam == b.cam or a.first > b.last or b.first > a.last:
                continue
            d = ground_distance(a, b, geo.min_shared)
            if d is None:
                continue
            if d < geo.near:
                boost[i, j] = boost[j, i] = geo.boost
            elif d > geo.far:
                far[i, j] = far[j, i] = True
    return boost, far


def average_linkage(similarity: np.ndarray, cannot: np.ndarray, threshold: float) -> list[list[int]]:
    """Merge the most similar pair of clusters while their average similarity is >= threshold.

    `cannot` marks pairs that must never share a cluster. Returns the members of each cluster.
    """
    m = len(similarity)
    if m == 0:
        return []
    S = similarity.copy()  # sum of pairwise similarities between clusters
    cannot = cannot.copy()
    size = np.ones(m)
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
    return [members[i] for i in np.flatnonzero(active)]


def number_clusters(rep: dict[Key, Key]) -> dict[Key, int]:
    """Turn a representative key per track into ids 0..K-1, numbered by representative."""
    gid = {r: g for g, r in enumerate(sorted(set(rep.values())))}
    return {k: gid[r] for k, r in rep.items()}


def cluster_tracks(tracks: dict[Key, Track], threshold: float, min_len: int = 3,
                   geo: GeoGate | None = None) -> dict[Key, int]:
    """Greedy average-linkage clustering on cosine similarity.

    Merges the most similar pair of clusters while their average similarity is
    >= threshold. Two clusters never merge if they hold two tracks of the same
    camera whose frame ranges overlap. Tracks with fewer than min_len rows (or no
    embedding) keep their own id. With `geo`, cross-camera pairs that share
    frames get a similarity boost when their ground paths are close and a
    cannot-link when they are far apart (see GeoGate). Returns (cam, tid) ->
    global id in 0..K-1, numbered by each cluster's smallest key.
    """
    keys = sorted(tracks)
    elig = [k for k in keys if tracks[k].n >= min_len and tracks[k].emb is not None]
    m = len(elig)
    parent = {k: k for k in keys}  # cluster representative per key

    if m > 1:
        X = np.stack([tracks[k].emb for k in elig]).astype(np.float64)
        S = X @ X.T
        cams = np.array([tracks[k].cam for k in elig])
        first = np.array([tracks[k].first for k in elig])
        last = np.array([tracks[k].last for k in elig])
        cannot = (cams[:, None] == cams[None, :]) & (first[:, None] <= last[None, :]) & (
            first[None, :] <= last[:, None])
        if geo is not None:
            boost, far = _geo_adjust([tracks[k] for k in elig], geo)
            S += boost
            cannot |= far
        for members in average_linkage(S, cannot, threshold):
            rep = min(elig[t] for t in members)
            for t in members:
                parent[elig[t]] = rep

    return number_clusters(parent)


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


def embeddings_dir(root: str | Path, tracks_dir: Path, reid_model: str, recording: str | None = None,
                   crops: int | None = None) -> Path:
    """<root>/<tracks dir name>/<model stem>; with recordings, <tracks parent>/<tracks dir name> as the middle part.

    The last folder is then only the recording name, which all tracker variants share.
    With `crops` (features kept per crop) the model stem gets a -crops<n> ending.
    """
    name = Path(tracks_dir.parent.name) / tracks_dir.name if recording else Path(tracks_dir.name)
    return Path(root) / name / (Path(reid_model).stem + (f"-crops{crops}" if crops else ""))


def ensure_embeddings(cfg, tracks_dir: Path, emb_dir: Path, device: str,
                      reid_model: str | None = None, crops: int | None = None) -> None:
    """Compute <emb_dir>/<cam>.npz for cameras that miss it. With `crops`, keep that many crops per track."""
    from reid.embed import embed_crops, embed_tracks, make_encoder, save_crops, save_embeddings

    encoder = None
    for cam, cam_dir in cfg.cameras.items():
        path = emb_dir / f"{cam}.npz"
        if path.exists():
            continue
        if encoder is None:
            encoder = make_encoder(reid_model or cfg.reid_model, device)
        t0 = time.time()
        rows = read_mot(tracks_dir / f"{cam}.txt")
        if crops:
            emb = embed_crops(cam_dir, rows, encoder, crops)
            save_crops(path, emb)
        else:
            emb = embed_tracks(cam_dir, rows, encoder)
            save_embeddings(path, emb)
        print(f"{cam}: {len(emb)} track embeddings in {time.time() - t0:.1f}s", flush=True)


def _evaluate(gt, tracks_dir: Path, mapping, cams, out_dir: Path):
    from reid.evaluate import evaluate, load_hyp

    write_global_tracks(tracks_dir, mapping, out_dir, cams)
    hyps = {c: load_hyp(out_dir / f"{c}.txt") for c in cams}
    return evaluate(gt, hyps)


def main() -> None:
    import argparse

    import yaml

    from reid.config import load_config
    from reid.evaluate import CAMS, load_config_gt

    p = argparse.ArgumentParser(description="Cluster per-camera tracks into global ids")
    p.add_argument("--config", default="configs/wildtrack.yaml")
    p.add_argument("--recording", help="CHIRLA recording, e.g. seq_004 (default: config)")
    p.add_argument("--threshold", type=float, help="cosine similarity to merge (default: config)")
    p.add_argument("--sweep", help="comma-separated thresholds; prints multi-camera IDF1 per value")
    p.add_argument("--linking", choices=["mean", "sets"], help="how tracks are compared (default: config); the threshold stays the config's")
    p.add_argument("--min-len", type=int, default=3, help="shorter tracks keep their own id (linking mean only)")
    p.add_argument("--tracks-dir", help="default: outputs/tracks, plus /<recording> for CHIRLA")
    p.add_argument("--emb-dir", default="outputs/embeddings",
                   help="embeddings root; files go to <emb-dir>/<tracks dir name>/<model stem>/<cam>.npz, "
                        "for CHIRLA <emb-dir>/<tracks parent>/<recording>/<model stem>/<cam>.npz")
    p.add_argument("--reid-model", help="ReID weights file in weights/ (default: config)")
    p.add_argument("--out-dir", help="default: outputs/global_tracks, plus /<recording> for CHIRLA")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--geo", action="store_true", help="use the ground-plane gate for cross-camera pairs")
    p.add_argument("--geo-near", type=float, default=1.0, help="median distance (m) below which to boost")
    p.add_argument("--geo-far", type=float, default=2.5, help="median distance (m) above which to cannot-link")
    p.add_argument("--geo-boost", type=float, default=0.3, help="similarity added to near pairs")
    args = p.parse_args()

    cfg = load_config(args.config, args.recording)
    reid_model = args.reid_model or cfg.reid_model
    tracks_dir = Path(args.tracks_dir) if args.tracks_dir else cfg.output_dir("tracks")
    out_dir = Path(args.out_dir) if args.out_dir else cfg.output_dir("global_tracks")
    raw = yaml.safe_load(Path(args.config).read_text())
    if args.geo and "calibrations" not in raw:
        p.error(f"--geo needs camera calibrations, and {args.config} has none")
    crops = cfg.crops_per_track if (args.linking or cfg.linking) == "sets" else None
    if args.geo and crops:
        p.error("--geo works only with --linking mean")
    emb_dir = embeddings_dir(args.emb_dir, tracks_dir, reid_model, cfg.recording, crops)
    cams = [c for c in CAMS if c in cfg.cameras]

    t0 = time.time()
    ensure_embeddings(cfg, tracks_dir, emb_dir, args.device, reid_model, crops)
    print(f"{reid_model}: embeddings ready in {time.time() - t0:.1f}s")
    geo = None
    calibrations = None
    if args.geo:
        from reid.geometry import load_calibrations

        geo = GeoGate(args.geo_near, args.geo_far, args.geo_boost)
        calibrations = load_calibrations(raw["calibrations"])
        print(f"geometry gate: near {geo.near} m, far {geo.far} m, boost {geo.boost}")
    if crops:
        from reid.embed import load_crops
        from reid.link import crop_tracks, link_tracks

        tracks = {}
        for cam in cams:
            tracks.update(crop_tracks(cam, read_mot(tracks_dir / f"{cam}.txt"), load_crops(emb_dir / f"{cam}.npz")))
    else:
        tracks = load_tracks(tracks_dir, emb_dir, cams, calibrations)

    def cluster(th: float) -> dict[Key, int]:
        return link_tracks(tracks, th) if crops else cluster_tracks(tracks, th, args.min_len, geo)

    gt = load_config_gt(cfg, tuple(cams))
    n_gt = len({int(i) for cam in gt.values() for ids, _ in cam.values() for i in ids})
    print(f"{len(tracks)} tracks, {n_gt} GT persons")

    if args.sweep:
        print(f"{'threshold':>9} {'global_ids':>10} {'idf1':>7} {'secs':>6}")
        with tempfile.TemporaryDirectory() as tmp:
            for th in [float(x) for x in args.sweep.split(",")]:
                t0 = time.time()
                mapping = cluster(th)
                secs = time.time() - t0
                df = _evaluate(gt, tracks_dir, mapping, cams, Path(tmp))
                k = len(set(mapping.values()))
                print(f"{th:>9.3f} {k:>10d} {df.loc['multi-camera', 'idf1']:>7.4f} {secs:>6.2f}")
        return

    th = cfg.match_threshold if args.threshold is None else args.threshold
    t0 = time.time()
    mapping = cluster(th)
    print(f"threshold {th}: {len(set(mapping.values()))} global ids, clustering {time.time() - t0:.2f}s")
    df = _evaluate(gt, tracks_dir, mapping, cams, out_dir)
    print(df.round(4).to_string())


if __name__ == "__main__":
    main()
