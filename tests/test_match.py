from pathlib import Path

import numpy as np

from reid.embed import read_mot
from reid.match import (GeoGate, Track, cluster_tracks, ground_distance, tracks_from_rows,
                        write_global_tracks)


def unit(*v):
    x = np.zeros(8, np.float32)
    x[: len(v)] = v
    return x / np.linalg.norm(x)


def T(cam, tid, first, last, emb, n=10):
    return Track(cam, tid, first, last, n, emb)


def as_dict(*ts):
    return {(t.cam, t.tid): t for t in ts}


def test_same_person_two_cameras_one_id():
    m = cluster_tracks(as_dict(T("C1", 0, 0, 100, unit(1, 0.1)), T("C2", 0, 0, 100, unit(1, 0))), 0.6)
    assert m[("C1", 0)] == m[("C2", 0)]
    assert sorted(set(m.values())) == [0]


def test_different_people_stay_apart():
    m = cluster_tracks(as_dict(T("C1", 0, 0, 100, unit(1)), T("C2", 0, 0, 100, unit(0, 1))), 0.6)
    assert m[("C1", 0)] != m[("C2", 0)]
    assert sorted(set(m.values())) == [0, 1]


def test_same_camera_overlap_cannot_link():
    e = unit(1)
    m = cluster_tracks(as_dict(T("C1", 0, 0, 50, e), T("C1", 1, 40, 90, e)), 0.6)
    assert m[("C1", 0)] != m[("C1", 1)]


def test_cannot_link_carries_through_merges():
    # C2/0 matches both C1 tracks, but those overlap in time: only one may join it.
    e = unit(1)
    m = cluster_tracks(as_dict(T("C1", 0, 0, 50, e), T("C1", 1, 40, 90, e), T("C2", 0, 0, 90, e)), 0.6)
    assert m[("C1", 0)] != m[("C1", 1)]
    assert m[("C2", 0)] in (m[("C1", 0)], m[("C1", 1)])


def test_same_camera_fragments_merge():
    m = cluster_tracks(as_dict(T("C1", 0, 0, 50, unit(1, 0.1)), T("C1", 1, 55, 90, unit(1, 0))), 0.6)
    assert m[("C1", 0)] == m[("C1", 1)]


def test_short_track_stays_alone():
    e = unit(1)
    m = cluster_tracks(as_dict(T("C1", 0, 0, 100, e), T("C2", 0, 0, 10, e, n=2)), 0.6, min_len=3)
    assert m[("C1", 0)] != m[("C2", 0)]


def test_missing_embedding_stays_alone():
    m = cluster_tracks(as_dict(T("C1", 0, 0, 100, unit(1)), T("C2", 0, 0, 100, None)), 0.6)
    assert m[("C1", 0)] != m[("C2", 0)]


def test_ids_deterministic_and_dense():
    ts = as_dict(*[T(f"C{c}", t, 0, 100, unit(t + 1, c)) for c in (1, 2) for t in range(3)])
    a = cluster_tracks(ts, 0.9)
    b = cluster_tracks(dict(reversed(list(ts.items()))), 0.9)
    assert a == b
    assert sorted(set(a.values())) == list(range(len(set(a.values()))))


def test_tracks_from_rows():
    rows = np.array([[5, 2, 0, 0, 1, 1, 1, -1, -1, -1], [10, 2, 0, 0, 1, 1, 1, -1, -1, -1],
                     [0, 3, 0, 0, 1, 1, 1, -1, -1, -1]], float)
    ts = tracks_from_rows("C1", rows, {2: unit(1)})
    assert (ts[("C1", 2)].first, ts[("C1", 2)].last, ts[("C1", 2)].n) == (5, 10, 2)
    assert ts[("C1", 3)].emb is None


def test_write_global_tracks_roundtrip(tmp_path):
    src, out = tmp_path / "tracks", tmp_path / "global"
    src.mkdir()
    (src / "C1.txt").write_text("0,0,10.00,20.00,30.00,40.00,0.9000,-1,-1,-1\n"
                                "5,1,11.00,21.00,31.00,41.00,0.8000,-1,-1,-1\n")
    (src / "C2.txt").write_text("0,0,1.50,2.50,3.50,4.50,0.7000,-1,-1,-1\n")
    mapping = {("C1", 0): 2, ("C1", 1): 0, ("C2", 0): 2}
    write_global_tracks(src, mapping, out)
    a, b = read_mot(out / "C1.txt"), read_mot(out / "C2.txt")
    assert a[:, 1].tolist() == [2, 0] and b[:, 1].tolist() == [2]
    np.testing.assert_allclose(a[:, [0, 2, 3, 4, 5, 6]], read_mot(src / "C1.txt")[:, [0, 2, 3, 4, 5, 6]])
    np.testing.assert_allclose(b[0, 2:7], [1.5, 2.5, 3.5, 4.5, 0.7])


def G(cam, tid, frames, xy, emb):
    """Track with a constant ground point (x, y) over the given frames."""
    ground = {f: np.array(xy, float) for f in frames}
    return Track(cam, tid, min(frames), max(frames), len(frames), emb, ground)


def test_ground_distance_median_over_shared_frames():
    a = G("C1", 0, range(0, 50, 5), (0, 0), unit(1))
    b = G("C2", 0, range(20, 100, 5), (3, 4), unit(1))
    assert ground_distance(a, b) == 5.0
    assert ground_distance(a, G("C2", 1, range(45, 100, 5), (0, 0), unit(1))) is None  # 1 shared frame


def test_geo_near_pair_merges():
    # Similarity 0.55 is below the 0.6 threshold; the near-ground boost lifts it over.
    e1, e2 = unit(1, 0), unit(0.55, np.sqrt(1 - 0.55 ** 2))
    ts = as_dict(G("C1", 0, range(0, 100, 5), (1, 1), e1), G("C2", 0, range(0, 100, 5), (1.3, 1), e2))
    assert cluster_tracks(ts, 0.6)[("C1", 0)] != cluster_tracks(ts, 0.6)[("C2", 0)]
    m = cluster_tracks(ts, 0.6, geo=GeoGate())
    assert m[("C1", 0)] == m[("C2", 0)]


def test_geo_far_pair_cannot_link():
    e = unit(1)
    ts = as_dict(G("C1", 0, range(0, 100, 5), (0, 0), e), G("C2", 0, range(0, 100, 5), (5, 0), e))
    assert cluster_tracks(ts, 0.6)[("C1", 0)] == cluster_tracks(ts, 0.6)[("C2", 0)]
    m = cluster_tracks(ts, 0.6, geo=GeoGate())
    assert m[("C1", 0)] != m[("C2", 0)]


def test_geo_far_blocks_through_third_track():
    # C3/0 matches both, but C1/0 and C2/0 are far apart on the ground: only one may join it.
    e = unit(1)
    ts = as_dict(G("C1", 0, range(0, 100, 5), (0, 0), e), G("C2", 0, range(0, 100, 5), (5, 0), e),
                 G("C3", 0, range(200, 300, 5), (9, 9), e))
    m = cluster_tracks(ts, 0.6, geo=GeoGate())
    assert m[("C1", 0)] != m[("C2", 0)]


def test_geo_no_overlap_unchanged():
    e1, e2 = unit(1, 0), unit(0.55, np.sqrt(1 - 0.55 ** 2))
    near = as_dict(G("C1", 0, range(0, 100, 5), (0, 0), e1), G("C2", 0, range(200, 300, 5), (0, 0), e2))
    far = as_dict(G("C1", 0, range(0, 100, 5), (0, 0), unit(1)),
                  G("C2", 0, range(200, 300, 5), (9, 9), unit(1)))
    for ts in (near, far):
        assert cluster_tracks(ts, 0.6, geo=GeoGate()) == cluster_tracks(ts, 0.6)


def test_geo_ignores_same_camera_pairs():
    # Same camera, no time overlap, far apart on the ground: still allowed to merge.
    e = unit(1)
    ts = as_dict(G("C1", 0, range(0, 50, 5), (0, 0), e), G("C1", 1, range(55, 100, 5), (9, 9), e))
    m = cluster_tracks(ts, 0.6, geo=GeoGate())
    assert m[("C1", 0)] == m[("C1", 1)]


def test_tracks_from_rows_ground():
    from reid.geometry import make_camera

    # Camera 10 m above the origin looking straight down; foot pixel (u, v) -> ((u - 50) / 100, (v - 50) / 100) m.
    cam = make_camera("top", [[1000, 0, 50], [0, 1000, 50], [0, 0, 1]], np.zeros(5), [0, 0, 0], [0, 0, 1000])
    rows = np.array([[0, 1, 40, 30, 20, 120, 1, -1, -1, -1], [5, 1, 140, 30, 20, 220, 1, -1, -1, -1]], float)
    tr = tracks_from_rows("C1", rows, {}, cam)[("C1", 1)]
    np.testing.assert_allclose(tr.ground[0], [0.0, 1.0], atol=1e-9)
    np.testing.assert_allclose(tr.ground[5], [1.0, 2.0], atol=1e-9)
    assert tracks_from_rows("C1", rows, {})[("C1", 1)].ground is None


def test_embeddings_dir_keeps_tracker_variants_apart():
    from reid.match import embeddings_dir

    model = "osnet_x1_0_msmt17.pt"
    assert embeddings_dir("e", Path("outputs/tracks"), model) == Path("e/tracks/osnet_x1_0_msmt17")
    a = embeddings_dir("e", Path("outputs/tracks/seq_004"), model, "seq_004")
    b = embeddings_dir("e", Path("outputs/tracks_bytetrack/seq_004"), model, "seq_004")
    assert a == Path("e/tracks/seq_004/osnet_x1_0_msmt17")
    assert a != b


def reference_clusters(X, cannot, threshold):
    """Slow average linkage, written independently, for comparison."""
    groups = [[i] for i in range(len(X))]
    S = X @ X.T
    while True:
        best = None
        for a in range(len(groups)):
            for b in range(a + 1, len(groups)):
                if cannot[np.ix_(groups[a], groups[b])].any():
                    continue
                s = S[np.ix_(groups[a], groups[b])].mean()
                if s >= threshold and (best is None or s > best[0]):
                    best = (s, a, b)
        if best is None:
            return {frozenset(g) for g in groups}
        groups[best[1]] += groups.pop(best[2])


def test_cluster_tracks_matches_reference():
    rng = np.random.default_rng(1)
    people = rng.normal(size=(6, 8))
    tracks = {}
    for i in range(40):
        x = people[i % 6] + rng.normal(size=8) * 0.6
        x /= np.linalg.norm(x)
        cam, first = f"C{i % 3 + 1}", int(rng.integers(0, 500))
        tracks[(cam, i)] = Track(cam, i, first, first + 60, 60, x)
    keys = sorted(tracks)
    X = np.stack([tracks[k].emb for k in keys])
    cannot = np.array([[a[0] == b[0] and tracks[a].first <= tracks[b].last and tracks[b].first <= tracks[a].last
                        for b in keys] for a in keys])
    got = cluster_tracks(tracks, 0.6)
    clusters = {frozenset(i for i, k in enumerate(keys) if got[k] == g) for g in set(got.values())}
    assert clusters == reference_clusters(X, cannot, 0.6)
    assert 6 <= len(clusters) < 40
