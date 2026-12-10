import numpy as np

from reid.embed import read_mot
from reid.match import Track, cluster_tracks, tracks_from_rows, write_global_tracks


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
