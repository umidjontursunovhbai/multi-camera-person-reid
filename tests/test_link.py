import numpy as np
import pytest

from reid.embed import embed_crops, embed_tracks, load_crops, save_crops
from reid.link import CropTrack, crop_tracks, link_tracks, set_similarity, shared_frames


def unit(i, wobble=0.0, k=8):
    x = np.zeros(k)
    x[i], x[-1] = 1, wobble
    return x / np.linalg.norm(x)


def track(cam, start, n, *views):
    """n boxes from frame `start`, with one crop per view."""
    return CropTrack(cam, np.arange(start, start + n), np.array(views).reshape(-1, 8))


A, B, C = unit(0), unit(1), unit(2)


def test_set_similarity_finds_shared_views():
    # The first two tracks share view A only: their averages differ, their best crops agree.
    s = set_similarity([np.array([A, B]), np.array([A, C]), np.array([C, C])], top=1)
    assert s[0, 1] == pytest.approx(1.0)
    assert s[0, 2] == pytest.approx(0.0)
    np.testing.assert_allclose(s, s.T)
    # top larger than the set uses every crop: one of two finds a match
    assert set_similarity([np.array([A, B]), np.array([A, C])], top=5)[0, 1] == pytest.approx(0.5)


def test_shared_frames_same_camera_only():
    ts = [track("C1", 0, 10, A), track("C1", 7, 10, A), track("C2", 0, 10, A), track("C1", 50, 5, A)]
    s = shared_frames(ts)
    assert s[0, 1] == s[1, 0] == 3
    assert s[0, 2] == 0  # other camera
    assert s[0, 3] == 0


def test_long_tracks_link_across_cameras_and_returns():
    ts = {("C1", 1): track("C1", 0, 50, A), ("C1", 2): track("C1", 500, 50, A),
          ("C2", 1): track("C2", 0, 50, A), ("C2", 2): track("C2", 0, 50, B)}
    g = link_tracks(ts, 0.6)
    assert g[("C1", 1)] == g[("C1", 2)] == g[("C2", 1)] != g[("C2", 2)]


def test_two_people_in_one_camera_never_link():
    ts = {("C1", 1): track("C1", 0, 50, A), ("C1", 2): track("C1", 10, 50, A)}
    assert len(set(link_tracks(ts, 0.0, max_shared=20).values())) == 2


def test_short_double_box_may_link():
    ts = {("C1", 1): track("C1", 0, 50, A), ("C1", 2): track("C1", 41, 50, A)}
    assert len(set(link_tracks(ts, 0.6, max_shared=20).values())) == 1


def test_short_piece_never_joins_someone_seen_at_the_same_time():
    # 15 shared frames are under max_shared, but they are the whole short track.
    ts = {("C1", 1): track("C1", 0, 50, A), ("C1", 2): track("C1", 10, 15, A)}
    assert len(set(link_tracks(ts, 0.0).values())) == 2


def test_short_piece_joins_best_allowed_cluster():
    ts = {("C1", 1): track("C1", 0, 50, A), ("C2", 1): track("C2", 0, 50, B),
          ("C1", 2): track("C1", 100, 2, unit(0, 0.2)), ("C1", 3): track("C1", 200, 2, C)}
    g = link_tracks(ts, 0.6)
    assert g[("C1", 2)] == g[("C1", 1)]
    assert g[("C1", 3)] not in (g[("C1", 1)], g[("C2", 1)])  # looks like nobody


def test_track_without_crops_keeps_own_id():
    rows = np.array([[f, t, 0, 0, 5, 5, .9, -1, -1, -1] for t in (1, 2) for f in range(30)], float)
    ts = crop_tracks("C1", rows, {1: 3 * A[None]})
    np.testing.assert_allclose(np.linalg.norm(ts[("C1", 1)].crops, axis=1), 1)
    assert sorted(link_tracks(ts, 0.0).values()) == [0, 1]
    assert link_tracks({}, 0.5) == {}
    assert link_tracks({("C1", 2): ts[("C1", 2)]}, 0.5) == {("C1", 2): 0}


def test_crops_round_trip(tmp_path):
    crops = {3: np.ones((2, 512), np.float32), 1: np.zeros((1, 512), np.float32)}
    save_crops(tmp_path / "a" / "C1.npz", crops)
    back = load_crops(tmp_path / "a" / "C1.npz")
    assert {t: f.shape for t, f in back.items()} == {1: (1, 512), 3: (2, 512)}
    save_crops(tmp_path / "e.npz", {})
    assert load_crops(tmp_path / "e.npz") == {}


def test_embed_tracks_is_the_mean_of_embed_crops(tmp_path):
    import cv2

    rng = np.random.default_rng(0)
    for f in range(4):
        cv2.imwrite(str(tmp_path / f"{f:08d}.png"), rng.integers(0, 255, (100, 100, 3), np.uint8))
    rows = np.array([[f, 1, 10, 10, 40, 60, .9, -1, -1, -1] for f in range(4)], float)

    def encoder(img, boxes):
        return np.array([[img[..., 0].mean(), img[..., 1].mean(), img[..., 2].mean()] for _ in boxes])

    crops = embed_crops(tmp_path, rows, encoder, 10)[1]
    assert crops.shape == (4, 3)
    m = crops.mean(axis=0)
    np.testing.assert_allclose(embed_tracks(tmp_path, rows, encoder)[1], m / np.linalg.norm(m), rtol=1e-5)
