import cv2
import numpy as np

from reid.embed import embed_tracks, load_embeddings, read_mot, save_embeddings


def test_read_mot(tmp_path):
    p = tmp_path / "C1.txt"
    p.write_text("0,3,10.00,20.00,30.50,40.25,0.9000,-1,-1,-1\n")
    rows = read_mot(p)
    assert rows.shape == (1, 10)
    assert rows[0, 1] == 3 and rows[0, 4] == 30.5
    (tmp_path / "e.txt").write_text("")
    assert read_mot(tmp_path / "e.txt").shape == (0, 10)


def test_save_load_roundtrip(tmp_path):
    emb = {0: np.ones(512, np.float32), 7: np.zeros(512, np.float32)}
    save_embeddings(tmp_path / "x" / "C1.npz", emb)
    back = load_embeddings(tmp_path / "x" / "C1.npz")
    assert set(back) == {0, 7}
    assert back[7].dtype == np.float32
    np.testing.assert_array_equal(back[0], emb[0])


class FakeEncoder:
    """Returns a vector per box that depends on the frame's pixel value and the box x."""

    def __init__(self):
        self.calls = []

    def __call__(self, img, xyxy):
        self.calls.append(len(xyxy))
        out = np.zeros((len(xyxy), 512), np.float32)
        out[:, 0] = 1.0 if img[0, 0, 0] == 0 else 0.0
        out[:, 1] = 1.0 if img[0, 0, 0] != 0 else 0.0
        return out


def test_embed_tracks(tmp_path):
    cv2.imwrite(str(tmp_path / "00000000.png"), np.zeros((100, 100, 3), np.uint8))
    cv2.imwrite(str(tmp_path / "00000005.png"), np.full((100, 100, 3), 255, np.uint8))
    rows = np.array([
        [0, 1, 10, 10, 30, 40, 0.9, -1, -1, -1],
        [5, 1, 10, 10, 30, 40, 0.9, -1, -1, -1],
        [0, 2, 50, 50, 10, 10, 0.9, -1, -1, -1],   # too small -> no entry
        [5, 3, 90, 10, 30, 40, 0.9, -1, -1, -1],   # clipped to 10 px wide -> no entry
        [0, 4, -5, 0, 40, 40, 0.9, -1, -1, -1],    # clipped but still >= 20
    ], dtype=float)
    enc = FakeEncoder()
    emb = embed_tracks(tmp_path, rows, enc)
    assert set(emb) == {1, 4}
    s = np.sqrt(0.5)
    np.testing.assert_allclose(emb[1][:2], [s, s], atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(emb[1]), 1.0, atol=1e-6)
    np.testing.assert_allclose(emb[4][:2], [1, 0])
    assert enc.calls == [2, 1]  # one call per frame

    emb1 = embed_tracks(tmp_path, rows, FakeEncoder(), max_per_track=1)
    np.testing.assert_allclose(emb1[1][:2], [1, 0])  # only first frame kept
