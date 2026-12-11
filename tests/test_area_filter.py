import numpy as np

from reid.area_filter import filter_rows
from reid.embed import read_mot
from reid.geometry import make_camera
from reid.track import write_mot


def _camera():
    # Camera 10 m above the ground origin looking straight down (cm units).
    K = [[1000, 0, 960], [0, 1000, 540], [0, 0, 1]]
    return make_camera("test", K, np.zeros(5), [np.pi, 0, 0], [0, 0, 1000])


def _row(frame, tid, foot_uv):
    u, v = foot_uv
    return [frame, tid, u - 10, v - 40, 20, 40, 0.9, -1, -1, -1]


def test_filter_keeps_inside_drops_outside(tmp_path):
    cam = _camera()
    inside = cam.H @ np.array([1.0, 1.0, 1.0])
    outside = cam.H @ np.array([1.0, 40.0, 1.0])
    rows = np.array([
        _row(0, 1, inside[:2] / inside[2]),
        _row(0, 2, outside[:2] / outside[2]),
    ])
    kept = filter_rows(rows, cam, margin=0.5)
    assert kept[:, 1].tolist() == [1]

    path = tmp_path / "C1.txt"
    write_mot(kept[:, :7], path)
    back = read_mot(path)
    assert back.shape == (1, 10)
    np.testing.assert_allclose(back[0, :7], kept[0, :7], atol=1e-2)


def test_filter_empty():
    assert filter_rows(np.empty((0, 10)), _camera()).shape == (0, 10)
