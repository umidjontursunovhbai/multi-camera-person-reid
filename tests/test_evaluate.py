import json

import numpy as np
import pandas as pd
import pytest

from reid import evaluate as evaluate_module
from reid.evaluate import (
    chirla_camera_file,
    evaluate,
    iou_dist,
    load_chirla_gt,
    load_gt,
    load_hyp,
    per_camera_hyp_ids_to_global,
)

CAMS = ("C1", "C2")
HIDDEN = {"xmin": -1, "ymin": -1, "xmax": -1, "ymax": -1}


def view(i, x1, y1, x2, y2):
    return {"viewNum": i, "xmin": x1, "ymin": y1, "xmax": x2, "ymax": y2}


def write_gt(tmp_path):
    frames = {
        0: [
            {"personID": 1, "positionID": 10, "views": [view(0, 100, 100, 200, 300), view(1, 500, 100, 600, 300)]},
            {"personID": 2, "positionID": 20, "views": [view(0, 400, 100, 500, 300), {"viewNum": 1, **HIDDEN}]},
        ],
        5: [
            {"personID": 1, "positionID": 11, "views": [view(0, 110, 100, 210, 300), view(1, 510, 100, 610, 300)]},
            {"personID": 2, "positionID": 21, "views": [view(0, 1850, 1000, 2000, 1200), {"viewNum": 1, **HIDDEN}]},
        ],
        10: [
            {"personID": 1, "positionID": 12, "views": [view(0, 120, 100, 220, 300), view(1, 520, 100, 620, 300)]},
        ],
    }
    for f, people in frames.items():
        (tmp_path / f"{f:08d}.json").write_text(json.dumps(people))
    return tmp_path


def test_load_gt_parsing_and_clipping(tmp_path):
    gt = load_gt(write_gt(tmp_path), cams=CAMS)
    assert set(gt) == set(CAMS)
    assert sorted(gt["C1"]) == [0, 5, 10]
    ids, boxes = gt["C1"][0]
    assert ids.tolist() == [1, 2]
    np.testing.assert_allclose(boxes[0], [100, 100, 200, 300])
    # all -1 view is skipped
    assert gt["C2"][0][0].tolist() == [1]
    # partly out-of-frame box is clipped to the image
    ids, boxes = gt["C1"][5]
    np.testing.assert_allclose(boxes[ids == 2][0], [1850, 1000, 1920, 1080])


def test_load_hyp(tmp_path):
    p = tmp_path / "C1.txt"
    p.write_text("0,3,10,20,30,40,0.9,-1,-1,-1\n5,4,1,2,3,4,0.5,-1,-1,-1\n0,7,0,0,1,1,0.5,-1,-1,-1\n")
    hyp = load_hyp(p)
    assert sorted(hyp) == [0, 5]
    ids, boxes = hyp[0]
    assert ids.tolist() == [3, 7]
    np.testing.assert_allclose(boxes[0], [10, 20, 40, 60])


def test_load_hyp_empty_file(tmp_path):
    # A camera that saw nobody has an empty track file.
    p = tmp_path / "C5.txt"
    p.write_text("")
    assert load_hyp(p) == {}


def test_iou_dist():
    a = np.array([[0, 0, 10, 10]])
    b = np.array([[0, 0, 10, 10], [0, 0, 10, 5], [5, 0, 15, 10], [100, 100, 110, 110]])
    d = iou_dist(a, b)
    assert d.shape == (1, 4)
    assert d[0, 0] == pytest.approx(0.0)
    assert d[0, 1] == pytest.approx(0.5)  # IoU 0.5 is still a match
    assert np.isnan(d[0, 2])  # IoU 1/3
    assert np.isnan(d[0, 3])
    assert iou_dist(np.zeros((0, 4)), b).shape == (0, 4)


def gt_as_hyp(gt, id_map=None):
    out = {}
    for cam, frames in gt.items():
        out[cam] = {}
        for f, (ids, boxes) in frames.items():
            new = np.array([id_map(cam, i) for i in ids], dtype=np.int64) if id_map else ids.copy()
            out[cam][f] = (new, boxes.copy())
    return out


def test_evaluate_perfect(tmp_path):
    gt = load_gt(write_gt(tmp_path), cams=CAMS)
    df = evaluate(gt, gt_as_hyp(gt))
    assert list(df.index) == ["C1", "C2", "multi-camera"]
    assert (df["idf1"] == 1.0).all()
    assert (df["num_switches"] == 0).all()


def test_evaluate_missing_hyp_frames_count(tmp_path):
    gt = load_gt(write_gt(tmp_path), cams=CAMS)
    hyp = gt_as_hyp(gt)
    del hyp["C2"][10]
    df = evaluate(gt, hyp)
    assert df.loc["C2", "recall"] == pytest.approx(2 / 3)


def test_evaluate_unlinked_ids_lower_multi_camera(tmp_path):
    gt = load_gt(write_gt(tmp_path), cams=CAMS)
    hyp = per_camera_hyp_ids_to_global(gt_as_hyp(gt))
    df = evaluate(gt, hyp)
    assert df.loc["C1", "idf1"] == 1.0
    assert df.loc["C2", "idf1"] == 1.0
    assert df.loc["multi-camera", "idf1"] < 1.0


def boxes_at(*xs):
    return np.array([[x, 100, x + 50, 250] for x in xs], dtype=np.float64).reshape(-1, 4)


def wildtrack_like(seed=0):
    """Two cameras with WILDTRACK frame numbers (0, 5, ..., 1995) and noisy tracks."""
    rng = np.random.default_rng(seed)
    gt, hyp = {}, {}
    for cam in CAMS:
        gt[cam], hyp[cam] = {}, {}
        for f in range(0, 2000, 5):
            ids = np.flatnonzero(rng.random(6) < 0.7)
            gt[cam][f] = (ids, boxes_at(*(ids * 200)))
            seen = ids[rng.random(len(ids)) < 0.8]
            hyp[cam][f] = ((seen + rng.integers(0, 2, len(seen))) % 6, boxes_at(*(seen * 200 + 5)))
    return gt, hyp


def test_multi_camera_row_unchanged_for_wildtrack_frames(monkeypatch):
    gt, hyp = wildtrack_like()
    new = evaluate(gt, hyp)
    # The frame offset used before CHIRLA was a fixed 10000 per camera.
    real = evaluate_module._update
    stride = 1995 + 1

    def old_offset(acc, g, h, frameid):
        cam_index, frame = divmod(frameid, stride)
        real(acc, g, h, cam_index * 10000 + frame)

    monkeypatch.setattr(evaluate_module, "_update", old_offset)
    old = evaluate(gt, hyp)
    assert 0 < new.loc["multi-camera", "idf1"] < 1
    assert new.loc["multi-camera", "num_switches"] > 0
    pd.testing.assert_frame_equal(new, old)


def test_multi_camera_row_with_long_recordings():
    # C1 frame 10001 and C2 frame 1 used to land on the same frame number.
    ids = np.array([1, 2])
    gt = {"C1": {f: (ids, boxes_at(0, 200)) for f in range(1, 17001, 1000)},
          "C2": {f: (ids, boxes_at(400, 600)) for f in range(1, 17001, 1000)}}
    df = evaluate(gt, gt_as_hyp(gt))
    assert df.loc["multi-camera", "idf1"] == 1.0
    assert df.loc["multi-camera", "recall"] == 1.0
    assert df.loc["multi-camera", "num_switches"] == 0


def test_evaluate_frame_numbers_never_repeat(monkeypatch):
    used = []
    real = evaluate_module._update
    monkeypatch.setattr(evaluate_module, "_update",
                        lambda acc, g, h, frameid: (used.append((id(acc), frameid)), real(acc, g, h, frameid)))
    gt = {c: {f: (np.array([1]), boxes_at(0)) for f in (1, 7001, 10001, 17000)} for c in CAMS}
    evaluate(gt, gt)
    assert len(used) == len(set(used))


def test_load_chirla_gt(tmp_path):
    person = {"id": 3, "BboxP": [10, 20, 30, 60]}
    labels = {str(f): [] for f in range(1, 9)}
    labels["2"] = [{"id": 9, "BboxP": [0, 0, 5, 5]}]  # not sampled
    labels["4"] = [person, {"id": 7, "BboxP": [100, 20, 130, 90]}]
    (tmp_path / "camera_1_2023-06-02-12:09:07.json").write_text(json.dumps(labels))
    (tmp_path / "camera_2_2023-06-02-12:09:08.json").write_text(json.dumps({"1": [person]}))
    (tmp_path / "camera_2_2023-06-02-12:09:08.json.part").write_text("{")
    gt = load_chirla_gt(tmp_path, CAMS, step=3)
    assert sorted(gt["C1"]) == [1, 4, 7]
    ids, boxes = gt["C1"][4]
    assert ids.tolist() == [3, 7]
    np.testing.assert_allclose(boxes, [[10, 20, 30, 60], [100, 20, 130, 90]])
    assert gt["C1"][1][1].shape == (0, 4)
    assert gt["C2"][1][0].tolist() == [3]


def test_chirla_camera_file_missing(tmp_path):
    with pytest.raises(FileNotFoundError, match="camera_3_"):
        chirla_camera_file(tmp_path, "C3", ".avi")
