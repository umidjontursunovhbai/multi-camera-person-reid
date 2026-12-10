import json

import numpy as np
import pytest

from reid.evaluate import evaluate, iou_dist, load_gt, load_hyp, per_camera_hyp_ids_to_global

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
