import importlib.util
from pathlib import Path

import cv2
import numpy as np
import pytest

SCRIPT = Path(__file__).parents[1] / "scripts" / "prepare_chirla.py"
spec = importlib.util.spec_from_file_location("prepare_chirla", SCRIPT)
prepare_chirla = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare_chirla)


def test_extract_frames_uses_one_based_numbers(tmp_path):
    # Video frame k (1-based) is a flat gray image of brightness 20 * k.
    video = tmp_path / "v.avi"
    out = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 30, (64, 48))
    for k in range(1, 9):
        out.write(np.full((48, 64, 3), 20 * k, np.uint8))
    out.release()

    n = prepare_chirla.extract_frames(video, tmp_path / "C1", step=3)

    assert n == 8
    files = sorted((tmp_path / "C1").iterdir())
    assert [p.name for p in files] == ["00000001.jpg", "00000004.jpg", "00000007.jpg"]
    for p in files:
        assert abs(cv2.imread(str(p)).mean() - 20 * int(p.stem)) < 5


def test_extract_frames_refuses_frames_of_another_step(tmp_path):
    (tmp_path / "00000003.jpg").write_bytes(b"")
    with pytest.raises(ValueError, match="frame_step"):
        prepare_chirla.extract_frames(tmp_path / "v.avi", tmp_path, step=3)
