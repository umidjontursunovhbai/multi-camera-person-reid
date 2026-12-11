import cv2
import numpy as np
import pytest

from reid.geometry import (
    foot_to_ground,
    in_area,
    load_calibrations,
    make_camera,
    position_id_to_ground,
)

K = np.array([[1743.4, 0.0, 934.5], [0.0, 1735.2, 444.4], [0.0, 0.0, 1.0]])
RVEC = np.array([1.7591, 0.4671, -0.3317])
TVEC = np.array([-525.89, 45.41, 986.72])  # cm
GROUND_M = np.array([[0.0, 0.0], [1.5, 2.0], [-1.0, 4.0], [2.5, 6.0], [4.0, 1.0]])


def project(ground_m, dist):
    pts = np.column_stack([ground_m * 100.0, np.zeros(len(ground_m))])
    uv, _ = cv2.projectPoints(pts, RVEC, TVEC, K, dist)
    return uv.reshape(-1, 2)


def boxes_with_feet(uv):
    # Box 40 px wide, 120 px tall, bottom-center at uv.
    return np.column_stack([uv[:, 0] - 20, uv[:, 1] - 120, uv[:, 0] + 20, uv[:, 1]])


@pytest.mark.parametrize("dist", [np.zeros(5), np.array([-0.05, 0.01, 0.001, 0.0005, 0.0])])
def test_foot_to_ground_recovers_ground_point(dist):
    cam = make_camera("synthetic", K, dist, RVEC, TVEC)
    uv = project(GROUND_M, dist)
    assert np.all((uv > 0) & (uv < [1920, 1080]))
    got = foot_to_ground(cam, boxes_with_feet(uv))
    assert got.shape == (len(GROUND_M), 2)
    np.testing.assert_allclose(got, GROUND_M, atol=1e-3)


def test_foot_to_ground_empty():
    cam = make_camera("synthetic", K, np.zeros(5), RVEC, TVEC)
    assert foot_to_ground(cam, np.zeros((0, 4))).shape == (0, 2)


def test_homography_matches_projection():
    cam = make_camera("synthetic", K, np.zeros(5), RVEC, TVEC)
    p = np.column_stack([GROUND_M, np.ones(len(GROUND_M))]) @ cam.H.T
    np.testing.assert_allclose(p[:, :2] / p[:, 2:], project(GROUND_M, np.zeros(5)), atol=1e-6)


def test_position_id_to_ground():
    assert position_id_to_ground(0) == pytest.approx((-3.0, -9.0))
    assert position_id_to_ground(479) == pytest.approx((-3.0 + 11.975, -9.0))
    assert position_id_to_ground(480) == pytest.approx((-3.0, -9.0 + 0.025))
    assert position_id_to_ground(480 * 1440 - 1) == pytest.approx((8.975, 26.975))
    arr = position_id_to_ground(np.array([0, 479, 480]))
    assert arr.shape == (3, 2)
    np.testing.assert_allclose(arr[1], [8.975, -9.0])


def test_in_area():
    xy = np.array([[-3.0, -9.0], [9.0, 27.0], [0.0, 0.0], [-3.1, 0.0], [0.0, 27.2], [9.5, 0.0]])
    np.testing.assert_array_equal(in_area(xy), [True, True, True, False, False, False])
    np.testing.assert_array_equal(in_area(xy, margin=0.5), [True] * 6)
    assert in_area(np.zeros((0, 2))).shape == (0,)


def test_load_calibrations_parses_wildtrack_xml(tmp_path):
    names = ["CVLab1", "CVLab2", "CVLab3", "CVLab4", "IDIAP1", "IDIAP2", "IDIAP3"]
    (tmp_path / "intrinsic_zero").mkdir()
    (tmp_path / "extrinsic").mkdir()
    k = " ".join(str(v) for v in K.ravel())
    for n in names:
        (tmp_path / "intrinsic_zero" / f"intr_{n}.xml").write_text(
            '<?xml version="1.0"?>\n<opencv_storage>\n'
            f'<camera_matrix type_id="opencv-matrix"><rows>3</rows><cols>3</cols><dt>d</dt>'
            f"<data>{k}</data></camera_matrix>\n"
            '<distortion_coefficients type_id="opencv-matrix"><rows>5</rows><cols>1</cols>'
            "<dt>d</dt><data>\n 0 0 \n 0 0\n 0</data></distortion_coefficients>\n"
            "</opencv_storage>\n"
        )
        (tmp_path / "extrinsic" / f"extr_{n}.xml").write_text(
            '<?xml version="1.0"?>\n<opencv_storage>\n'
            f"  <rvec>\n    {RVEC[0]} {RVEC[1]} {RVEC[2]}\n   </rvec> \n"
            f"  <tvec>\n    {TVEC[0]} {TVEC[1]} {TVEC[2]}\n  </tvec>\n</opencv_storage>\n"
        )
    cams = load_calibrations(tmp_path)
    assert list(cams) == [f"C{i}" for i in range(1, 8)]
    assert cams["C1"].name == "CVLab1" and cams["C5"].name == "IDIAP1"
    np.testing.assert_allclose(cams["C3"].K, K)
    np.testing.assert_allclose(cams["C3"].tvec, TVEC)
    assert cams["C3"].dist.shape == (5,) and not cams["C3"].dist.any()
