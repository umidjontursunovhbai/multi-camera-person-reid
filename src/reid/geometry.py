"""WILDTRACK camera geometry: calibration loading and image <-> ground plane mapping.

World frame follows the dataset: ground plane z=0, calibration units cm. Public
functions in this module take and return ground coordinates in meters.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

# Camera id used across the repo -> calibration file stem.
CAM_TO_CALIB = {
    "C1": "CVLab1",
    "C2": "CVLab2",
    "C3": "CVLab3",
    "C4": "CVLab4",
    "C5": "IDIAP1",
    "C6": "IDIAP2",
    "C7": "IDIAP3",
}

CM_PER_M = 100.0

# Ground grid of positionID: 480 x 1440 cells of 2.5 cm, origin (-300, -900) cm.
GRID_W = 480
GRID_H = 1440
CELL_M = 0.025
ORIGIN_M = (-3.0, -9.0)
AREA_M = (GRID_W * CELL_M, GRID_H * CELL_M)  # (12, 36)

DEFAULT_INTRINSICS = "intrinsic_zero"


@dataclass
class Camera:
    name: str  # calibration name, e.g. "CVLab1"
    K: np.ndarray  # (3, 3)
    dist: np.ndarray  # (5,)
    rvec: np.ndarray  # (3,)
    tvec: np.ndarray  # (3,) in cm
    H: np.ndarray  # (3, 3) ground (x, y) meters -> undistorted image pixels
    H_inv: np.ndarray  # (3, 3) undistorted image pixels -> ground (x, y) meters


def _floats(text: str | None) -> np.ndarray:
    return np.array([float(v) for v in (text or "").split()], dtype=np.float64)


def _read_node(root: ET.Element, tag: str) -> np.ndarray:
    node = root.find(tag)
    if node is None:
        raise KeyError(f"missing <{tag}>")
    data = node.find("data")  # opencv-matrix form, else plain text node
    return _floats(data.text if data is not None else node.text)


def ground_homography(K: np.ndarray, rvec: np.ndarray, tvec: np.ndarray) -> np.ndarray:
    """Homography mapping ground (x, y, 0) in meters to image pixels (no distortion).

    rvec/tvec map world points in cm to the camera frame.
    """
    R, _ = cv2.Rodrigues(np.asarray(rvec, np.float64).reshape(3, 1))
    Rt = np.column_stack([R[:, 0], R[:, 1], np.asarray(tvec, np.float64).reshape(3)])
    H = K @ Rt @ np.diag([CM_PER_M, CM_PER_M, 1.0])
    return H / H[2, 2]


def make_camera(name: str, K, dist, rvec, tvec) -> Camera:
    K = np.asarray(K, np.float64).reshape(3, 3)
    dist = np.asarray(dist, np.float64).reshape(-1)
    rvec = np.asarray(rvec, np.float64).reshape(3)
    tvec = np.asarray(tvec, np.float64).reshape(3)
    H = ground_homography(K, rvec, tvec)
    return Camera(name, K, dist, rvec, tvec, H, np.linalg.inv(H))


def load_calibrations(
    calib_dir: str | Path, intrinsics: str = DEFAULT_INTRINSICS
) -> dict[str, Camera]:
    """Load all 7 cameras from a WILDTRACK `calibrations` dir, keyed C1..C7.

    `intrinsics` is the sub-folder to read: "intrinsic_zero" or "intrinsic_original".
    """
    calib_dir = Path(calib_dir)
    cams = {}
    for cam, name in CAM_TO_CALIB.items():
        intr = ET.parse(calib_dir / intrinsics / f"intr_{name}.xml").getroot()
        extr = ET.parse(calib_dir / "extrinsic" / f"extr_{name}.xml").getroot()
        cams[cam] = make_camera(
            name,
            _read_node(intr, "camera_matrix"),
            _read_node(intr, "distortion_coefficients"),
            _read_node(extr, "rvec"),
            _read_node(extr, "tvec"),
        )
    return cams


def image_to_ground(cam: Camera, uv) -> np.ndarray:
    """Image points (N, 2) in pixels -> ground (N, 2) in meters."""
    uv = np.asarray(uv, np.float64).reshape(-1, 2)
    if len(uv) == 0:
        return np.zeros((0, 2))
    if np.any(cam.dist != 0):
        uv = cv2.undistortPoints(uv.reshape(-1, 1, 2), cam.K, cam.dist, P=cam.K).reshape(-1, 2)
    p = np.column_stack([uv, np.ones(len(uv))]) @ cam.H_inv.T
    return p[:, :2] / p[:, 2:3]


def foot_to_ground(cam: Camera, xyxy) -> np.ndarray:
    """Boxes (N, 4) as x1, y1, x2, y2 -> ground (N, 2) meters of each box's bottom-center."""
    b = np.asarray(xyxy, np.float64).reshape(-1, 4)
    feet = np.column_stack([(b[:, 0] + b[:, 2]) / 2.0, b[:, 3]])
    return image_to_ground(cam, feet)


def position_id_to_ground(pos):
    """WILDTRACK positionID -> ground (x, y) in meters. Scalar in, tuple out; array in, (N, 2) out."""
    p = np.asarray(pos, np.int64)
    x = ORIGIN_M[0] + CELL_M * (p % GRID_W)
    y = ORIGIN_M[1] + CELL_M * (p // GRID_W)
    if p.ndim == 0:
        return float(x), float(y)
    return np.stack([x, y], axis=-1).astype(np.float64)


def in_area(xy, margin: float = 0.0) -> np.ndarray:
    """Bool mask: ground points (N, 2) in meters inside the 12 x 36 m area grown by `margin`."""
    xy = np.asarray(xy, np.float64).reshape(-1, 2)
    x0, y0 = ORIGIN_M
    return (
        (xy[:, 0] >= x0 - margin)
        & (xy[:, 0] <= x0 + AREA_M[0] + margin)
        & (xy[:, 1] >= y0 - margin)
        & (xy[:, 1] <= y0 + AREA_M[1] + margin)
    )
