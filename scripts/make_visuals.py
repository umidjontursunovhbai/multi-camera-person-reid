"""Draw cross-camera matching results: a 2x2 camera grid, a top-down ground map and a video.

Input is a dir of global-id MOT files `<cam>.txt` (frame,id,x,y,w,h,conf,-1,-1,-1).

    python scripts/make_visuals.py --tracks-dir outputs/global_tracks_x1_0 --out-dir outputs/visuals
"""

from __future__ import annotations

import argparse
import colorsys
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reid.geometry import AREA_M, ORIGIN_M, foot_to_ground, load_calibrations  # noqa: E402

GRID_CAMS = ("C1", "C3", "C5", "C7")
FRAMES = range(0, 2001, 5)


def id_color(gid: int) -> tuple[int, int, int]:
    """Stable BGR color for a global id."""
    h = (gid * 0.618033988749895) % 1.0
    s = 0.65 + 0.35 * ((gid * 7) % 3) / 2
    r, g, b = colorsys.hsv_to_rgb(h, s, 1.0)
    return int(b * 255), int(g * 255), int(r * 255)


def load_mot(tracks_dir: Path, cams) -> dict[str, dict[int, list[tuple[int, np.ndarray]]]]:
    """cam -> frame -> [(gid, xyxy)]."""
    out = {}
    for cam in cams:
        per_frame = defaultdict(list)
        f = tracks_dir / f"{cam}.txt"
        if f.exists() and f.stat().st_size > 0:
            a = np.loadtxt(f, delimiter=",", ndmin=2)
            for row in a:
                x, y, w, h = row[2:6]
                per_frame[int(row[0])].append((int(row[1]), np.array([x, y, x + w, y + h])))
        out[cam] = per_frame
    return out


def pick_frame(dets) -> int:
    """Frame with the most global ids seen in at least two of the grid cameras."""
    best, best_n = FRAMES[0], -1
    for fr in FRAMES:
        seen = defaultdict(int)
        for cam in GRID_CAMS:
            for gid in {g for g, _ in dets[cam].get(fr, [])}:
                seen[gid] += 1
        n = sum(1 for c in seen.values() if c >= 2)
        if n > best_n:
            best, best_n = fr, n
    return best


def draw_label(img, text, org, color, scale, thick):
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    x, y = int(org[0]), int(org[1])
    y = max(y, th + base)
    cv2.rectangle(img, (x, y - th - base), (x + tw + 2, y + 2), color, -1)
    cv2.putText(img, text, (x + 1, y - base + 1), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick, cv2.LINE_AA)


def render_cam(img_path: Path, cam: str, boxes, tile_w: int, tile_h: int) -> np.ndarray:
    img = cv2.imread(str(img_path))
    if img is None:
        img = np.zeros((1080, 1920, 3), np.uint8)
    for gid, b in boxes:
        c = id_color(gid)
        x1, y1, x2, y2 = (int(v) for v in b)
        cv2.rectangle(img, (x1, y1), (x2, y2), c, 4)
        draw_label(img, str(gid), (x1, y1), c, 1.4, 3)
    img = cv2.resize(img, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
    draw_label(img, cam, (8, 8), (255, 255, 255), 0.9 * tile_w / 960, 2)
    return img


def render_grid(cfg, dets, frame: int, tile_w: int, tile_h: int) -> np.ndarray:
    tiles = []
    for cam in GRID_CAMS:
        path = Path(cfg["cameras"][cam]) / f"{frame:08d}.png"
        tiles.append(render_cam(path, cam, dets[cam].get(frame, []), tile_w, tile_h))
    return np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])


def camera_positions(calibs) -> dict[str, np.ndarray]:
    """Camera centers on the ground plane in meters."""
    out = {}
    for cam, c in calibs.items():
        R, _ = cv2.Rodrigues(np.asarray(c.rvec, np.float64).reshape(3, 1))
        center = -R.T @ np.asarray(c.tvec, np.float64).reshape(3)
        out[cam] = center[:2] / 100.0
    return out


def ground_points(dets, calibs, frame: int) -> dict[int, tuple[np.ndarray, int]]:
    """gid -> (median foot point in meters, number of cameras)."""
    pts = defaultdict(list)
    for cam, per_frame in dets.items():
        boxes = per_frame.get(frame, [])
        if not boxes:
            continue
        xy = foot_to_ground(calibs[cam], np.stack([b for _, b in boxes]))
        for (gid, _), p in zip(boxes, xy):
            pts[gid].append(p)
    return {g: (np.median(np.stack(p), axis=0), len(p)) for g, p in pts.items()}


class GroundMap:
    def __init__(self, cam_pos: dict[str, np.ndarray], height: int):
        x0, y0 = ORIGIN_M
        x1, y1 = x0 + AREA_M[0], y0 + AREA_M[1]
        # Show the area plus nearby cameras, clipped to a sane margin.
        xs = [x0, x1] + [float(np.clip(p[0], x0 - 8, x1 + 8)) for p in cam_pos.values()]
        ys = [y0, y1] + [float(np.clip(p[1], y0 - 8, y1 + 8)) for p in cam_pos.values()]
        m = 1.5
        self.vx0, self.vx1 = min(xs) - m, max(xs) + m
        self.vy0, self.vy1 = min(ys) - m, max(ys) + m
        self.scale = height / (self.vy1 - self.vy0)
        self.w = int(round((self.vx1 - self.vx0) * self.scale)) // 2 * 2
        self.h = height
        self.cam_pos = cam_pos
        self.area = (x0, y0, x1, y1)

    def px(self, xy) -> tuple[int, int]:
        x = np.clip(xy[0], self.vx0, self.vx1)
        y = np.clip(xy[1], self.vy0, self.vy1)
        return int((x - self.vx0) * self.scale), int((y - self.vy0) * self.scale)

    def render(self, points: dict[int, tuple[np.ndarray, int]], frame: int) -> np.ndarray:
        img = np.full((self.h, self.w, 3), 30, np.uint8)
        x0, y0, x1, y1 = self.area
        for gx in np.arange(x0, x1 + 1e-6, 3.0):
            cv2.line(img, self.px((gx, y0)), self.px((gx, y1)), (55, 55, 55), 1)
        for gy in np.arange(y0, y1 + 1e-6, 3.0):
            cv2.line(img, self.px((x0, gy)), self.px((x1, gy)), (55, 55, 55), 1)
        cv2.rectangle(img, self.px((x0, y0)), self.px((x1, y1)), (200, 200, 200), 2)
        fs = max(0.4, self.h / 1800)
        for cam, p in self.cam_pos.items():
            q = self.px(p)
            cv2.drawMarker(img, q, (255, 255, 255), cv2.MARKER_TRIANGLE_UP, int(14 * fs / 0.6), 2)
            cv2.putText(img, cam, (q[0] + 8, q[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 1, cv2.LINE_AA)
        r = max(4, int(self.h / 120))
        for gid, (p, n) in sorted(points.items()):
            q = self.px(p)
            c = id_color(gid)
            cv2.circle(img, q, r, c, -1)
            if n > 1:
                cv2.circle(img, q, r + 2, (255, 255, 255), 1)
            cv2.putText(img, str(gid), (q[0] + r + 2, q[1] + r), cv2.FONT_HERSHEY_SIMPLEX, fs, c, 1, cv2.LINE_AA)
        cv2.putText(img, f"frame {frame}", (8, int(24 * fs / 0.6)), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 1,
                    cv2.LINE_AA)
        return img


def write_video(path: Path, cfg, dets, calibs, cam_pos, seconds: float, crf: int) -> None:
    tile_w, tile_h = 640, 360
    gmap = GroundMap(cam_pos, 2 * tile_h)
    W, H = 2 * tile_w + gmap.w, 2 * tile_h
    fps = len(FRAMES) / seconds
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
           "-r", f"{fps:.4f}", "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", str(crf),
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for i, fr in enumerate(FRAMES):
        grid = render_grid(cfg, dets, fr, tile_w, tile_h)
        frame = np.hstack([grid, gmap.render(ground_points(dets, calibs, fr), fr)])
        proc.stdin.write(frame.tobytes())
        if i % 50 == 0:
            print(f"video frame {i}/{len(FRAMES)}", flush=True)
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError("ffmpeg failed")


def main() -> None:
    p = argparse.ArgumentParser(description="Visualize global-id matching across cameras")
    p.add_argument("--tracks-dir", required=True, help="dir with global-id <cam>.txt files")
    p.add_argument("--config", default="configs/wildtrack.yaml")
    p.add_argument("--out-dir", default="outputs/visuals")
    p.add_argument("--frame", type=int, help="frame for the still images (default: busiest shared frame)")
    p.add_argument("--seconds", type=float, default=20.0)
    p.add_argument("--crf", type=int, default=28)
    p.add_argument("--no-video", action="store_true")
    args = p.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    cams = sorted(cfg["cameras"])
    dets = load_mot(Path(args.tracks_dir), cams)
    calibs = load_calibrations(cfg["calibrations"])
    cam_pos = camera_positions(calibs)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    frame = pick_frame(dets) if args.frame is None else args.frame
    grid = render_grid(cfg, dets, frame, 960, 540)
    grid_path = out / f"grid_{frame}.jpg"
    for q in (85, 75, 65, 55):
        cv2.imwrite(str(grid_path), grid, [cv2.IMWRITE_JPEG_QUALITY, q])
        if grid_path.stat().st_size < 1.5e6:
            break
    ground_path = out / f"ground_{frame}.png"
    cv2.imwrite(str(ground_path), GroundMap(cam_pos, 1080).render(ground_points(dets, calibs, frame), frame))
    print(f"frame {frame}: {grid_path}, {ground_path}")

    if not args.no_video:
        vid = out / "matching.mp4"
        write_video(vid, cfg, dets, calibs, cam_pos, args.seconds, args.crf)
        print(f"{vid}: {vid.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
