"""Video of all 7 CHIRLA cameras with global ids, plus a panel with the ids seen so far.

Give one or more folders of global tracks (<cam>.txt) to compare them on the same part of a recording:
one mp4 per folder, and with --still one picture with all of them at the same moment.

    python scripts/make_chirla_video.py --recording seq_004 --start 841 --seconds 75 \
        --tracks-dir outputs/global_tracks_old/seq_004 outputs/global_tracks/seq_004 --title Old New
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import cv2
import numpy as np

from make_visuals import draw_label, id_color, load_mot
from reid.config import load_config
from reid.embed import frame_image_path

TILE_W, TILE_H = 480, 320  # CHIRLA frames are 1080x720
VIDEO_FPS = 30  # of the recordings
LABEL_H = 22  # height of a drawn number
FONT = cv2.FONT_HERSHEY_SIMPLEX


def ids_in(dets, frame: int) -> set[int]:
    return {gid for per_frame in dets.values() for gid, _ in per_frame.get(frame, [])}


def render_camera(img: np.ndarray, cam: str, boxes) -> np.ndarray:
    """One tile. Boxes are drawn after resizing, so numbers stay sharp."""
    h, w = img.shape[:2]
    tile = cv2.resize(img, (TILE_W, TILE_H), interpolation=cv2.INTER_AREA)
    scale = np.array([TILE_W / w, TILE_H / h] * 2)
    boxes = [(gid, *(int(v) for v in box * scale)) for gid, box in boxes]
    for gid, x1, y1, x2, y2 in boxes:
        cv2.rectangle(tile, (x1, y1), (x2, y2), id_color(gid), 2)
    taken: list[tuple[int, int, int]] = []
    for gid, x1, y1, _, _ in boxes:
        width = 14 * len(str(gid))
        x, y = min(max(x1, 0), TILE_W - width), max(y1, LABEL_H)
        # People close together: move the number down until it covers no other number.
        while any(abs(y - ty) < LABEL_H and x < tx + tw and tx < x + width for tx, ty, tw in taken):
            y += 1
        taken.append((x, y, width))
        draw_label(tile, str(gid), (x, y), id_color(gid), 0.6, 2)
    draw_label(tile, cam, (6, 8), (255, 255, 255), 0.5, 1)
    return tile


def render_panel(title: str, seen: list[int], visible: set[int], seconds: float) -> np.ndarray:
    """Ids in the order they appeared. Bright: on screen now, dark: not visible at the moment."""
    img = np.full((TILE_H, TILE_W, 3), 25, np.uint8)
    white = (255, 255, 255)
    cv2.putText(img, title, (12, 26), FONT, 0.62, white, 2, cv2.LINE_AA)
    cv2.putText(img, f"{seconds:5.1f} s    IDs so far: {len(seen)}", (12, 54), FONT, 0.6, white, 1, cv2.LINE_AA)
    cols = 10
    rows = max(5, -(-len(seen) // cols))
    cw, ch = (TILE_W - 24) // cols, min(48, (TILE_H - 76) // rows)
    for i, gid in enumerate(seen):
        x, y = 12 + i % cols * cw, 68 + i // cols * ch
        color = id_color(gid) if gid in visible else tuple(int(v * 0.35) for v in id_color(gid))
        cv2.rectangle(img, (x, y), (x + cw - 4, y + ch - 4), color, -1)
        cv2.putText(img, str(gid), (x + 6, y + ch // 2 + 4), FONT, 0.5, (0, 0, 0) if gid in visible else white, 1,
                    cv2.LINE_AA)
    return img


def render_frame(images, dets, title: str, seen: list[int], frame: int, seconds: float) -> np.ndarray:
    tiles = [render_camera(img, cam, dets[cam].get(frame, [])) for cam, img in images.items()]
    tiles.append(render_panel(title, seen, ids_in(dets, frame), seconds))
    return np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:])])


def open_video(path: Path, fps: float, crf: int) -> subprocess.Popen:
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
           "-s", f"{4 * TILE_W}x{2 * TILE_H}", "-r", f"{fps:g}", "-i", "-", "-c:v", "libx264", "-preset", "medium",
           "-crf", str(crf), "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/chirla.yaml")
    p.add_argument("--recording", help="e.g. seq_004 (default: config)")
    p.add_argument("--tracks-dir", nargs="+", help="default: outputs/global_tracks/<recording>")
    p.add_argument("--title", nargs="+", help="text for each --tracks-dir (default: its path)")
    p.add_argument("--start", type=int, default=1, help="first video frame, 1-based like the labels")
    p.add_argument("--seconds", type=float, default=75)
    p.add_argument("--still", type=int, help="video frame for a picture that compares all --tracks-dir")
    p.add_argument("--out-dir", default="outputs/visuals")
    p.add_argument("--crf", type=int, default=25)
    p.add_argument("--no-video", action="store_true")
    args = p.parse_args()

    cfg = load_config(args.config, args.recording)
    if len(cfg.cameras) != 7:
        p.error(f"expected 7 cameras, {args.config} has {len(cfg.cameras)}")
    dirs = args.tracks_dir or [str(cfg.output_dir("global_tracks"))]
    titles = args.title or dirs
    if len(titles) != len(dirs):
        p.error("give one --title per --tracks-dir")
    for d in dirs:
        if not any((Path(d) / f"{cam}.txt").exists() for cam in cfg.cameras):
            p.error(f"no track files (<cam>.txt) in {d}")
    step = cfg.frame_step
    first = args.start + (1 - args.start) % step  # next sampled frame
    frames = [f for f in range(first, args.start + int(args.seconds * VIDEO_FPS), step)
              if any(frame_image_path(d, f).exists() for d in cfg.cameras.values())]
    if not frames:
        p.error("no frames in this part, run scripts/prepare_chirla.py first")
    if args.still is not None and args.still not in frames:
        p.error(f"--still must be a sampled frame between {frames[0]} and {frames[-1]}")

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    dets = [load_mot(Path(d), list(cfg.cameras)) for d in dirs]
    seen: list[list[int]] = [[] for _ in dirs]
    name = f"{cfg.recording}_{frames[0]}"
    paths = [out / f"{name}_{i + 1}.mp4" for i in range(len(dirs))]
    videos = [] if args.no_video else [open_video(path, VIDEO_FPS / step, args.crf) for path in paths]
    blank = np.zeros((TILE_H, TILE_W, 3), np.uint8)
    for frame in frames:
        for s, d in zip(seen, dets):
            s += sorted(ids_in(d, frame) - set(s))
        if args.no_video and frame != args.still:
            continue
        images = {}
        for cam, folder in cfg.cameras.items():
            img = cv2.imread(str(frame_image_path(folder, frame)))
            images[cam] = blank if img is None else img  # a camera can stop a few frames early
        views = [render_frame(images, d, t, s, frame, (frame - frames[0]) / VIDEO_FPS)
                 for d, t, s in zip(dets, titles, seen)]
        for video, view in zip(videos, views):
            video.stdin.write(view.tobytes())
        if frame == args.still:
            path = out / f"{name}_still_{frame}.jpg"
            line = np.full((8, views[0].shape[1], 3), 255, np.uint8)
            picture = np.vstack([part for view in views for part in (line, view)][1:])
            cv2.imwrite(str(path), picture, [cv2.IMWRITE_JPEG_QUALITY, 90])
            print(path)
    for video, path, s in zip(videos, paths, seen):
        video.stdin.close()
        if video.wait() != 0:
            raise RuntimeError(f"ffmpeg failed for {path}")
        print(f"{path}: {path.stat().st_size / 1e6:.1f} MB, {len(s)} ids")


if __name__ == "__main__":
    main()
