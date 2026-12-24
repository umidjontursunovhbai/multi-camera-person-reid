"""Save every n-th video frame of one CHIRLA recording as <frame:08d>.jpg per camera.

Frame numbers are 1-based, like in the CHIRLA labels.
"""

import argparse
import json
from pathlib import Path

import cv2

from reid.config import load_config
from reid.evaluate import chirla_camera_file, is_sampled


def extract_frames(video: str | Path, out_dir: str | Path, step: int) -> int:
    """Write the sampled frames of a video and return how many frames it has in total."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if any(not is_sampled(int(p.stem), step) for p in out_dir.glob("*.jpg")):
        raise ValueError(f"{out_dir} holds frames of another frame_step, move them away first")
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise OSError(f"cannot open {video}")
    frame = 0
    while cap.grab():
        frame += 1
        if is_sampled(frame, step):
            ok, img = cap.retrieve()
            if not ok:
                raise OSError(f"cannot decode frame {frame} of {video}")
            if not cv2.imwrite(str(out_dir / f"{frame:08d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                raise OSError(f"cannot write frame {frame} to {out_dir}")
    cap.release()
    return frame


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/chirla.yaml")
    ap.add_argument("--recording", help="e.g. seq_004 (default: config)")
    args = ap.parse_args()

    cfg = load_config(args.config, args.recording)
    mismatch = []
    for cam, out_dir in cfg.cameras.items():
        n = extract_frames(chirla_camera_file(cfg.videos, cam, ".avi"), out_dir, cfg.frame_step)
        n_labels = len(json.loads(chirla_camera_file(cfg.annotations, cam, ".json").read_text()))
        print(f"{cam}: {n} video frames, {n_labels} labelled frames", flush=True)
        if n != n_labels:
            mismatch.append(cam)
    if mismatch:
        raise SystemExit(f"video and label frame counts differ: {', '.join(mismatch)}")


if __name__ == "__main__":
    main()
