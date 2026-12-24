"""Run per-camera detection and tracking on all cameras in a config."""

import argparse
from pathlib import Path

import cv2

from reid.config import load_config
from reid.track import draw_tracks, track_camera, write_mot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/wildtrack.yaml")
    ap.add_argument("--recording", help="CHIRLA recording, e.g. seq_004 (default: config)")
    ap.add_argument("--out", help="default: outputs/tracks, plus /<recording> for CHIRLA")
    ap.add_argument("--samples", help="where to save sample frames (default: assets, or outputs/samples/<recording>)")
    ap.add_argument("--sample-cams", default="C1,C4,C7")
    ap.add_argument("--sample-frame", type=int, default=1000)
    ap.add_argument("--tracker", choices=["boosttrack", "bytetrack"], help="default: config")
    args = ap.parse_args()

    from ultralytics import YOLO

    cfg = load_config(args.config, args.recording)
    out_dir = Path(args.out) if args.out else cfg.output_dir("tracks")
    samples_dir = Path(args.samples) if args.samples else cfg.output_dir("samples") if cfg.recording else Path("assets")
    detector = YOLO(cfg.detector)
    tracker = args.tracker or cfg.tracker
    print(f"tracker: {tracker}")
    sample_cams = set(args.sample_cams.split(","))
    for cam, cam_dir in cfg.cameras.items():
        def on_frame(idx, img, tracks, cam=cam):
            if cam in sample_cams and idx == args.sample_frame:
                out = draw_tracks(img.copy(), tracks)
                out = cv2.resize(out, (960, 540))
                samples_dir.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(f"{samples_dir}/tracks_{cam}.jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 80])

        rows, fps = track_camera(cam_dir, detector, on_frame=on_frame, tracker=tracker,
                                 det_thresh=cfg.tracker_det_thresh, reid_model=cfg.reid_model)
        write_mot(rows, out_dir / f"{cam}.txt")
        ids = len({r[1] for r in rows})
        print(f"{cam}: {fps:.1f} FPS, {len(rows)} boxes, {ids} track IDs")


if __name__ == "__main__":
    main()
