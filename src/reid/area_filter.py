"""Drop tracked boxes whose foot point projects outside the WILDTRACK ground area."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from reid.embed import read_mot
from reid.geometry import Camera, foot_to_ground, in_area, load_calibrations
from reid.track import write_mot


def filter_rows(rows, camera: Camera, margin: float = 0.5) -> np.ndarray:
    """Keep MOT rows (frame, id, x, y, w, h, ...) whose box bottom-center is inside the area + margin."""
    rows = np.asarray(rows, np.float64)
    if rows.size == 0:
        return rows.reshape(0, rows.shape[1] if rows.ndim == 2 else 10)
    x, y, w, h = rows[:, 2], rows[:, 3], rows[:, 4], rows[:, 5]
    xy = foot_to_ground(camera, np.column_stack([x, y, x + w, y + h]))
    return rows[in_area(xy, margin)]


def main() -> None:
    import argparse

    p = argparse.ArgumentParser(description="Keep only tracks inside the WILDTRACK ground area")
    p.add_argument("--config", default="configs/wildtrack.yaml")
    p.add_argument("--in", dest="in_dir", default="outputs/tracks")
    p.add_argument("--out", dest="out_dir", default="outputs/tracks_area")
    p.add_argument("--margin", type=float, default=0.5)
    args = p.parse_args()

    raw = yaml.safe_load(Path(args.config).read_text())
    cams = load_calibrations(raw["calibrations"])
    for cam, camera in cams.items():
        src = Path(args.in_dir) / f"{cam}.txt"
        if not src.exists():
            print(f"{cam}: missing {src}")
            continue
        rows = read_mot(src)
        kept = filter_rows(rows, camera, args.margin)
        write_mot(kept[:, :7], Path(args.out_dir) / f"{cam}.txt")
        print(f"{cam}: kept {len(kept)} / {len(rows)}")


if __name__ == "__main__":
    main()
