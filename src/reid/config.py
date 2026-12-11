from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass
class Config:
    cameras: dict[str, Path]
    detector: str
    reid_model: str
    match_threshold: float
    tracker: str = "boosttrack"
    tracker_det_thresh: float = 0.3


def load_config(path: str | Path) -> Config:
    raw = yaml.safe_load(Path(path).read_text())
    return Config(
        cameras={name: Path(p) for name, p in raw["cameras"].items()},
        detector=raw["detector"],
        reid_model=raw["reid_model"],
        match_threshold=float(raw["match_threshold"]),
        tracker=raw.get("tracker", "boosttrack"),
        tracker_det_thresh=float(raw.get("tracker_det_thresh", 0.3)),
    )
