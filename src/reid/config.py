from dataclasses import dataclass
from pathlib import Path

import yaml

DATASETS = ("wildtrack", "chirla")
LINKING = ("mean", "sets")


@dataclass
class Config:
    cameras: dict[str, Path]
    detector: str
    reid_model: str
    match_threshold: float
    tracker: str = "boosttrack"
    tracker_det_thresh: float = 0.3
    dataset: str = "wildtrack"
    annotations: Path = Path("data/wildtrack/Wildtrack_dataset/annotations_positions")
    recording: str | None = None  # CHIRLA only, e.g. seq_002
    videos: Path | None = None  # CHIRLA only, folder with the recording's camera_N_*.avi
    frame_step: int = 1  # CHIRLA only, every n-th video frame is used and scored
    linking: str = "mean"  # mean: one averaged embedding per track; sets: compare crops, two passes (link.py)
    crops_per_track: int = 40  # for linking "sets"

    def output_dir(self, name: str) -> Path:
        """outputs/<name>, with one subfolder per recording so recordings never share files."""
        return Path("outputs") / name / (self.recording or "")


def load_config(path: str | Path, recording: str | None = None) -> Config:
    """Read a YAML config. `{recording}` in paths becomes `recording` (default: the config's own)."""
    raw = yaml.safe_load(Path(path).read_text())
    if recording and "recording" not in raw:
        raise ValueError(f"{path} has no recordings, so recording {recording!r} cannot be used")
    recording = recording or raw.get("recording")
    dataset = raw.get("dataset", "wildtrack")
    if dataset not in DATASETS:
        raise ValueError(f"unknown dataset {dataset!r}, expected one of {DATASETS}")
    linking = raw.get("linking", "mean")
    if linking not in LINKING:
        raise ValueError(f"unknown linking {linking!r}, expected one of {LINKING}")

    crops_per_track = int(raw.get("crops_per_track", 40))
    if crops_per_track < 1:
        raise ValueError(f"crops_per_track must be at least 1, got {crops_per_track}")

    def to_path(p: str) -> Path:
        return Path(p.replace("{recording}", recording or "{recording}"))

    return Config(
        cameras={name: to_path(p) for name, p in raw["cameras"].items()},
        detector=raw["detector"],
        reid_model=raw["reid_model"],
        match_threshold=float(raw["match_threshold"]),
        tracker=raw.get("tracker", "boosttrack"),
        tracker_det_thresh=float(raw.get("tracker_det_thresh", 0.3)),
        dataset=dataset,
        annotations=to_path(raw["annotations"]) if "annotations" in raw else Config.annotations,
        recording=recording,
        videos=to_path(raw["videos"]) if "videos" in raw else None,
        frame_step=int(raw.get("frame_step", 1)),
        linking=linking,
        crops_per_track=crops_per_track,
    )
