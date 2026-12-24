from pathlib import Path

import pytest

from reid.config import load_config


def test_load_config():
    cfg = load_config(Path(__file__).parents[1] / "configs" / "wildtrack.yaml")
    assert set(cfg.cameras) == {f"C{i}" for i in range(1, 8)}
    assert 0 < cfg.match_threshold < 1
    assert cfg.linking == "mean"


def test_tracker_fields(tmp_path):
    cfg = load_config(Path(__file__).parents[1] / "configs" / "wildtrack.yaml")
    assert cfg.tracker in {"boosttrack", "bytetrack"}
    assert 0 < cfg.tracker_det_thresh < 1
    # Older configs without tracker keys fall back to BoostTrack defaults.
    p = tmp_path / "c.yaml"
    p.write_text("cameras: {C1: x}\ndetector: d.pt\nreid_model: r.pt\nmatch_threshold: 0.7\n")
    old = load_config(p)
    assert (old.tracker, old.tracker_det_thresh) == ("boosttrack", 0.3)
    # and to WILDTRACK, using every frame.
    assert (old.dataset, old.frame_step) == ("wildtrack", 1)


def test_chirla_config_recording():
    path = Path(__file__).parents[1] / "configs" / "chirla.yaml"
    cfg = load_config(path)
    assert (cfg.dataset, cfg.recording, cfg.frame_step) == ("chirla", "seq_002", 3)
    assert cfg.linking == "sets"
    assert set(cfg.cameras) == {f"C{i}" for i in range(1, 8)}
    assert cfg.cameras["C1"] == Path("data/chirla/frames/seq_002/C1")
    other = load_config(path, "seq_004")
    assert other.recording == "seq_004"
    assert other.cameras["C7"] == Path("data/chirla/frames/seq_004/C7")
    assert other.annotations == Path("data/chirla/annotations/seq_004")
    assert other.videos == Path("data/chirla/videos/seq_004")


def test_unknown_dataset(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("dataset: nope\ncameras: {C1: x}\ndetector: d.pt\nreid_model: r.pt\nmatch_threshold: 0.7\n")
    with pytest.raises(ValueError, match="nope"):
        load_config(p)


def test_output_dirs():
    configs = Path(__file__).parents[1] / "configs"
    assert load_config(configs / "wildtrack.yaml").output_dir("tracks") == Path("outputs/tracks")
    assert load_config(configs / "chirla.yaml", "seq_004").output_dir("tracks") == Path("outputs/tracks/seq_004")


def test_recording_needs_a_recording_config():
    with pytest.raises(ValueError, match="seq_004"):
        load_config(Path(__file__).parents[1] / "configs" / "wildtrack.yaml", "seq_004")


def test_crops_per_track_must_be_positive(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("cameras: {C1: x}\ndetector: d.pt\nreid_model: r.pt\nmatch_threshold: 0.7\n"
                 "linking: sets\ncrops_per_track: 0\n")
    with pytest.raises(ValueError, match="crops_per_track"):
        load_config(p)
