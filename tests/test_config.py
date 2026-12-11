from pathlib import Path

from reid.config import load_config


def test_load_config():
    cfg = load_config(Path(__file__).parents[1] / "configs" / "wildtrack.yaml")
    assert set(cfg.cameras) == {f"C{i}" for i in range(1, 8)}
    assert 0 < cfg.match_threshold < 1


def test_tracker_fields(tmp_path):
    cfg = load_config(Path(__file__).parents[1] / "configs" / "wildtrack.yaml")
    assert cfg.tracker in {"boosttrack", "bytetrack"}
    assert 0 < cfg.tracker_det_thresh < 1
    # Older configs without tracker keys fall back to BoostTrack defaults.
    p = tmp_path / "c.yaml"
    p.write_text("cameras: {C1: x}\ndetector: d.pt\nreid_model: r.pt\nmatch_threshold: 0.7\n")
    old = load_config(p)
    assert (old.tracker, old.tracker_det_thresh) == ("boosttrack", 0.3)
