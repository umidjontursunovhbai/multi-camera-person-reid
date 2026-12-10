from pathlib import Path

from reid.config import load_config


def test_load_config():
    cfg = load_config(Path(__file__).parents[1] / "configs" / "wildtrack.yaml")
    assert set(cfg.cameras) == {"C1", "C2", "C3"}
    assert 0 < cfg.match_threshold < 1
