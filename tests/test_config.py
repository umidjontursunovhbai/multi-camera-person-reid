from pathlib import Path

from reid.config import load_config


def test_load_config():
    cfg = load_config(Path(__file__).parents[1] / "configs" / "wildtrack.yaml")
    assert set(cfg.cameras) == {f"C{i}" for i in range(1, 8)}
    assert 0 < cfg.match_threshold < 1
