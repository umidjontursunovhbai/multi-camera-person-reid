import sys
import types

import pytest

from reid.track import make_tracker, write_mot


def test_write_mot(tmp_path):
    out = tmp_path / "sub" / "C1.txt"
    write_mot([(0, 3, 10.0, 20.0, 30.5, 40.25, 0.9), (5, 4, 1, 2, 3, 4, 0.5)], out)
    lines = out.read_text().splitlines()
    assert lines[0] == "0,3,10.00,20.00,30.50,40.25,0.9000,-1,-1,-1"
    assert lines[1].startswith("5,4,1.00,2.00,3.00,4.00,0.5000")
    assert len(lines) == 2


@pytest.fixture
def fake_boxmot(monkeypatch):
    """Stand-in for boxmot that records constructor arguments (no GPU or weights needed)."""
    m = types.ModuleType("boxmot")

    def rec(kind):
        return lambda *a, **k: (kind, a, k)

    for kind in ("ByteTrack", "BoostTrack", "BoostTrackConfig", "ReIDConfig"):
        setattr(m, kind, rec(kind))
    monkeypatch.setitem(sys.modules, "boxmot", m)
    return m


def test_make_tracker_boosttrack(fake_boxmot):
    kind, args, kw = make_tracker("boosttrack", det_thresh=0.4, reid_model="osnet_x1_0_msmt17.pt", device=1)
    assert kind == "BoostTrack"
    assert args[0] == ("BoostTrackConfig", (), {"det_thresh": 0.4, "use_cmc": False})
    reid = kw["reid"]
    assert reid[0] == "ReIDConfig"
    assert reid[2] == {"model": "weights/osnet_x1_0_msmt17.pt", "device": "cuda:1", "precision": "fp32",
                       "allow_download": False}


def test_make_tracker_bytetrack(fake_boxmot):
    assert make_tracker("bytetrack")[0] == "ByteTrack"


def test_make_tracker_unknown(fake_boxmot):
    with pytest.raises(ValueError):
        make_tracker("sort")
