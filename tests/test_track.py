from reid.track import write_mot


def test_write_mot(tmp_path):
    out = tmp_path / "sub" / "C1.txt"
    write_mot([(0, 3, 10.0, 20.0, 30.5, 40.25, 0.9), (5, 4, 1, 2, 3, 4, 0.5)], out)
    lines = out.read_text().splitlines()
    assert lines[0] == "0,3,10.00,20.00,30.50,40.25,0.9000,-1,-1,-1"
    assert lines[1].startswith("5,4,1.00,2.00,3.00,4.00,0.5000")
    assert len(lines) == 2
