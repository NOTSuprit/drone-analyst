import pytest
from conftest import make_video
from ingestion.video import extract_frames, video_metadata


def test_metadata(tmp_path):
    p = make_video(tmp_path / "v.mp4", seconds=10, fps=10, size=(320, 180))
    m = video_metadata(p)
    assert (m["width"], m["height"]) == (320, 180)
    assert m["fps"] == pytest.approx(10, abs=0.1) and m["duration_s"] == pytest.approx(10, abs=0.2)


def test_extraction_preserves_timestamps(tmp_path):
    p = make_video(tmp_path / "v.mp4", seconds=10, fps=10)
    frames, used = extract_frames(p, tmp_path / "f", interval_s=2, start_epoch=1_000.0)
    assert used == pytest.approx(2.0, abs=0.1) and len(frames) == 5
    for f in frames:                                         # ts = start + frame_index/fps, from the original video
        assert f["ts"] == pytest.approx(1_000.0 + int(f["frame_id"][1:]) / 10, abs=1e-6)
        assert f["video_t"] == pytest.approx(int(f["frame_id"][1:]) / 10)
    assert [round(f["video_t"]) for f in frames] == [0, 2, 4, 6, 8]


def test_max_frames_widens_interval(tmp_path):
    p = make_video(tmp_path / "v.mp4", seconds=10, fps=10)
    frames, used = extract_frames(p, tmp_path / "f", interval_s=0.5, max_frames=4)
    assert len(frames) == 4 and used >= 2.4


def test_resize_keeps_aspect(tmp_path):
    p = make_video(tmp_path / "v.mp4", seconds=2, fps=10, size=(640, 360))
    frames, _ = extract_frames(p, tmp_path / "f", interval_s=1, max_width=320)
    assert (frames[0]["width"], frames[0]["height"]) == (320, 180)


def test_bad_video(tmp_path):
    (tmp_path / "x.mp4").write_bytes(b"not a video")
    with pytest.raises(ValueError):
        video_metadata(tmp_path / "x.mp4")
