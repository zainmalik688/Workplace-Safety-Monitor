"""Run the whole video pipeline on a small generated video.

A fake detector and the real ByteTrack are used, so no trained model is
needed. Skipped if OpenCV, imageio or supervision are not installed.
"""

import pytest

cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")
pytest.importorskip("imageio_ffmpeg")
pytest.importorskip("supervision")

from wsm.config import load_config  # noqa: E402
from wsm.pipeline import analyse_video  # noqa: E402


def make_video(path, seconds=4, fps=25, size=(640, 360)):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for i in range(seconds * fps):
        frame = np.full((size[1], size[0], 3), 90, dtype=np.uint8)
        cv2.putText(frame, str(i), (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        writer.write(frame)
    writer.release()


def fake_detect(frame):
    """Two workers walking right: worker A wears a helmet, worker B does not."""
    fake_detect.calls += 1
    x = 2 * fake_detect.calls
    return [
        (1, 0.95, (40 + x, 50, 120 + x, 330)),           # worker A
        (2, 0.90, (60 + x, 52, 100 + x, 100)),           # helmet on A's head
        (3, 0.85, (50 + x, 120, 110 + x, 220)),          # vest on A
        (1, 0.92, (400 + x, 50, 480 + x, 330)),          # worker B
        (3, 0.88, (410 + x, 120, 470 + x, 220)),         # vest on B, no helmet
    ]


def test_pipeline_end_to_end(tmp_path):
    fake_detect.calls = 0
    video = tmp_path / "site.mp4"
    output = tmp_path / "annotated.mp4"
    make_video(video)

    result = analyse_video(video, fake_detect, load_config(), output_path=output)

    assert result["sampled_fps"] == 5.0
    assert fake_detect.calls == 20  # 4 s at 5 fps
    outcomes = sorted(worker["outcome"] for worker in result["workers"])
    assert outcomes == ["Compliant", "Potential violation"]
    violator = next(w for w in result["workers"] if w["colour"] == "red")
    assert violator["helmet_missing"] and not violator["vest_missing"]
    assert output.exists() and output.stat().st_size > 0
