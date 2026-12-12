from wsm.config import load_config
from wsm.pipeline import frame_states, frame_step, missing_spans, split_detections, summarise

CONFIG = load_config()


def test_frame_step_samples_about_5_fps():
    assert frame_step(25, 5) == 5
    assert frame_step(30, 5) == 6
    assert frame_step(4, 5) == 1


def test_low_score_helmets_are_ignored_but_all_workers_kept():
    detections = [(1, 0.2, (0, 0, 10, 10)), (2, 0.3, (0, 0, 5, 5)), (2, 0.9, (1, 1, 5, 5)), (3, 0.8, (0, 3, 9, 8))]
    workers, helmets, vests = split_detections(detections, 0.5)
    assert len(workers) == 1 and len(helmets) == 1 and len(vests) == 1


def test_small_or_unsure_workers_are_not_visible():
    tracked = {
        1: ((0, 0, 100, 400), 0.9),   # tall and confident
        2: ((200, 0, 230, 40), 0.9),  # only 40 px tall
        3: ((400, 0, 500, 400), 0.3), # low detector score
    }
    states = frame_states(tracked, [(20, 10, 80, 70)], [], CONFIG)
    assert states[1] == (True, True, False)
    assert states[2][0] is False
    assert states[3][0] is False


def test_missing_spans_skip_hidden_frames_and_split_on_long_gaps():
    times = [0, 1, 2, 3, 4, 10, 11]
    frames = [
        (True, True, True),
        (True, False, True),
        (False, False, False),  # hidden: does not end the span
        (True, False, True),
        (True, True, True),     # helmet back: span ends
        (True, False, True),
        (True, False, True),
    ]
    assert missing_spans(times, frames, 1, max_gap=2.0) == [(1, 3), (10, 11)]


def test_summary_gives_one_result_per_worker():
    tracks = {
        1: {"times": [0.2 * i for i in range(10)], "frames": [(True, True, True)] * 10},
        2: {"times": [0.2 * i for i in range(10)], "frames": [(True, False, True)] * 10},
        3: {"times": [0.0, 0.2], "frames": [(True, True, True)] * 2},
    }
    results = {r["worker_id"]: r for r in summarise(tracks, CONFIG)}
    assert results[1]["outcome"] == "Compliant"
    assert results[2]["outcome"] == "Potential violation"
    assert results[2]["helmet_missing"] == [(0.0, 1.8)]
    assert results[3]["outcome"] == "Verify manually"
