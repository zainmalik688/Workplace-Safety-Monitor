import pytest

pytest.importorskip("scipy")

from wsm.evaluation import (  # noqa: E402
    clear_mot, frame_label, frame_vs_track, id_assignment, iou, label_changes, worker_scores,
)

A = (0, 0, 10, 10)
B = (100, 0, 110, 10)


def test_iou():
    assert iou(A, A) == 1.0
    assert iou(A, B) == 0.0
    assert iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(1 / 3)


def test_perfect_tracking():
    gt = {f: {1: A, 2: B} for f in range(5)}
    pred = {f: {7: A, 8: B} for f in range(5)}
    assert clear_mot(gt, pred)["MOTA"] == 1.0
    result = id_assignment(gt, pred)
    assert result["IDF1"] == 1.0
    assert result["pairs"] == {1: 7, 2: 8}


def test_id_switch_is_counted():
    gt = {f: {1: A} for f in range(6)}
    pred = {f: ({7: A} if f < 3 else {9: A}) for f in range(6)}  # tracker gave a new ID halfway
    mot = clear_mot(gt, pred)
    assert mot["id_switches"] == 1
    assert mot["MOTA"] == pytest.approx(1 - 1 / 6)
    assert id_assignment(gt, pred)["IDF1"] == pytest.approx(0.5)


def test_misses_and_false_positives():
    gt = {0: {1: A}, 1: {1: A}}
    pred = {0: {}, 1: {5: A, 6: B}}
    mot = clear_mot(gt, pred)
    assert (mot["misses"], mot["false_positives"]) == (1, 1)


def test_worker_scores():
    outcomes = {1: "compliant", 2: "missing_helmet", 3: "cannot_verify", 4: "missing_vest"}
    pairs = {1: 10, 2: 20, 3: 30}            # worker 4 was never tracked
    predicted = {10: "green", 20: "red", 30: "red", 99: "red"}  # 99: a false track
    scores = worker_scores(outcomes, pairs, predicted)
    assert scores["accuracy"] == 0.5
    assert scores["violation_recall"] == 0.5
    assert scores["violation_precision"] == pytest.approx(1 / 3)
    assert scores["confusion"]["red->missed"] == 1


def test_frame_label_and_changes():
    assert frame_label((False, True, True)) == "orange"
    assert frame_label((True, True, False)) == "red"
    assert label_changes(["green", "red", "red", "green"]) == 2


def test_track_level_labels_change_less_than_frame_level():
    frames = [(True, True, True)] * 3 + [(True, False, True)] + [(True, True, True)] * 3
    tracks = {10: {"frames": frames, "live": ["orange"] * 4 + ["green"] * 3}}
    report = frame_vs_track({1: "compliant"}, {1: 10}, tracks)
    assert report["frame_level"]["label_changes_per_worker"] == 2
    assert report["track_level"]["label_changes_per_worker"] == 1
