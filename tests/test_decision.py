from wsm.decision import decide, item_status, live_colour

RULES = dict(min_visible_frames=5, present_share=0.70, missing_share=0.30)


def test_item_status_thresholds():
    assert item_status(0.70, 0.70, 0.30) == "present"
    assert item_status(0.30, 0.70, 0.30) == "missing"
    assert item_status(0.50, 0.70, 0.30) == "unsure"


def test_compliant_worker_is_green():
    frames = [(True, True, True)] * 10
    assert decide(frames, **RULES) == "green"


def test_missing_helmet_is_red():
    frames = [(True, False, True)] * 10
    assert decide(frames, **RULES) == "red"


def test_too_few_visible_frames_is_orange():
    frames = [(True, False, False)] * 4 + [(False, False, False)] * 20
    assert decide(frames, **RULES) == "orange"


def test_hidden_frames_are_not_counted_as_missing():
    frames = [(True, True, True)] * 6 + [(False, False, False)] * 30
    assert decide(frames, **RULES) == "green"


def test_mixed_evidence_is_orange():
    frames = [(True, True, True)] * 5 + [(True, False, True)] * 5
    assert decide(frames, **RULES) == "orange"


def test_one_missed_detection_does_not_flip_the_outcome():
    frames = [(True, True, True)] * 9 + [(True, False, True)]
    assert decide(frames, **RULES) == "green"


def test_live_colour_uses_the_last_frames_only():
    frames = [(True, False, True)] * 10 + [(True, True, True)] * 10
    assert live_colour(frames, window=10, **RULES) == "green"
    assert decide(frames, **RULES) == "orange"
