"""Decide each worker's compliance from all of their sampled frames.

A frame is a tuple (visible, has_helmet, has_vest). Frames where the worker
is not clearly visible are ignored, so a hidden head is never a violation.
Outcomes: "green" (compliant), "red" (potential violation),
"orange" (verify manually).
"""


def item_status(share, present_share, missing_share):
    """'present', 'missing' or 'unsure' from the share of frames with the item."""
    if share >= present_share:
        return "present"
    if share <= missing_share:
        return "missing"
    return "unsure"


def decide(frames, min_visible_frames, present_share, missing_share):
    """Outcome for one tracked worker."""
    visible = [frame for frame in frames if frame[0]]
    if len(visible) < min_visible_frames:
        return "orange"

    statuses = []
    for item in (1, 2):  # 1 = helmet, 2 = vest
        share = sum(1 for frame in visible if frame[item]) / len(visible)
        statuses.append(item_status(share, present_share, missing_share))

    if "missing" in statuses:
        return "red"
    if statuses == ["present", "present"]:
        return "green"
    return "orange"


def live_colour(frames, window, min_visible_frames, present_share, missing_share):
    """Colour shown while the video plays: the decision over the last frames only."""
    return decide(frames[-window:], min_visible_frames, present_share, missing_share)
