"""Evaluation of tracking and per-worker decisions against the Site Video Set.

Frames are dicts {frame_number: {track_id: (x1, y1, x2, y2)}}. Only frames
the pipeline analysed (every frame_step-th frame) are compared.
"""

import numpy as np
from scipy.optimize import linear_sum_assignment

from wsm.cvat import OUTCOME_COLOUR


def iou(a, b):
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    inter = max(0.0, width) * max(0.0, height)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match(gt, pred, threshold):
    """Best one-to-one pairs (gt_id, pred_id) with IoU >= threshold."""
    gt_ids, pred_ids = list(gt), list(pred)
    if not gt_ids or not pred_ids:
        return []
    overlap = np.array([[iou(gt[g], pred[p]) for p in pred_ids] for g in gt_ids])
    rows, cols = linear_sum_assignment(-overlap)
    return [(gt_ids[r], pred_ids[c]) for r, c in zip(rows, cols) if overlap[r, c] >= threshold]


def clear_mot(gt_frames, pred_frames, threshold=0.5):
    """MOTA, misses, false positives and ID switches (CLEAR MOT rules).

    A worker keeps its previous match while the boxes still overlap; an ID
    switch is counted when a ground-truth worker is matched to a different
    predicted track than last time.
    """
    misses = false_pos = switches = gt_count = 0
    last = {}
    for frame in sorted(set(gt_frames) | set(pred_frames)):
        gt, pred = gt_frames.get(frame, {}), pred_frames.get(frame, {})
        gt_count += len(gt)
        pairs = []
        for g in gt:
            p = last.get(g)
            if p in pred and p not in {q for _, q in pairs} and iou(gt[g], pred[p]) >= threshold:
                pairs.append((g, p))
        kept_g, kept_p = {g for g, _ in pairs}, {p for _, p in pairs}
        rest = match({g: b for g, b in gt.items() if g not in kept_g},
                     {p: b for p, b in pred.items() if p not in kept_p}, threshold)
        for g, p in rest:
            if g in last and last[g] != p:
                switches += 1
            last[g] = p
        matched = len(pairs) + len(rest)
        misses += len(gt) - matched
        false_pos += len(pred) - matched
    mota = 1 - (misses + false_pos + switches) / gt_count if gt_count else None
    return {"MOTA": mota, "misses": misses, "false_positives": false_pos, "id_switches": switches, "gt_boxes": gt_count}


def id_assignment(gt_frames, pred_frames, threshold=0.5):
    """IDF1 and the best one-to-one pairing of ground-truth workers with predicted tracks.

    A pair's score is the number of frames in which their boxes overlap.
    """
    gt_ids = sorted({g for boxes in gt_frames.values() for g in boxes})
    pred_ids = sorted({p for boxes in pred_frames.values() for p in boxes})
    gt_total = sum(len(boxes) for boxes in gt_frames.values())
    pred_total = sum(len(boxes) for boxes in pred_frames.values())
    if not gt_ids or not pred_ids:
        return {"IDF1": 0.0 if gt_total + pred_total else None, "pairs": {}}
    overlap_frames = np.zeros((len(gt_ids), len(pred_ids)))
    g_index = {g: i for i, g in enumerate(gt_ids)}
    p_index = {p: i for i, p in enumerate(pred_ids)}
    for frame, gt in gt_frames.items():
        pred = pred_frames.get(frame, {})
        for g, gbox in gt.items():
            for p, pbox in pred.items():
                if iou(gbox, pbox) >= threshold:
                    overlap_frames[g_index[g], p_index[p]] += 1
    rows, cols = linear_sum_assignment(-overlap_frames)
    id_true_pos = overlap_frames[rows, cols].sum()
    pairs = {gt_ids[r]: pred_ids[c] for r, c in zip(rows, cols) if overlap_frames[r, c] > 0}
    return {"IDF1": 2 * id_true_pos / (gt_total + pred_total), "pairs": pairs}


def worker_scores(outcomes, pairs, predicted):
    """Per-worker decision quality.

    outcomes: {gt worker id: outcome}; pairs: {gt id: pred id};
    predicted: {pred id: colour}. Workers with no matching track count as wrong.
    """
    confusion = {}
    correct = 0
    for g, outcome in outcomes.items():
        expected = OUTCOME_COLOUR[outcome]
        got = predicted.get(pairs.get(g), "missed")
        confusion[f"{expected}->{got}"] = confusion.get(f"{expected}->{got}", 0) + 1
        correct += expected == got
    expected_red = [g for g, o in outcomes.items() if OUTCOME_COLOUR[o] == "red"]
    found_red = [g for g in expected_red if predicted.get(pairs.get(g)) == "red"]
    predicted_red = [p for p, colour in predicted.items() if colour == "red"]
    true_red = [p for p in predicted_red if any(pairs.get(g) == p for g in expected_red)]
    total = len(outcomes)
    return {
        "workers": total,
        "accuracy": correct / total if total else None,
        "violation_recall": len(found_red) / len(expected_red) if expected_red else None,
        "violation_precision": len(true_red) / len(predicted_red) if predicted_red else None,
        "orange_share": sum(1 for g in outcomes if predicted.get(pairs.get(g)) == "orange") / total if total else None,
        "confusion": confusion,
    }


def frame_label(state):
    """Label a single frame on its own (the image-based approach)."""
    visible, has_helmet, has_vest = state
    if not visible:
        return "orange"
    return "green" if has_helmet and has_vest else "red"


def label_changes(labels):
    return sum(1 for before, after in zip(labels, labels[1:]) if before != after)


def frame_vs_track(outcomes, pairs, tracks):
    """Key experiment: per-frame labels vs the smoothed per-track labels.

    tracks: {pred id: {"frames": [...], "live": [...]}} from analyse_video.
    Reports, for each method, label changes per worker and the share of
    frames whose label agrees with the worker's true outcome.
    """
    stats = {"frame_level": {"changes": [], "agree": [], "frames": 0},
             "track_level": {"changes": [], "agree": [], "frames": 0}}
    for g, outcome in outcomes.items():
        p = pairs.get(g)
        if p not in tracks:
            continue
        expected = OUTCOME_COLOUR[outcome]
        methods = {"frame_level": [frame_label(s) for s in tracks[p]["frames"]], "track_level": tracks[p]["live"]}
        for name, labels in methods.items():
            stats[name]["changes"].append(label_changes(labels))
            stats[name]["agree"].append(sum(1 for label in labels if label == expected))
            stats[name]["frames"] += len(labels)
    report = {}
    for name, s in stats.items():
        report[name] = {
            "label_changes_per_worker": float(np.mean(s["changes"])) if s["changes"] else None,
            "frames_agreeing_with_truth": sum(s["agree"]) / s["frames"] if s["frames"] else None,
        }
    return report
