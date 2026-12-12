"""ByteTrack (Roboflow `trackers` package, Apache 2.0) for worker boxes only."""

import numpy as np
import supervision as sv
from trackers import ByteTrackTracker


class WorkerTracker:
    def __init__(self, fps, high_score=0.5):
        # high_score: detections at or above it are "high confidence" (first
        # matching round and new tracks); lower ones are only used in the second
        # round to keep partly hidden workers on their existing track.
        self.tracker = ByteTrackTracker(
            frame_rate=fps,
            track_activation_threshold=high_score,
            high_conf_det_threshold=high_score,
        )

    def update(self, workers):
        """workers: list of (score, box) -> {track_id: (box, score)}.

        Tracks are reported once they are confirmed (seen in 2 frames in a row).
        IDs are shown from 1 upwards ("worker 1"), so 1 is added to ByteTrack's IDs.
        """
        xyxy = np.array([box for _, box in workers], dtype=float).reshape(-1, 4)
        scores = np.array([score for score, _ in workers], dtype=float)
        detections = sv.Detections(xyxy=xyxy, confidence=scores, class_id=np.zeros(len(workers), dtype=int))
        tracked = self.tracker.update(detections)
        return {
            int(track_id) + 1: (tuple(float(v) for v in box), float(score))
            for box, score, track_id in zip(tracked.xyxy, tracked.confidence, tracked.tracker_id)
            if track_id >= 0
        }
