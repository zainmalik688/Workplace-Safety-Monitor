"""Video pipeline: sample frames -> detect -> track -> associate -> decide.

The small functions at the top are pure (no video, no model) so they are
easy to test. analyse_video() at the bottom does the video work.
"""

from wsm.association import associate
from wsm.decision import decide, live_colour

OUTCOMES = {"green": "Compliant", "red": "Potential violation", "orange": "Verify manually"}
COLOURS_RGB = {"green": (46, 139, 71), "red": (192, 57, 43), "orange": (230, 126, 34)}
WORKER, HELMET, VEST = 1, 2, 3


def frame_step(video_fps, sample_fps):
    """Use every n-th frame so that about sample_fps frames per second are analysed."""
    return max(1, round(video_fps / sample_fps))


def split_detections(detections, score_threshold):
    """All workers (for the tracker) plus confident helmets and vests."""
    workers = [(score, box) for label, score, box in detections if label == WORKER]
    helmets = [box for label, score, box in detections if label == HELMET and score >= score_threshold]
    vests = [box for label, score, box in detections if label == VEST and score >= score_threshold]
    return workers, helmets, vests


def frame_states(tracked, helmets, vests, config):
    """{track_id: (box, score)} -> {track_id: (visible, has_helmet, has_vest)}.

    A worker is "clearly visible" when the box is tall enough and the
    detector is confident; otherwise the frame is ignored by the decision.
    """
    assoc = config["association"]
    boxes = {track_id: box for track_id, (box, _) in tracked.items()}
    has_helmet = associate(boxes, helmets, *assoc["head_band"], assoc["helmet_min_overlap"])
    has_vest = associate(boxes, vests, *assoc["torso_band"], assoc["vest_min_overlap"])
    states = {}
    for track_id, (box, score) in tracked.items():
        tall_enough = box[3] - box[1] >= assoc["min_worker_height_px"]
        confident = score >= config["detector"]["score_threshold"]
        states[track_id] = (tall_enough and confident, has_helmet[track_id], has_vest[track_id])
    return states


def missing_spans(times, frames, item, max_gap):
    """Time spans (start_s, end_s) when the worker was visible without the item.

    item: 1 = helmet, 2 = vest (position in the frame tuple). Hidden frames
    are skipped; a gap longer than max_gap seconds starts a new span.
    """
    spans = []
    start = last = None
    for t, frame in zip(times, frames):
        if not frame[0]:
            continue
        if frame[item]:
            if start is not None:
                spans.append((start, last))
                start = None
            continue
        if start is not None and t - last > max_gap:
            spans.append((start, last))
            start = None
        if start is None:
            start = t
        last = t
    if start is not None:
        spans.append((start, last))
    return spans


def rounded(spans):
    return [(round(start, 2), round(end, 2)) for start, end in spans]


def share(frames, item):
    visible = [frame for frame in frames if frame[0]]
    if not visible:
        return None
    return sum(1 for frame in visible if frame[item]) / len(visible)


def summarise(tracks, config):
    """{track_id: {"times": [...], "frames": [...]}} -> one result per worker."""
    rules = config["decision"]
    results = []
    for track_id in sorted(tracks):
        times, frames = tracks[track_id]["times"], tracks[track_id]["frames"]
        colour = decide(frames, rules["min_visible_frames"], rules["present_share"], rules["missing_share"])
        results.append({
            "worker_id": track_id,
            "colour": colour,
            "outcome": OUTCOMES[colour],
            "first_seen_s": round(times[0], 2),
            "last_seen_s": round(times[-1], 2),
            "visible_frames": sum(1 for frame in frames if frame[0]),
            "helmet_share": share(frames, 1),
            "vest_share": share(frames, 2),
            "helmet_missing": rounded(missing_spans(times, frames, 1, rules["span_max_gap_s"])),
            "vest_missing": rounded(missing_spans(times, frames, 2, rules["span_max_gap_s"])),
        })
    return results


def draw(frame, tracked, colours, helmets, vests):
    """Annotated copy of an RGB frame: coloured worker boxes with IDs."""
    import cv2

    image = frame.copy()
    thick = max(2, round(min(image.shape[:2]) / 300))
    for box in helmets + vests:
        x1, y1, x2, y2 = (int(v) for v in box)
        cv2.rectangle(image, (x1, y1), (x2, y2), (255, 255, 255), 1)
    for track_id, (box, _) in tracked.items():
        x1, y1, x2, y2 = (int(v) for v in box)
        colour = COLOURS_RGB[colours[track_id]]
        cv2.rectangle(image, (x1, y1), (x2, y2), colour, thick)
        label = f"ID {track_id}"
        scale = thick / 3
        (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
        cv2.rectangle(image, (x1, max(0, y1 - h - 8)), (x1 + w + 8, y1), colour, -1)
        cv2.putText(image, label, (x1 + 4, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thick)
    return image


def analyse_video(video_path, detect, config, output_path=None, progress=None, make_tracker=None,
                  include_tracks=False):
    """Analyse one video file.

    detect(frame) -> list of (label, score, box); see wsm.detector.make_detector.
    output_path: where to write the annotated video (H.264 .mp4), or None.
    progress(fraction): optional callback, e.g. for a progress bar.
    include_tracks: also return every track frame by frame (for evaluation).
    """
    import cv2

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError("Could not open the video file.")
    video_fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    step = frame_step(video_fps, config["video"]["sample_fps"])
    sample_fps = video_fps / step

    if make_tracker is None:
        from wsm.tracker import WorkerTracker as make_tracker
    tracker = make_tracker(sample_fps, config["detector"]["score_threshold"])

    writer = None
    if output_path:
        import imageio.v2 as imageio

        writer = imageio.get_writer(str(output_path), fps=sample_fps, codec="libx264", quality=7, macro_block_size=1)

    rules = config["decision"]
    tracks = {}
    index = 0
    try:
        while True:
            ok, bgr = capture.read()
            if not ok:
                break
            if index % step == 0:
                time_s = index / video_fps
                frame = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                workers, helmets, vests = split_detections(detect(frame), config["detector"]["score_threshold"])
                tracked = tracker.update(workers)
                colours = {}
                for track_id, state in frame_states(tracked, helmets, vests, config).items():
                    track = tracks.setdefault(track_id, {"times": [], "frames": [], "frame_ids": [], "boxes": [], "live": []})
                    track["times"].append(time_s)
                    track["frames"].append(state)
                    colours[track_id] = live_colour(
                        track["frames"], rules["live_window_frames"],
                        rules["min_visible_frames"], rules["present_share"], rules["missing_share"],
                    )
                    track["frame_ids"].append(index)
                    track["boxes"].append(tracked[track_id][0])
                    track["live"].append(colours[track_id])
                if writer is not None:
                    writer.append_data(draw(frame, tracked, colours, helmets, vests))
                if progress is not None and total:
                    progress(min(1.0, index / total))
            index += 1
    finally:
        capture.release()
        if writer is not None:
            writer.close()

    result = {
        "duration_s": round(index / video_fps, 2),
        "sampled_fps": round(sample_fps, 2),
        "frame_step": step,
        "workers": summarise(tracks, config),
    }
    if include_tracks:
        result["tracks"] = tracks
    return result
