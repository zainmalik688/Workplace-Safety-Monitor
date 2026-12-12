"""Read CVAT annotations exported as "CVAT for video 1.1" (XML).

Each clip is one CVAT task annotated in track mode with the labels
worker, helmet and vest. Every worker track carries a fixed attribute
"outcome": compliant, missing_helmet, missing_vest, missing_both or
cannot_verify. See docs/ANNOTATION.md.
"""

import xml.etree.ElementTree as ET

OUTCOME_COLOUR = {
    "compliant": "green",
    "missing_helmet": "red",
    "missing_vest": "red",
    "missing_both": "red",
    "cannot_verify": "orange",
}


def parse_tracks(xml_text):
    """-> list of {"id", "label", "attributes", "boxes": [{"frame", "box", "occluded"}]}.

    Boxes marked outside (the object has left the view) are dropped. CVAT
    writes interpolated boxes for every frame of a track, so no gaps are filled here.
    """
    root = ET.fromstring(xml_text)
    tracks = []
    for track in root.iter("track"):
        attributes = {}
        boxes = []
        for box in track.iter("box"):
            if box.get("outside") == "1":
                continue
            for attribute in box.iter("attribute"):
                attributes.setdefault(attribute.get("name"), (attribute.text or "").strip())
            coords = tuple(float(box.get(key)) for key in ("xtl", "ytl", "xbr", "ybr"))
            boxes.append({"frame": int(box.get("frame")), "box": coords, "occluded": box.get("occluded") == "1"})
        tracks.append({"id": int(track.get("id")), "label": track.get("label"), "attributes": attributes, "boxes": boxes})
    return tracks


def boxes_by_frame(tracks, label):
    """{frame: {track_id: box}} for one label (e.g. all worker boxes)."""
    frames = {}
    for track in tracks:
        if track["label"] != label:
            continue
        for item in track["boxes"]:
            frames.setdefault(item["frame"], {})[track["id"]] = item["box"]
    return frames


def worker_outcomes(tracks):
    """{worker track id: outcome}. Raises if an outcome is missing or misspelt."""
    outcomes = {}
    for track in tracks:
        if track["label"] != "worker":
            continue
        outcome = track["attributes"].get("outcome", "")
        if outcome not in OUTCOME_COLOUR:
            raise ValueError(f"worker track {track['id']} has outcome {outcome!r}; expected one of {list(OUTCOME_COLOUR)}")
        outcomes[track["id"]] = outcome
    return outcomes
