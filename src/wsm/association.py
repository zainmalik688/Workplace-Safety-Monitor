"""Link helmets and vests to tracked workers in one frame.

Boxes are (x1, y1, x2, y2) in pixels. A helmet belongs to the worker whose
head band contains most of it; a vest to the worker whose torso band does.
Each item is given to at most one worker.
"""


def band(worker_box, top, bottom):
    """Horizontal slice of a worker box, e.g. top=0.0, bottom=0.25 for the head."""
    x1, y1, x2, y2 = worker_box
    height = y2 - y1
    return (x1, y1 + top * height, x2, y1 + bottom * height)


def share_inside(item_box, region):
    """Share of the item box's area that lies inside the region (0 to 1)."""
    width = min(item_box[2], region[2]) - max(item_box[0], region[0])
    height = min(item_box[3], region[3]) - max(item_box[1], region[1])
    overlap = max(0, width) * max(0, height)
    area = (item_box[2] - item_box[0]) * (item_box[3] - item_box[1])
    return overlap / area if area > 0 else 0.0


def associate(workers, items, top, bottom, min_overlap):
    """Return {track_id: True/False}: does this worker have one of the items?

    workers: {track_id: box}; items: list of helmet (or vest) boxes.
    """
    linked = {track_id: False for track_id in workers}
    for item in items:
        best_id = None
        best_share = 0.0
        for track_id, box in workers.items():
            share = share_inside(item, band(box, top, bottom))
            if share >= min_overlap and share > best_share:
                best_id = track_id
                best_share = share
        if best_id is not None:
            linked[best_id] = True
    return linked
