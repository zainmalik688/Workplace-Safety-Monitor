"""Map dataset labels to this project's three classes.

Project classes (label 0 is background in Faster R-CNN):
    1 = worker, 2 = helmet, 3 = vest
"""

CLASS_NAMES = {1: "worker", 2: "helmet", 3: "vest"}

# SH17 class numbers come from sh17.yaml in the official SH17 repository:
# 0 person, 10 helmet, 16 safety-vest. All other SH17 classes are dropped.
SH17_TO_WSM = {0: 1, 10: 2, 16: 3}


def yolo_to_box(line, width, height):
    """One YOLO label line -> (class number, (x1, y1, x2, y2) in pixels).

    YOLO stores the box centre and size as fractions of the image size.
    """
    parts = line.split()
    cls = int(parts[0])
    cx, cy, w, h = (float(value) for value in parts[1:5])
    x1 = (cx - w / 2) * width
    y1 = (cy - h / 2) * height
    x2 = (cx + w / 2) * width
    y2 = (cy + h / 2) * height
    # Keep the box inside the image.
    box = (max(0.0, x1), max(0.0, y1), min(float(width), x2), min(float(height), y2))
    return cls, box


def convert_sh17(label_text, width, height):
    """All useful objects in one SH17 label file -> list of (label, box).

    width and height are the size of the image the boxes should fit
    (after any resizing). Boxes smaller than 1 pixel are dropped.
    """
    objects = []
    for line in label_text.splitlines():
        if not line.strip():
            continue
        cls, box = yolo_to_box(line, width, height)
        if cls not in SH17_TO_WSM:
            continue
        if box[2] - box[0] < 1 or box[3] - box[1] < 1:
            continue
        objects.append((SH17_TO_WSM[cls], box))
    return objects
