"""Turn the annotated Site Video Set into training data and ground truth.

Input (the same layout as MyDrive/wsm/site_video_set on Google Drive):
    videos/<clip_id>.mp4            the clips
    annotations/<clip_id>.xml       CVAT for video 1.1 exports
    clips.csv                       clip_id, source_url, licence, duration_s, split (train / val / test)

Output (--out):
    images/<clip_id>_<frame>.jpg    the sampled frames (about 5 per second)
    train.json, val.json, test.json COCO boxes for detector fine-tuning and detection evaluation
    gt/<clip_id>.json               tracks and per-worker outcomes for tracking and per-worker evaluation

    python scripts/cvat_to_dataset.py --src site_video_set --out data/processed/site_video_set
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from wsm.config import load_config  # noqa: E402
from wsm.cvat import parse_tracks, worker_outcomes  # noqa: E402
from wsm.labels import CLASS_NAMES  # noqa: E402
from wsm.pipeline import frame_step  # noqa: E402

LABEL_IDS = {name: label for label, name in CLASS_NAMES.items()}
SPLITS = ("train", "val", "test")


def convert_clip(clip_id, video_path, xml_path, out, sample_fps, coco, next_ids):
    tracks = parse_tracks(xml_path.read_text(encoding="utf-8"))
    outcomes = worker_outcomes(tracks)

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError(f"cannot open {video_path}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    step = frame_step(fps, sample_fps)

    objects_at = {}  # frame -> list of (label id, box)
    for track in tracks:
        if track["label"] not in LABEL_IDS:
            continue
        for item in track["boxes"]:
            objects_at.setdefault(item["frame"], []).append((LABEL_IDS[track["label"]], item["box"]))

    index = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if index % step == 0:
            name = f"{clip_id}_{index:06d}.jpg"
            cv2.imwrite(str(out / "images" / name), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
            image_id = next_ids["image"]
            next_ids["image"] += 1
            height, width = frame.shape[:2]
            coco["images"].append({"id": image_id, "file_name": name, "width": width, "height": height,
                                   "clip_id": clip_id, "frame": index})
            for label, (x1, y1, x2, y2) in objects_at.get(index, []):
                coco["annotations"].append({
                    "id": next_ids["annotation"], "image_id": image_id, "category_id": label,
                    "bbox": [x1, y1, x2 - x1, y2 - y1], "area": (x2 - x1) * (y2 - y1), "iscrowd": 0,
                })
                next_ids["annotation"] += 1
        index += 1
    capture.release()

    ground_truth = {"clip_id": clip_id, "video": video_path.name, "fps": fps, "frame_step": step,
                    "frames": index, "outcomes": outcomes, "tracks": tracks}
    (out / "gt" / f"{clip_id}.json").write_text(json.dumps(ground_truth), encoding="utf-8")
    return len(outcomes)


def main():
    parser = argparse.ArgumentParser(description="CVAT exports -> COCO frames + ground truth.")
    parser.add_argument("--src", required=True, type=Path)
    parser.add_argument("--out", default=Path("data/processed/site_video_set"), type=Path)
    args = parser.parse_args()

    for folder in ("images", "gt"):
        (args.out / folder).mkdir(parents=True, exist_ok=True)
    sample_fps = load_config()["video"]["sample_fps"]
    categories = [{"id": i, "name": n} for i, n in CLASS_NAMES.items()]
    cocos = {split: {"images": [], "annotations": [], "categories": categories} for split in SPLITS}
    next_ids = {"image": 1, "annotation": 1}

    with open(args.src / "clips.csv", newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    for row in rows:
        clip_id, split = row["clip_id"].strip(), row["split"].strip()
        if split not in SPLITS:
            raise ValueError(f"clip {clip_id}: split must be train, val or test, not {split!r}")
        xml_path = args.src / "annotations" / f"{clip_id}.xml"
        if not xml_path.exists():
            print(f"skipped {clip_id}: no annotation file yet")
            continue
        video_path = next((args.src / "videos").glob(f"{clip_id}.*"), None)
        if video_path is None:
            raise ValueError(f"clip {clip_id}: no video in {args.src / 'videos'}")
        workers = convert_clip(clip_id, video_path, xml_path, args.out, sample_fps, cocos[split], next_ids)
        print(f"{clip_id} ({split}): {workers} workers")

    for split, coco in cocos.items():
        (args.out / f"{split}.json").write_text(json.dumps(coco), encoding="utf-8")
        print(f"{split}: {len(coco['images'])} frames, {len(coco['annotations'])} boxes")


if __name__ == "__main__":
    main()
