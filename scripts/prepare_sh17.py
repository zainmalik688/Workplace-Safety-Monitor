"""Turn the downloaded SH17 dataset into a smaller COCO dataset for training.

What it does:
- reads SH17's own train_files.txt and val_files.txt (the official split);
- shrinks every image so its longest side is at most --max-side pixels
  (SH17 images are up to 8192 px wide; Faster R-CNN works at about 800-1333 px);
- keeps only person, helmet and safety-vest, renamed worker, helmet, vest;
- writes images/ plus train.json and val.json in COCO format.

Usage (on Colab, after downloading SH17 with kagglehub):
    python scripts/prepare_sh17.py --src /path/to/sh17 --out data/processed/sh17
"""

import argparse
import json
import sys
from pathlib import Path

from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from wsm.labels import CLASS_NAMES, convert_sh17  # noqa: E402


def read_split(src, name):
    """Image file names listed in an SH17 split file (paths or bare names)."""
    lines = (src / name).read_text(encoding="utf-8").splitlines()
    return [Path(line.strip()).name for line in lines if line.strip()]


def prepare_split(src, out, names, max_side):
    images, annotations = [], []
    for image_id, name in enumerate(names, start=1):
        image_path = src / "images" / name
        label_path = src / "labels" / (Path(name).stem + ".txt")
        if not image_path.exists():
            print(f"skipped (image missing): {name}")
            continue

        with Image.open(image_path) as img:
            img = ImageOps.exif_transpose(img).convert("RGB")
            img.thumbnail((max_side, max_side))
            width, height = img.size
            out_name = Path(name).stem + ".jpg"
            img.save(out / "images" / out_name, quality=92)

        label_text = label_path.read_text(encoding="utf-8") if label_path.exists() else ""
        images.append({"id": image_id, "file_name": out_name, "width": width, "height": height})
        for label, (x1, y1, x2, y2) in convert_sh17(label_text, width, height):
            annotations.append({
                "id": len(annotations) + 1,
                "image_id": image_id,
                "category_id": label,
                "bbox": [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)],
                "area": round((x2 - x1) * (y2 - y1), 2),
                "iscrowd": 0,
            })
        if image_id % 500 == 0:
            print(f"{image_id}/{len(names)} images")

    categories = [{"id": i, "name": n} for i, n in CLASS_NAMES.items()]
    return {"images": images, "annotations": annotations, "categories": categories}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--src", required=True, type=Path, help="SH17 folder with images/, labels/, train_files.txt")
    parser.add_argument("--out", default=Path("data/processed/sh17"), type=Path)
    parser.add_argument("--max-side", default=1333, type=int)
    args = parser.parse_args()

    (args.out / "images").mkdir(parents=True, exist_ok=True)
    for split, file_name in (("train", "train_files.txt"), ("val", "val_files.txt")):
        coco = prepare_split(args.src, args.out, read_split(args.src, file_name), args.max_side)
        (args.out / f"{split}.json").write_text(json.dumps(coco), encoding="utf-8")
        counts = {name: 0 for name in CLASS_NAMES.values()}
        for ann in coco["annotations"]:
            counts[CLASS_NAMES[ann["category_id"]]] += 1
        print(f"{split}: {len(coco['images'])} images, objects {counts}")


if __name__ == "__main__":
    main()
