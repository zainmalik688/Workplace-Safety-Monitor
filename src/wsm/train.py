"""Fine-tune Faster R-CNN on a COCO-format dataset (made by scripts/prepare_sh17.py).

Every epoch it saves last.pt (to resume after a Colab or Kaggle disconnect), evaluates
on the validation set with pycocotools, and keeps the best model as best.pt.
"""

import json
import random
import time
from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms.functional import pil_to_tensor

from wsm.detector import build_model
from wsm.labels import CLASS_NAMES


class CocoBoxes(torch.utils.data.Dataset):
    def __init__(self, image_dir, json_path, train, limit=None):
        coco = json.loads(Path(json_path).read_text(encoding="utf-8"))
        self.images = coco["images"][:limit] if limit else coco["images"]
        self.annotations = {}
        for ann in coco["annotations"]:
            self.annotations.setdefault(ann["image_id"], []).append(ann)
        self.image_dir = Path(image_dir)
        self.train = train

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        info = self.images[index]
        with Image.open(self.image_dir / info["file_name"]) as img:
            image = pil_to_tensor(img.convert("RGB")).float() / 255
        anns = self.annotations.get(info["id"], [])
        boxes = torch.tensor([[x, y, x + w, y + h] for x, y, w, h in (a["bbox"] for a in anns)], dtype=torch.float32)
        boxes = boxes.reshape(-1, 4)
        labels = torch.tensor([a["category_id"] for a in anns], dtype=torch.int64)
        if self.train and random.random() < 0.5:  # random horizontal flip
            image = image.flip(-1)
            width = image.shape[-1]
            boxes[:, [0, 2]] = width - boxes[:, [2, 0]]
        return image, {"boxes": boxes, "labels": labels, "image_id": info["id"]}


def collate(batch):
    return tuple(zip(*batch))


@torch.inference_mode()
def evaluate(model, loader, json_path, device):
    """COCO mAP on the validation set: overall and per class."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    model.eval()
    results = []
    for images, targets in loader:
        outputs = model([image.to(device) for image in images])
        for target, output in zip(targets, outputs):
            for box, label, score in zip(output["boxes"].tolist(), output["labels"].tolist(), output["scores"].tolist()):
                x1, y1, x2, y2 = box
                results.append({"image_id": target["image_id"], "category_id": label,
                                "bbox": [x1, y1, x2 - x1, y2 - y1], "score": score})
    if not results:
        return {"mAP": 0.0, "mAP50": 0.0, "per_class_AP": {}}

    truth = COCO(str(json_path))
    coco_eval = COCOeval(truth, truth.loadRes(results), "bbox")
    coco_eval.params.imgIds = [info["id"] for info in loader.dataset.images]
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()

    per_class = {}
    precision = coco_eval.eval["precision"]  # [IoU, recall, class, area, max dets]
    for k, class_id in enumerate(coco_eval.params.catIds):
        values = precision[:, :, k, 0, -1]
        values = values[values > -1]
        per_class[CLASS_NAMES[class_id]] = float(values.mean()) if values.size else 0.0
    return {"mAP": float(coco_eval.stats[0]), "mAP50": float(coco_eval.stats[1]), "per_class_AP": per_class}


def train(data_dir, out_dir, epochs=12, batch_size=4, lr=0.01, workers=2, limit=None, pretrained=True,
          init_weights=None):
    """init_weights: start from an earlier best.pt (used to fine-tune on video frames)."""
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    train_set = CocoBoxes(data_dir / "images", data_dir / "train.json", train=True, limit=limit)
    val_set = CocoBoxes(data_dir / "images", data_dir / "val.json", train=False, limit=limit)
    train_loader = torch.utils.data.DataLoader(train_set, batch_size, shuffle=True, num_workers=workers, collate_fn=collate)
    val_loader = torch.utils.data.DataLoader(val_set, 2, shuffle=False, num_workers=workers, collate_fn=collate)

    model = build_model(pretrained=pretrained and init_weights is None).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=1e-4)
    # Lower the learning rate 10x at 2/3 and 11/12 of training (standard schedule).
    milestones = [int(epochs * 2 / 3), int(epochs * 11 / 12)]
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=milestones, gamma=0.1)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    start_epoch, best_map = 0, -1.0
    last_path = out_dir / "last.pt"
    if last_path.exists():  # resume after a disconnect
        state = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        start_epoch, best_map = state["epoch"] + 1, state["best_map"]
        print(f"resumed from epoch {start_epoch}")
    elif init_weights:
        model.load_state_dict(torch.load(init_weights, map_location=device, weights_only=True)["model"])
        print(f"starting from {init_weights}")

    warmup_iters = min(500, len(train_loader) - 1)
    for epoch in range(start_epoch, epochs):
        model.train()
        started = time.time()
        total_loss = 0.0
        for i, (images, targets) in enumerate(train_loader):
            if epoch == 0 and i <= warmup_iters:  # linear warm-up in the first epoch
                for group in optimizer.param_groups:
                    group["lr"] = lr * (0.001 + 0.999 * i / max(1, warmup_iters))
            images = [image.to(device) for image in images]
            targets = [{"boxes": t["boxes"].to(device), "labels": t["labels"].to(device)} for t in targets]
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                loss = sum(model(images, targets).values())
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.item()
            if i % 50 == 0:
                print(f"epoch {epoch + 1}/{epochs} step {i}/{len(train_loader)} loss {loss.item():.3f}")
        scheduler.step()

        metrics = evaluate(model, val_loader, data_dir / "val.json", device)
        metrics.update(epoch=epoch + 1, train_loss=total_loss / len(train_loader), minutes=(time.time() - started) / 60)
        print(json.dumps(metrics))
        with open(out_dir / "metrics.jsonl", "a", encoding="utf-8") as log:
            log.write(json.dumps(metrics) + "\n")

        if metrics["mAP"] > best_map:
            best_map = metrics["mAP"]
            torch.save({"model": model.state_dict(), "metrics": metrics}, out_dir / "best.pt")
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                    "epoch": epoch, "best_map": best_map}, last_path)
    print(f"done. best validation mAP: {best_map:.3f} (saved in {out_dir / 'best.pt'})")
