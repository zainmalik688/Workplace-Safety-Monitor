"""Faster R-CNN (ResNet-50-FPN) for workers, helmets and vests."""

import torch
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights, fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

NUM_CLASSES = 4  # background + worker, helmet, vest


def build_model(pretrained=True):
    """Faster R-CNN with its last layer replaced for our 4 classes.

    pretrained=True starts from COCO weights (downloaded once by torchvision).
    """
    if pretrained:
        model = fasterrcnn_resnet50_fpn(weights=FasterRCNN_ResNet50_FPN_Weights.COCO_V1)
    else:
        model = fasterrcnn_resnet50_fpn(weights=None, weights_backbone=None)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, NUM_CLASSES)
    return model


def load_model(path, device="cpu", min_score=0.1):
    """Load trained weights saved by wsm.train (best.pt or last.pt)."""
    model = build_model(pretrained=False)
    state = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(state["model"] if "model" in state else state)
    model.roi_heads.score_thresh = min_score
    return model.to(device).eval()


def make_detector(model, device="cpu"):
    """Return detect(frame) -> list of (label, score, (x1, y1, x2, y2)).

    frame is an RGB image as a NumPy array (height x width x 3, uint8).
    """

    @torch.inference_mode()
    def detect(frame):
        image = torch.from_numpy(frame).permute(2, 0, 1).float().div(255).to(device)
        output = model([image])[0]
        return [
            (int(label), float(score), tuple(float(v) for v in box))
            for box, label, score in zip(output["boxes"].cpu(), output["labels"].cpu(), output["scores"].cpu())
        ]

    return detect
