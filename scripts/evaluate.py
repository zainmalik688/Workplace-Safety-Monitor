"""Evaluate the whole system on Site Video Set clips (after cvat_to_dataset.py).

    # 1. tune the decision thresholds on the validation clips
    python scripts/evaluate.py --data data/processed/site_video_set --videos site_video_set/videos \
        --weights weights/detector.pt --split val --tune

    # 2. evaluate once on the test clips with the tuned thresholds
    python scripts/evaluate.py --data data/processed/site_video_set --videos site_video_set/videos \
        --weights weights/detector.pt --split test --config configs/tuned.yaml

Reports detection mAP, tracking (MOTA, IDF1, ID switches), per-worker accuracy,
the frame-level vs track-level comparison and speed, and saves them as JSON.
"""

import argparse
import copy
import itertools
import json
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from wsm.config import load_config  # noqa: E402
from wsm.cvat import boxes_by_frame  # noqa: E402
from wsm.evaluation import clear_mot, frame_vs_track, id_assignment, worker_scores  # noqa: E402
from wsm.pipeline import analyse_video, summarise  # noqa: E402

GRID = {
    "min_visible_frames": [3, 5, 8],
    "present_share": [0.6, 0.7, 0.8],
    "missing_share": [0.2, 0.3, 0.4],
}


def run_clips(gt_files, videos, detect, config):
    """Run the pipeline once per clip; keep the tracks so thresholds can be re-scored cheaply."""
    runs = []
    for gt_file in gt_files:
        gt = json.loads(gt_file.read_text(encoding="utf-8"))
        started = time.time()
        result = analyse_video(videos / gt["video"], detect, config, include_tracks=True)
        seconds = time.time() - started
        sampled = sum(1 for f in range(gt["frames"]) if f % result["frame_step"] == 0)
        print(f"{gt['clip_id']}: {len(result['workers'])} tracks, {sampled / seconds:.1f} frames/s")
        runs.append({"gt": gt, "result": result, "seconds": seconds, "sampled_frames": sampled})
    return runs


def score(runs, config):
    """All metrics for a set of clip runs under one config's decision rules."""
    totals = {"misses": 0, "false_positives": 0, "id_switches": 0, "gt_boxes": 0}
    idf1_num = idf1_den = 0.0
    outcomes, pairs, predicted, tracks = {}, {}, {}, {}
    for run in runs:
        gt, result = run["gt"], run["result"]
        step, clip = result["frame_step"], gt["clip_id"]
        gt_frames = {f: boxes for f, boxes in boxes_by_frame(gt["tracks"], "worker").items() if f % step == 0}
        pred_frames = {}
        for track_id, track in result["tracks"].items():
            for frame, box in zip(track["frame_ids"], track["boxes"]):
                pred_frames.setdefault(frame, {})[track_id] = box
        mot = clear_mot(gt_frames, pred_frames)
        for key in totals:
            totals[key] += mot[key]
        ids = id_assignment(gt_frames, pred_frames)
        gt_n = sum(len(b) for b in gt_frames.values())
        pred_n = sum(len(b) for b in pred_frames.values())
        if ids["IDF1"] is not None:
            idf1_num += ids["IDF1"] * (gt_n + pred_n)
            idf1_den += gt_n + pred_n
        # Keys are made unique across clips: (clip, id).
        workers = summarise(result["tracks"], config)
        outcomes.update({(clip, int(g)): o for g, o in gt["outcomes"].items()})
        pairs.update({(clip, int(g)): (clip, p) for g, p in ids["pairs"].items()})
        predicted.update({(clip, w["worker_id"]): w["colour"] for w in workers})
        tracks.update({(clip, t): track for t, track in result["tracks"].items()})

    gt_boxes = totals["gt_boxes"]
    tracking = dict(totals, MOTA=1 - (totals["misses"] + totals["false_positives"] + totals["id_switches"]) / gt_boxes
                    if gt_boxes else None, IDF1=idf1_num / idf1_den if idf1_den else None)
    return {
        "tracking": tracking,
        "per_worker": worker_scores(outcomes, pairs, predicted),
        "frame_vs_track": frame_vs_track(outcomes, pairs, tracks),
    }


def tune(runs, config):
    """Pick the decision rules with the best per-worker accuracy (ties: fewer orange)."""
    best = None
    for values in itertools.product(*GRID.values()):
        rules = dict(zip(GRID, values))
        if rules["missing_share"] >= rules["present_share"]:
            continue
        trial = copy.deepcopy(config)
        trial["decision"].update(rules)
        per_worker = score(runs, trial)["per_worker"]
        key = (per_worker["accuracy"] or 0, -(per_worker["orange_share"] or 0))
        if best is None or key > best[0]:
            best = (key, rules, per_worker)
    return best[1], best[2]


def main():
    parser = argparse.ArgumentParser(description="Evaluate on Site Video Set clips.")
    parser.add_argument("--data", required=True, type=Path, help="output folder of cvat_to_dataset.py")
    parser.add_argument("--videos", required=True, type=Path, help="folder with the clip videos")
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--config", default=None, type=Path)
    parser.add_argument("--tune", action="store_true", help="grid-search decision thresholds (val only)")
    parser.add_argument("--out", default=Path("results"), type=Path)
    args = parser.parse_args()
    if args.tune and args.split != "val":
        parser.error("tune on the validation clips only (--split val)")

    import torch
    from torch.utils.data import DataLoader

    from wsm.detector import load_model, make_detector
    from wsm.train import CocoBoxes, collate, evaluate

    config = load_config(args.config)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(args.weights, device, config["detector"]["min_score"])
    split_json = args.data / f"{args.split}.json"
    gt_files = sorted((args.data / "gt").glob("*.json"))
    clip_ids = {img["clip_id"] for img in json.loads(split_json.read_text(encoding="utf-8"))["images"]}
    gt_files = [f for f in gt_files if f.stem in clip_ids]
    if not gt_files:
        sys.exit(f"no annotated {args.split} clips found in {args.data}")

    loader = DataLoader(CocoBoxes(args.data / "images", split_json, train=False), 2, collate_fn=collate)
    detection = evaluate(model, loader, split_json, device)
    runs = run_clips(gt_files, args.videos, make_detector(model, device), config)

    report = {"split": args.split, "clips": [f.stem for f in gt_files], "device": device, "detection": detection}
    if args.tune:
        rules, per_worker = tune(runs, config)
        config["decision"].update(rules)
        tuned_path = Path(__file__).resolve().parents[1] / "configs" / "tuned.yaml"
        tuned_path.write_text("# Decision thresholds tuned on the validation clips by scripts/evaluate.py --tune\n"
                              + yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        report["tuned_rules"] = rules
        print(f"tuned rules {rules} -> per-worker accuracy {per_worker['accuracy']:.3f}; saved {tuned_path}")
    report.update(score(runs, config))
    report["decision_rules"] = config["decision"]
    report["speed_frames_per_s"] = sum(r["sampled_frames"] for r in runs) / sum(r["seconds"] for r in runs)

    args.out.mkdir(parents=True, exist_ok=True)
    out_file = args.out / f"evaluation_{args.split}.json"
    out_file.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("detection", "tracking", "per_worker", "frame_vs_track")}, indent=2, default=str))
    print(f"saved {out_file}")


if __name__ == "__main__":
    main()
