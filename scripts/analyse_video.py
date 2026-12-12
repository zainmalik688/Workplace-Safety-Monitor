"""Analyse one video from the command line.

    python scripts/analyse_video.py --video site.mp4 --weights weights/detector.pt --out outputs/site

Writes outputs/site/annotated.mp4 and outputs/site/result.json.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from wsm.config import load_config  # noqa: E402
from wsm.detector import load_model, make_detector  # noqa: E402
from wsm.pipeline import analyse_video  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Per-worker PPE compliance for one video.")
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--out", default=Path("outputs"), type=Path)
    parser.add_argument("--config", default=None, type=Path)
    args = parser.parse_args()

    import torch

    config = load_config(args.config)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(args.weights, device, config["detector"]["min_score"])
    args.out.mkdir(parents=True, exist_ok=True)
    result = analyse_video(args.video, make_detector(model, device), config,
                           output_path=args.out / "annotated.mp4",
                           progress=lambda f: print(f"\r{f:.0%}", end="", flush=True))
    print()
    (args.out / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    for worker in result["workers"]:
        print(f"Worker {worker['worker_id']}: {worker['outcome']}"
              f"  helmet missing {worker['helmet_missing']}  vest missing {worker['vest_missing']}")


if __name__ == "__main__":
    main()
