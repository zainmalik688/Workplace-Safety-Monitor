"""Train the detector. Run on a GPU (Google Colab or Kaggle).

    python scripts/train_detector.py --data data/processed/sh17 --out /content/drive/MyDrive/wsm/runs/sh17

Running the same command again resumes from last.pt in --out.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from wsm.train import train  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Fine-tune Faster R-CNN for worker, helmet and vest.")
    parser.add_argument("--data", required=True, help="folder with images/, train.json, val.json")
    parser.add_argument("--out", required=True, help="folder for last.pt, best.pt and metrics.jsonl")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--limit", type=int, default=None, help="use only the first N images (quick test)")
    parser.add_argument("--init", default=None, help="start from this best.pt (fine-tuning on video frames)")
    args = parser.parse_args()
    train(args.data, args.out, args.epochs, args.batch_size, args.lr, args.workers, args.limit, init_weights=args.init)


if __name__ == "__main__":
    main()
