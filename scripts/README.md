# Scripts

| Script | Phase | Status | Purpose |
| --- | --- | :---: | --- |
| `prepare_sh17.py` | 1 | ✅ | Turn the downloaded SH17 into a smaller COCO dataset with `worker`, `helmet`, `vest` |
| `train_detector.py` | 2 | ✅ | Fine-tune Faster R-CNN; saves `last.pt` (resume), `best.pt` and `metrics.jsonl` |
| `analyse_video.py` | 4–5 | ✅ | Run the whole pipeline on one video: annotated video + `result.json` |
| `extract_frames.py` | 3 | ⬜ | Sample Site Video Set clips at 5 fps |
| `evaluate.py` | 6 | ⬜ | Run TrackEval and the per-worker metrics on the Site Video Set test clips |

Examples:

```bash
python scripts/prepare_sh17.py --src /path/to/sh17 --out data/processed/sh17
python scripts/train_detector.py --data data/processed/sh17 --out runs/sh17 --epochs 12
python scripts/analyse_video.py --video site.mp4 --weights weights/detector.pt --out outputs/site
```
