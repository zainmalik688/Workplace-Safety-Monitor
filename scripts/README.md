# Scripts

| Script | Phase | Status | Purpose |
| --- | --- | :---: | --- |
| `prepare_sh17.py` | 1 | ✅ | Turn the downloaded SH17 into a smaller COCO dataset with `worker`, `helmet`, `vest` |
| `train_detector.py` | 2–3 | ✅ | Fine-tune Faster R-CNN; saves `last.pt` (resume), `best.pt` and `metrics.jsonl`; `--init` starts from earlier weights |
| `cvat_to_dataset.py` | 3 | ✅ | CVAT exports of the Site Video Set → sampled frames, COCO boxes per split, ground-truth tracks |
| `analyse_video.py` | 4–5 | ✅ | Run the whole pipeline on one video: annotated video + `result.json` |
| `evaluate.py` | 6 | ✅ | Detection mAP, MOTA, IDF1, ID switches, per-worker scores, frame vs track; `--tune` on validation clips |

Examples:

```bash
python scripts/prepare_sh17.py --src /path/to/sh17 --out data/processed/sh17
python scripts/train_detector.py --data data/processed/sh17 --out runs/sh17 --epochs 12
python scripts/cvat_to_dataset.py --src site_video_set --out data/processed/site_video_set
python scripts/evaluate.py --data data/processed/site_video_set --videos site_video_set/videos --weights weights/detector.pt --split val --tune
python scripts/analyse_video.py --video site.mp4 --weights weights/detector.pt --out outputs/site
```
