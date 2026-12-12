# Scripts

| Script | Phase | Purpose |
| --- | --- | --- |
| `download_data.py` | 1 | Download SH17 and Hard Hat Workers from their official sources into `data/raw/` |
| `convert_labels.py` | 1 | Map every dataset's classes to `worker`, `helmet`, `vest` |
| `extract_frames.py` | 3 | Sample Site Video Set clips at 5 fps |
| `evaluate.py` | 6 | Run TrackEval and the per-worker metrics |
