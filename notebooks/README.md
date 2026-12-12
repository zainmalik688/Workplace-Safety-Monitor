# Colab notebooks

Training and evaluation run on Google Colab (free GPU). Each notebook clones this repository, installs `requirements.txt` and imports the same `src/wsm` code used locally.

| Notebook | Phase | Purpose |
| --- | --- | --- |
| `01_train_detector.ipynb` | 2 | Fine-tune Faster R-CNN on SH17 + Hard Hat Workers |
| `02_finetune_on_video.ipynb` | 3 | Fine-tune on Site Video Set training clips |
| `03_evaluate.ipynb` | 6 | Detection, tracking and per-worker evaluation |

Trained weights are saved to Google Drive and published with each release, never committed to Git.
