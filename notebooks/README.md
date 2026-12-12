# Colab notebooks

Training and evaluation run on Google Colab (free GPU). Each notebook clones this repository, installs what Colab is missing and uses the same `src/wsm` code as the website.

| Notebook | Phase | Status | Purpose |
| --- | --- | :---: | --- |
| [`01_train_detector.ipynb`](01_train_detector.ipynb) | 2 | ✅ | Download SH17, prepare it, smoke test, train Faster R-CNN, save `detector.pt` to Drive |
| `02_finetune_on_video.ipynb` | 3 | ⬜ | Fine-tune on Site Video Set training clips |
| `03_evaluate.ipynb` | 6 | ⬜ | Detection, tracking and per-worker evaluation |

To open a notebook in Colab: go to [colab.research.google.com](https://colab.research.google.com), choose **GitHub**, search for `zainmalik688/workplace-safety-monitor` and pick the notebook.

Trained weights are saved to Google Drive (`MyDrive/wsm/`) and published with each release, never committed to Git.
