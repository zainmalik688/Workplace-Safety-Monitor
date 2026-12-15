# Notebooks

Training and evaluation run on a free cloud GPU (Google Colab or Kaggle). Each notebook clones this repository, installs what is missing and uses the same `src/wsm` code as the website. **The final detector was trained with the Kaggle notebook** (12 epochs, 7 h 19 min on a T4): SH17 validation mAP 0.502, mAP@0.5 0.731.

| Notebook | Phase | Status | Purpose |
| --- | --- | :---: | --- |
| [`01_train_detector.ipynb`](01_train_detector.ipynb) | 2 | ✅ written | Download SH17, prepare it, smoke test, train Faster R-CNN, save `detector.pt` to Drive |
| [`01k_train_detector_kaggle.ipynb`](01k_train_detector_kaggle.ipynb) | 2 | ✅ run | Same training on Kaggle (for when the Colab GPU limit is reached); runs in the background and saves `detector.pt` to the run's Output |
| [`02_finetune_and_evaluate.ipynb`](02_finetune_and_evaluate.ipynb) | 3, 5, 6 | 🟡 written, not run (needs the Site Video Set) | Convert the CVAT annotations, fine-tune on video, tune thresholds on validation clips, evaluate once on test clips |

To open a notebook in Colab: go to [colab.research.google.com](https://colab.research.google.com), choose **GitHub**, search for `zainmalik688/workplace-safety-monitor` and pick the notebook.

On Colab, weights and results are saved to Google Drive (`MyDrive/wsm/`); on Kaggle, to the version's **Output** tab. Weights are never committed to Git (166 MB); the small result files are copied into `results/` and committed (for example `results/sh17_metrics.jsonl`).
