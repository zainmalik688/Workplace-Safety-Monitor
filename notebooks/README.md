# Colab notebooks

Training and evaluation run on Google Colab (free GPU). Each notebook clones this repository, installs what Colab is missing and uses the same `src/wsm` code as the website.

| Notebook | Phase | Status | Purpose |
| --- | --- | :---: | --- |
| [`01_train_detector.ipynb`](01_train_detector.ipynb) | 2 | ✅ | Download SH17, prepare it, smoke test, train Faster R-CNN, save `detector.pt` to Drive |
| [`01k_train_detector_kaggle.ipynb`](01k_train_detector_kaggle.ipynb) | 2 | ✅ | Same training on Kaggle (for when the Colab GPU limit is reached); runs in the background and saves `detector.pt` to the run's Output |
| [`02_finetune_and_evaluate.ipynb`](02_finetune_and_evaluate.ipynb) | 3, 5, 6 | ✅ | Convert the CVAT annotations, fine-tune on video, tune thresholds on validation clips, evaluate once on test clips |

To open a notebook in Colab: go to [colab.research.google.com](https://colab.research.google.com), choose **GitHub**, search for `zainmalik688/workplace-safety-monitor` and pick the notebook.

Trained weights and results are saved to Google Drive (`MyDrive/wsm/`). Weights are published with each release, never committed to Git; the small result JSON files are copied into `results/` and committed.
