# Data

This project is fully open: the code, the annotations it creates and the trained models are all public.
Third-party datasets are **downloaded from their official sources** rather than copied into this repository, for two reasons: their licences require attribution (and, for SH17, share-alike), and they are several gigabytes, far above GitHub's 100 MB file limit.

## Datasets used

| Dataset | Size | Classes used | Licence | Source |
| --- | --- | --- | --- | --- |
| SH17 | 8,099 images, 75,994 objects, 17 classes | person (0), helmet (10), safety-vest (16) | CC BY-NC-SA 4.0 | [Kaggle](https://www.kaggle.com/datasets/mugheesahmad/sh17-dataset-for-ppe-detection) · [GitHub](https://github.com/ahmadmughees/SH17dataset) |
| Hard Hat Workers (optional, not used yet) | 7,035 images | helmet, head, person | Public domain | [public.roboflow.com](https://public.roboflow.com/object-detection/hard-hat-workers) |
| Site Video Set (this project) | about 25–30 clips, 10–40 s each, 5 fps | worker (with track ID), helmet, vest | Annotations: CC BY 4.0 | Released with this project |

All class names are mapped to one label set: `worker`, `helmet`, `vest`. The SH17 class numbers come from `sh17.yaml` in the official SH17 repository (they differ from the order in its README).

## Preparing SH17

SH17 (about 14 GB) is downloaded on Google Colab by [`notebooks/01_train_detector.ipynb`](../notebooks/01_train_detector.ipynb) with `kagglehub`, or attached directly as an input dataset on Kaggle by [`notebooks/01k_train_detector_kaggle.ipynb`](../notebooks/01k_train_detector_kaggle.ipynb) (used for the final model). Then [`scripts/prepare_sh17.py`](../scripts/prepare_sh17.py):

- keeps SH17's own split (`train_files.txt`, `val_files.txt`);
- shrinks images to at most 1,333 px on the longest side (Faster R-CNN's own working size);
- keeps only person, helmet and safety-vest, renamed worker, helmet, vest;
- writes `images/`, `train.json` and `val.json` in COCO format.

**Why Hard Hat Workers is not used in the first training run:** many people in its images have no `person` box. Training on it would teach the detector that unlabelled workers are background, which would hurt the `worker` class. It can be added later for the `helmet` class only.

## Site Video Set (created in this project)

**Status:** planned. The clip list template and annotation guide are ready; no clips have been collected or annotated yet. (The 12 unlabelled demo clips in [`test/`](../test/README.md) are separate: they are only for trying the website.)

- **Clips:** free-licence stock footage of construction work (for example Pexels or Pixabay). The licence and source link of every clip are recorded in `site_video_set/clips.csv`. Clips are redistributed only where their licence allows; otherwise the CSV link and a download script fetch them.
- **Labels per frame:** boxes for worker, helmet and vest; every worker box has a track ID.
- **Labels per worker:** one outcome per track: compliant, missing helmet, missing vest, or cannot be verified.
- **Tool:** CVAT in track mode, exported in MOT and COCO formats.
- **Split:** by clip, never by frame: about 50% fine-tuning, 20% validation, 30% test.
- **Hosting:** annotations live in this repository (`site_video_set/annotations/`); clips and frames are published on Hugging Face Datasets or Zenodo and linked here once released.

## Folder layout

```text
data/
├── README.md                 this file (committed)
├── site_video_set/           clip list and annotations (committed)
├── raw/                      downloaded datasets (ignored by git)
├── processed/                converted labels and splits (ignored by git)
└── videos/                   local video files (ignored by git)
```

## Attribution

- H. M. Ahmad and A. Rahimi, "SH17: A dataset for human safety and personal protective equipment detection in manufacturing industry," *Journal of Safety Science and Resilience*, 2024.
- Northeastern University — China, "Hard Hat Workers Dataset," Roboflow Public Datasets.
