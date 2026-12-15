# Building the Site Video Set

This guide explains how to collect and annotate the project's own video data. It takes the most manual effort in the project, so follow the steps in order.

## 1. Collect 25–30 clips

**Where:** [pexels.com/videos](https://www.pexels.com/videos/) and [pixabay.com/videos](https://pixabay.com/videos/) (both free to use).

**Search words:** `construction worker`, `construction site`, `building site`, `scaffolding`, `hard hat`, `road works`, `site engineer`.

**A good clip:**
- is 10–40 seconds long (trim longer ones);
- shows at least one worker clearly, ideally several;
- comes from a fixed or slowly moving camera (like a site camera);
- includes some workers **without** a helmet or vest. Violations are rarer, so look for them on purpose: about a third of the clips should contain one.

For each clip:
1. Download it and rename it to a short ID, for example `svs01.mp4`, `svs02.mp4`.
2. Add a row to [`data/site_video_set/clips.csv`](../data/site_video_set/clips.csv):

```text
clip_id,source_url,licence,duration_s,split
svs01,https://www.pexels.com/video/...,Pexels License,24,train
```

**Split by clip** into about 50 % `train`, 20 % `val` and 30 % `test`:
- Clips from the **same site or the same videographer** go in the **same split**, because neighbouring shots look almost identical.
- Every split should contain some violations.

## 2. Set up CVAT

1. Make a free account at [app.cvat.ai](https://app.cvat.ai).
2. **Projects → +** → name it `Site Video Set`.
3. Under **Labels**, choose **Raw** and paste:

```json
[
  {
    "name": "worker",
    "type": "rectangle",
    "attributes": [
      {
        "name": "outcome",
        "input_type": "select",
        "mutable": false,
        "default_value": "compliant",
        "values": ["compliant", "missing_helmet", "missing_vest", "missing_both", "cannot_verify"]
      }
    ]
  },
  { "name": "helmet", "type": "rectangle", "attributes": [] },
  { "name": "vest", "type": "rectangle", "attributes": [] }
]
```

4. For each clip: **Tasks → +**, name the task with the clip ID (`svs01`), choose the project, upload the video. **Leave "frame step" and "start frame" at their defaults**, so frame numbers match the video.

## 3. Annotate each clip (track mode)

Use **Track** mode (not Shape). You draw a box on a few keyframes, and CVAT fills in the frames between.

| Object | What to box |
|---|---|
| `worker` | Every person working on site, from head to feet (only the visible part). One track per person for the whole clip |
| `helmet` | Every safety helmet, worn or not |
| `vest` | Every high-visibility vest, worn or not |

Rules:
- Add a keyframe whenever the box drifts from the object (roughly every 5–15 frames while people move).
- When an object leaves the view, press **Outside** (`O`). If it comes back, turn Outside off again on the **same** track.
- Tick **Occluded** (`Q`) while a worker's head or torso is hidden, for example behind a beam or turned fully away.
- Set the worker's **outcome** once per track, judged over the **whole** clip:

| outcome | When |
|---|---|
| `compliant` | Helmet and vest worn whenever the worker is clearly visible |
| `missing_helmet` | No helmet for most of the visible time, vest worn |
| `missing_vest` | No vest for most of the visible time, helmet worn |
| `missing_both` | Neither for most of the visible time |
| `cannot_verify` | The head or torso is never clearly visible, or the worker is too small to judge |

Save often (`Ctrl+S`).

## 4. Export

For each task: **Actions → Export task dataset → "CVAT for video 1.1"**, with **Save images off**. Unzip it and rename `annotations.xml` to `<clip_id>.xml` (for example `svs01.xml`).

## 5. Put the files on Google Drive

```text
MyDrive/wsm/site_video_set/
├── videos/        svs01.mp4, svs02.mp4, ...
├── annotations/   svs01.xml, svs02.xml, ...
└── clips.csv
```

Then run [`notebooks/02_finetune_and_evaluate.ipynb`](../notebooks/02_finetune_and_evaluate.ipynb) on Colab (or upload the folder as a Kaggle dataset). Also copy the XML files into `data/site_video_set/annotations/` and `clips.csv` into `data/site_video_set/` in this repository, so the annotations are published openly.
