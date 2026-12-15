<div align="center">

# 🦺 Workplace Safety Monitor

### *Detect. Track. Decide.*

**A video-based computer vision system that tracks every worker on a construction site<br/>and decides helmet and vest compliance for each worker over time.**

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Torchvision-EE4C2C?logo=pytorch&logoColor=white)
![Faster R-CNN](https://img.shields.io/badge/Detector-Faster_R--CNN-6c4fa3)
![ByteTrack](https://img.shields.io/badge/Tracker-ByteTrack-1e8072)
![OpenCV](https://img.shields.io/badge/OpenCV-video-5C3EE8?logo=opencv&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-website-FF4B4B?logo=streamlit&logoColor=white)
![Kaggle](https://img.shields.io/badge/Kaggle-training-20BEFF?logo=kaggle&logoColor=white)
![License](https://img.shields.io/badge/code-MIT-2e8b47)

Computer Vision Project · Department of Artificial Intelligence · Bahria University, Islamabad<br/>
Developer: **Muhammad Zain Ul Abidin**

</div>

---

## 📖 Table of contents

1. [What is Workplace Safety Monitor?](#-what-is-workplace-safety-monitor)
2. [Why video, not images](#-why-video-not-images)
3. [Project status](#-project-status)
4. [System architecture](#-system-architecture)
5. [Detection: Faster R-CNN](#-detection-faster-r-cnn)
6. [Tracking: ByteTrack](#-tracking-bytetrack)
7. [Worker–PPE association](#-workerppe-association)
8. [Per-worker decision over time](#-per-worker-decision-over-time)
9. [End-to-end flow](#-end-to-end-flow)
10. [Datasets](#-datasets)
11. [Data model](#-data-model)
12. [Project tree](#-project-tree)
13. [Tech stack](#-tech-stack)
14. [Ethics and privacy](#-ethics-and-privacy)
15. [Getting started](#-getting-started)
16. [Roadmap](#-roadmap)
17. [Evaluation plan](#-evaluation-plan)
18. [Demo on real clips](#-demo-on-real-clips)
19. [Known limitations](#-known-limitations)
20. [Open source and licences](#-open-source-and-licences)
21. [Citation](#-citation)

---

## 💡 What is Workplace Safety Monitor?

Construction sites require workers to wear a **safety helmet** and a **high-visibility vest**. Checking this by hand across hours of camera footage is slow, and most automatic detectors only look at single images.

Workplace Safety Monitor takes a **site video** and, for **each worker**, decides:

| Outcome | Colour | Meaning |
|---|:---:|---|
| Compliant | 🟢 | Helmet and vest seen on this worker in most of the frames where they are clearly visible |
| Potential violation | 🔴 | Helmet or vest missing in most visible frames, with the **time span** when it was missing |
| Verify manually | 🟠 | Too few clear frames, or the evidence is mixed |

It does this in four steps:

1. 🔍 **Detect** workers, helmets and vests in sampled frames with a fine-tuned **Faster R-CNN**.
2. 🧭 **Track** each worker across frames with **ByteTrack**, so every worker keeps one ID.
3. 🔗 **Associate** each helmet with the worker whose **head band** it sits in, and each vest with the worker whose **torso band** it sits in.
4. ⏱️ **Decide** per worker from **all their clearly visible frames**, not from one frame.

> [!IMPORTANT]
> The system **assists** human safety inspectors. It does not guarantee safety, does not replace inspectors, and is not meant for disciplinary use.

---

## 🎬 Why video, not images

| Problem with image-only detection | How this project handles it in video |
|---|---|
| A helmet somewhere in the frame is counted as compliance | The helmet must sit in **one specific worker's** head band |
| A missed detection becomes a violation | Only frames where the worker is **clearly visible** count; one miss cannot flip the result |
| A hidden head (behind a beam, turned away) looks like "no helmet" | Hidden frames are **ignored**; too few clear frames gives 🟠 *verify manually* |
| Labels flicker from frame to frame | One decision **per tracked worker**, plus a smoothed live colour over the last 10 frames |
| The same worker is counted again in every frame | ByteTrack gives **one ID per worker** for the whole clip |

---

## 📊 Project status

> [!NOTE]
> The detector is **trained** and the website **runs with it**. This README describes the **complete target system** from the revised proposal, and every part is labelled with its real status. The only accuracy figures claimed are the detector scores on the SH17 validation split (below); the Site Video Set has not been collected, so tracking and per-worker scores on real site clips are **not measured yet**.

| Legend | Meaning |
|:---:|---|
| ✅ | Implemented **and verified** by tests |
| 🟡 | Partially implemented |
| ⬜ | Planned (not started) |

| Area | Status | Details |
|---|:---:|---|
| Project structure, config, licences | ✅ | Folders, `configs/default.yaml` (all thresholds in one place), MIT licence, citation file |
| Worker–PPE association | ✅ | `src/wsm/association.py`: head and torso bands, overlap share, each item given to at most one worker; 6 unit tests |
| Per-worker decision rules | ✅ | `src/wsm/decision.py`: visible frames only, present / missing / unsure shares, green / red / orange, live colour over the last frames; 8 unit tests |
| Data plan and Site Video Set format | ✅ | Sources, licences, split rules and the clip list template written in [`data/README.md`](data/README.md) |
| Dataset download and label conversion | ✅ | `scripts/prepare_sh17.py` + `src/wsm/labels.py`: SH17 (from Kaggle) → COCO with `worker`, `helmet`, `vest`, images shrunk to 1,333 px; 4 unit tests. Run on the full SH17 dataset on Kaggle |
| Faster R-CNN training | ✅ | `src/wsm/train.py` + `notebooks/01k_train_detector_kaggle.ipynb`: trained 12 epochs on SH17 on a Kaggle T4 GPU (7 h 19 min). SH17 validation split: **mAP 0.502, mAP@0.5 0.731**; AP per class worker 0.670, helmet 0.507, vest 0.328. Scores per epoch in [`results/sh17_metrics.jsonl`](results/sh17_metrics.jsonl) |
| Site Video Set annotation tools | ✅ | Step-by-step guide with the CVAT label setup ([`docs/ANNOTATION.md`](docs/ANNOTATION.md)) and `scripts/cvat_to_dataset.py` (CVAT export → sampled frames, COCO boxes and ground-truth tracks); 3 unit tests |
| ByteTrack integration | ✅ | `src/wsm/tracker.py`: Roboflow `trackers` ByteTrack on worker boxes only, low-score workers kept for its second matching round; covered by the end-to-end video test |
| Video pipeline (end to end) | ✅ | `src/wsm/pipeline.py`: 5 fps sampling → detection → tracking → association → decision → missing-time spans and an annotated H.264 video; 5 unit tests plus a full run on a generated video with a stand-in detector |
| Streamlit website | ✅ | `web/streamlit_app.py` + `web/ui.py`: upload, progress bar, animated result card per worker, annotated video, per-worker table, timeline; the uploaded file is deleted after analysis. Loads the trained `weights/detector.pt` (about 9 s per 720p frame on a laptop CPU) |
| Evaluation code | ✅ | `src/wsm/evaluation.py` + `scripts/evaluate.py` + `notebooks/02_finetune_and_evaluate.ipynb`: detection mAP, MOTA, IDF1, ID switches, per-worker accuracy and violation precision/recall, frame-level vs track-level comparison, speed, and threshold tuning on validation clips only; 7 unit tests and a full run on generated clips |
| Demo on real clips | ✅ | 12 trimmed Pexels clips ([`test/README.md`](test/README.md)); results and screenshots in [Demo on real clips](#-demo-on-real-clips) |

**Next step (not done yet):** collect and annotate the Site Video Set clips, then run the evaluation code on them. Until then, tracking and per-worker scores on real site video are not measured (see [Known limitations](#-known-limitations)).

---

## 🧱 System architecture

```mermaid
flowchart LR
    subgraph WEB["🌐 Streamlit website"]
        direction TB
        UP["Upload a site video"]
        VIEW["Annotated video<br/>colour-coded worker IDs"]
        TL["Per-worker timeline<br/>when PPE was missing"]
        SUM["Compliance summary<br/>for the whole clip"]
    end

    subgraph PIPE["⚙️ Video pipeline · src/wsm"]
        direction TB
        SAMP["Frame sampling<br/>about 5 fps"]
        DET["Faster R-CNN<br/>worker · helmet · vest"]
        TRK["ByteTrack<br/>one ID per worker"]
        ASC["Worker–PPE association<br/>head and torso bands"]
        DEC["Per-worker decision<br/>visible frames only"]
        SAMP --> DET --> TRK --> ASC --> DEC
    end

    CFG[("⚙️ configs/default.yaml<br/>classes · sampling · thresholds")]
    W[("🧠 Trained weights<br/>detector.pt from Kaggle training")]

    UP --> SAMP
    DEC --> VIEW
    DEC --> TL
    DEC --> SUM
    CFG -.-> ASC
    CFG -.-> DEC
    W -.-> DET

    classDef done fill:#16a34a,stroke:#14532d,color:#ffffff
    classDef partial fill:#f59e0b,stroke:#92400e,color:#111111
    classDef planned fill:#475569,stroke:#1e293b,color:#ffffff
    class ASC,DEC,CFG,SAMP,TRK,UP,VIEW,TL,SUM,DET,W done
```

<sub>🟩 implemented · 🟧 partial · ⬛ planned</sub>

All processing is **offline**: a recorded clip is uploaded and analysed. Live camera streams are out of scope.

---

## 🔍 Detection: Faster R-CNN

```mermaid
flowchart TB
    subgraph TRAIN["🧪 Training on a free cloud GPU (Kaggle T4; Colab also works)"]
        direction TB
        SH["SH17<br/>8,099 images · 17 classes"]
        MAP["Map labels to 3 classes<br/>worker · helmet · vest"]
        BASE["Faster R-CNN ResNet-50-FPN<br/>COCO pre-trained (Torchvision)"]
        HEAD["Replace the box predictor<br/>4 outputs: background + 3 classes"]
        FT1["Stage 1: fine-tune on images"]
        FT2["Stage 2: fine-tune on Site Video Set<br/>training clips (real video frames)"]
        VAL["Pick the checkpoint and score threshold<br/>on validation clips only"]
        OUTW["Trained weights<br/>detector.pt (SH17 val mAP@0.5 0.731)"]
        SH --> MAP
        MAP --> FT1
        BASE --> HEAD --> FT1 --> FT2 --> VAL --> OUTW
    end

    classDef done fill:#16a34a,stroke:#14532d,color:#ffffff
    classDef planned fill:#475569,stroke:#1e293b,color:#ffffff
    classDef rule fill:#7c3aed,stroke:#4c1d95,color:#ffffff
    class SH,MAP,BASE,HEAD,FT1,OUTW done
    class FT2 planned
    class VAL rule
```

- **Why Faster R-CNN:** a two-stage detector is strong on **small objects** such as distant helmets, and Torchvision provides a well-tested, COCO pre-trained version.
- **Two-stage fine-tuning:** image datasets teach what PPE looks like; video frames from the Site Video Set teach motion blur, compression and camera angles. Stage 1 is done (12 epochs on SH17); stage 2 waits for the Site Video Set.
- **No test data is used** for training, checkpoint choice or threshold tuning.

---

## 🧭 Tracking: ByteTrack

```mermaid
flowchart LR
    D["Worker boxes in frame t<br/>(high and low confidence)"]
    K["Kalman filter predicts<br/>where each track moves"]
    M1["Round 1: match high-confidence<br/>boxes by IoU"]
    M2["Round 2: match leftover tracks<br/>to LOW-confidence boxes"]
    NEW["Unmatched high boxes<br/>start new tracks"]
    LOST["Unmatched tracks kept briefly<br/>(worker may reappear)"]
    OUT["Worker boxes with stable IDs"]
    D --> M1
    K --> M1
    M1 --> M2 --> OUT
    M1 --> NEW --> OUT
    M2 --> LOST

    classDef done fill:#16a34a,stroke:#14532d,color:#ffffff
    class D,K,M1,M2,NEW,LOST,OUT done
```

- **Why ByteTrack:** its second matching round keeps **partly hidden workers** (low detection scores) on their track instead of dropping them, which is common on sites with scaffolding and machinery.
- **No training needed:** it works on the detector's boxes directly (Roboflow `trackers` package, Apache 2.0 licence).
- Only **worker** boxes are tracked. Helmets and vests are linked to workers frame by frame.

---

## 🔗 Worker–PPE association

```mermaid
flowchart TB
    WB["Worker box<br/>(tracked, with ID)"]
    HB["Head band<br/>top 0 – 25 % of the box"]
    TOR["Torso band<br/>20 – 65 % of the box"]
    H["Helmet box"]
    V["Vest box"]
    HS{"≥ 50 % of the helmet<br/>inside the head band?"}
    VS{"≥ 50 % of the vest<br/>inside the torso band?"}
    BEST["Several candidates?<br/>give it to the worker with<br/>the highest share (one only)"]
    YES["Item linked to this worker<br/>in this frame"]
    NO["Not linked"]

    WB --> HB
    WB --> TOR
    H --> HS
    HB --> HS
    V --> VS
    TOR --> VS
    HS -->|"yes"| BEST
    VS -->|"yes"| BEST
    HS -->|"no"| NO
    VS -->|"no"| NO
    BEST --> YES

    classDef done fill:#16a34a,stroke:#14532d,color:#ffffff
    classDef rule fill:#7c3aed,stroke:#4c1d95,color:#ffffff
    class WB,HB,TOR,H,V,BEST,YES,NO done
    class HS,VS rule
```

Each frame gives every worker one of **three states** per item:

| State | When |
|---|---|
| ✅ Associated | The item sits in this worker's band |
| ❌ Not associated (visible) | The worker is clearly visible, but no item is in the band |
| 👁️ Not visible | The worker is too small (under 60 px tall) or too hidden to judge; this frame is ignored |

A helmet **held in the hand** or lying on the ground is not in the head band, so it does not count. Implemented in [`src/wsm/association.py`](src/wsm/association.py).

> [!WARNING]
> The fixed bands assume an **upright** worker. A worker who bends over, crouches or is cut off by the frame edge can have the helmet or vest outside the band even though the detector found it. This was seen on a real clip (see [Demo on real clips](#-demo-on-real-clips)).

---

## ⏱️ Per-worker decision over time

```mermaid
flowchart TB
    T(["All sampled frames of one tracked worker"]) --> VIS["Keep only clearly visible frames"]
    VIS --> N{"At least 5<br/>visible frames?"}
    N -->|"no"| OR1["🟠 Verify manually<br/>not enough evidence"]
    N -->|"yes"| SH["Share of visible frames with<br/>the helmet, and with the vest"]
    SH --> S{"Each item"}
    S -->|"≥ 70 %"| P["present"]
    S -->|"≤ 30 %"| M["potentially missing"]
    S -->|"between"| U["unsure"]
    P --> R{"Combine helmet + vest"}
    M --> R
    U --> R
    R -->|"any item missing"| RED["🔴 Potential violation<br/>+ time span it was missing"]
    R -->|"both present"| GREEN["🟢 Compliant"]
    R -->|"otherwise"| OR2["🟠 Verify manually"]

    classDef done fill:#16a34a,stroke:#14532d,color:#ffffff
    classDef rule fill:#7c3aed,stroke:#4c1d95,color:#ffffff
    classDef red fill:#c0392b,stroke:#7f1d1d,color:#ffffff
    classDef orange fill:#e67e22,stroke:#92400e,color:#111111
    class T,VIS,SH,P,M,U,GREEN done
    class N,S,R rule
    class RED red
    class OR1,OR2 orange
```

- **Live colour while the video plays:** the same rule over the **last 10 sampled frames**, so the box colour is stable and does not flicker.
- **Final result:** the rule over **all** of the worker's frames.
- All numbers (5 frames, 70 %, 30 %, 10-frame window, 60 px, 50 % overlap) are **provisional starting values** in [`configs/default.yaml`](configs/default.yaml), tuned on validation clips only.

Implemented in [`src/wsm/decision.py`](src/wsm/decision.py).

---

## 🔄 End-to-end flow

```mermaid
sequenceDiagram
    autonumber
    actor U as Safety inspector
    participant W as Streamlit website
    participant P as Video pipeline
    participant D as Faster R-CNN
    participant T as ByteTrack

    U->>W: upload a site video
    W->>P: start analysis
    loop every sampled frame (about 5 fps)
        P->>D: frame
        D-->>P: worker, helmet and vest boxes
        P->>T: worker boxes
        T-->>P: worker boxes with stable IDs
        P->>P: link helmets and vests to workers (head and torso bands)
        P->>P: update live colour per worker (last 10 frames)
    end
    P->>P: final decision per worker (all visible frames)
    P-->>W: annotated video, timelines, summary
    W-->>U: green, red or orange per worker, with time spans
```

### Failure handling

| Situation | System behaviour | Inspector sees |
|---|---|---|
| Worker hidden behind equipment | Hidden frames ignored, not counted as missing | Result from the clear frames only, or 🟠 |
| Worker very small or far away | Below 60 px tall → not visible | 🟠 if too few clear frames |
| Helmet held in the hand | Not in the head band → not linked | 🔴 if this lasts most of the clip |
| Two workers overlapping | Each item given to one worker only | Separate results per worker |
| One missed detection | Shares barely change | Result unchanged |
| Tracker loses and re-finds a worker (ID switch) | Treated as two tracks | Two entries for one person (known limitation, measured by IDF1 and ID switches) |
| Blur, low light, low detection scores | Boxes below the score threshold ignored | 🟠 rather than a false 🔴 |
| No workers found | Nothing to judge | "No workers detected" |

---

## 🗂️ Datasets

| Dataset | Used for | Size | Classes used | Licence |
|---|---|---|---|---|
| [SH17](https://github.com/ahmadmughees/SH17dataset) | Main detector training | 8,099 images · 75,994 objects · 17 classes | Person, Head, Helmet, Safety-vest | CC BY-NC-SA 4.0 |
| [Hard Hat Workers](https://public.roboflow.com/object-detection/hard-hat-workers) | Optional, **not used yet**: many people in it have no `person` box, which would teach the detector to ignore workers | 7,035 images | helmet, head, person | Public domain |
| **Site Video Set** (built in this project) | Video fine-tuning, threshold tuning and testing | 25–30 clips · 10–40 s each · 5 fps · about 2,000–3,000 frames | worker (with track ID), helmet, vest | Annotations: CC BY 4.0 |

> [!NOTE]
> No public PPE **video** dataset with worker track IDs was found, so this project builds a small one: the **Site Video Set**.

```mermaid
flowchart LR
    SRC["Free-licence stock clips<br/>Pexels · Pixabay<br/>licence + link recorded"]
    FPS["Sample at 5 fps"]
    CVAT["Annotate in CVAT (track mode)<br/>boxes + worker track IDs"]
    LBL["Per-worker label<br/>compliant · missing helmet ·<br/>missing vest · cannot verify"]
    EXP["Export MOT + COCO"]
    SPL["Split BY CLIP<br/>50 % train · 20 % val · 30 % test"]
    PUB["Publish openly<br/>annotations in this repo ·<br/>clips and frames on Hugging Face"]
    SRC --> FPS --> CVAT --> LBL --> EXP --> SPL --> PUB

    classDef partial fill:#f59e0b,stroke:#92400e,color:#111111
    classDef planned fill:#475569,stroke:#1e293b,color:#ffffff
    class SPL partial
    class SRC,FPS,CVAT,LBL,EXP,PUB planned
```

Splitting **by clip, never by frame**, stops near-identical neighbouring frames from leaking between training and test. Full details: [`data/README.md`](data/README.md).

---

## 💾 Data model

What the pipeline produces for one video (✅ written by `analyse_video` to `result.json`; field names in the code differ slightly):

```mermaid
erDiagram
    VIDEO ||--o{ FRAME : "sampled at about 5 fps"
    FRAME ||--o{ DETECTION : "boxes from Faster R-CNN"
    VIDEO ||--o{ TRACK : "one per worker (ByteTrack)"
    TRACK ||--o{ FRAME_STATE : "one per sampled frame"
    TRACK ||--|| WORKER_RESULT : "final decision"

    VIDEO {
        string name
        float duration_s
        float sample_fps
    }
    FRAME {
        int index
        float time_s
    }
    DETECTION {
        string label "worker, helmet or vest"
        float score
        float x1
        float y1
        float x2
        float y2
    }
    TRACK {
        int track_id "local to this video only"
        float first_seen_s
        float last_seen_s
    }
    FRAME_STATE {
        boolean visible
        boolean has_helmet
        boolean has_vest
        string live_colour "green, red or orange"
    }
    WORKER_RESULT {
        string outcome "compliant, potential violation, verify manually"
        float helmet_share
        float vest_share
        string missing_spans "e.g. 00:12 to 00:31"
    }
```

---

## 🌳 Project tree

```text
workplace-safety-monitor/
├── ⚙️ configs/
│   └── default.yaml                 ✅ classes, sampling rate, association and decision thresholds
│
├── 🗂️ data/
│   ├── README.md                    ✅ datasets, licences, Site Video Set plan, attribution
│   ├── site_video_set/
│   │   ├── clips.csv                🟡 clip list template (source, licence, duration, split)
│   │   └── annotations/             ⬜ CVAT exports (MOT + COCO)
│   ├── raw/                         ⬜ downloaded datasets (not committed: too large)
│   └── processed/                   ⬜ converted labels and splits (not committed)
│
├── 🧠 src/wsm/                      the Python package
│   ├── __init__.py                  ✅
│   ├── association.py               ✅ head and torso bands, overlap share, one item per worker
│   ├── decision.py                  ✅ visible frames, present / missing shares, green / red / orange, live colour
│   ├── config.py                    ✅ loads configs/default.yaml
│   ├── labels.py                    ✅ SH17 classes → worker, helmet, vest
│   ├── detector.py                  ✅ Faster R-CNN with a 4-class head; load weights; detect on a frame
│   ├── tracker.py                   ✅ ByteTrack wrapper (worker boxes only)
│   ├── pipeline.py                  ✅ video → frames → detect → track → associate → decide → annotated video
│   ├── train.py                     ✅ resumable training + COCO evaluation (used for the SH17 run)
│   ├── cvat.py                      ✅ reads CVAT for video 1.1 exports (tracks, occlusion, outcomes)
│   └── evaluation.py                ✅ MOTA, IDF1, ID switches, per-worker scores, frame vs track
│
├── 🧪 tests/
│   ├── test_association.py          ✅ 6 tests
│   ├── test_decision.py             ✅ 8 tests
│   ├── test_labels.py               ✅ 4 tests
│   ├── test_pipeline.py             ✅ 5 tests
│   ├── test_video.py                ✅ whole pipeline on a generated video
│   ├── test_cvat.py                 ✅ 3 tests
│   └── test_evaluation.py           ✅ 7 tests
│
├── 📓 notebooks/
│   ├── 01_train_detector.ipynb      ✅ Colab: download SH17, prepare, smoke test, train, save detector.pt
│   ├── 01k_train_detector_kaggle.ipynb ✅ Kaggle version, used for the final training run
│   └── 02_finetune_and_evaluate.ipynb 🟡 Colab: convert annotations, fine-tune on video, tune on val, test once (waits for the Site Video Set)
├── 🛠️ scripts/
│   ├── prepare_sh17.py              ✅ SH17 → COCO (worker, helmet, vest)
│   ├── train_detector.py            ✅ training from the command line
│   ├── analyse_video.py             ✅ one video → annotated.mp4 + result.json
│   ├── cvat_to_dataset.py           ✅ CVAT exports → frames, COCO boxes, ground truth
│   └── evaluate.py                  ✅ all metrics + threshold tuning → results/evaluation_<split>.json
├── 🌐 web/
│   ├── streamlit_app.py             ✅ website: upload, result cards, annotated video, per-worker table, timeline
│   └── ui.py                        ✅ colours, animations and worker result cards
├── ⚖️ weights/                       ✅ detector.pt from the Kaggle run (166 MB, not committed)
├── 📊 results/                       🟡 sh17_metrics.jsonl (detector scores per epoch); site-clip evaluation not run yet
├── 📚 docs/
│   ├── proposal.pdf                 ✅ revised video-based proposal
│   ├── ANNOTATION.md                ✅ how to collect clips and annotate them in CVAT
│   └── screenshots/                 ✅ website results on a real clip
├── 🎞️ test/
│   └── README.md                    ✅ 12 trimmed Pexels demo clips: sources and what each shows (videos not committed)
│
├── pyproject.toml                   ✅ package metadata, pytest settings
├── requirements.txt                 ✅ dependencies
├── CITATION.cff                     ✅ how to cite
├── LICENSE                          ✅ MIT
└── README.md                        you are here
```

---

## 🧰 Tech stack

| Layer | Technology | Why |
|---|---|---|
| Detection | PyTorch · Torchvision Faster R-CNN (ResNet-50-FPN) | Strong on small objects; COCO pre-trained weights |
| Tracking | ByteTrack via Roboflow `trackers` (Apache 2.0) | Keeps partly hidden workers; no training needed |
| Video | OpenCV | Read, sample and write annotated frames |
| Annotation | CVAT (track mode) | Boxes with track IDs; MOT and COCO export |
| Evaluation | `pycocotools` (detection mAP) · MOTA, IDF1 and ID switches written in `evaluation.py` with SciPy's Hungarian matching | Standard, comparable metrics; small and tested |
| Website | Streamlit | A simple web page in pure Python |
| Training | Kaggle (free T4 GPU; Colab also supported) | GPU without local hardware; Kaggle runs keep going with the laptop off |
| Development | VS Code · pytest · GitHub | Local coding, tests, version control |
| Hosting of data and weights | Hugging Face Datasets · GitHub Releases | Large files kept out of Git, but public |

---

## 🔒 Ethics and privacy

| Area | Measure | Status |
|---|---|:---:|
| Identity | **No face recognition** and no identification of workers; a track ID means "worker 3 in this clip" only | ✅ (by design) |
| Scope of IDs | IDs are local to one video; no tracking across videos or cameras | ✅ (by design) |
| Purpose | An assistant for safety inspectors, **not** a disciplinary tool and not a certified safety decision | ✅ (by design) |
| Uncertainty | Unclear cases are shown as 🟠 *verify manually*, never as a confident 🔴 or 🟢 | ✅ (in `decision.py`) |
| Video data | Only free-licence footage, with its licence and source recorded | 🟡 (rules written) |
| Uploaded videos | Processed on the machine running the website; not sent elsewhere; deleted after analysis | ✅ (in `streamlit_app.py`) |

---

## 🚀 Getting started

### Prerequisites

Python 3.10 or newer, Git, and (optionally) an NVIDIA GPU. Without a GPU, train on Kaggle or Google Colab.

### Install

```bash
git clone https://github.com/zainmalik688/Workplace-Safety-Monitor.git
cd workplace-safety-monitor
python -m venv .venv
.venv\Scripts\activate             # Windows  (macOS / Linux: source .venv/bin/activate)
pip install -r requirements.txt    # install PyTorch for your machine first: pytorch.org
```

### Run the tests

```bash
pytest
```

### Run the website

```bash
streamlit run web/streamlit_app.py     # then open http://localhost:8501
```

On Windows with Smart App Control, `streamlit.exe` may be blocked; use `.venv\Scripts\python.exe -m streamlit run web\streamlit_app.py` instead.

The website needs trained weights at `weights/detector.pt` (download `detector.pt` from the Output tab of the Kaggle notebook below). Without them it opens but asks for the file.

### Analyse a video from the command line

```bash
python scripts/analyse_video.py --video site.mp4 --weights weights/detector.pt --out outputs/site
```

### Train on Kaggle (used for the final model)

Open [`notebooks/01k_train_detector_kaggle.ipynb`](notebooks/01k_train_detector_kaggle.ipynb) on Kaggle, add the SH17 dataset, select **GPU T4 x2**, and use **Save Version → Save & Run All (Commit)** so it runs on Kaggle's servers even with your laptop off. When it finishes, download `detector.pt` and `metrics.jsonl` (saved here as `results/sh17_metrics.jsonl`) from the version's **Output** tab.

### Train on Colab

Open [`notebooks/01_train_detector.ipynb`](notebooks/01_train_detector.ipynb) in Colab (**File → Open notebook → GitHub**), select **Runtime → Change runtime type → T4 GPU**, and run all cells. It downloads SH17, trains Faster R-CNN, and saves `detector.pt` to your Google Drive (`MyDrive/wsm/weights/`). If Colab disconnects, run all cells again: training resumes.

---

## 🚦 Roadmap

```mermaid
flowchart LR
    P1["✅ Phase 1 · weeks 1–2<br/>Data setup<br/>downloads · label mapping"]
    P2["✅ Phase 2 · weeks 3–5<br/>Detector training<br/>Faster R-CNN on Kaggle"]
    P3["🟡 Phase 3 · weeks 6–7<br/>Site Video Set<br/>collect · annotate in CVAT"]
    P4["🟡 Phase 4 · weeks 8–9<br/>Tracking + association<br/>ByteTrack · head and torso bands"]
    P5["🟡 Phase 5 · weeks 10–11<br/>Temporal decision<br/>per-worker rules · tuning"]
    P6["🟡 Phase 6 · weeks 12–13<br/>Evaluation + website<br/>metrics · Streamlit"]
    P7["⬜ Phase 7 · week 14<br/>Report + demo"]
    P1 --> P2 --> P3 --> P4 --> P5 --> P6 --> P7

    classDef done fill:#2e8b47,stroke:#14532d,color:#ffffff
    classDef partial fill:#f59e0b,stroke:#92400e,color:#111111
    classDef planned fill:#475569,stroke:#1e293b,color:#ffffff
    class P1,P2 done
    class P3,P4,P5,P6 partial
    class P7 planned
```

Phases 1–2 are ✅: SH17 is prepared and the detector is trained (mAP@0.5 0.731 on the SH17 validation split). Phases 3–6 are 🟡: their code, the website and the annotation guide are written and tested, but the Site Video Set clips still have to be collected and annotated, so tracking (MOTA, IDF1) and per-worker accuracy on real site video are not measured yet. Each phase ends with a working, tested part of the system.

---

## 📏 Evaluation plan

| Area | What is tested | Metrics |
|---|---|---|
| Detection | Faster R-CNN on Site Video Set **test clips** | Precision, recall, AP per class, mAP@0.5, mAP@[.5:.95] |
| Tracking | ByteTrack worker tracks vs ground-truth track IDs | MOTA, IDF1, ID switches (HOTA with TrackEval: optional extra) |
| Association | Measured through the per-worker results below (a wrong link changes the worker's outcome) | Per-worker accuracy, violation precision and recall |
| Per-worker decision | Final outcome vs the per-worker label | Accuracy, violation precision and recall, share of 🟠 |
| **Key experiment** | **Frame-level** decisions vs **track-level** decisions | Label changes per track (flicker), false violations, per-worker accuracy |
| Speed | Whole pipeline on a GPU and on CPU | Frames per second |

Thresholds are tuned on **validation clips only**; test clips are used **once**, at the end. Results will be reported as obtained.

**Results so far:**

- 33 unit tests plus an end-to-end video test pass (34 in total), and the whole evaluation runs on generated clips (with a stand-in detector).
- Detector trained on SH17 (12 epochs, Kaggle T4): on the **SH17 validation split**, mAP 0.502 and mAP@0.5 0.731; AP worker 0.670, helmet 0.507, vest 0.328 ([`results/sh17_metrics.jsonl`](results/sh17_metrics.jsonl)). These are image scores, not scores on the Site Video Set test clips.
- Speed on a laptop CPU: about 9 s per 720p frame, so a 10 s clip at 5 fps takes about 7–8 minutes.
- Tracking and per-worker results on real site video have **not been measured yet** (the Site Video Set is not collected).

Note on the key experiment: the track-level live colour stays 🟠 until a worker has 5 clearly visible frames, and those warm-up frames count as disagreeing with the truth. The report shows both label changes and agreement so the trade-off is visible.

---

## 🎥 Demo on real clips

Twelve short free clips from Pexels are listed in [`test/README.md`](test/README.md), with what a person sees in each (full PPE, one item missing, or none). They have no labels, so they show how the system behaves; they are **not** an accuracy measurement.

**Clip 04** (three workers, all wearing a helmet and a vest, bending over close to the camera):

| What a person sees | Website result |
| --- | --- |
| 3 workers, all with helmet + vest | 0 fully equipped · 2 "missing PPE" (one helmet, one vest) · 1 "verify manually" |

![Result banner and worker cards for clip 04](docs/screenshots/clip04_results.png)
![Annotated video and per-worker table for clip 04](docs/screenshots/clip04_video_and_table.png)
![Per-worker timeline for clip 04](docs/screenshots/clip04_timeline.png)

**What went wrong and why:** the detector found every helmet and vest (thin white boxes in the annotated video). The mistakes come from the association step: the workers are bending and partly outside the frame, so their items sit lower in their boxes than the head and torso bands expect. For the front worker about 49 % of the vest was inside the torso band and about 43 % of the helmet inside the head band (measured on the screenshot), just under the 50 % needed. The other clips have not been recorded yet.

---

## ⚠️ Known limitations

- **Pose:** head and torso bands are fixed shares of the worker box and assume an upright worker (see above). Bending or crouching workers can be reported as missing PPE. A pose-aware band (from body keypoints) would fix this.
- **Thresholds not tuned:** all thresholds in [`configs/default.yaml`](configs/default.yaml) are starting values. They must be tuned on labelled validation clips, which need the Site Video Set; they were deliberately **not** changed to fit the demo clips.
- **Vests:** the weakest class (AP 0.328 on SH17 validation), so vests are missed more often than helmets.
- **Speed:** about 9 s per frame on a laptop CPU; real-time use needs a GPU.
- **ID switches:** a worker who is lost and found again gets a new ID and appears twice.
- **Caps:** a cloth cap may be mistaken for a helmet.

---

## 📜 Open source and licences

The whole project is open: code, annotations, trained models and documentation.

| Part | Licence |
|---|---|
| Source code | [MIT](LICENSE) |
| Site Video Set annotations | CC BY 4.0 |
| Site Video Set clips | Each clip's own free licence (recorded in `data/site_video_set/clips.csv`) |
| Trained weights (trained on SH17) | CC BY-NC-SA 4.0, following SH17's licence |
| SH17 · Hard Hat Workers | Their own licences; downloaded from the official sources (SH17 by the training notebooks) |

Third-party datasets are downloaded rather than copied into this repository, because they are several gigabytes (GitHub's limit is 100 MB per file) and their licences require attribution.

---

## 🔖 Citation

If you use this project, cite it with [`CITATION.cff`](CITATION.cff) (GitHub shows a **Cite this repository** button), and cite the methods and data it builds on:

- S. Ren, K. He, R. Girshick and J. Sun, "Faster R-CNN: Towards real-time object detection with region proposal networks," *NeurIPS*, 2015.
- Y. Zhang et al., "ByteTrack: Multi-object tracking by associating every detection box," *ECCV*, 2022.
- H. M. Ahmad and A. Rahimi, "SH17: A dataset for human safety and personal protective equipment detection in manufacturing industry," *Journal of Safety Science and Resilience*, 2024.

---

<div align="center">

**Workplace Safety Monitor** · Computer Vision Project · Bahria University, Islamabad<br/>
<sub>Developed by Muhammad Zain Ul Abidin · Revised proposal: <a href="docs/proposal.pdf">docs/proposal.pdf</a></sub>

</div>
