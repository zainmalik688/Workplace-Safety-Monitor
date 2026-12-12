# Workplace Safety Monitor

**Video-based PPE compliance monitoring for construction sites.**
Faster R-CNN detects workers, safety helmets and high-visibility vests in each video frame, ByteTrack gives every worker a stable ID, and a per-worker decision over time marks each worker **compliant**, a **potential violation**, or **verify manually**.

> The system assists human safety inspectors. It does not guarantee safety and does not replace them.

![status](https://img.shields.io/badge/status-in%20development-orange)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![license](https://img.shields.io/badge/code-MIT-green)
![data](https://img.shields.io/badge/annotations-CC%20BY%204.0-lightgrey)

---

## Why this project

Most helmet detectors work on single images and report that a helmet appears *somewhere* in the frame. On video this causes three problems:

1. A detected helmet is not proof that a particular worker is wearing it.
2. A missed detection is treated as a violation, even when the worker's head is hidden.
3. Frame-by-frame labels flicker as workers move, turn or pass behind equipment.

This project links each helmet and vest to **one tracked worker**, and decides compliance from **all the frames where that worker is clearly visible**, not from one frame.

## How it works

```mermaid
flowchart LR
    A[Video input] --> B[Frame sampling<br/>about 5 fps]
    B --> C[Faster R-CNN<br/>worker, helmet, vest]
    C --> D[ByteTrack<br/>one ID per worker]
    D --> E[Worker–PPE association<br/>head and torso bands]
    E --> F[Per-track temporal decision]
    F --> G[Annotated video,<br/>timeline and summary]
```

| Step | What happens |
| --- | --- |
| Detection | A Faster R-CNN (ResNet-50-FPN) model, fine-tuned on PPE data, finds workers, helmets and vests in sampled frames. |
| Tracking | ByteTrack links worker boxes across frames, including low-confidence (partly hidden) workers. |
| Association | Each helmet is linked to the worker whose head band it overlaps; each vest to the worker whose torso band it overlaps. Each item goes to at most one worker. |
| Temporal decision | Only clearly visible frames count. Helmet and vest present in most visible frames → **green**. Missing in most → **red** (with its time span). Too few frames or mixed evidence → **orange**. |
| Output | Annotated video with colour-coded worker IDs, a per-worker timeline and a compliance summary on a Streamlit website. |

All thresholds (minimum visible frames, agreement shares, sliding window) are starting values in [`configs/default.yaml`](configs/default.yaml) and are tuned on validation clips only.

## Project status

| Phase | Weeks | Status |
| --- | --- | --- |
| 1. Data setup | 1–2 | Planned |
| 2. Detector training | 3–5 | Planned |
| 3. Video annotation (Site Video Set) | 6–7 | Planned |
| 4. Tracking and association | 8–9 | Planned |
| 5. Temporal decision | 10–11 | Planned |
| 6. Evaluation and Streamlit website | 12–13 | Planned |
| 7. Report and demo | 14 | Planned |

No experiments have been run yet, and no accuracy figures are claimed.

## Repository structure

```text
workplace-safety-monitor/
├── web/                 Streamlit website (upload a video, view results)
├── configs/             Class names, sampling rate and decision thresholds
├── data/                Dataset download scripts' output (not committed) and data docs
├── docs/                Project proposal and reports
├── notebooks/           Colab notebooks for training and evaluation
├── scripts/             Dataset download, label conversion, evaluation scripts
├── src/wsm/             The Python package: detection, tracking, association, decision
└── tests/               Unit tests for association and decision logic
```

## Getting started

```bash
git clone https://github.com/zainmalik688/workplace-safety-monitor.git
cd workplace-safety-monitor
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

Install PyTorch for your machine first if you have a GPU (see [pytorch.org](https://pytorch.org/get-started/locally/)). Training runs on **Google Colab** (free GPU); development and the Streamlit website run locally in VS Code.

## Datasets

| Dataset | Use | Licence |
| --- | --- | --- |
| [SH17](https://github.com/ahmadmughees/SH17dataset) | Main detector training (Person, Head, Helmet, Safety-vest) | CC BY-NC-SA 4.0 |
| [Hard Hat Workers](https://public.roboflow.com/object-detection/hard-hat-workers) | Extra helmet and head examples | Public domain |
| **Site Video Set** (this project) | Video fine-tuning and testing, with worker track IDs and per-worker labels | Annotations: CC BY 4.0 |

Third-party datasets are downloaded from their official sources by the scripts in [`scripts/`](scripts/), so their licences and attribution stay intact. Everything this project creates — code, annotations, the Site Video Set labels and trained models — is released openly. See [`data/README.md`](data/README.md).

## Open source

| Part | Licence |
| --- | --- |
| Source code | [MIT](LICENSE) |
| Site Video Set annotations | [CC BY 4.0](data/README.md) |
| Trained model weights (trained on SH17) | CC BY-NC-SA 4.0, following SH17's licence |

## Scope

In scope: worker, helmet and vest detection in video; worker tracking within one video; per-worker compliance decisions; offline processing of uploaded clips.
Out of scope: face recognition or identifying workers, tracking across cameras, live camera streams, disciplinary use, certified safety decisions.

## Citation

If you use this project, please cite it using [`CITATION.cff`](CITATION.cff).

## Author

**Muhammad Zain Ul Abidin** — BS Artificial Intelligence, Bahria University Islamabad.
