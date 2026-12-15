# Demo clips

Twelve short clips for trying the website. They are **not** the Site Video Set: they have no labels, so they are used for demonstration only, never to measure accuracy.

All clips are free stock videos from [Pexels](https://www.pexels.com) (Pexels licence: free to use, no attribution required). Each was trimmed to the part where the workers are clearly visible (5–8 s) and shrunk to 720p with FFmpeg, so one clip takes about 4–6 minutes to analyse on a laptop CPU. The video files are not committed (`.gitignore` blocks `*.mp4`); download them again from Pexels by their video number.

"What a person sees" is the true answer when you watch the clip, not a model result.

| Clip | Pexels video | Part kept | What a person sees |
| --- | --- | --- | --- |
| `01_green_two_workers_far.mp4` | [8964933](https://www.pexels.com/video/man-and-woman-walking-on-a-construction-site-8964933/) | 0–6.5 s | 2 workers far away, helmet + vest |
| `02_green_two_workers_walking.mp4` | [8965526](https://www.pexels.com/video/construction-workers-walking-at-the-construction-site-8965526/) | 5–12.6 s | the same kind of scene, workers coming closer, helmet + vest |
| `03_green_corridor_vest.mp4` | [5434220](https://www.pexels.com/video/back-view-of-workers-walking-in-construction-site-5434220/) | 7–15 s | worker from behind, red helmet + X vest; more workers at the end |
| `04_green_orange_vest_group.mp4` | [19832500](https://www.pexels.com/video/a-group-of-men-in-orange-vests-and-hard-hats-working-on-a-construction-site-19832500/) | whole (4.9 s) | 3 workers bending over, all with helmet + vest |
| `05_green_cement_bags.mp4` | 17415536 | 0–6 s | worker carrying bags, helmet + vest |
| `06_green_helmet_glasses.mp4` | 15783302 | 0–6 s | close-up worker, white helmet + orange vest |
| `07_green_rigging_worker.mp4` | 13751987 | whole (8.1 s) | blue helmet + red vest |
| `08_green_red_vest_cables.mp4` | 13752045 | 9–16.2 s | blue helmet + red vest (part where the head is in view) |
| `09_mixed_scaffolding_no_vest.mp4` | 13751993 | whole (6.4 s) | one worker with helmet + vest, **one with a helmet but no vest** |
| `10_red_bricklayers_group.mp4` | 16752316 | 0–8 s | bricklayers with **no helmet and no vest** |
| `11_red_bricklayer_wall.mp4` | 16908395 | 8–15.8 s | one worker with a cloth cap, **no helmet, no vest** |
| `12_red_worker_by_wall.mp4` | 16752354 | 0–6 s | one worker, **no helmet, no vest** |

## Results seen so far

Only clip 04 has been checked and recorded (screenshots in [`docs/screenshots/`](../docs/screenshots/)):

| Clip | What a person sees | Website result |
| --- | --- | --- |
| 04 | 3 workers, all with helmet + vest | 0 fully equipped, 2 "missing PPE" (one helmet, one vest), 1 "verify manually" |

The detector found every helmet and vest in clip 04 (the thin white boxes in the annotated video). The wrong results come from the **association step**: it looks for the helmet in the top quarter of a worker's box and the vest in its middle part, which assumes an upright worker. These workers are bending over and cut off by the frame edge, so their items fall outside those zones. See "Known limitations" in the main README.
