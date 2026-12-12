# Guardex Computer Vision Assignment

Lightweight computer vision for factory CCTV: solutions designed to run in real time on a CPU, using the fixed, low-resolution, imperfect cameras that plants already have.

| Task | Problem | Folder |
|------|---------|--------|
| 1 | Count objects on a conveyor belt and measure each object's speed and the belt's speed, live | [`task1/`](task1/README.md) |
| 2 | *To be added* | `task2/` |

---

## Task 1: Conveyor belt monitor

**Problem.** A CCTV camera watches a conveyor belt. The plant manager wants three live numbers: how many objects have passed, the speed of each object, and the speed of the belt. The system must cope with real line conditions: objects touching, uneven spacing, the belt slowing or stopping, and changing light.

**Approach** (classical OpenCV, no neural network):

1. **Perspective calibration:** a homography flattens the off-angle belt into a top-down strip with a known number of pixels per cm.
2. **Belt speed:** phase correlation between consecutive frames, on the belt surface only, with objects masked out.
3. **Object detection:** an empty-belt background model that doesn't learn stopped objects, with brightness-gain correction for lighting changes.
4. **Touching objects** are split where the blob narrows or where a seam edge crosses it.
5. **Tracking:** tracks are moved by the measured belt motion before matching, which keeps IDs stable when the belt slows down or stops.
6. **Counting and speed:** a track is counted once when it crosses the line; object speed comes from edge displacement over 0.5 s.

**Why it is lightweight:** no model weights, no GPU, and about 2.5 ms per frame on a laptop CPU (measured). The only dependencies are OpenCV and NumPy.

**Measured on a synthetic CCTV-style video with known ground truth** (details in [`task1/README.md`](task1/README.md)):

| Metric | Result |
|--------|--------|
| Count | 18 / 18 (also exact on 3 other random layouts) |
| Belt speed error (mean) | 0.32 cm/s, across 20 → 8 → 0 → 25 cm/s |
| Object speed error (mean) | 0.28 cm/s, including a slipping object |
| Processing time | 2.5 ms/frame pipeline, ≈ 370 FPS end to end incl. decoding (Apple M5 CPU) |

---

## Installation

Requires Python 3.9 or newer.

```bash
git clone <repository-url>
cd guardex-computer-vision
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Running Task 1

```bash
# Reproduce the measured results on the synthetic test video
python task1/make_test_video.py --out sample_data/synthetic_belt.mp4
python task1/main.py --source sample_data/synthetic_belt.mp4 \
    --config sample_data/synthetic_belt_config.json \
    --output outputs/task1/annotated.mp4 --log-dir outputs/task1
python task1/evaluate.py --ground-truth sample_data/synthetic_belt_ground_truth.json \
    --log-dir outputs/task1

# Real camera: calibrate once, then run live
python task1/main.py --source 0 --calibrate --config task1/config.json
python task1/main.py --source 0 --config task1/config.json
```

**Expected output:** a window (or `outputs/task1/annotated.mp4`) showing the count, the belt speed and state (RUNNING / STOPPED), and a box with an ID and speed for each object. The terminal prints a summary with the processing time. `evaluate.py` prints the count and speed errors against the ground truth.

---

## Repository structure

```
guardex-computer-vision/
├── task1/
│   ├── main.py               # the conveyor monitor
│   ├── make_test_video.py    # synthetic test video with ground truth
│   ├── evaluate.py           # measures accuracy against the ground truth
│   └── README.md
├── task2/                    # to be added
├── sample_data/              # test config, ground truth and a sample frame
├── requirements.txt
└── README.md
```

Generated videos and logs go to `outputs/` and are not committed. The test video is recreated with one command.

## Limitations and future work (Task 1)

- Objects must differ in colour or brightness from the belt. A belt-coloured object isn't detected.
- Identical boxes pressed together with no visible seam are counted as one.
- A plain, textureless belt can't be measured directly. The system falls back to object speeds.
- Accuracy is measured on synthetic footage. The real-footage demo shows the behaviour but has no ground truth.
- Future work: profile on real edge hardware (Raspberry Pi / Jetson), add an optional tiny segmentation model for low-contrast products, and publish counts over MQTT or REST to the plant dashboard.
