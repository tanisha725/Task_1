# Task 1: Conveyor Belt Monitor

A real-time system that reads a fixed CCTV camera pointed at a moving belt and reports three live numbers:

1. **Object count**: how many objects have passed a counting line.
2. **Object speed**: the speed of each object, in cm/s.
3. **Belt speed**: the speed of the belt surface itself, in cm/s.

It uses classical computer vision only (OpenCV and NumPy), with no neural network and no GPU.

![Annotated output](../sample_data/demo_frame.png)

*Top: the camera view with tracked objects, their IDs and speeds, and the red counting line. Bottom: the belt "flattened" to a top-down view, with the object mask in green.*

---

## Plan of action

1. **Fix the camera angle with a calibration step.** The user clicks the 4 corners of a belt section and types in its real length and width. A homography (a perspective transform) warps that region into a flat, top-down strip where 1 cm is always 4 pixels. Every later step works in this strip, so speeds come out in real cm/s and the camera can be off-angle.
2. **Measure belt speed from the belt surface itself.** Phase correlation compares two consecutive strips and returns how many pixels the surface moved. Detected objects are blanked out first, so an object that slips on the belt doesn't affect the reading. This works even when the belt is empty.
3. **Detect objects against a model of the empty belt.** Each pixel is compared to a background model. The model is only updated where there is no object, so items on a stopped belt don't fade into the background. A brightness-gain correction absorbs sudden lighting changes.
4. **Split touching objects.** Each blob is scanned column by column along the belt. It's split where it narrows (a neck between two round items) or where a strong edge crosses it (the seam between two boxes).
5. **Track with a belt-motion prediction.** Before matching, every track is moved forward by the measured belt shift. This keeps IDs stable when the belt slows down, stops or speeds up, and when spacing is uneven. Lost tracks "coast" for a few frames to bridge short occlusions.
6. **Count once and measure speed.** A track is counted the first time its centre crosses the line in the downstream direction. Object speed is the displacement of its box edge over about 0.5 s, using an edge that is fully in view.

### Why no deep-learning detector?

The camera is fixed and the question is "what is on the belt and how fast is it moving", not "what kind of object is this". Background subtraction finds any object, of any shape or colour, without training data. A detector like YOLO only finds the classes it was trained on, needs labelled factory images, and is much heavier to run on a CPU. On this task the whole pipeline takes about 2.5 ms per frame on a laptop CPU (measured, see below). That leaves plenty of headroom for a small edge device and for running several cameras on one box.

---

## Files

| File | Purpose |
|------|---------|
| `main.py` | The monitor: calibration, live processing, overlay, logs. |
| `make_test_video.py` | Renders a synthetic CCTV-style belt video with **known ground truth**. |
| `evaluate.py` | Compares `main.py`'s logs against that ground truth. |

---

## How to run

Run these from the repository root, after `pip install -r requirements.txt`.

### A. Reproduce the measured results (synthetic video)

```bash
python task1/make_test_video.py --out sample_data/synthetic_belt.mp4
python task1/main.py --source sample_data/synthetic_belt.mp4 \
    --config sample_data/synthetic_belt_config.json \
    --output outputs/task1/annotated.mp4 --log-dir outputs/task1
python task1/evaluate.py --ground-truth sample_data/synthetic_belt_ground_truth.json \
    --log-dir outputs/task1
```

Add `--no-display` to run without a window, for example on a headless device.

### B. Run on a real camera or recording

```bash
# 1. One-time calibration: click the 4 belt corners, then type length and width in cm
python task1/main.py --source 0 --calibrate --config task1/config.json

# 2. Run live (webcam 0), or pass a video file or RTSP URL as --source
python task1/main.py --source 0 --config task1/config.json --output outputs/task1/live.mp4
```

**Corner order matters:** click clockwise, starting at the **far upstream** corner. The 1st→2nd corner edge must point in the direction the belt moves.

### Command-line options

| Option | Meaning |
|--------|---------|
| `--source` | Webcam index (`0`), video file, or stream URL |
| `--config` | Calibration and settings JSON (default `task1/config.json`) |
| `--calibrate` | Click the corners and save the config, then exit |
| `--output` | Save the annotated video |
| `--log-dir` | Write `frames.csv` (belt speed per frame) and `counts.csv` (one row per counted object) |
| `--no-display` | No preview window |
| `--max-frames` | Stop after N frames |

All tuning values (threshold, minimum object size, count-line position and so on) are listed in `DEFAULTS` at the top of `main.py`. Any of them can be overridden in the config JSON.

---

## Recording the real demo

Any moving surface works: a treadmill, a toy conveyor, or a long sheet of paper or cloth pulled at a steady pace.

- Mount the phone or webcam **fixed**, slightly off-angle, at 720p or lower. Don't use 4K.
- Give the belt some **texture**, such as a few strips of tape, writing or a patterned cloth. A perfectly plain belt has nothing to measure. The system detects this and falls back to the objects' speed (see the limitations below).
- Include the hard cases: objects touching, uneven gaps, slowing down and stopping the belt, and switching a light on or off.
- Measure the real belt section length and width with a ruler for calibration.

---

## Results (measured)

All numbers come from running the commands above. The synthetic video is 40 s at 30 FPS, 640×360, JPEG-compressed with sensor noise and blur, viewed off-angle. It includes 3 touching pairs, uneven gaps, and one object slipping at 80 % of belt speed. The belt runs at 20 cm/s, slows to 8 cm/s, stops for 4 s and restarts at 25 cm/s. The lights dim to 65 % at t = 30 s.

| Metric | Default scene (seed 7) |
|--------|-----------------------|
| Objects counted | **18 / 18** (no misses, no false counts) |
| Belt speed, mean absolute error | 0.32 cm/s (95th percentile 0.86 cm/s) |
| Belt speed while stopped | mean −0.02 cm/s (true 0) |
| Object speed, mean absolute error (at the count line) | 0.28 cm/s over 18 objects |
| Slipping object | measured 20.0 cm/s, true 20.0, while the belt ran at 25 |

Three other random layouts (seeds 11, 23 and 42) also counted exactly right (17/17, 17/17, 18/18). Their belt-speed MAE was 0.27–0.31 cm/s and their object-speed MAE 0.31–0.78 cm/s.

**Speed:** Apple M5 laptop CPU, OpenCV 5.1, 1,200 frames:

| Measurement | Result |
|-------------|--------|
| Pipeline only (rectify → detect → track), mean | 2.5 ms/frame (≈ 400 FPS) |
| Same, OpenCV limited to 1 thread | 2.5 ms/frame |
| End to end including video decode, no drawing | 3.25 s for 1,200 frames (≈ 370 FPS) |
| End to end with drawing and writing the output video | 5.2 s for 1,200 frames (≈ 230 FPS) |

I haven't measured it on edge hardware (for example a Raspberry Pi or Jetson). Those CPUs are several times slower than this laptop, but the pipeline has a large margin over the 25–30 FPS a CCTV camera produces.

**Edge cases tested:** missing video, missing or invalid config, a config with the wrong number of corners, a non-video file, and a video shorter than the background warm-up all stop with a clear message. On a perfectly plain belt the belt-speed reading is marked as unreliable. The system then reports the median object speed instead (30.0 cm/s, true 30), or holds the last value when no objects are present.

> **Important:** the synthetic video is cleaner than a real factory: solid-coloured objects, a uniform belt, and known geometry. Its numbers show that the logic is correct; they are not a promise of real-world accuracy.

---

## Limitations and possible improvements

- **Low-contrast objects.** An object of the same colour as the belt won't be detected, because detection relies on colour difference. *Improvement:* add edge or texture cues, or a small trained segmentation model if the products are known.
- **Touching objects without a visible seam.** Two identical boxes pressed together with no edge between them look like one long box. *Improvement:* use the known product length, or a top-down camera angle.
- **Overlapping or stacked objects** are counted as one.
- **Plain belt.** A belt with no texture can't be measured directly. The fallback is the speed of objects on it, or the last good value.
- **Background warm-up.** The first 30 frames (1 s) build the empty-belt model. If the belt is stopped with items on it at start-up, those items become part of the model until it slowly adapts.
- **Long stops.** Object pixels still adapt at 1/20 of the normal rate, so an item stopped for a very long time (minutes) eventually fades into the background.
- **Shadows** are counted as part of the object, which enlarges its box but doesn't affect counting.
- **Calibration accuracy** limits speed accuracy. A 2 % error in the measured belt length gives a 2 % speed error.
- **Speed resolution.** Object speed is measured from whole-pixel box edges over 0.5 s, so it moves in steps of about 0.5 cm/s. Belt speed uses sub-pixel phase correlation and is finer.
