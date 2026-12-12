"""
Real-time conveyor belt monitor: object count, per-object speed, belt speed.

Pipeline for every frame (all classical OpenCV, CPU only, no neural network):
  1. Rectify   - warp the off-angle belt region to a flat top-down strip
                 using a homography, so pixels map to real centimetres.
  2. Belt speed- phase correlation between consecutive strips measures how
                 far the belt surface moved (sub-pixel, works with no objects).
  3. Detect    - compare the strip to a background model of the empty belt;
                 split blobs that contain several touching objects.
  4. Track     - move each track by the measured belt shift, then match it to
                 the nearest detection (stable IDs with uneven spacing/stops).
  5. Measure   - object speed = displacement over a short time window;
                 count an object once when its track crosses the count line.

Usage:
  python task1/main.py --source 0 --calibrate --config task1/config.json
  python task1/main.py --source 0 --config task1/config.json
  python task1/main.py --source video.mp4 --config cfg.json --output out.mp4
"""
import argparse
import csv
import json
import os
import sys
import time

import cv2
import numpy as np

# Tunable settings. Any of them can be overridden in the JSON config.
DEFAULTS = {
    "count_line_fraction": 0.6,     # count line position along the belt (0..1)
    "px_per_cm": 4.0,               # resolution of the rectified strip
    "diff_threshold": 30,           # colour difference (0-255) that means "object"
    "min_object_area_cm2": 20.0,    # smaller blobs are treated as noise
    "min_split_length_cm": 5.0,     # touching-object pieces must be at least this long
    "background_rate": 0.02,        # how fast the empty-belt model adapts
    "background_init_frames": 30,   # frames used to build the first model
    "min_phase_confidence": 0.05,   # below this the belt-speed reading is unreliable
    "min_belt_texture": 2.0,        # grey-level std; a plainer belt cannot be measured
    "stopped_speed_cm_s": 0.5,      # below this the belt is reported as stopped
    "speed_window_s": 0.5,          # time window used for object speed
    "max_missed_frames": 10,        # keep a lost track alive this long (occlusion)
    "min_track_hits": 3,            # detections needed before a track may be counted
}


# ----------------------------------------------------------------------------
# Configuration and calibration
# ----------------------------------------------------------------------------
def load_config(path):
    """Read the JSON config and fill in defaults. Exits with a clear message."""
    if not os.path.isfile(path):
        sys.exit(f"Config '{path}' not found. Create one with --calibrate first.")
    try:
        with open(path) as f:
            user_config = json.load(f)
    except json.JSONDecodeError as err:
        sys.exit(f"Config '{path}' is not valid JSON: {err}")
    config = {**DEFAULTS, **user_config}
    corners = config.get("belt_corners")
    if not corners or len(corners) != 4:
        sys.exit("Config needs 'belt_corners': 4 [x, y] image points.")
    for key in ("belt_length_cm", "belt_width_cm"):
        if float(config.get(key, 0)) <= 0:
            sys.exit(f"Config needs a positive '{key}'.")
    return config


def open_source(source):
    """Open a webcam index ('0'), a video file or a stream URL."""
    is_camera = source.isdigit()
    if not is_camera and "://" not in source and not os.path.isfile(source):
        sys.exit(f"Video file '{source}' not found.")
    cap = cv2.VideoCapture(int(source) if is_camera else source)
    if not cap.isOpened():
        sys.exit(f"Could not open video source '{source}'.")
    return cap, is_camera


def run_calibration(source, config_path):
    """
    Click the 4 belt corners clockwise, starting at the far upstream corner
    (top-left of the flattened belt, objects move towards the 2nd corner).
    Then type the real length and width of that belt section.
    """
    cap, _ = open_source(source)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        sys.exit("Could not read a frame for calibration.")

    points = []

    def on_click(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append([x, y])

    window = "Calibrate: click 4 belt corners clockwise from far-upstream (q = quit)"
    cv2.namedWindow(window)
    cv2.setMouseCallback(window, on_click)
    while len(points) < 4:
        view = frame.copy()
        for i, p in enumerate(points):
            cv2.circle(view, tuple(p), 5, (0, 255, 255), -1)
            cv2.putText(view, str(i + 1), (p[0] + 6, p[1] - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.imshow(window, view)
        if cv2.waitKey(20) & 0xFF == ord("q"):
            sys.exit("Calibration cancelled.")
    cv2.destroyAllWindows()

    try:
        length = float(input("Real belt length between corners 1->2 (cm): "))
        width = float(input("Real belt width between corners 2->3 (cm): "))
    except ValueError:
        sys.exit("Please enter numbers, e.g. 60")
    config = {"belt_corners": points, "belt_length_cm": length, "belt_width_cm": width,
              "count_line_fraction": DEFAULTS["count_line_fraction"]}
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)
    print(f"Saved calibration to {config_path}")


def make_rectifier(config):
    """Homography from the camera image to a top-down strip (x = along belt)."""
    ppc = float(config["px_per_cm"])
    width_px = int(round(config["belt_length_cm"] * ppc))
    height_px = int(round(config["belt_width_cm"] * ppc))
    target = np.float32([[0, 0], [width_px, 0], [width_px, height_px], [0, height_px]])
    to_strip = cv2.getPerspectiveTransform(np.float32(config["belt_corners"]), target)
    return to_strip, np.linalg.inv(to_strip), (width_px, height_px)


# ----------------------------------------------------------------------------
# Belt speed
# ----------------------------------------------------------------------------
def measure_belt_shift(prev_gray, gray, window):
    """
    Phase correlation: finds the translation between two images from the
    phase of their Fourier transforms. Returns (shift along belt in px,
    confidence). It is insensitive to brightness changes, which helps under
    flickering or changing factory lighting.
    """
    (dx, dy), confidence = cv2.phaseCorrelate(prev_gray, gray, window)
    if abs(dy) > 2.0:            # the belt only moves along x; reject odd results
        confidence = 0.0
    return dx, confidence


def hide_objects(gray, mask):
    """
    Replace object pixels with the average belt brightness, so only the belt
    surface drives the phase correlation. Otherwise an object that slips
    (moves slower than the belt) would pull the belt-speed reading.
    """
    objects = cv2.dilate(mask, np.ones((9, 9), np.uint8)) > 0
    if objects.all():
        return gray
    belt_only = gray.copy()
    belt_only[objects] = gray[~objects].mean()
    return belt_only


def crop_for_speed(gray):
    """Ignore the outer margins, where static rails/belt edges would pull towards 0."""
    h, w = gray.shape
    return np.ascontiguousarray(gray[int(0.1 * h):int(0.9 * h), int(0.03 * w):int(0.97 * w)])


# ----------------------------------------------------------------------------
# Object detection
# ----------------------------------------------------------------------------
def foreground_mask(strip, background, prev_belt_pixels, threshold):
    """
    Pixels that differ from the empty-belt model are objects. A global gain
    factor first corrects sudden brightness changes (lights dimmed/brightened).
    """
    gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY).astype(np.float32)
    bg_gray = cv2.cvtColor(background, cv2.COLOR_BGR2GRAY)
    gain = np.median(bg_gray[prev_belt_pixels]) / max(np.median(gray[prev_belt_pixels]), 1.0)
    gain = float(np.clip(gain, 0.4, 2.5))

    corrected = strip.astype(np.float32) * gain
    difference = np.abs(corrected - background).max(axis=2)
    mask = (difference > threshold).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    return mask, np.clip(corrected, 0, 255).astype(np.uint8)


def update_background(background, strip, mask, rate):
    """
    Blend the new frame into the model mostly where there is NO object, so
    objects on a stopped belt are not "learned" as belt. Object pixels still
    update 20x slower, so a wrong model can never get stuck forever.
    """
    object_area = cv2.dilate(mask, np.ones((7, 7), np.uint8)) > 0
    rates = np.where(object_area, rate / 20.0, rate)[..., None].astype(np.float32)
    background += rates * (strip.astype(np.float32) - background)


def find_split_columns(blob_mask, blob_gray, min_len_px):
    """
    Touching objects form one blob. Look at the blob column by column (along
    the belt) and split where either:
      - the blob gets much narrower (a "neck" between two round objects), or
      - a strong edge crosses most of the blob (the seam between two boxes).
    """
    heights = blob_mask.sum(axis=0).astype(np.float32)
    edges = np.abs(cv2.Sobel(blob_gray, cv2.CV_32F, 1, 0, ksize=3)) > 60
    edge_span = (edges & blob_mask).sum(axis=0) / np.maximum(heights, 1)

    scores = np.zeros_like(heights)
    width = len(heights)
    for c in range(min_len_px, width - min_len_px):
        reference = min(heights[:c].max(), heights[c:].max())
        neck = 1.0 - heights[c] / max(reference, 1)
        scores[c] = max(neck if neck > 0.35 else 0, edge_span[c] if edge_span[c] > 0.6 else 0)

    splits = []
    for c in np.argsort(-scores):          # strongest candidates first
        if scores[c] <= 0:
            break
        if all(abs(c - s) >= min_len_px for s in splits):
            splits.append(int(c))
    return sorted(splits)


def detect_objects(mask, gray, config):
    """Return object boxes (in strip pixels) from the foreground mask."""
    ppc = config["px_per_cm"]
    min_area = config["min_object_area_cm2"] * ppc * ppc
    min_len = int(config["min_split_length_cm"] * ppc)
    strip_w = mask.shape[1]
    detections = []
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        if cv2.contourArea(contour) < min_area:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        blob = np.zeros((h, w), np.uint8)
        cv2.drawContours(blob, [contour], -1, 1, -1, offset=(-x, -y))   # filled blob
        blob = blob.astype(bool)
        cuts = [0] + find_split_columns(blob, gray[y:y + h, x:x + w], min_len) + [w]
        for c0, c1 in zip(cuts[:-1], cuts[1:]):
            rows = np.where(blob[:, c0:c1].any(axis=1))[0]
            if len(rows) == 0 or blob[:, c0:c1].sum() < min_area / 2:
                continue
            x0, x1 = x + c0, x + c1
            y0, y1 = y + rows[0], y + rows[-1] + 1
            detections.append({
                "x0": x0, "x1": x1, "y0": y0, "y1": y1,
                "cx": (x0 + x1) / 2, "cy": (y0 + y1) / 2,
                "at_start": x0 <= 1, "at_end": x1 >= strip_w - 1,   # partly out of view
            })
    return detections


# ----------------------------------------------------------------------------
# Tracking, speed and counting
# ----------------------------------------------------------------------------
def update_tracks(tracks, detections, shift_px, t, state, config):
    """
    Predict where every track should be (old position + belt shift), then
    greedily pair tracks and detections, closest first. Unmatched detections
    start new tracks; unmatched tracks "coast" for a few frames (occlusion).
    """
    gate_min = 3.0 * config["px_per_cm"]
    candidates = []
    for i, track in enumerate(tracks):
        predicted_x = track["cx"] + shift_px
        gate = max(0.5 * (track["x1"] - track["x0"]), gate_min)
        for j, det in enumerate(detections):
            dx, dy = det["cx"] - predicted_x, det["cy"] - track["cy"]
            if abs(dx) < gate and abs(dy) < gate:
                candidates.append((np.hypot(dx, dy), i, j))

    used_tracks, used_dets = set(), set()
    for _, i, j in sorted(candidates):
        if i in used_tracks or j in used_dets:
            continue
        used_tracks.add(i)
        used_dets.add(j)
        track, det = tracks[i], detections[j]
        track["prev_cx"] = track["cx"]
        track.update({k: det[k] for k in ("x0", "x1", "y0", "y1", "cx", "cy")})
        track["history"].append((t, det))
        track["hits"] += 1
        track["missed"] = 0
        track["matched"] = True

    for i, track in enumerate(tracks):
        if i not in used_tracks:           # not seen: move with the belt
            for key in ("x0", "x1", "cx"):
                track[key] += shift_px
            track["missed"] += 1
            track["matched"] = False

    for j, det in enumerate(detections):
        if j not in used_dets:
            state["next_id"] += 1
            tracks.append({**{k: det[k] for k in ("x0", "x1", "y0", "y1", "cx", "cy")},
                           "id": state["next_id"], "history": [(t, det)], "hits": 1,
                           "missed": 0, "matched": True, "counted": False,
                           "prev_cx": det["cx"], "speed": None})

    # Drop old history and lost tracks.
    keep = []
    for track in tracks:
        track["history"] = [h for h in track["history"] if t - h[0] <= 2 * config["speed_window_s"]]
        if track["missed"] <= config["max_missed_frames"]:
            keep.append(track)
    return keep


def estimate_object_speed(track, t, config):
    """
    Speed (cm/s) from the displacement over ~speed_window_s. Uses an edge
    that is fully in view in both samples, so an object that is still
    entering or already leaving the strip is measured correctly.
    """
    window = config["speed_window_s"]
    old = [h for h in track["history"] if t - h[0] <= window]
    if len(old) < 2:
        return None
    (t0, a), (t1, b) = old[0], old[-1]
    if t1 - t0 < 0.4 * window:
        return None
    positions = []
    if not a["at_end"] and not b["at_end"]:
        positions.append(b["x1"] - a["x1"])          # leading edge
    if not a["at_start"] and not b["at_start"]:
        positions.append(b["x0"] - a["x0"])          # trailing edge
    if not positions:
        return None
    return float(np.mean(positions)) / config["px_per_cm"] / (t1 - t0)


def check_count(track, line_x, config):
    """Count a track once, when its (detected) centre crosses the line downstream."""
    if track["counted"] or not track["matched"] or track["hits"] < config["min_track_hits"]:
        return False
    if track["prev_cx"] < line_x <= track["cx"]:
        track["counted"] = True
        return True
    return False


# ----------------------------------------------------------------------------
# Visualisation
# ----------------------------------------------------------------------------
def strip_to_image(points, to_image):
    pts = np.float32(points).reshape(-1, 1, 2)
    return np.int32(cv2.perspectiveTransform(pts, to_image))


def draw_overlay(frame, strip, mask, tracks, config, to_image, strip_size, info):
    """Annotated camera view on top, flattened belt + object mask underneath."""
    view = frame.copy()
    w, h = strip_size
    line_x = config["count_line_fraction"] * w
    cv2.polylines(view, [np.int32(config["belt_corners"])], True, (255, 200, 0), 1)
    cv2.polylines(view, [strip_to_image([[line_x, 0], [line_x, h]], to_image)], False, (0, 0, 255), 2)

    strip_view = strip.copy()
    strip_view[mask > 0] = (0.5 * strip_view[mask > 0] + [0, 90, 0]).astype(np.uint8)
    cv2.line(strip_view, (int(line_x), 0), (int(line_x), h), (0, 0, 255), 1)

    for track in tracks:
        if track["hits"] < config["min_track_hits"] or track["missed"] > 0:
            continue
        color = (0, 200, 255) if track["counted"] else (0, 255, 0)
        box = [[track["x0"], track["y0"]], [track["x1"], track["y0"]],
               [track["x1"], track["y1"]], [track["x0"], track["y1"]]]
        poly = strip_to_image(box, to_image)
        cv2.polylines(view, [poly], True, color, 2)
        label = f"#{track['id']} " + (f"{track['speed']:.1f}cm/s" if track["speed"] is not None else "--")
        x, y = poly[:, 0, 0].min(), poly[:, 0, 1].min() - 4
        cv2.putText(view, label, (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3)
        cv2.putText(view, label, (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
        cv2.rectangle(strip_view, (int(track["x0"]), int(track["y0"])),
                      (int(track["x1"]), int(track["y1"])), color, 1)

    lines = [f"COUNT: {info['count']}",
             f"BELT: {abs(info['belt_speed']) if info['belt_state'] == 'STOPPED' else info['belt_speed']:.1f} cm/s  {info['belt_state']}",
             f"processing: {info['ms']:.1f} ms/frame"]
    cv2.rectangle(view, (0, 0), (330, 24 * len(lines) + 8), (0, 0, 0), -1)
    for i, text in enumerate(lines):
        cv2.putText(view, text, (8, 22 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    scale = view.shape[1] / w
    strip_view = cv2.resize(strip_view, (view.shape[1], int(h * scale)))
    return np.vstack([view, strip_view])


# ----------------------------------------------------------------------------
# Main loop
# ----------------------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(description="Conveyor belt counter and speed monitor")
    parser.add_argument("--source", default="0", help="webcam index, video file or stream URL")
    parser.add_argument("--config", default=os.path.join(os.path.dirname(__file__), "config.json"))
    parser.add_argument("--calibrate", action="store_true", help="click belt corners and save config")
    parser.add_argument("--output", help="save the annotated video here (.mp4)")
    parser.add_argument("--log-dir", help="write frames.csv and counts.csv here")
    parser.add_argument("--no-display", action="store_true", help="run without a window")
    parser.add_argument("--max-frames", type=int, default=0, help="stop after N frames (0 = all)")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.calibrate:
        run_calibration(args.source, args.config)
        return

    config = load_config(args.config)
    to_strip, to_image, strip_size = make_rectifier(config)
    cap, is_camera = open_source(args.source)
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if fps and fps > 1 else 30.0
    line_x = config["count_line_fraction"] * strip_size[0]
    ppc = config["px_per_cm"]

    writer, frames_log, counts_log, log_files = None, None, None, []
    if args.log_dir:
        os.makedirs(args.log_dir, exist_ok=True)
        log_files = [open(os.path.join(args.log_dir, name), "w", newline="")
                     for name in ("frames.csv", "counts.csv")]
        frames_log, counts_log = csv.writer(log_files[0]), csv.writer(log_files[1])
        frames_log.writerow(["frame", "time_s", "belt_speed_cm_s", "confidence", "count"])
        counts_log.writerow(["count", "track_id", "time_s", "object_speed_cm_s"])

    background, init_frames = None, []
    prev_gray, window = None, None
    belt_pixels = np.ones(strip_size[::-1], bool)
    tracks, state = [], {"next_id": 0}
    count, belt_speed, recent_speeds = 0, 0.0, []
    processing_ms, frame_index, start_time = [], 0, time.monotonic()
    last_t = None

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if args.max_frames and frame_index >= args.max_frames:
            break
        # Timestamp: video time for files (exact), wall-clock for live cameras.
        t = time.monotonic() - start_time if is_camera else frame_index / fps
        dt = (t - last_t) if last_t is not None else 1.0 / fps
        last_t = t
        tic = time.perf_counter()

        strip = cv2.warpPerspective(frame, to_strip, strip_size)
        strip = cv2.GaussianBlur(strip, (5, 5), 0)
        gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY).astype(np.float32)

        # 1) Background model of the empty belt (built from the first frames).
        if background is None:
            init_frames.append(strip)
            if len(init_frames) >= config["background_init_frames"]:
                background = np.median(np.stack(init_frames), axis=0).astype(np.float32)
                init_frames = []
            frame_index += 1
            continue

        # 2) Object mask: what differs from the empty belt.
        mask, corrected = foreground_mask(strip, background, belt_pixels, config["diff_threshold"])
        belt_pixels = mask == 0

        # 3) Belt speed from consecutive frames, using the belt surface only.
        speed_gray = crop_for_speed(hide_objects(gray, mask))
        shift_px, confidence = 0.0, 0.0
        if prev_gray is not None:
            if window is None:
                window = cv2.createHanningWindow(speed_gray.shape[::-1], cv2.CV_32F)
            shift_px, confidence = measure_belt_shift(prev_gray, speed_gray, window)
        prev_gray = speed_gray
        if speed_gray.std() < config["min_belt_texture"]:
            confidence = 0.0                                # plain belt: nothing to lock on to
        if confidence >= config["min_phase_confidence"] and dt > 0:
            recent_speeds = (recent_speeds + [shift_px / ppc / dt])[-7:]
            belt_speed = float(np.median(recent_speeds))   # median rejects outliers
            belt_state = "STOPPED" if abs(belt_speed) < config["stopped_speed_cm_s"] else "RUNNING"
        else:
            # Unreliable reading: objects ride on the belt, so use their median
            # speed; with no objects either, hold the last good value.
            object_speeds = [tr["speed"] for tr in tracks
                             if tr["speed"] is not None and tr["missed"] == 0]
            if object_speeds:
                belt_speed = float(np.median(object_speeds))
                belt_state = "FROM OBJECTS"
            else:
                belt_state = "LOW CONFIDENCE"
            shift_px = belt_speed * ppc * dt

        # 4) Detect, track, measure speed and count.
        detections = detect_objects(mask, cv2.cvtColor(corrected, cv2.COLOR_BGR2GRAY), config)
        tracks = update_tracks(tracks, detections, shift_px, t, state, config)
        for track in tracks:
            if track["matched"]:
                track["speed"] = estimate_object_speed(track, t, config)
            if check_count(track, line_x, config):
                count += 1
                if counts_log:
                    counts_log.writerow([count, track["id"], round(t, 3),
                                         "" if track["speed"] is None else round(track["speed"], 2)])
        update_background(background, corrected, mask, config["background_rate"])
        processing_ms.append((time.perf_counter() - tic) * 1000)

        if frames_log:
            frames_log.writerow([frame_index, round(t, 3), round(belt_speed, 2),
                                 round(confidence, 3), count])
        if args.output or not args.no_display:
            info = {"count": count, "belt_speed": belt_speed, "belt_state": belt_state,
                    "ms": float(np.mean(processing_ms[-30:]))}
            view = draw_overlay(frame, strip, mask, tracks, config, to_image, strip_size, info)
            if args.output and writer is None:
                os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
                writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                         (view.shape[1], view.shape[0]))
            if writer is not None:
                writer.write(view)
            if not args.no_display:
                cv2.imshow("Conveyor monitor (q = quit)", view)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
        frame_index += 1

    cap.release()
    if writer is not None:
        writer.release()
    for f in log_files:
        f.close()
    if background is None:
        print(f"Video ended after {frame_index} frames, before the background model was "
              f"ready (needs {config['background_init_frames']}). No results.")
    cv2.destroyAllWindows()
    if processing_ms:
        mean_ms = float(np.mean(processing_ms))
        print(f"Frames processed: {frame_index}")
        print(f"Objects counted:  {count}")
        print(f"Final belt speed: {belt_speed:.1f} cm/s")
        print(f"Processing time:  {mean_ms:.2f} ms/frame mean, "
              f"{np.percentile(processing_ms, 95):.2f} ms p95 "
              f"(~{1000 / mean_ms:.0f} FPS, excludes video decode and drawing)")


if __name__ == "__main__":
    main()
