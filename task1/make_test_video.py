"""
Generate a synthetic, CCTV-like conveyor belt video WITH ground truth.

Why this exists:
    A real recording tells you "it looks right", but it cannot tell you
    the true belt speed or the true object count. This script renders a
    belt scene where every number is known, so main.py can be measured
    honestly (see evaluate.py).

What the video contains (all deliberately "imperfect"):
    - off-angle camera (perspective), 640x360, noise, blur, JPEG artefacts
    - textured belt with faint seams
    - uneven spacing, touching objects, one object that slips on the belt
    - belt slows down, stops completely, then restarts faster
    - lights dim suddenly part-way through, plus small flicker

Usage:
    python task1/make_test_video.py --out sample_data/synthetic_belt.mp4
Outputs:
    <out>.mp4, <out>_ground_truth.json, and a matching config next to it.
"""
import argparse
import json
import os

import cv2
import numpy as np

FPS = 30
DURATION_S = 40
FRAME_W, FRAME_H = 640, 360

BELT_LENGTH_CM = 120.0     # visible belt section, along the motion
BELT_WIDTH_CM = 40.0
RENDER_PX_PER_CM = 5       # resolution of the top-down render before warping
COUNT_LINE_FRACTION = 0.6  # must match "count_line_fraction" in the config

# Belt corners in the camera image, clockwise from the far upstream corner.
# (far-upstream, far-downstream, near-downstream, near-upstream)
IMAGE_CORNERS = [[150, 150], [520, 128], [600, 292], [70, 322]]


def belt_speed_at(t):
    """Ground-truth belt speed (cm/s): run, slow, stop, restart faster."""
    keyframes = [(0, 20), (10, 20), (14, 8), (20, 8), (22, 0),
                 (26, 0), (28, 25), (DURATION_S, 25)]
    times, speeds = zip(*keyframes)
    return float(np.interp(t, times, speeds))


def light_level_at(t, rng):
    """Global brightness: sudden dimming at t=30s plus mains flicker."""
    level = float(np.interp(t, [0, 30, 30.5, DURATION_S], [1.0, 1.0, 0.65, 0.65]))
    return level * (1.0 + rng.uniform(-0.03, 0.03))


def make_belt_texture(rng):
    """Dark grey rubber with blurred noise and faint transverse seams."""
    h = int(BELT_WIDTH_CM * RENDER_PX_PER_CM)
    w = int(BELT_LENGTH_CM * RENDER_PX_PER_CM)
    noise = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 2.0)
    gray = 85 + 10 * noise / (noise.std() + 1e-6)
    for x in range(0, w, 30 * RENDER_PX_PER_CM):      # a seam every 30 cm
        gray[:, x:x + 3] -= 14
    texture = np.dstack([gray + 6, gray + 2, gray])     # slightly blue-ish
    return np.clip(texture, 0, 255).astype(np.float32)


def make_objects(rng):
    """
    Objects are defined by their starting position on the belt (cm, negative
    means upstream and not yet visible). Includes touching pairs and a
    slipping object, with irregular gaps between groups.
    """
    colors = [(40, 120, 200), (60, 170, 60), (200, 160, 40), (50, 50, 170),
              (170, 90, 160), (30, 190, 210), (140, 140, 140)]
    objects, x0 = [], -10.0
    plan = ["box", "cyl", "touch_same", "box", "cyl", "touch_diff", "box",
            "box", "touch_cyl", "cyl", "box", "slip", "box", "cyl", "box"]
    for i, kind in enumerate(plan):
        color = colors[i % len(colors)]
        if kind in ("box", "cyl", "slip"):
            length = float(rng.uniform(9, 16))
            objects.append(dict(x0=x0, y=float(rng.uniform(15, 25)), L=length,
                                W=float(rng.uniform(9, 14)),
                                kind="cyl" if kind == "cyl" else "box",
                                color=color, slip=0.8 if kind == "slip" else 1.0))
            x0 -= length
        else:
            # Two objects with zero gap between them.
            shape = "cyl" if kind == "touch_cyl" else "box"
            color_b = color if kind == "touch_same" else colors[(i + 3) % len(colors)]
            y = float(rng.uniform(17, 23))
            la, lb = float(rng.uniform(10, 14)), float(rng.uniform(10, 14))
            wa = la if shape == "cyl" else 12.0
            wb = lb if shape == "cyl" else 12.0
            objects.append(dict(x0=x0, y=y, L=la, W=wa, kind=shape, color=color, slip=1.0))
            objects.append(dict(x0=x0 - (la + lb) / 2, y=y, L=lb, W=wb, kind=shape,
                                color=color_b, slip=1.0))
            x0 -= la + lb
        # Uneven spacing; leave room behind the slipping object so that
        # the next object does not run into it.
        x0 -= 45.0 if kind == "slip" else float(rng.choice([4, 8, 15, 25, 40]))
    return objects


def object_position(obj, belt_offset_cm):
    """
    Position (cm) along the visible belt. A slipping object moves at
    slip * belt speed once it is on the visible section (e.g. a rolling
    item or a worn belt patch), so its speed differs from the belt speed.
    """
    x = obj["x0"] + belt_offset_cm
    return x if x <= 0 else obj["slip"] * x


def draw_object(canvas, obj, x_cm):
    """Draw one object (with a soft shadow) onto the top-down belt render."""
    s = RENDER_PX_PER_CM
    cx, cy = x_cm * s, obj["y"] * s
    half_l, half_w = obj["L"] * s / 2, obj["W"] * s / 2
    shadow = canvas.copy()
    color = np.array(obj["color"], dtype=np.float32)
    if obj["kind"] == "box":
        p1, p2 = (int(cx - half_l), int(cy - half_w)), (int(cx + half_l), int(cy + half_w))
        cv2.rectangle(shadow, (p1[0] + 4, p1[1] + 5), (p2[0] + 4, p2[1] + 5), (25, 25, 25), -1)
        cv2.addWeighted(shadow, 0.5, canvas, 0.5, 0, dst=canvas)
        cv2.rectangle(canvas, p1, p2, color.tolist(), -1)
        cv2.rectangle(canvas, p1, p2, (color * 0.55).tolist(), 2)       # box edge
        label = (int(cx - half_l * 0.3), int(cy - half_w * 0.3))         # paper label
        cv2.rectangle(canvas, label, (label[0] + int(half_l * 0.5), label[1] + int(half_w * 0.4)),
                      (225, 225, 225), -1)
    else:
        radius = int(half_l)
        cv2.circle(shadow, (int(cx) + 4, int(cy) + 5), radius, (25, 25, 25), -1)
        cv2.addWeighted(shadow, 0.5, canvas, 0.5, 0, dst=canvas)
        cv2.circle(canvas, (int(cx), int(cy)), radius, color.tolist(), -1)
        cv2.circle(canvas, (int(cx), int(cy)), radius, (color * 0.55).tolist(), 2)
        cv2.circle(canvas, (int(cx - radius * 0.3), int(cy - radius * 0.3)),
                   max(2, radius // 4), (color * 0.6 + 100).tolist(), -1)  # highlight


def make_floor(rng):
    """Static concrete floor plus a few static props around the belt."""
    noise = cv2.GaussianBlur(rng.normal(0, 1, (FRAME_H, FRAME_W)).astype(np.float32), (0, 0), 3)
    floor = 120 + 12 * noise / (noise.std() + 1e-6)
    floor = np.dstack([floor, floor + 3, floor + 8]).astype(np.float32)
    cv2.rectangle(floor, (10, 20), (110, 110), (70, 90, 110), -1)    # cabinet
    cv2.rectangle(floor, (560, 20), (630, 100), (60, 60, 140), -1)   # bin
    return floor


def render_frame(t, belt_offset_cm, texture, floor, objects, H, belt_mask, rng):
    """Render one camera frame for time t."""
    s = RENDER_PX_PER_CM
    h, w = texture.shape[:2]
    # Scroll the belt texture by the distance travelled (sub-pixel, wraps around).
    shift = np.float32([[1, 0, (belt_offset_cm * s) % w], [0, 1, 0]])
    top_down = cv2.warpAffine(texture, shift, (w, h), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_WRAP)
    for obj in objects:
        x_cm = object_position(obj, belt_offset_cm)
        if -obj["L"] < x_cm < BELT_LENGTH_CM + obj["L"]:
            draw_object(top_down, obj, x_cm)

    # Project the top-down belt into the off-angle camera view.
    warped = cv2.warpPerspective(top_down, H, (FRAME_W, FRAME_H), flags=cv2.INTER_LINEAR)
    frame = np.where(belt_mask[..., None] > 0, warped, floor)
    cv2.polylines(frame, [np.int32(IMAGE_CORNERS)], True, (40, 40, 40), 3)   # belt frame/rails

    # Camera imperfections: lighting, vignetting, blur, sensor noise, JPEG.
    frame = frame * light_level_at(t, rng)
    yy, xx = np.mgrid[0:FRAME_H, 0:FRAME_W]
    vignette = 1.0 - 0.25 * (((xx - FRAME_W / 2) / FRAME_W) ** 2 + ((yy - FRAME_H / 2) / FRAME_H) ** 2) * 2
    frame = frame * vignette[..., None]
    frame = cv2.GaussianBlur(frame, (3, 3), 0.8)
    frame = frame + rng.normal(0, 4, frame.shape)
    frame = np.clip(frame, 0, 255).astype(np.uint8)
    ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 40])
    return cv2.imdecode(jpg, cv2.IMREAD_COLOR)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="sample_data/synthetic_belt.mp4")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    out_dir = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    s = RENDER_PX_PER_CM
    top_down_corners = np.float32([[0, 0], [BELT_LENGTH_CM * s, 0],
                                   [BELT_LENGTH_CM * s, BELT_WIDTH_CM * s], [0, BELT_WIDTH_CM * s]])
    H = cv2.getPerspectiveTransform(top_down_corners, np.float32(IMAGE_CORNERS))
    belt_mask = np.zeros((FRAME_H, FRAME_W), np.uint8)
    cv2.fillPoly(belt_mask, [np.int32(IMAGE_CORNERS)], 255)

    texture, floor, objects = make_belt_texture(rng), make_floor(rng), make_objects(rng)
    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (FRAME_W, FRAME_H))
    if not writer.isOpened():
        raise SystemExit(f"Could not open video writer for {args.out}")

    count_line_cm = COUNT_LINE_FRACTION * BELT_LENGTH_CM
    belt_offset, belt_speeds, crossings = 0.0, [], []
    previous_x = [o["x0"] for o in objects]
    for i in range(FPS * DURATION_S):
        t = i / FPS
        speed = belt_speed_at(t)
        if i > 0:
            belt_offset += speed / FPS        # distance travelled since frame 0
        belt_speeds.append(speed)
        writer.write(render_frame(t, belt_offset, texture, floor, objects, H, belt_mask, rng))
        for k, obj in enumerate(objects):
            x = object_position(obj, belt_offset)
            if previous_x[k] < count_line_cm <= x:
                true_speed = speed * (obj["slip"] if x > 0 else 1.0)
                crossings.append(dict(object=k, frame=i, time_s=round(t, 3),
                                      speed_cm_s=round(true_speed, 2)))
            previous_x[k] = x
    writer.release()

    stem = os.path.splitext(args.out)[0]
    with open(stem + "_ground_truth.json", "w") as f:
        json.dump(dict(fps=FPS, belt_speed_cm_s=belt_speeds, crossings=crossings,
                       total_objects_crossed=len(crossings)), f, indent=1)
    with open(stem + "_config.json", "w") as f:
        json.dump(dict(belt_corners=IMAGE_CORNERS, belt_length_cm=BELT_LENGTH_CM,
                       belt_width_cm=BELT_WIDTH_CM, count_line_fraction=COUNT_LINE_FRACTION),
                  f, indent=2)
    print(f"Wrote {args.out} ({FPS * DURATION_S} frames), "
          f"{len(crossings)} objects cross the count line.")


if __name__ == "__main__":
    main()
