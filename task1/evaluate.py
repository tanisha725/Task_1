"""
Compare main.py's logs against the ground truth of the synthetic video.

Usage:
    python task1/evaluate.py --ground-truth sample_data/synthetic_belt_ground_truth.json \
                             --log-dir outputs/task1
Reports: count error, belt-speed error (overall and per phase) and the
object-speed error of every counted object matched to a true crossing.
"""
import argparse
import csv
import json
import os
import sys

import numpy as np


def read_csv(path):
    if not os.path.isfile(path):
        sys.exit(f"Missing log file: {path} (run main.py with --log-dir)")
    with open(path) as f:
        return list(csv.DictReader(f))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ground-truth", required=True)
    parser.add_argument("--log-dir", required=True)
    args = parser.parse_args()

    with open(args.ground_truth) as f:
        truth = json.load(f)
    frames = read_csv(os.path.join(args.log_dir, "frames.csv"))
    counts = read_csv(os.path.join(args.log_dir, "counts.csv"))
    fps = truth["fps"]

    # --- Count ---------------------------------------------------------
    true_count = truth["total_objects_crossed"]
    print(f"Count: measured {len(counts)} / true {true_count}")

    # --- Belt speed (skip the first second while the median filter fills) ---
    times = np.array([float(r["time_s"]) for r in frames])
    measured = np.array([float(r["belt_speed_cm_s"]) for r in frames])
    true = np.array([truth["belt_speed_cm_s"][int(r["frame"])] for r in frames])
    valid = times >= 1.0
    error = np.abs(measured[valid] - true[valid])
    print(f"Belt speed MAE: {error.mean():.2f} cm/s, "
          f"95th percentile error: {np.percentile(error, 95):.2f} cm/s")
    for name, lo, hi in [("steady 20 cm/s", 2, 10), ("steady 8 cm/s", 15, 20),
                         ("stopped", 23, 26), ("steady 25 cm/s", 29, 40)]:
        sel = valid & (times >= lo) & (times < hi)
        if sel.any():
            print(f"  {name:15s} t={lo:>2}-{hi:<2}s  mean measured {measured[sel].mean():6.2f}"
                  f"  true {true[sel].mean():6.2f}  MAE {np.abs(measured[sel] - true[sel]).mean():.2f}")

    # --- Object speeds: match each count to the closest true crossing -----
    crossings = list(truth["crossings"])
    errors = []
    print("Counted objects (measured speed vs true speed at crossing):")
    for row in counts:
        t = float(row["time_s"])
        if not crossings:
            print(f"  t={t:6.2f}s  no unmatched true crossing left (extra count)")
            continue
        best = min(crossings, key=lambda c: abs(c["time_s"] - t))
        if abs(best["time_s"] - t) > 1.0:
            print(f"  t={t:6.2f}s  no true crossing within 1 s (false count)")
            continue
        crossings.remove(best)
        speed = row["object_speed_cm_s"]
        if speed:
            errors.append(abs(float(speed) - best["speed_cm_s"]))
            print(f"  t={t:6.2f}s  {float(speed):6.2f} vs {best['speed_cm_s']:6.2f} cm/s")
        else:
            print(f"  t={t:6.2f}s  speed not available")
    for c in crossings:
        print(f"  MISSED true crossing at t={c['time_s']:.2f}s")
    if errors:
        print(f"Object speed MAE: {np.mean(errors):.2f} cm/s over {len(errors)} objects")


if __name__ == "__main__":
    main()
