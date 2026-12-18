"""Usage: python run.py data/clips/road.mp4"""
import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

from glare.detector import find_vehicles
from glare.model import BeamModel, verdict
from glare.tracker import Point, Tracker

COLOURS = {"low": (80, 220, 80), "high": (60, 60, 255), "not sure": (0, 200, 255)}
FIELDS = ["vehicle", "first_second", "last_second", "chance_high", "beam"]


def frames(path, width=1280):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise SystemExit(f"Cannot open {path}")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame.shape[1] > width:
            frame = cv2.resize(frame, (width, int(frame.shape[0] * width / frame.shape[1])))
        yield frame
    cap.release()


def video_info(path):
    cap = cv2.VideoCapture(str(path))
    info = cap.get(cv2.CAP_PROP_FPS) or 30, int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return info


def analyse(path, progress=None):
    """First pass: find, score and follow every vehicle."""
    model, tracker, total = BeamModel(), Tracker(), video_info(path)[1]
    for n, frame in enumerate(frames(path)):
        tracker.update(n, [Point(n, v.x, v.y, v.size, v.box, model.chance_high(frame, v.box), v.soft)
                           for v in find_vehicles(frame)])
        if progress and total:
            progress(min((n + 1) / total, 1.0))
    return tracker.vehicles()


def open_writer(stem, fps, size):
    """Both kinds play in a browser. H.264 is twice as quick, but only Windows has it built in."""
    if sys.platform == "win32":
        out = f"{stem}.mp4"
        writer = cv2.VideoWriter(out, cv2.CAP_MSMF, cv2.VideoWriter_fourcc(*"H264"), fps, size)
        if writer.isOpened():
            return writer, out
    out = f"{stem}.webm"
    return cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"VP80"), fps, size), out


def draw(path, vehicles, stem):
    """Second pass: draw the boxes. The colour follows the last half second."""
    fps = video_info(path)[0]
    todo = {}
    for t in vehicles:
        for i, p in enumerate(t.points):
            recent = float(np.median([q.chance for q in t.points[max(0, i - 14):i + 1]]))
            todo.setdefault(p.frame, []).append((t.id, p.box, recent))
    writer, out = None, None
    for n, frame in enumerate(frames(path)):
        for number, (x0, y0, x1, y1), chance in todo.get(n, []):
            colour = COLOURS[verdict(chance)]
            cv2.rectangle(frame, (x0 - 6, y0 - 6), (x1 + 6, y1 + 6), colour, 2)
            cv2.putText(frame, f"{number}: {verdict(chance)}", (x0 - 6, y0 - 12), 0, 0.5, colour, 1, cv2.LINE_AA)
        if writer is None:
            writer, out = open_writer(stem, fps, (frame.shape[1], frame.shape[0]))
        writer.write(frame)
    if writer:
        writer.release()
    return out


def table(vehicles, fps):
    rows = []
    for t in vehicles:
        chance = float(np.median([p.chance for p in t.points]))
        rows.append({"vehicle": t.id, "first_second": round(t.points[0].frame / fps, 1),
                     "last_second": round(t.points[-1].frame / fps, 1),
                     "chance_high": round(chance, 2), "beam": verdict(chance)})
    return rows


def process(path, out_dir="outputs", progress=None):
    out_dir, name = Path(out_dir), Path(path).stem
    out_dir.mkdir(exist_ok=True)
    vehicles = analyse(path, progress)
    rows = table(vehicles, video_info(path)[0])
    video = draw(path, vehicles, out_dir / f"{name}_marked")
    with open(out_dir / f"{name}_vehicles.csv", "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)
    return rows, video


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("video")
    rows, _ = process(p.parse_args().video)
    print(f"{len(rows)} vehicles:", ", ".join(f"{sum(r['beam'] == b for r in rows)} {b}" for b in COLOURS))
