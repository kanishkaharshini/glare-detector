"""Train the beam model on light2 and test it on frames it has not seen.

Usage: python train.py            (needs data/light2/raw, see README)

The images are frames of two videos, so neighbouring frames look the same. A
random split would put near copies on both sides and make the result look too
good. Each video is cut into 5 time blocks instead, and 10 frames on each side
of the test block are left out of training.
"""
from collections import defaultdict

import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from glare.dataset import load
from glare.detector import find_vehicles
from glare.model import HIGH, LOW, MODEL, features
from glare.score import vehicle_score

BLOCKS, GAP = 5, 10


def collect(root):
    """Use the boxes our own finder draws, not the hand-drawn ones."""
    by_image = defaultdict(list)
    for a in load(root):
        by_image[a.image].append(a)
    X, high, video, frame, old, missed = [], [], [], [], [], 0
    for path, labels in by_image.items():
        image = cv2.imread(path)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        vehicles = find_vehicles(image)
        for a in labels:
            x0, y0, x1, y1 = a.box[0] * w - 4, a.box[1] * h - 4, a.box[2] * w + 4, a.box[3] * h + 4
            hits = [v for v in vehicles if x0 < v.x < x1 and y0 < v.y < y1]
            if not hits:
                missed += 1
                continue
            v = max(hits, key=lambda v: sum(l.area for l in v.lights))
            X.append(features(gray, v.box))
            old.append(vehicle_score(image, v))
            high.append(a.high)
            video.append(a.video)
            frame.append(a.frame)
    return np.array(X), np.array(high, int), np.array(video), np.array(frame), np.array(old), missed


def new_model():
    return make_pipeline(StandardScaler(), LogisticRegression(alpha=100, class_weight="balanced", max_iter=2000))


def report(name, high, p):
    sure = (p >= HIGH) | (p <= LOW)
    right = (p >= 0.5) == high
    print(f"{name}\n  high beams caught {((p >= .5) & (high == 1)).sum() / (high == 1).sum():.0%}"
          f" | low beams passed {((p < .5) & (high == 0)).sum() / (high == 0).sum():.0%}"
          f" | all correct {right.mean():.0%} | AUC {roc_auc_score(high, p):.2f}"
          f"\n  with 'not sure': answers {sure.mean():.0%} of vehicles, {right[sure].mean():.0%} of those correct")


def main(root="data/light2/raw"):
    X, high, video, frame, old, missed = collect(root)
    print(f"finder: {len(high)} of {len(high) + missed} labelled vehicles found ({len(high) / (len(high) + missed):.0%})")
    print(f"always answering 'high' would be {high.mean():.0%} correct")
    print(f"old glow score: AUC {roc_auc_score(high, old):.2f} (0.5 is guessing)")
    p = np.zeros(len(high))
    for k in range(BLOCKS):
        test, near = np.zeros(len(high), bool), np.zeros(len(high), bool)
        for name in set(video):
            f = frame[video == name]
            a, b = np.quantile(f, [k / BLOCKS, (k + 1) / BLOCKS])
            last = k == BLOCKS - 1
            test |= (video == name) & (frame >= a) & ((frame < b) | last)
            near |= (video == name) & (frame >= a - GAP) & (frame <= b + GAP)
        p[test] = new_model().fit(X[~near], high[~near]).predict_proba(X[test])[:, 1]
    report("time blocks", high, p)
    for name in sorted(set(video)):
        inside = video == name
        q = new_model().fit(X[~inside], high[~inside]).predict_proba(X[inside])[:, 1]
        report(f"trained on the other video, tested on {name} ({inside.sum()} vehicles)", high[inside], q)
    final = new_model().fit(X, high)
    s, m = final[0], final[1]
    np.savez(MODEL, mean=s.mean_, scale=s.scale_, weights=m.coef_[0], bias=m.intercept_[0])
    print("saved", MODEL.name)


if __name__ == "__main__":
    main()
