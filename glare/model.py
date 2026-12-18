"""Step 3: is this headlight on high beam?

The area around the lamps is cut out, shrunk to 48 x 48 and turned into 158
numbers: a tiny 12 x 12 picture, the brightness of 8 rings around the centre, and
how much of the cut-out is very bright. Logistic regression
gives each number a weight, adds them up and turns the total into a chance from
0 to 1. The weights come from train.py.
"""
from pathlib import Path

import cv2
import numpy as np

SIZE, ZOOM = 48, 3.0
HIGH, LOW = 0.65, 0.35          # between these the answer is "not sure"
MODEL = Path(__file__).with_name("model.npz")

_yy, _xx = np.mgrid[:SIZE, :SIZE] - (SIZE - 1) / 2
_RADIUS = np.hypot(_yy, _xx)


def features(gray, box):
    x0, y0, x1, y1 = box
    side = max(x1 - x0, y1 - y0, 6) * ZOOM
    k, mid = SIZE / side, SIZE / 2
    move = np.float32([[k, 0, mid - (x0 + x1) / 2 * k], [0, k, mid - (y0 + y1) / 2 * k]])
    crop = cv2.warpAffine(gray, move, (SIZE, SIZE), flags=cv2.INTER_AREA,
                          borderMode=cv2.BORDER_REPLICATE)
    tiny = cv2.resize(crop, (12, 12), interpolation=cv2.INTER_AREA).ravel() / 255
    rings = [crop[(_RADIUS >= r) & (_RADIUS < r + 3)].mean() / 255 for r in range(0, 24, 3)]
    bright = [(crop > t).mean() for t in (60, 110, 160, 200, 225, 245)]
    return np.r_[tiny, rings, bright]


class BeamModel:
    def __init__(self, path=MODEL):
        d = np.load(path)
        self.mean, self.scale, self.weights, self.bias = d["mean"], d["scale"], d["weights"], d["bias"]

    def chance_high(self, frame, box):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        z = (features(gray, box) - self.mean) / self.scale
        return float(1 / (1 + np.exp(-(z @ self.weights + self.bias))))


def verdict(chance):
    return "high" if chance >= HIGH else "low" if chance <= LOW else "not sure"
