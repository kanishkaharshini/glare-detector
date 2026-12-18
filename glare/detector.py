"""Step 1: find headlights in one frame.

A headlight is a small, very bright, nearly white blob. Tail lights are bright
too, but red, so they are dropped. Two lights side by side become one vehicle.
"""
from dataclasses import dataclass

import cv2
import numpy as np

BRIGHT = 225        # a headlight's centre is at least this bright (0-255)
MIN_AREA = 12       # smaller blobs are noise or very far away
MIN_FILL = 0.45     # a lamp fills most of its box; a guard rail or sign does not
SOFT = 6.5          # light on the road fades out over an area this many times bigger
FADED = 110         # ... measured down to this brightness
SOFT_MIN_AREA = 90  # smaller blobs are too blurry for that check
RED_RATIO = 1.35    # edge this much redder than green means a tail light


@dataclass
class Light:
    x: float
    y: float
    w: float
    h: float
    area: float
    soft: bool = False      # fades slowly, like light on the road


@dataclass
class Vehicle:
    lights: list        # one light (bike) or two (car, bus, truck)

    @property
    def x(self):
        return sum(l.x for l in self.lights) / len(self.lights)

    @property
    def y(self):
        return sum(l.y for l in self.lights) / len(self.lights)

    @property
    def size(self):
        return max(max(l.w, l.h) for l in self.lights)

    @property
    def area(self):
        return sum(l.area for l in self.lights)

    @property
    def soft(self):
        return any(l.soft for l in self.lights)

    @property
    def is_sharp_pair(self):
        """Two sharp lamps: surely a vehicle, not a patch of lit road."""
        return len(self.lights) == 2 and all(
            not l.soft and 0.6 < l.w / l.h < 3.5 and l.area > 0.45 * l.w * l.h for l in self.lights)

    @property
    def box(self):
        x0 = min(l.x - l.w / 2 for l in self.lights)
        y0 = min(l.y - l.h / 2 for l in self.lights)
        x1 = max(l.x + l.w / 2 for l in self.lights)
        y1 = max(l.y + l.h / 2 for l in self.lights)
        return int(x0), int(y0), int(x1), int(y1)


def is_red(frame, mask):
    """The centre of any lamp looks white, so check the ring around it."""
    ring = cv2.dilate(mask, np.ones((7, 7), np.uint8)) - mask
    b, g, r, _ = cv2.mean(frame, ring)
    return r > RED_RATIO * max(g, 1) and r > RED_RATIO * max(b, 1) and g < 110


def is_soft(bright, x, y, w, h, area):
    if area < SOFT_MIN_AREA:
        return False
    r, x, y = int(max(w, h) * 1.5 + 4), int(x), int(y)
    y0, x0 = max(y - r, 0), max(x - r, 0)
    part = (bright[y0:y + r, x0:x + r] >= FADED).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(part)
    here = labels[y - y0, x - x0]
    return bool(here and stats[here][4] > SOFT * area)


def find_lights(frame):
    bright = frame[:, :, 1]     # green: high for white and yellow lamps, low for orange road
    bright = cv2.GaussianBlur(bright, (3, 3), 0)
    _, mask = cv2.threshold(bright, BRIGHT, 255, cv2.THRESH_BINARY)
    n, labels, stats, centres = cv2.connectedComponentsWithStats(mask)
    lights = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < MIN_AREA or w > 4 * h or h > 2.5 * w or area < MIN_FILL * w * h:
            continue                                # noise, a guard rail or a long reflection
        if area > 150 and area > 0.93 * w * h:
            continue                                # a full rectangle is a lit sign
        pad = 8
        y0, x0 = max(y - pad, 0), max(x - pad, 0)
        part = (labels[y0:y + h + pad, x0:x + w + pad] == i).astype(np.uint8) * 255
        if is_red(frame[y0:y + h + pad, x0:x + w + pad], part):
            continue
        lights.append(Light(*centres[i], w, h, area, is_soft(bright, *centres[i], w, h, area)))
    return lights


def pair_lights(lights):
    """Join two similar lights at the same height into one vehicle."""
    options = []
    for i, a in enumerate(lights):
        for j in range(i + 1, len(lights)):
            b = lights[j]
            if max(a.h / a.w, b.h / b.w) > 1.8 or max(a.w / a.h, b.w / b.h) > 3.5:
                continue            # lamps already joined to each other or to the lit road
            size = (min(a.w, a.h) + min(b.w, b.h)) / 2
            gap = abs(a.x - b.x)
            if abs(a.y - b.y) > 0.6 * size + 1:
                continue
            if max(a.area, b.area) > 4 * min(a.area, b.area):
                continue
            if not 1.2 * size < gap < 6 * size:
                continue
            options.append((gap, i, j))
    used, vehicles = set(), []
    for _, i, j in sorted(options):
        if i not in used and j not in used:
            used |= {i, j}
            vehicles.append(Vehicle([lights[i], lights[j]]))
    vehicles += [Vehicle([l]) for i, l in enumerate(lights) if i not in used]
    return vehicles


def drop_reflections(vehicles):
    """A lamp lights up the road just below it. That patch is not a vehicle."""
    keep = []
    for v in vehicles:
        if v.is_sharp_pair:
            keep.append(v)
            continue
        x0, y0, x1, _ = v.box
        for a in vehicles:
            ax0, ay0, ax1, ay1 = a.box
            reach = max(ax1 - ax0, 4 * a.size if len(a.lights) == 1 else 0)
            if a is not v and a.area > 0.1 * v.area and ay0 < y0 and ay1 - 3 <= y0 < ay1 + 1.2 * reach \
                    and ax0 - 0.3 * reach < v.x < ax1 + 0.3 * reach and x1 - x0 < 2.5 * reach:
                break
        else:
            keep.append(v)
    return keep


def drop_small_lamps(vehicles):
    """Trucks carry small lamps around the main pair. Keep only the main pair."""
    mains = [v for v in vehicles if v.is_sharp_pair]
    keep = []
    for v in vehicles:
        for m in mains:
            x0, y0, x1, y1 = m.box
            wide = x1 - x0
            if m is not v and v.area < 0.5 * m.area and x0 - 0.7 * wide < v.x < x1 + 0.5 * wide \
                    and y0 - 1.6 * wide < v.y < y1 + 0.3 * wide:
                break
        else:
            keep.append(v)
    return keep


def find_vehicles(frame):
    return drop_small_lamps(drop_reflections(pair_lights(find_lights(frame))))
