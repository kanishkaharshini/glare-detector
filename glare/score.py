"""Step 3: how far does the glow spread around the lamp?

An early idea, kept for comparison: it fails on real images (see train.py).

score = radius of the glow / radius of the white centre

Both grow as the vehicle comes closer, so dividing them mostly cancels distance.
The glow is measured ring by ring. Each ring uses its median brightness, so a
second lamp beside this one does not add to the score.
"""
import cv2
import numpy as np

GLOW = 110          # the glow ends where a ring is darker than this
LIMIT = 1.6         # PLACEHOLDER from the made-up scene, not from real headlights


def light_score(gray, light):
    core = max((light.area / np.pi) ** 0.5, 1.0)
    r = int(core * 6 + 6)
    x, y = int(round(light.x)), int(round(light.y))
    y0, x0 = max(y - r, 0), max(x - r, 0)
    crop = gray[y0:y + r, x0:x + r]
    if crop.size == 0:
        return 0.0
    yy, xx = np.ogrid[:crop.shape[0], :crop.shape[1]]
    ring = np.hypot(yy - (light.y - y0), xx - (light.x - x0)).astype(int)
    edge = 0
    for d in range(r):
        values = crop[ring == d]
        if values.size == 0 or np.median(values) < GLOW:
            break
        edge = d + 1
    return float(edge / core)


def vehicle_score(frame, vehicle):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return max(light_score(gray, l) for l in vehicle.lights)
