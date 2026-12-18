"""A made-up night road where the right answer is known."""
import cv2
import numpy as np

W, H, FRAMES = 1280, 720, 150
# start frame, lane end x, high beam?, two lamps?
CARS = [(0, 250, False, True), (25, 420, True, True), (55, 250, True, False), (75, 420, False, True)]


def glow(img, x, y, core, spread, colour):
    r = int(core + spread * 4)
    x, y = int(x), int(y)
    x0, x1, y0, y1 = max(x - r, 0), min(x + r, W), max(y - r, 0), min(y + r, H)
    if x0 >= x1 or y0 >= y1:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1]
    d = np.hypot(xx - x, yy - y)
    light = np.where(d <= core, 1.6, 1.1 * np.exp(-((d - core) / spread)))
    img[y0:y1, x0:x1] += light[..., None] * np.array(colour, float)


def make_scene(path, seed=0):
    rng = np.random.default_rng(seed)
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (W, H))
    for f in range(FRAMES):
        img = np.full((H, W, 3), 14.0)
        for i in range(6):                                  # street lights: never move
            glow(img, 700 + i * 95, 200 - i * 28, 4 + i, 5 + i, (150, 215, 255))
        for start, end_x, high, two in CARS:                # oncoming vehicles
            p = (f - start) / 70
            if 0 <= p <= 1:
                z = p ** 2
                x, y = 620 + (end_x - 620) * z, 250 + 400 * z
                core, gap = 2.5 + 9 * z, 9 + 62 * z
                spread = core * (1.5 if high else 0.45)
                for dx in ((-gap / 2, gap / 2) if two else (0,)):
                    glow(img, x + dx, y, core, spread, (235, 245, 255))
        p = (f % 75) / 75                                   # tail lights driving away
        z = (1 - p) ** 2
        for dx in (-1, 1):
            glow(img, 660 + 300 * z + dx * (5 + 26 * z), 250 + 350 * z, 2 + 4 * z, 2 + 2 * z, (30, 30, 255))
        img += rng.normal(0, 3, img.shape)
        out.write(np.clip(img, 0, 255).astype(np.uint8))
    out.release()


if __name__ == "__main__":
    from pathlib import Path
    out = Path("data/clips/made_up_scene.mp4")
    out.parent.mkdir(parents=True, exist_ok=True)
    make_scene(out)
    print("saved", out)
