"""Test the beam model on a parked vehicle whose beam we know.

Usage: python check_clip.py activa.mp4 low:0-10 high:10-20

The vehicle does not move, so tracking is not used. In every frame the biggest
light is taken as the vehicle. One second around each beam change is skipped.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

from glare.detector import find_vehicles
from glare.model import BeamModel, verdict
from run import frames, video_info


def main(path, parts):
    model, fps = BeamModel(), video_info(path)[0]
    spans = []
    for part in parts:
        beam, times = part.split(":")
        a, b = map(float, times.split("-"))
        spans.append((beam, a, b, []))
    missed, sheet = 0, []
    for n, frame in enumerate(frames(path)):
        span = next((s for s in spans if s[1] + 0.5 <= n / fps <= s[2] - 0.5), None)
        if span is None:
            continue
        found = find_vehicles(frame)
        if not found:
            missed += 1
            continue
        v = max(found, key=lambda v: v.area)
        span[3].append(model.chance_high(frame, v.box))
        if len(span[3]) == 15:
            x0, y0, x1, y1 = v.box
            cv2.rectangle(frame, (x0 - 6, y0 - 6), (x1 + 6, y1 + 6), (0, 255, 0), 2)
            cv2.putText(frame, f"true: {span[0]}  chance high: {span[3][-1]:.0%}", (20, 50), 0, 1.2, (0, 255, 255), 2)
            sheet.append(cv2.resize(frame, (640, int(frame.shape[0] * 640 / frame.shape[1]))))
    for beam, a, b, chances in spans:
        if not chances:
            print(f"{beam:4s} {a:g}-{b:g} s: no lamp found")
            continue
        c = np.array(chances)
        right = np.mean((c >= 0.5) == (beam == "high"))
        print(f"{beam:4s} {a:g}-{b:g} s: {right:.0%} of {len(c)} frames right, "
              f"middle chance {np.median(c):.0%}, overall answer: {verdict(float(np.median(c)))}")
    print(f"frames with no lamp found: {missed}")
    if sheet:
        out = Path("outputs") / f"{Path(path).stem}_check.png"
        out.parent.mkdir(exist_ok=True)
        cv2.imwrite(str(out), np.vstack(sheet))
        print("saved", out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
