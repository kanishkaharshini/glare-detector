"""Read the light2 labels. Class 0 is high beam, class 1 is low beam."""
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Label:
    image: str
    video: str
    frame: int
    high: bool
    box: tuple          # x0, y0, x1, y1 from 0 to 1


def load(root):
    labels, seen = [], set()
    for image in sorted(Path(root).glob("*/images/*")):
        name = image.name.split(".rf.")[0]
        if name in seen:            # an edited copy of an image we already have
            continue
        seen.add(name)
        video, frame = re.match(r"(.*)_mp4-(\d+)", name).groups()
        text = image.parent.parent / "labels" / (image.stem + ".txt")
        for line in text.read_text().splitlines():
            c, x, y, w, h = line.split()[:5]
            x, y, w, h = map(float, (x, y, w, h))
            labels.append(Label(str(image), video, int(frame), c == "0",
                                (x - w / 2, y - h / 2, x + w / 2, y + h / 2)))
    return labels
