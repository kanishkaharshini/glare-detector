"""Step 2: follow each vehicle from frame to frame, then count each one once.

Each new detection joins the nearest track. Lights that never move are street
lights or signs, so they are ignored. One car can leave several tracks (main
lamps, fog lamps, a short gap), so tracks that belong together are joined.
"""
from dataclasses import dataclass, field

import numpy as np

MAX_MISSED = 8      # frames a vehicle may disappear before we drop it
MIN_FRAMES = 15     # seen this often (half a second) before it counts
MIN_MOVE = 15       # pixels; less than this is a street light
MIN_DOWN = 10       # oncoming vehicles move down the picture, others move up
MIN_LAMP = 9        # pixels; smaller lamps are too far away to judge
JOIN_GAP = 15       # frames a track may be lost and still be the same vehicle


@dataclass
class Point:
    frame: int
    x: float
    y: float
    size: float         # of the bigger lamp
    box: tuple
    chance: float = 0.0
    soft: bool = False

    @property
    def rank(self):
        """Prefer the biggest lamps, but count road light for much less."""
        return self.width * self.size * (0.05 if self.soft else 1)

    @property
    def width(self):
        return max(self.box[2] - self.box[0], self.size)


@dataclass
class Track:
    id: int
    points: list = field(default_factory=list)
    missed: int = 0
    _widths: tuple = None

    @property
    def width(self):
        return float(np.median([p.width for p in self.points]))

    def width_near(self, frame):
        """Usual full width around this moment: sometimes only one lamp is seen,
        and sometimes two cars melt into one box, so neither extreme is used."""
        if self._widths is None or self._widths[0] != len(self.points):
            at = np.array([p.frame for p in self.points])
            wide = np.array([p.width for p in self.points])
            self._widths = len(at), {f: np.percentile(wide[abs(at - f) <= 10], 75) for f in at}
        return self._widths[1].get(frame, self.width)

    @property
    def is_vehicle(self):
        """Seen long enough, big enough, and moving down the picture all the way."""
        if len(self.points) < MIN_FRAMES or max(p.size for p in self.points) < MIN_LAMP:
            return False
        a, b, c = (np.median([(p.x, p.y) for p in part], axis=0)
                   for part in np.array_split(np.array(self.points, dtype=object), 3))
        return (a[1] < b[1] < c[1] and c[1] - a[1] >= MIN_DOWN
                and np.hypot(*(c - a)) >= max(MIN_MOVE, self.width))

    def expected(self, ahead):
        """Where it should be some frames later if it keeps moving the same way."""
        b = self.points[-1]
        a = self.points[-min(5, len(self.points))]
        step = ahead / max(b.frame - a.frame, 1)
        return b.x + (b.x - a.x) * step, b.y + (b.y - a.y) * step


class Tracker:
    def __init__(self):
        self.active, self.finished, self.next_id = [], [], 1

    def update(self, frame_no, points):
        options = []
        for t in self.active:
            ex, ey = t.expected(t.missed + 1)
            reach = 12 + 0.8 * t.points[-1].size
            for i, p in enumerate(points):
                d = np.hypot(p.x - ex, p.y - ey)
                if d < reach:
                    options.append((d, t.id, i))
        by_id = {t.id: t for t in self.active}
        used_t, used_p = set(), set()
        for _, tid, i in sorted(options):
            if tid in used_t or i in used_p:
                continue
            used_t.add(tid)
            used_p.add(i)
            by_id[tid].points.append(points[i])
            by_id[tid].missed = 0
        for t in self.active:
            if t.id not in used_t:
                t.missed += 1
        for i, p in enumerate(points):
            if i not in used_p:
                self.active.append(Track(self.next_id, [p]))
                self.next_id += 1
        self.finished += [t for t in self.active if t.missed > MAX_MISSED]
        self.active = [t for t in self.active if t.missed <= MAX_MISSED]

    def vehicles(self):
        """Real vehicles, each once, in the order they appeared."""
        tracks = [t for t in self.finished + self.active if len(t.points) >= 5]
        tracks.sort(key=lambda t: -len(t.points))
        groups = []
        for t in tracks:
            home = next((g for g in groups if any(same_vehicle(t, o) for o in g)), None)
            if home is None:
                groups.append([t])
            else:
                home.append(t)
        joined = [join(g) for g in groups]
        found = [t for t in joined if t.is_vehicle]
        found = [t for t in found if not any(rides_on(t, o) for o in found if o is not t)]
        found.sort(key=lambda t: t.points[0].frame)
        for number, t in enumerate(found, 1):
            t.id = number
        return found


def same_vehicle(a, b):
    if a.points[0].frame > b.points[0].frame:
        a, b = b, a
    where = {p.frame: p for p in a.points}
    both = [(where[p.frame], p) for p in b.points if p.frame in where]
    if both:                                # seen together: do they stay side by side?
        near = []
        for p, q in both:
            width = max(a.width_near(p.frame), b.width_near(p.frame))
            near.append(abs(p.x - q.x) < 0.8 * width and abs(p.y - q.y) < 0.8 * width)
        return np.mean(near) > 0.7
    wait = b.points[0].frame - a.points[-1].frame
    if not 0 < wait <= JOIN_GAP:
        return False
    x, y = a.expected(wait)                 # one ended: does the other carry on?
    width = max(a.width_near(a.points[-1].frame), b.width_near(b.points[0].frame))
    return np.hypot(b.points[0].x - x, b.points[0].y - y) < 0.8 * width + 5


def rides_on(small, main):
    """Is this a small lamp fixed to a bigger vehicle, like a truck's roof light?

    Measured in widths of the main lamps, a fixed lamp stays at the same place
    while the vehicle comes closer, and it leaves the picture with that vehicle.
    A bike behind a car carries on after the car has gone, so it is kept.
    """
    if small.points[-1].frame > main.points[-1].frame + 5:
        return False
    where = {p.frame: p for p in main.points}
    places = []
    for p in small.points:
        m = where.get(p.frame)
        if m is None:
            continue
        width = main.width_near(p.frame)
        if p.size > 0.7 * m.size or m.width < 0.7 * width:
            continue
        places.append(((p.x - m.x) / width, (p.y - m.y) / width))
    if len(places) < max(10, 0.5 * len(small.points)):
        return False
    x, y = np.median(places, axis=0)
    low, high = np.percentile(places, [20, 80], axis=0)
    spread = (high - low).max() / 2         # ignores a few odd frames
    return abs(x) < 2 and -1.6 < y < 0.5 and spread < 0.15


def join(group):
    """Keep one point per frame, the one with the biggest lamps."""
    best = {}
    for t in group:
        for p in t.points:
            if p.frame not in best or p.rank > best[p.frame].rank:
                best[p.frame] = p
    return Track(0, [best[f] for f in sorted(best)])
