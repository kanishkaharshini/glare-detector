import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parents[1])]
from run import process
from glare.tracker import Point, Track, rides_on
from scene import CARS, make_scene


def test_counts_only_oncoming_vehicles(tmp_path):
    """The drawn lamps are too simple to test the beam model, only the counting."""
    make_scene(tmp_path / "scene.mp4")
    rows, _ = process(tmp_path / "scene.mp4", tmp_path)
    assert len(rows) == len(CARS)           # no street lights or tail lights
    assert all(0 <= r["chance_high"] <= 1 for r in rows)


def moving(frames, place, width, size):
    """A made-up track: place(i) gives x, y and width(i) its full width."""
    points = []
    for i in frames:
        x, y, w = *place(i), width(i)
        points.append(Point(i, x, y, size(i), (int(x - w / 2), int(y - 5), int(x + w / 2), int(y + 5))))
    return Track(0, points)


def test_truck_lamp_is_joined_but_bike_behind_a_car_is_kept():
    car = moving(range(60), lambda i: (300 - i, 200 + 5 * i), lambda i: 40 + i, lambda i: 12 + i / 4)
    roof = moving(range(60), lambda i: (300 - i, 200 + 5 * i - 1.1 * (40 + i)), lambda i: 6, lambda i: 6)
    bike = moving(range(90), lambda i: (300 - i, 130 + 5 * i), lambda i: 8, lambda i: 8)
    assert rides_on(roof, car)
    assert not rides_on(bike, car)
