"""Make the demo video from the marked videos in outputs/.

Usage: python run.py on both clips first, then python make_demo.py
"""
import csv
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 1280, 720, 30
BG, INK, SOFT, ACCENT = (12, 14, 18), (240, 240, 236), (150, 156, 165), (150, 200, 235)
FONTS = Path("C:/Windows/Fonts")
OUT = Path("submission/demo.mp4")


def font(size, bold=False):
    for name in (("segoeuib.ttf" if bold else "segoeui.ttf"), "arial.ttf"):
        if (FONTS / name).exists():
            return ImageFont.truetype(str(FONTS / name), size)
    return ImageFont.load_default(size)


def card(title, lines, small=None):
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.text((110, 120), title, font=font(54, True), fill=INK)
    d.rectangle((110, 200, 190, 204), fill=ACCENT)
    y = 250
    for line in lines:
        size = 32 if not line.startswith("  ") else 28
        d.text((110 + (30 if line.startswith("  ") else 0), y), line.strip(), font=font(size),
               fill=INK if not line.startswith("  ") else SOFT)
        y += 52 if not line.startswith("  ") else 44
    if small:
        d.text((110, H - 80), small, font=font(22), fill=SOFT)
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def caption(frame, text):
    img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(img)
    d.rectangle((0, H - 60, W, H), fill=BG)
    d.text((30, H - 50), text, font=font(26), fill=INK)
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def clip(path, text):
    cap = cv2.VideoCapture(str(path))
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        yield caption(cv2.resize(frame, (W, H)), text)


def count(name):
    with open(Path("outputs") / f"{name}_vehicles.csv") as f:
        rows = list(csv.DictReader(f))
    return len(rows), sum(r["beam"] == "high" for r in rows)


def main():
    writer = cv2.VideoWriter(str(OUT), cv2.CAP_MSMF, cv2.VideoWriter_fourcc(*"H264"), FPS, (W, H))
    if not writer.isOpened():
        writer = cv2.VideoWriter(str(OUT), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    hold = lambda img, s: [writer.write(img) for _ in range(int(s * FPS))]
    a, b = "9945631-uhd_3840_2160_30fps", "9689475-uhd_3840_2160_30fps"
    n_a, high_a = count(a)
    n_b, _ = count(b)

    hold(card("High-beam glare detector", [
        "Finds oncoming headlights in night video",
        "and says high beam, low beam or not sure.",
        "  Road Safety Hackathon 2027, IIT Madras. Theme 2: two-wheelers"]), 5)
    hold(card("The problem", [
        "Oncoming high beams blind riders at night.",
        "A rider has no windscreen, and a few seconds of",
        "glare can hide a person, an animal or a pothole.",
        "  India keeps no separate record of glare crashes,",
        "  so nobody knows how often it happens on a road."]), 8)
    hold(card("How it works", [
        "1  Find bright white or yellow lamps",
        "2  Pair them: two lamps a car, one a bike",
        "3  Drop road reflections: their edges fade slowly",
        "4  Follow each vehicle and count it once",
        "5  A small trained model: high beam or low beam"]), 8)
    for f in clip(Path("outputs") / f"{a}_marked.mp4",
                  "Real night traffic. Green = low beam, red = high beam, yellow = not sure"):
        writer.write(f)
    hold(card("This clip", [
        f"{n_a} vehicles counted, {high_a} on high beam.",
        "Checked by eye: all counted vehicles are real and separate.",
        "  One car near the end was missed.",
        "  The clip has no labels, so the beam answers are not checked."]), 7)
    for f in clip(Path("outputs") / f"{b}_marked.mp4", "A harder clip: a truck and far-away traffic"):
        writer.write(f)
    hold(card("This clip", [
        f"{n_b} counted, but only 3 are clear single vehicles.",
        "  Far-away traffic melts into one bright patch,",
        "  and one truck side lamp is counted as a vehicle."]), 6)
    hold(card("Is it right? Tested on labelled images", [
        "81% correct on frames kept out of training",
        "  Always answering 'high beam' would be 74% correct",
        "75 to 80% on a video it was not trained on",
        "  Labelled images: light2, two videos of one road"]), 8)
    hold(card("What it cannot do yet", [
        "Not tested on Indian roads or vehicles",
        "Needs a still camera facing oncoming traffic",
        "Measures how a lamp looks, not its brightness:",
        "  a result, not legal proof. Never use it to fine anyone."]), 8)
    hold(card("Try it", [
        "streamlit run app.py",
        "  Pick or upload a night road video.",
        "  Everything in this video comes from the code in the repository."],
        "Clips: Pexels (9945631, 9689475). Labelled images: light2, CC BY 4.0."), 5)
    writer.release()
    cap = cv2.VideoCapture(str(OUT))
    print(f"saved {OUT}: {cap.get(cv2.CAP_PROP_FRAME_COUNT) / FPS:.0f} s")


if __name__ == "__main__":
    main()
