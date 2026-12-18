# High-beam glare detector

Software that watches a night road video, finds each oncoming vehicle and says
whether its headlights are on **high beam**, **low beam** or **not sure**. It
counts each vehicle once and gives a table and a marked video.

Entry for the Road Safety Hackathon 2027, CoERS, IIT Madras.
Theme 2: Protecting Two-Wheeler Riders and Pedestrians.

## Why

Riders on two wheelers are blinded at night by oncoming high beams. India keeps
no separate record of crashes caused by this glare, so nobody knows how often it
happens on a given road. This tool is a first step: point a still phone at
oncoming traffic, and it counts how many vehicles pass and how many use high beam.

## How it works

1. **Find lamps.** Very bright spots in the green channel. Green is high for
   white and yellow lamps but low for orange road under street lights. Red tail
   lights, thin shapes like guard rails and filled rectangles like signs are skipped.
2. **Pair lamps.** Two similar lamps side by side are one car; one lamp alone is a bike.
3. **Drop reflections.** Light on the road fades out slowly; a lamp has a sharp
   edge. A soft patch just below a vehicle is its reflection.
4. **Follow each vehicle** from frame to frame. Only vehicles that move down the
   picture (towards the camera) for at least half a second are counted.
5. **Count each vehicle once.** Tracks that stay side by side, or carry on where
   another stopped, are one vehicle. A small lamp that stays at the same place on
   a bigger vehicle (a truck's roof lamp) is part of it.
6. **High or low beam.** A small logistic regression model looks at a 48 x 48
   cut-out around the lamps and gives a chance of high beam. Between 35% and 65%
   the answer is "not sure".

## Results

All numbers come from `python train.py` and from checking the clips by eye.

### High or low beam (light2 images)

The light2 images are frames from **two videos of one road on one evening**.
Neighbouring frames look almost the same, so a random split would give numbers
that are too good. Each video is cut into 5 time blocks; the model is tested on
one block after training on the others, leaving out 10 frames either side.

| Test | Correct | High beams caught | Low beams passed |
| --- | --- | --- | --- |
| Always answer "high" (the score to beat) | 74% | 100% | 0% |
| Our first idea, a glow-size score | AUC 0.76 | | |
| **Model, frames kept aside** | **81%** | 82% | 78% |
| Model, trained on video A, tested on video B | 75% | 73% | 89% |
| Model, trained on video B, tested on video A | 80% | 93% | 59% |

The finder locates 84% of the labelled vehicles; the beam numbers are for those
it found. With "not sure" allowed, it answers 77% of vehicles and 88% of those
answers are right.

### Counting (two Pexels clips, checked by eye)

| Clip | Reported | Correct and separate | Wrong |
| --- | --- | --- | --- |
| 9945631, city highway, 21 s | 13 | 13 | 0 (1 car missed) |
| 9689475, highway with a truck, 6 s | 6 | 3 | 3: two far groups melted together, one truck side lamp |

**Warning:** I fixed the code while looking at these two clips, so these counts
are better than a new video would get.

### Where it fails

- **Not tested on Indian roads or vehicles.** The labelled images and clips are
  from elsewhere. A friend's scooter clip could not be filmed in time.
- **Beam on the clips is unchecked.** Every car in both clips was called low
  beam, but the clips have no labels, so this cannot be confirmed.
- **Busy far-away traffic** melts into one bright patch and is miscounted.
- **A new camera lowers accuracy.** Trained on one video, it was 75% to 80%
  right on the other.
- **It measures appearance, not brightness.** A bright or badly aimed low beam
  can look like a high beam. It is not a legal measurement.
- **Needs a still camera** facing oncoming traffic. A moving camera is not supported.
- **Speed:** 6 to 15 frames a second on an Intel i5-1235U laptop with 4K input,
  so it suits recorded video, not live use.

## Setup

Needs Python 3.11 or newer (tested on 3.13.4, Windows 11).

```
python -m venv .venv
.venv\Scripts\activate          (on Mac or Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

## Data

Data is not included; the licences do not allow re-sharing copies. Put it here:

| What | Where | From |
| --- | --- | --- |
| A made-up test scene | `data/clips/made_up_scene.mp4` | `python -m tests.scene` makes it |
| Night traffic clips | `data/clips/` | [Pexels 9945631](https://www.pexels.com/video/highway-with-traffic-at-night-9945631/), [Pexels 9689475](https://www.pexels.com/video/cars-driving-at-night-9689475/) |
| Labelled headlights (only for training) | `data/light2/raw/` (unzip the YOLOv8 export here) | [light2 on Roboflow](https://universe.roboflow.com/li-wapv2/light2-slmkn), free account needed |

The trained model is included (`glare/model.npz`), so light2 is only needed to retrain.

## Use

| Command | What it does |
| --- | --- |
| `streamlit run app.py` | Report page in the browser: pick or upload a video |
| `python run.py data/clips/VIDEO.mp4` | Writes a marked video and a table to `outputs/` |
| `python train.py` | Retrains the model and prints the test results above |
| `python check_clip.py CLIP.mp4 low:0-10 high:10-20` | Tests a parked vehicle whose beam you know |
| `python -m pytest` | Automatic tests |
| `python make_demo.py` | Makes the demo video in `submission/` from the marked videos |

## Files

| File | Purpose |
| --- | --- |
| `glare/detector.py` | Find lamps, pair them, drop reflections |
| `glare/tracker.py` | Follow vehicles and count each once |
| `glare/model.py` | High or low beam |
| `glare/dataset.py` | Read the light2 labels |
| `glare/score.py` | The first idea (glow size), kept to show why it was replaced |
| `run.py`, `app.py` | Command line and report page |

## Credits and licences

| Item | Licence |
| --- | --- |
| [light2 dataset](https://universe.roboflow.com/li-wapv2/light2-slmkn) by "li" on Roboflow Universe | CC BY 4.0 |
| [Pexels](https://www.pexels.com/license/) clips 9945631 by Evgenij Mikhailov and 9689475 by El Jundi | Pexels licence |
| OpenCV | Apache 2.0 |
| NumPy, scikit-learn, pandas | BSD 3-Clause |
| Streamlit | Apache 2.0 |
| pytest | MIT |

Written with help from an AI coding assistant (Claude by Anthropic).

## Team

Kanishka Harshini, (college name)

## Submission files

`submission/` holds the demo video (`demo.mp4`, 82 s), the slides
(`slides.pptx` and `slides.pdf`) and the idea text (`idea.md`).
