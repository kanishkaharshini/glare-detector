# High-beam glare detector

**Theme 2: Protecting Two-Wheeler Riders and Pedestrians**

## Problem
At night, oncoming high beams blind two-wheeler riders. A rider has no
windscreen or tinted glass, and a few seconds of glare can hide a pedestrian,
an animal or a pothole. High beams are meant to be dipped for oncoming
traffic, but many drivers don't dip them. Crash records do not list glare as a
cause, so nobody knows which roads and hours are worst, and awareness drives
or enforcement cannot be aimed.

## Idea
A phone or an existing roadside camera films oncoming traffic. The software
finds each vehicle's headlights, follows the vehicle, counts it once and says
whether it was on high beam, low beam or "not sure". The result is a table
and a marked video, and over time a simple measure for each road:
"what share of vehicles used high beam between 8 pm and 10 pm".

## Prototype (working)
- Finds lamps by brightness, skips red tail lights, street signs and road
  reflections, pairs lamps into vehicles, tracks and counts them.
- A small trained model (logistic regression on a 48 x 48 cut-out) decides
  high or low beam.
- A report page (Streamlit): upload a video, get counts, a marked video and a CSV.
- Runs on an ordinary laptop with no GPU. Cost so far: Rs 0.

## Results (honest)
- High or low beam: 81% correct on frames kept out of training (always
  answering "high" would score 74%); 75% to 80% when trained on one video and
  tested on another. Data: light2 (CC BY 4.0), two videos of one road.
- Counting: 13 of 13 vehicles correct and counted once on a clear city
  highway clip (one car missed); only 3 of 6 right on a clip with a truck and
  crowded far traffic.
- Not yet tested on Indian roads or vehicles. It judges how a lamp looks, not
  its measured brightness, so it is a survey tool, not proof for a fine.

## Next steps
1. Test with a parked scooter and car at 10, 20 and 30 m (a tool for this is ready).
2. Collect and label clips from Indian roads with many two-wheelers, then retrain.
3. Run it on roadside cameras to build a glare map by road and hour, so police
   can plan awareness drives where they are needed.
