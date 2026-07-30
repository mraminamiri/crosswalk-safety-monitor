# Crosswalk Safety Monitor

A small video-analytics project for fixed-camera intersection footage.

The script uses YOLO object detection with ByteTrack to follow pedestrians and vehicles, monitor a crosswalk region, and export a short set of safety-related metrics.

## What it reports

- pedestrians currently inside the crosswalk
- completed pedestrian crossings
- crosswalk occupancy time
- vehicle entries while the crosswalk is occupied
- visual pedestrian–vehicle proximity candidates

The last metric is only an image-space screening signal. It is not a calibrated time-to-collision value and it should not be described as a confirmed near-miss.

## Demo

The short video used in the LinkedIn post is available here:

[Open the demo video](assets/demo.mp4)

The final event summary was checked manually because one pedestrian track was partly affected by distance and occlusion.

## Project structure

```text
crosswalk-safety-monitor/
├── app.py
├── config.json
├── validated_events.json
├── requirements.txt
├── assets/
│   └── demo.mp4
└── tools/
    └── make_short_demo.py
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows:

```bash
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run the monitor

```bash
python app.py \
  --input intersection.mp4 \
  --output results/crosswalk_output.mp4 \
  --config config.json \
  --validation validated_events.json
```

The script downloads the selected Ultralytics model automatically the first time it runs.

For a faster test:

```bash
python app.py --input intersection.mp4 --model yolo11n.pt
```

For the version used during development:

```bash
python app.py --input intersection.mp4 --model yolo11s.pt
```

## Region configuration

The polygon coordinates in `config.json` are normalized from 0 to 1, so the same configuration can be scaled to the original video resolution.

The crosswalk region should cover the road surface only. Sidewalk waiting areas should stay outside the polygon.

## Validation file

`validated_events.json` stores the events checked against the video. Automated and human-validated values remain separate in the exported summary.

This is useful for a prototype because tracking can break when a person is small, temporarily occluded, or close to the edge of the frame.

## Output

The script creates:

```text
crosswalk_output.mp4
crosswalk_output.summary.json
```

## Limitations

- The analysis is camera-specific because the regions are drawn manually.
- Pixel displacement is not physical speed.
- No camera calibration or homography is included.
- A visual proximity candidate is not a confirmed safety conflict.
- Dense crowds need stronger re-identification and additional validation.

## Demo footage

The demonstration was prepared from a fixed-camera intersection clip available on Pexels:

https://www.pexels.com/video/traffic-flow-in-an-intersection-4791734/

## Author

Mohammad Amin Amiri
