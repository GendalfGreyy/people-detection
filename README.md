# PeopleCount

Privacy-first people detection and counting for images, video, and live cameras.

PeopleCount finds and counts people in any visual feed and turns it into the
numbers a business actually buys — footfall, occupancy, in/out flow, dwell —
**without ever identifying anyone**. No face matching, no biometric templates,
no stored images required. That anonymity is the product's core commercial and
regulatory advantage.

---

## What it does

- **Detect & count** people in a photo, a video file, a folder of images, or a
  live webcam/camera.
- **In/out counting** across a virtual line (entrances, gates, corridors).
- **Occupancy** over time and **dwell** estimates.
- **Analytics export** to CSV and JSON — the deliverable a customer keeps.
- **Privacy mode:** optional face blurring and a no-image-retention mode that
  writes only aggregate numbers to disk.
- **Clean overlay** for demos: boxes, track IDs, counting line, and a HUD.

It does **not** identify individuals, recognise faces, or control mouse/keyboard.
This is a legitimate analytics tool, not a targeting tool.

---

## Install

```bash
python -m venv .venv && source .venv/bin/activate      # optional
pip install -r requirements.txt
```

First run downloads the small YOLO weights automatically. Read
**LICENSE_NOTICE.md** before commercial use — the detection engine is AGPL.

---

## Quick start

```bash
# Count people in a photo and save an annotated copy
python cli.py --source crowd.jpg --save-annotated out.jpg

# Video with an entrance line, export analytics
python cli.py --source street.mp4 --line 0,540,960,540 \
    --save-annotated street_out.mp4 --csv counts.csv --json report.json

# Live webcam demo with on-screen HUD
python cli.py --source webcam --show

# Strict privacy: blur faces, keep no images, export only numbers
python cli.py --source lobby.mp4 --blur-faces --no-image-retention --csv lobby.csv
```

Run `python cli.py --help` for all options.

### The counting line

`--line x1,y1,x2,y2` draws a virtual line in pixel coordinates. People crossing
one way are counted as **in**, the other way as **out**. Use `--invert-line` if
the direction reads backwards for your camera. Occupancy = in − out.

---

## How it's structured

```
people_detection/
├── cli.py                  # command-line entry point
├── config.yaml             # default settings (mirror of the CLI flags)
├── requirements.txt
├── LICENSE_NOTICE.md       # AGPL + privacy — read before selling
└── peoplecount/
    ├── detector.py         # YOLO person detection (the only AGPL touch-point)
    ├── tracker.py          # centroid tracker → stable ephemeral IDs
    ├── counter.py          # line-crossing in/out + occupancy
    ├── analytics.py        # session stats + CSV/JSON export
    ├── privacy.py          # face blur + no-image-retention
    ├── sources.py          # image / folder / video / webcam inputs
    └── visualize.py        # boxes, tracks, line, HUD
```

The detection engine is isolated in `detector.py` so you can upgrade the model
(accuracy) or replace it with a permissively licensed one (licensing) without
touching the rest of the product.

---

## From prototype to sellable

This repo is the working core. To reach "confidently sell it", the recommended
next steps, in order:

1. **Resolve the model license** (LICENSE_NOTICE.md) — Ultralytics Enterprise
   license or a permissive detector. Blocking for any paid deployment.
2. **Benchmark accuracy** on public datasets and a customer pilot; the market
   bar is 95–99%. Publish the number.
3. **Add integrations** buyers pay for on top of free detection: a Power BI /
   CSV export (done), a webhook/REST callback, and a POS join for retail.
4. **Pick one vertical** with pull — UK venues under Martyn's Law (crowd
   safety), industrial safety (person-in-zone), or retail footfall — and package
   a 60–90 day pilot with a measurable KPI.

See the accompanying market & sales report for the full go-to-market rationale.

---

## Tests

```bash
python tests/test_logic.py
```

The logic tests (tracker, line counter, analytics) run without a GPU or model
weights, using synthetic detections.
