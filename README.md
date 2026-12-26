# Face Recognition Examples

Small, readable Python examples for locating, comparing, identifying and cropping faces in images and video. Real detection and recognition use the optional [face_recognition](https://github.com/ageitgey/face_recognition) library (dlib); a fully offline demo mode runs on bundled synthetic avatars and needs only Pillow.

> **Demo mode is simulated.** Commands with `--demo` read face boxes and identities from a manifest instead of analyzing pixels. Demo mode exists so you can try every command, and run the tests, without installing dlib. Real photos are only analyzed when you run a command **without** `--demo` after installing the optional computer-vision extras.

## Overview

This project is a modernized rewrite of a classic set of single-file face recognition scripts. The original scripts hard-coded image paths and people's names, crashed when no face was found, used Pillow APIs that have since been removed, and shipped photos of real people. This version keeps the examples easy to follow while fixing those problems:

- One small package with a single CLI: `python -m face_recognition_examples <command>`.
- Real mode built on `face_recognition` (dlib) and OpenCV, imported lazily with clear messages when the optional extras are missing.
- Offline demo mode with synthetic, procedurally generated avatars and simulated detections, so the repo contains no photos of real people.
- Pure-Python helpers for box geometry and encoding matching, covered by unit tests that do not need dlib or any model files.

## Features

- **find-faces** – count faces and print their bounding boxes.
- **face-match** – compare two faces and report `MATCH` / `NO MATCH` with the distance and tolerance.
- **identify** – label every face in an image against a folder of known people and save an annotated copy.
- **pull-faces** – crop every detected face into its own image, in reading order.
- **video** – detect and optionally identify faces in a webcam feed or video file, with optional annotated video output.
- **demo** – run all of the above offline on the bundled synthetic avatars.
- JSON output (`--json`) for `find-faces`, `face-match`, `identify` and `pull-faces`.
- Unit tests for geometry, matching, input validation, the demo backend and the CLI.

## Demo mode vs. real mode

| | Demo mode (`--demo`) | Real mode (default) |
| --- | --- | --- |
| Extra dependencies | Pillow only | `requirements-cv.txt` (dlib, `face_recognition`, OpenCV, NumPy) |
| Input | Bundled synthetic avatars listed in `annotations.json` | Your own images or video |
| How faces are found | Boxes and labels read from the manifest | `face_recognition.face_locations` (dlib HOG model) |
| How faces are compared | Synthetic identity vectors from the manifest | 128-number dlib face encodings |
| Output labels | Marked `[demo: simulated detections]`, annotated images carry a `DEMO` footer | Normal output |
| Purpose | Learn the commands, verify the install, run tests | Actual face detection and recognition |

Demo mode never opens, analyzes or stores a real photo. Passing an image that is not part of the bundled synthetic set to a `--demo` command returns an error.

## Requirements

- Python 3.10 or newer (developed and verified on Python 3.12).
- Core install: Pillow (pinned in `requirements.txt`).
- Optional real mode: `requirements-cv.txt` plus the system libraries needed to build dlib (see below).
- No API keys, accounts, `.env` file or other configuration are needed.

## Install

### Core install (demo mode and tests)

```bash
python -m venv .venv
# Windows (PowerShell):  .venv\Scripts\Activate.ps1
# macOS / Linux:         source .venv/bin/activate
python -m pip install -r requirements.txt
```

If PowerShell blocks the activation script, call the interpreter directly instead: `.venv\Scripts\python.exe -m pip install -r requirements.txt`.

### Optional: real face detection and video

```bash
python -m pip install -r requirements-cv.txt
```

`requirements-cv.txt` adds pinned versions of `numpy`, `dlib`, `face_recognition`, `opencv-python` and `setuptools`. Keep these points in mind:

- **dlib is distributed as source code on PyPI**, so pip compiles it. You need CMake and a C++ compiler:
  - **Windows:** Visual Studio Build Tools with the "Desktop development with C++" workload, plus CMake on `PATH`.
  - **Debian / Ubuntu:** `sudo apt-get install build-essential cmake` (and `libgl1` if OpenCV complains about `libGL.so.1`).
  - **macOS:** `xcode-select --install` and `brew install cmake`.
- Compiling dlib can take several minutes. Python 3.10–3.12 is the safest range because prebuilt wheels for the other pinned packages are widely available there.
- `setuptools` is pinned because `face_recognition_models` imports `pkg_resources`, which is not bundled with Python 3.12+ virtual environments.
- On a headless Linux server, replace `opencv-python` with `opencv-python-headless` (same `cv2` import) if you do not need GUI windows.
- If the optional install fails, nothing is broken: demo mode and the test suite still work with the core install.

## Quick start

```bash
# Run every example offline on the synthetic avatars (no dlib needed)
python -m face_recognition_examples demo

# Show all commands and options
python -m face_recognition_examples --help
```

`demo` writes its outputs to `output/demo/` (ignored by git):

```text
[1/6] find-faces on a group image
Found 3 face(s) in groups/team.png [demo: simulated detections].
...
[2/6] face-match: same synthetic person (expect MATCH)
MATCH: the face in unknown/alex-lookup.png matches 'Alex Morgan' (distance 0.000 <= tolerance 0.60). [demo: simulated detections]

[3/6] face-match: different synthetic person (expect NO MATCH)
NO MATCH: the face in unknown/stranger.png does not match 'Alex Morgan' (closest distance 1.414 > tolerance 0.60). [demo: simulated detections]

[4/6] identify a group image
Identified 3 face(s) in groups/team.png against 3 known face(s) [demo: simulated detections]:
  1. Alex Morgan (distance 0.000)
  2. Jordan Lee (distance 0.000)
  3. Unknown (nearest distance 1.414 > tolerance 0.60)
Annotated image saved to output/demo/identify.png
...
```

## Commands

All examples below assume the virtual environment is active and you are in the repository root. In demo mode, image paths are resolved inside `face_recognition_examples/assets/demo/`, so `groups/team.png` is enough. In real mode, pass normal file paths.

### find-faces

Locate every face in one image and print its bounding box as `top`, `right`, `bottom`, `left` in pixels.

```bash
# Demo
python -m face_recognition_examples find-faces groups/team.png --demo

# Real
python -m face_recognition_examples find-faces photos/team.jpg
python -m face_recognition_examples find-faces photos/team.jpg --json
```

```text
Found 3 face(s) in groups/team.png [demo: simulated detections].
  1. top=86 right=200 bottom=232 left=60 (140x146 px)
  2. top=78 right=432 bottom=228 left=288 (144x150 px)
  3. top=89 right=660 bottom=234 left=520 (140x145 px)
```

### face-match

Compare the first face in a reference image with the first face in another image. A match is reported when the Euclidean distance between the two encodings is less than or equal to `--tolerance` (default `0.6`). The reference name defaults to the reference file name (`alex-morgan.png` becomes `Alex Morgan`) and can be overridden with `--label`.

```bash
# Demo: same synthetic person -> MATCH
python -m face_recognition_examples face-match known/alex-morgan.png unknown/alex-lookup.png --demo

# Demo: different synthetic person -> NO MATCH
python -m face_recognition_examples face-match known/alex-morgan.png unknown/stranger.png --demo

# Real
python -m face_recognition_examples face-match photos/alex-morgan.jpg photos/group.jpg --label "Alex Morgan"
```

```text
MATCH: the face in unknown/alex-lookup.png matches 'Alex Morgan' (distance 0.000 <= tolerance 0.60). [demo: simulated detections]
NO MATCH: the face in unknown/stranger.png does not match 'Alex Morgan' (closest distance 1.414 > tolerance 0.60). [demo: simulated detections]
```

If an image contains several faces, only the first one is used and a note is printed to stderr. Lower `--tolerance` makes matching stricter; raise it if the same person is rejected too often, but expect more false matches.

### identify

Build a known-face set from a folder, label every face in a test image, and save an annotated copy. Each reference file name becomes a display name (`alex-morgan.jpg` becomes `Alex Morgan`). Faces that do not match anyone within the tolerance are labelled `Unknown`.

```bash
# Demo (uses the bundled known/ folder automatically)
python -m face_recognition_examples identify groups/team.png --demo --output output/demo-identify.png

# Real
python -m face_recognition_examples identify photos/group.jpg --known-dir photos/known --output output/identify.jpg
python -m face_recognition_examples identify photos/group.jpg --known-dir photos/known --show
```

```text
Identified 3 face(s) in groups/team.png against 3 known face(s) [demo: simulated detections]:
  1. Alex Morgan (distance 0.000)
  2. Jordan Lee (distance 0.000)
  3. Unknown (nearest distance 1.414 > tolerance 0.60)
Annotated image saved to output/demo-identify.png
```

Notes:

- `--known-dir` is required in real mode. Reference images with no face are skipped with a warning; if a reference image has several faces, the largest is used and a warning is printed.
- `--show` also opens the annotated image in the default viewer; the image is always saved to `--output` first.
- Annotated images use green tags for matches and red tags for unknown faces.

### pull-faces

Detect faces, sort them in reading order (top-to-bottom rows, then left-to-right) and save each face as its own image.

```bash
# Demo
python -m face_recognition_examples pull-faces groups/team.png --demo --margin 8 --output-dir output/demo-faces

# Real: PNG crops with a custom prefix
python -m face_recognition_examples pull-faces photos/group.jpg --output-dir output/faces --format png --prefix person
```

```text
Saved 3 face crop(s) from groups/team.png to output/demo-faces [demo: simulated detections]:
  1. output/demo-faces/face-01.jpg
  2. output/demo-faces/face-02.jpg
  3. output/demo-faces/face-03.jpg
```

`--margin` keeps extra pixels around each box (clipped to the image). `--prefix` must start with a letter or digit and may only contain letters, digits, `.`, `_` and `-`.

### video

**Real mode** opens a webcam or video file, runs detection on every Nth frame at a reduced scale, and draws boxes and names. Press `Q` or `Esc` in the preview window to stop. Without `--known-dir` it only detects faces and labels them `Unknown`; with `--known-dir` it also identifies them.

```bash
# Webcam 0, detection only
python -m face_recognition_examples video --source 0

# Webcam 0 with identification
python -m face_recognition_examples video --source 0 --known-dir photos/known

# Video file, saving an annotated MP4 as well
python -m face_recognition_examples video --source photos/clip.mp4 --known-dir photos/known --output output/annotated.mp4
```

Useful options: `--scale 0.25` (detection resolution, `0 < scale <= 1`), `--every-n 2` (detect every second frame and reuse the boxes in between), `--tolerance 0.6`.

**Demo mode** needs no camera and no OpenCV: it annotates the bundled synthetic frames and writes them to `--output-dir`.

```bash
python -m face_recognition_examples video --demo --output-dir output/demo-video
```

```text
Frame 1/2 (groups/team.png): Alex Morgan (distance 0.000), Jordan Lee (distance 0.000), Unknown (nearest distance 1.414)
Frame 2/2 (groups/huddle.png): Sam Rivera (distance 0.000), Alex Morgan (distance 0.000), Jordan Lee (distance 0.000)
Demo video frames saved to output/demo-video [demo: simulated detections].
```

### demo

Runs `find-faces`, both `face-match` cases, `identify`, `pull-faces` and the demo video annotator on the synthetic avatars, writing everything under `--output-dir` (default `output/demo`).

```bash
python -m face_recognition_examples demo
python -m face_recognition_examples demo --output-dir output/my-demo
```

### JSON output and exit codes

`find-faces`, `face-match`, `identify` and `pull-faces` accept `--json` and print a single JSON object to stdout. Errors are always printed to stderr as `Error: ...`.

| Exit code | Meaning |
| --- | --- |
| `0` | Command ran successfully. `face-match` also exits `0` for `NO MATCH`; check `matched` in JSON or the printed text. |
| `2` | Invalid input, missing file, missing optional dependency, or no usable face where one was required. |
| `130` | Interrupted with Ctrl+C. |

### Mapping from the original scripts

| Original single-file script | Command now |
| --- | --- |
| `facematch.py` | `face-match` |
| `findfaces.py` | `find-faces` |
| Original identify script (its file name was misspelled) | `identify` |
| `pullfaces.py` | `pull-faces` |
| `video.py` | `video` |

Problems fixed compared with those scripts:

- The misspelled identify script file name is gone; the command is `identify`.
- `identify` no longer calls `ImageDraw.textsize`, which was removed in Pillow 10, and picks the nearest known face instead of the first one under the threshold.
- Missing faces produce clear error messages instead of `IndexError`; missing optional packages produce install hints instead of `ModuleNotFoundError`.
- Output paths are created on demand, crop file names are deterministic (`face-01.jpg`, ...), and prefixes are validated so crops cannot escape the output folder.
- The webcam loop handles read failures, validates the source, always releases the camera and windows, and can identify against any `--known-dir`.
- Hard-coded image paths and real people's names are gone; the bundled data is synthetic.

## Example data

All images under `face_recognition_examples/assets/demo/` are **procedurally generated flat cartoon avatars**. They are not photos, do not depict real people, and contain no EXIF metadata. Each image is labelled `SYNTHETIC AVATAR` / `NOT A REAL PERSON` so it cannot be mistaken for a real photo.

| File | Size | Contents |
| --- | --- | --- |
| `known/alex-morgan.png` | 256x256 | Reference avatar for Alex Morgan |
| `known/jordan-lee.png` | 256x256 | Reference avatar for Jordan Lee |
| `known/sam-rivera.png` | 256x256 | Reference avatar for Sam Rivera |
| `unknown/alex-lookup.png` | 256x256 | Alex Morgan drawn in a different shirt and background (demo match) |
| `unknown/stranger.png` | 256x256 | An avatar that is not one of the known people (demo non-match) |
| `groups/team.png` | 720x420 | Alex Morgan, Jordan Lee and an unknown avatar |
| `groups/huddle.png` | 720x420 | Sam Rivera, Alex Morgan and Jordan Lee |
| `annotations.json` | – | Face boxes, labels, identities and demo video frames |

`annotations.json` is the source of truth for demo mode. It lists the known identities, the box and label of every synthetic face, and the frames used by `video --demo`. The demo backend turns each identity into a small one-hot vector, so `face-match` and `identify` still run the real distance-and-tolerance logic from `matching.py`; only the detection and encoding steps are simulated.

Regenerate the assets (deterministic, Pillow only):

```bash
python scripts/generate_placeholder_assets.py
```

### Supplying your own images

- Supported formats: JPG, PNG, BMP and WebP.
- Put one clear, front-facing photo per person in a known folder, for example `photos/known/alex-morgan.jpg` and `photos/known/jordan-lee.jpg`. File names become display names.
- Use well-lit photos where the face is large and not heavily occluded. The dlib HOG detector works best on frontal faces.
- Keep personal photos in `photos/` or `data/` at the repository root; both folders are ignored by git. Never commit images of other people without their permission.
- Only analyze images of people who have consented to face recognition. See [Ethics, privacy and responsible use](#ethics-privacy-and-responsible-use).

## Project structure

```text
face-recognition-examples/
├── face_recognition_examples/
│   ├── __init__.py          # app name and version
│   ├── __main__.py          # python -m entry point
│   ├── cli.py               # argparse CLI and command handlers
│   ├── backend.py           # real face_recognition backend + manifest demo backend
│   ├── matching.py          # pure-Python distance, tolerance and nearest-match helpers
│   ├── geometry.py          # pure-Python box, sorting, label placement and frame helpers
│   ├── inputs.py            # pure-Python input validation and naming helpers
│   ├── imaging.py           # Pillow loading, drawing, cropping and saving
│   ├── demo_assets.py       # paths to the bundled synthetic assets
│   └── assets/demo/         # synthetic avatars + annotations.json
├── scripts/
│   └── generate_placeholder_assets.py
├── tests/                   # unittest suite (no dlib or models required)
├── requirements.txt         # core dependency (Pillow)
├── requirements-cv.txt      # optional computer-vision extras
├── LICENSE
└── README.md
```

## How it works

1. **Detection** – real mode calls `face_recognition.face_locations(image, model="hog")` to get `(top, right, bottom, left)` boxes.
2. **Encoding** – `face_recognition.face_encodings(image, boxes)` turns each face into a 128-number vector. Demo mode substitutes one-hot identity vectors from the manifest.
3. **Matching** – `matching.nearest_match` computes the Euclidean distance to every known encoding and accepts the closest one when it is within the tolerance (default `0.6`, the `face_recognition` default). Ties keep the first known entry.
4. **Annotation** – Pillow draws boxes, labels and (in demo mode) a footer note. `identify` saves the annotated image; `pull-faces` crops each box.
5. **Video** – real mode resizes each processed frame by `--scale`, converts BGR to RGB, detects and matches, scales boxes back, draws with Pillow and shows the frame with OpenCV. Frames between detections reuse the previous boxes.

## Tests

The test suite uses only the standard library `unittest` runner and Pillow. It does not need dlib, OpenCV or model files.

```bash
python -m unittest discover -s tests -v
```

The tests cover:

- box clamping, cropping, expansion, scaling, reading-order sorting, label placement and frame scheduling;
- Euclidean distance, tolerance validation, nearest-match behaviour and tie-breaking;
- video source parsing, display-name generation and output prefix validation;
- the manifest demo backend, including rejection of images outside the manifest;
- the real backend adapter against a stand-in `face_recognition` module (API glue only, no dlib);
- the CLI end to end in demo mode, error exit codes and the missing-dependency message.

## Limitations

- **Accuracy varies.** Face recognition is probabilistic. Lighting, pose, image quality, occlusion, age and appearance changes all affect results, and false matches or missed matches will happen. The default tolerance is a starting point, not a guarantee.
- **Demographic bias.** Face recognition systems, including dlib's models, can perform unevenly across skin tones, ages, genders and expressions. Test on the population you care about and do not treat a match as proof of identity.
- **No liveness detection.** A photo of a face can match the same face in another photo. These examples cannot tell a live person from a printed or screen image.
- **No tracking.** Video mode detects every Nth frame and reuses boxes in between, so boxes can lag during fast motion. It does not track identities across frames.
- **One reference face per person.** `identify` and `video` use the first (or largest) face in each reference image. There is no multi-photo enrollment, database or persistence.
- **CPU only.** The HOG detector runs on CPU. There is no GPU path, and real video speed depends on frame size, `--scale` and `--every-n`.
- **Demo mode is not recognition.** It reads answers from `annotations.json` and only works with the bundled synthetic images.
- **Not packaged for PyPI.** Run it from the repository with `python -m face_recognition_examples`; there is no published wheel or console-script entry point.
- **Real detection and video are not covered by the automated tests.** The tests cover the pure helpers, the demo backend, the CLI demo flows and the real backend adapter against a stand-in module. Actual dlib detection, recognition and webcam capture require the optional extras and a camera, and were not run in environments without a dlib build toolchain.

## Ethics, privacy and responsible use

These examples are for learning and for consented, small-scale experiments. Use them responsibly:

- **Get consent.** Only run face detection or recognition on images or video of people who have agreed to it. Do not upload, scrape or process other people's photos without permission.
- **No surveillance.** Do not use this code for surveillance, tracking people in public spaces, monitoring workers or students, or identifying strangers, public figures or protesters.
- **Do not build watchlists.** Do not use it to infer identity, sensitive attributes, emotions or health, and do not combine it with other data to re-identify people.
- **Mind the law.** Face data is biometric data and is regulated in many places (for example GDPR in the EU, BIPA in Illinois and similar laws elsewhere). You are responsible for complying with the rules that apply to you.
- **Minimize data.** Keep personal photos out of git (use the ignored `photos/` or `data/` folders), delete outputs you no longer need, and do not commit secrets or personal data.
- **Expect errors and bias.** A `MATCH` label is a similarity score, not proof of identity. Treat mismatches and unknown results as normal, and never use these examples for decisions about people (access, employment, policing, benefits and so on).
- **Synthetic data only in this repo.** The bundled avatars are generated cartoons, not photos of real people. If you contribute examples, use synthetic or properly licensed and consented images.

## Deployment

This is a local Python and computer-vision project, not a web service. The public home for it is the GitHub repository; there is nothing to deploy to Vercel or another serverless platform:

- There is no HTTP server, frontend or API route to host.
- Real mode depends on native dlib and OpenCV builds, local CPU inference and (for `video`) a camera or video device, none of which fit a static or serverless deployment.
- Demo mode is a local CLI walkthrough, not a hosted demo.

Clone the repository, install the dependencies and run the commands locally as shown above. No environment variables or secrets are required.

## License and attribution

This project is released under the [MIT License](LICENSE).

Third-party dependencies remain under their own licenses: `face_recognition` (MIT), `face_recognition_models` (MIT), `dlib` (Boost Software License 1.0), `opencv-python` (Apache License 2.0), `numpy` (BSD-3-Clause) and `Pillow` (MIT-CMU). Review the licenses and the provenance of the pre-trained model files shipped by `face_recognition_models` before commercial redistribution.

The examples were inspired by the widely shared `face_recognition` tutorial patterns (load an image, locate faces, encode faces, compare distances). The code here is an independent rewrite; the synthetic avatars are generated by `scripts/generate_placeholder_assets.py`.
