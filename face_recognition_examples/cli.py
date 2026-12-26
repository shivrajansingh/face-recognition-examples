"""Command-line interface for Face Recognition Examples."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from PIL import Image

from . import APP_NAME, __version__
from .backend import (
    CV_INSTALL_HINT,
    BackendError,
    DetectedFace,
    FaceBackend,
    FaceRecognitionBackend,
    ManifestBackend,
    MissingDependencyError,
    load_known_faces,
)
from .demo_assets import DEMO_NOTE, default_known_dir
from .geometry import scale_box, should_process_frame, sort_boxes
from .imaging import UNKNOWN_LABEL, crop_face, draw_detections, load_rgb, save_rgb
from .inputs import display_name_from_stem, parse_video_source, validate_output_prefix
from .matching import DEFAULT_TOLERANCE, nearest_match, validate_tolerance

Handler = Callable[[argparse.Namespace, FaceBackend | None], int]


def _backend(args: argparse.Namespace) -> FaceBackend:
    if args.demo:
        return ManifestBackend()
    return FaceRecognitionBackend()


def _add_demo_and_json(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Use the bundled synthetic avatars and simulated detections from annotations.json (no dlib needed).",
    )
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON instead of text.")


def _describe_face(face: DetectedFace) -> str:
    if face.label is not None:
        distance = f" (distance {face.distance:.3f})" if face.distance is not None else ""
        return f"{face.label}{distance}"
    if face.distance is not None:
        return f"{UNKNOWN_LABEL} (nearest distance {face.distance:.3f})"
    return UNKNOWN_LABEL


def _print_warnings(warnings: Sequence[str]) -> None:
    for warning in warnings:
        print(f"Warning: {warning}", file=sys.stderr)


def handle_find_faces(args: argparse.Namespace, backend: FaceBackend | None = None) -> int:
    backend = backend or _backend(args)
    faces = backend.scan(Path(args.image))
    payload = {
        "image": str(args.image),
        "backend": backend.name,
        "simulated": backend.simulated,
        "face_count": len(faces),
        "faces": [
            {
                "index": index,
                "box": face.box.as_dict(),
                "width": face.box.width,
                "height": face.box.height,
            }
            for index, face in enumerate(faces, start=1)
        ],
    }
    if args.json:
        print(json.dumps(payload, indent=2))
        return 0
    suffix = " [demo: simulated detections]" if backend.simulated else ""
    print(f"Found {len(faces)} face(s) in {args.image}{suffix}.")
    for item in payload["faces"]:
        box = item["box"]
        print(
            f"  {item['index']}. top={box['top']} right={box['right']} bottom={box['bottom']} left={box['left']}"
            f" ({item['width']}x{item['height']} px)"
        )
    if not faces:
        print("  No faces detected. Try an image with a clear, front-facing face.")
    return 0


def handle_face_match(args: argparse.Namespace, backend: FaceBackend | None = None) -> int:
    backend = backend or _backend(args)
    tolerance = validate_tolerance(args.tolerance)
    known_path = Path(args.known)
    unknown_path = Path(args.unknown)
    reference_faces = backend.scan(known_path)
    if not reference_faces:
        raise BackendError(f"No face found in reference image: {known_path}")
    candidate_faces = backend.scan(unknown_path)
    if not candidate_faces:
        raise BackendError(f"No face found in comparison image: {unknown_path}")
    label = args.label.strip() if args.label else display_name_from_stem(known_path.stem)
    if not label:
        raise ValueError("Reference label must not be empty.")
    result = nearest_match(candidate_faces[0].encoding, {label: reference_faces[0].encoding}, tolerance)
    payload = {
        "known_image": str(known_path),
        "unknown_image": str(unknown_path),
        "reference_label": label,
        "matched": result.matched,
        "distance": result.distance,
        "tolerance": result.tolerance,
        "backend": backend.name,
        "simulated": backend.simulated,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
        return 0
    suffix = " [demo: simulated detections]" if backend.simulated else ""
    if result.matched:
        print(
            f"MATCH: the face in {unknown_path} matches '{label}' "
            f"(distance {result.distance:.3f} <= tolerance {result.tolerance:.2f}).{suffix}"
        )
    else:
        print(
            f"NO MATCH: the face in {unknown_path} does not match '{label}' "
            f"(closest distance {result.distance:.3f} > tolerance {result.tolerance:.2f}).{suffix}"
        )
    if len(reference_faces) > 1:
        print(f"Note: {len(reference_faces)} faces found in {known_path}; only the first was used.", file=sys.stderr)
    if len(candidate_faces) > 1:
        print(f"Note: {len(candidate_faces)} faces found in {unknown_path}; only the first was used.", file=sys.stderr)
    return 0


def handle_identify(args: argparse.Namespace, backend: FaceBackend | None = None) -> int:
    backend = backend or _backend(args)
    tolerance = validate_tolerance(args.tolerance)
    if args.known_dir:
        known_dir = Path(args.known_dir)
    elif args.demo:
        known_dir = default_known_dir()
    else:
        raise BackendError(
            "--known-dir is required unless --demo is used. Point it at a folder with one labelled photo per person; "
            "each file name becomes the person's display name (for example 'alex-morgan.jpg' -> 'Alex Morgan')."
        )
    known, warnings = load_known_faces(backend, known_dir)
    _print_warnings(warnings)
    resolved = backend.resolve_image(Path(args.image))
    faces = backend.identify(resolved, known, tolerance)
    image = load_rgb(resolved)
    annotated = draw_detections(image, faces, note=DEMO_NOTE if backend.simulated else None)
    output_path = save_rgb(annotated, Path(args.output))
    payload = {
        "image": str(args.image),
        "known_dir": str(known_dir),
        "known_people": sorted(known),
        "tolerance": tolerance,
        "backend": backend.name,
        "simulated": backend.simulated,
        "face_count": len(faces),
        "faces": [
            {
                "index": index,
                "label": face.label or UNKNOWN_LABEL,
                "matched": face.matched,
                "distance": face.distance,
                "box": face.box.as_dict(),
            }
            for index, face in enumerate(faces, start=1)
        ],
        "output": str(output_path),
    }
    if args.show:
        try:
            annotated.show()
        except (OSError, RuntimeError) as exc:
            print(f"Warning: could not open the image viewer: {exc}", file=sys.stderr)
    if args.json:
        print(json.dumps(payload, indent=2))
        return 0
    suffix = " [demo: simulated detections]" if backend.simulated else ""
    print(f"Identified {len(faces)} face(s) in {args.image} against {len(known)} known face(s){suffix}:")
    for item in payload["faces"]:
        if item["matched"]:
            print(f"  {item['index']}. {item['label']} (distance {item['distance']:.3f})")
        else:
            print(
                f"  {item['index']}. {UNKNOWN_LABEL} "
                f"(nearest distance {item['distance']:.3f} > tolerance {tolerance:.2f})"
            )
    if not faces:
        print("  No faces detected; nothing to label.")
    print(f"Annotated image saved to {output_path}")
    return 0


def handle_pull_faces(args: argparse.Namespace, backend: FaceBackend | None = None) -> int:
    backend = backend or _backend(args)
    prefix = validate_output_prefix(args.prefix)
    if args.margin < 0:
        raise ValueError("--margin must be zero or a positive integer.")
    resolved = backend.resolve_image(Path(args.image))
    faces = backend.scan(resolved)
    ordered = sort_boxes([face.box for face in faces])
    output_dir = Path(args.output_dir)
    crops: list[dict[str, object]] = []
    if ordered:
        image = load_rgb(resolved)
        for index, box in enumerate(ordered, start=1):
            crop = crop_face(image, box, args.margin)
            if crop is None:
                continue
            destination = output_dir / f"{prefix}-{index:02d}.{args.format}"
            save_rgb(crop, destination)
            crops.append({"index": index, "path": str(destination), "box": box.as_dict()})
    payload = {
        "image": str(args.image),
        "output_dir": str(output_dir),
        "backend": backend.name,
        "simulated": backend.simulated,
        "face_count": len(ordered),
        "crop_count": len(crops),
        "crops": crops,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
        return 0
    suffix = " [demo: simulated detections]" if backend.simulated else ""
    if not crops:
        print(f"No faces detected in {args.image}; no crops written.{suffix}")
        return 0
    print(f"Saved {len(crops)} face crop(s) from {args.image} to {output_dir}{suffix}:")
    for item in crops:
        print(f"  {item['index']}. {item['path']}")
    return 0


def _run_demo_video(args: argparse.Namespace) -> int:
    tolerance = validate_tolerance(args.tolerance)
    backend = ManifestBackend()
    known_dir = Path(args.known_dir) if args.known_dir else default_known_dir()
    known, warnings = load_known_faces(backend, known_dir)
    _print_warnings(warnings)
    frames = backend.video_frames()
    output_dir = Path(args.output_dir)
    for index, frame_path in enumerate(frames, start=1):
        faces = backend.identify(frame_path, known, tolerance)
        annotated = draw_detections(load_rgb(frame_path), faces, note=DEMO_NOTE)
        destination = output_dir / f"frame-{index:02d}.png"
        save_rgb(annotated, destination)
        names = ", ".join(_describe_face(face) for face in faces) or "no faces"
        relative = frame_path.relative_to(backend.demo_dir).as_posix()
        print(f"Frame {index}/{len(frames)} ({relative}): {names}")
    print(f"Demo video frames saved to {output_dir} [demo: simulated detections].")
    print("Live webcam mode needs OpenCV, face_recognition and a camera; run 'video' without --demo.")
    return 0


def _run_real_video(args: argparse.Namespace) -> int:
    tolerance = validate_tolerance(args.tolerance)
    source = parse_video_source(args.source)
    backend = FaceRecognitionBackend()
    backend.preflight()
    try:
        import cv2  # type: ignore[import-not-found]
        import numpy as np  # type: ignore[import-not-found]
    except ImportError as exc:
        raise MissingDependencyError(
            "Video mode needs OpenCV and NumPy in addition to face_recognition.\n"
            f"{CV_INSTALL_HINT}\nFor a camera-free preview run: python -m face_recognition_examples video --demo"
        ) from exc
    known: dict[str, tuple[float, ...]] = {}
    if args.known_dir:
        known, warnings = load_known_faces(backend, Path(args.known_dir))
        _print_warnings(warnings)
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        capture.release()
        kind = "camera" if isinstance(source, int) else "video file"
        raise BackendError(
            f"Could not open {kind} '{args.source}'. Check that a webcam is connected and not in use, "
            "or pass --source path/to/video.mp4."
        )
    window_name = f"{APP_NAME} - press Q or Esc to quit"
    writer = None
    cached: list[DetectedFace] = []
    frame_index = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok or frame is None:
                break
            full_height, full_width = frame.shape[:2]
            if should_process_frame(frame_index, args.every_n):
                if args.scale == 1.0:
                    small = frame
                else:
                    small = cv2.resize(frame, (0, 0), fx=args.scale, fy=args.scale, interpolation=cv2.INTER_AREA)
                rgb_small = np.ascontiguousarray(small[:, :, ::-1])
                faces: list[DetectedFace] = []
                for detection in backend.scan_array(rgb_small):
                    box = scale_box(detection.box, 1.0 / args.scale, full_width, full_height)
                    if known:
                        match = nearest_match(detection.encoding, known, tolerance)
                        faces.append(
                            DetectedFace(
                                box=box,
                                encoding=detection.encoding,
                                label=match.label,
                                distance=match.distance,
                            )
                        )
                    else:
                        faces.append(DetectedFace(box=box, encoding=detection.encoding))
                cached = faces
            frame_index += 1
            rgb_frame = np.ascontiguousarray(frame[:, :, ::-1])
            annotated = draw_detections(Image.fromarray(rgb_frame), cached, show_distance=False)
            display = cv2.cvtColor(np.asarray(annotated), cv2.COLOR_RGB2BGR)
            if args.output:
                if writer is None:
                    output_path = Path(args.output)
                    output_path.parent.mkdir(parents=True, exist_ok=True)
                    writer = cv2.VideoWriter(
                        str(output_path),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        20.0,
                        (full_width, full_height),
                    )
                    if not writer.isOpened():
                        raise BackendError(f"Could not open output video for writing: {output_path}")
                writer.write(display)
            try:
                cv2.imshow(window_name, display)
                key = cv2.waitKey(1) & 0xFF
            except cv2.error as exc:
                raise BackendError(
                    "OpenCV could not open a preview window (is this a headless environment?). "
                    "Run on a machine with a display, or use 'video --demo' for a camera-free preview."
                ) from exc
            if key in (ord("q"), 27):
                break
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()
    if frame_index == 0:
        raise BackendError(f"No video frames could be read from '{args.source}'.")
    if args.output:
        print(f"Processed {frame_index} frame(s); annotated video saved to {args.output}")
    else:
        print(f"Processed {frame_index} frame(s).")
    return 0


def handle_video(args: argparse.Namespace, backend: FaceBackend | None = None) -> int:
    if args.demo:
        return _run_demo_video(args)
    return _run_real_video(args)


def handle_demo(args: argparse.Namespace) -> int:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    backend = ManifestBackend()
    print(f"{APP_NAME} {__version__} - offline demo")
    print("Synthetic avatars + simulated detections from annotations.json (no dlib, no real photos).")
    print(f"Demo assets: {backend.demo_dir}")
    steps: list[tuple[str, Handler, argparse.Namespace]] = [
        (
            "find-faces on a group image",
            handle_find_faces,
            argparse.Namespace(image="groups/team.png", json=False),
        ),
        (
            "face-match: same synthetic person (expect MATCH)",
            handle_face_match,
            argparse.Namespace(
                known="known/alex-morgan.png",
                unknown="unknown/alex-lookup.png",
                label=None,
                tolerance=DEFAULT_TOLERANCE,
                json=False,
            ),
        ),
        (
            "face-match: different synthetic person (expect NO MATCH)",
            handle_face_match,
            argparse.Namespace(
                known="known/alex-morgan.png",
                unknown="unknown/stranger.png",
                label=None,
                tolerance=DEFAULT_TOLERANCE,
                json=False,
            ),
        ),
        (
            "identify a group image",
            handle_identify,
            argparse.Namespace(
                image="groups/team.png",
                known_dir=None,
                output=str(output_dir / "identify.png"),
                tolerance=DEFAULT_TOLERANCE,
                demo=True,
                json=False,
                show=False,
            ),
        ),
        (
            "pull face crops from a group image",
            handle_pull_faces,
            argparse.Namespace(
                image="groups/team.png",
                output_dir=str(output_dir / "faces"),
                margin=8,
                prefix="face",
                format="png",
                json=False,
            ),
        ),
        (
            "annotate synthetic video frames",
            handle_video,
            argparse.Namespace(
                demo=True,
                known_dir=None,
                output_dir=str(output_dir / "video"),
                tolerance=DEFAULT_TOLERANCE,
                source="0",
                scale=0.25,
                every_n=2,
                output=None,
            ),
        ),
    ]
    for number, (title, handler, step_args) in enumerate(steps, start=1):
        print(f"\n[{number}/{len(steps)}] {title}")
        code = handler(step_args, backend=backend)
        if code != 0:
            return code
    print(f"\nDemo finished. Outputs are in {output_dir}")
    return 0


def _positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer") from exc
    if number < 1:
        raise argparse.ArgumentTypeError("must be one or greater")
    return number


def _scale_factor(value: str) -> float:
    try:
        number = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a number") from exc
    if not 0.0 < number <= 1.0:
        raise argparse.ArgumentTypeError("must be greater than 0 and at most 1.0")
    return number


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="face-recognition-examples",
        description=(
            f"{APP_NAME}: locate, compare, identify and crop faces in images and video "
            "using the optional face_recognition library."
        ),
        epilog=(
            "Start here:\n"
            "  python -m face_recognition_examples demo\n"
            "    Run every example offline on bundled synthetic avatars (only Pillow required).\n\n"
            "Real photos need the optional computer-vision extras:\n"
            "  pip install -r requirements-cv.txt\n"
            "  python -m face_recognition_examples find-faces path/to/photo.jpg\n\n"
            "Only analyze images of people who have given their consent."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command", metavar="COMMAND")
    subparsers.required = True

    find = subparsers.add_parser(
        "find-faces",
        help="Count and locate faces in one image.",
        description="Locate every face in an image and print its bounding box.",
        epilog=(
            "Examples:\n"
            "  python -m face_recognition_examples find-faces groups/team.png --demo\n"
            "  python -m face_recognition_examples find-faces photo.jpg --json"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    find.add_argument("image", help="Path to the image to scan.")
    _add_demo_and_json(find)
    find.set_defaults(handler=handle_find_faces)

    match = subparsers.add_parser(
        "face-match",
        help="Compare the face in one image with a reference face.",
        description=(
            "Compare the first face in a reference image with the first face in another image. "
            "A match is reported when the Euclidean distance between encodings is within --tolerance."
        ),
        epilog=(
            "Examples:\n"
            "  python -m face_recognition_examples face-match known/alex-morgan.png unknown/alex-lookup.png --demo\n"
            "  python -m face_recognition_examples face-match reference.jpg photo.jpg --label 'Alex Morgan'"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    match.add_argument("known", help="Reference image containing one face.")
    match.add_argument("unknown", help="Image to compare against the reference.")
    match.add_argument("--label", help="Name for the reference face (default: built from the reference file name).")
    match.add_argument(
        "--tolerance",
        type=float,
        default=DEFAULT_TOLERANCE,
        help=f"Maximum matching distance, greater than 0 and at most 1.0 (default: {DEFAULT_TOLERANCE}).",
    )
    _add_demo_and_json(match)
    match.set_defaults(handler=handle_face_match)

    identify = subparsers.add_parser(
        "identify",
        help="Label every face in an image and save an annotated copy.",
        description=(
            "Build a known-face set from a folder (one image per person, file names become names), "
            "label every face in the test image and save an annotated copy."
        ),
        epilog=(
            "Examples:\n"
            "  python -m face_recognition_examples identify groups/team.png --demo --output output/demo-identify.png\n"
            "  python -m face_recognition_examples identify group.jpg --known-dir known/ --output output/identify.jpg"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    identify.add_argument("image", help="Image containing the faces to identify.")
    identify.add_argument(
        "--known-dir",
        help="Folder with one reference image per person (required unless --demo is used).",
    )
    identify.add_argument("--output", default="output/identify.jpg", help="Where to save the annotated image.")
    identify.add_argument(
        "--tolerance",
        type=float,
        default=DEFAULT_TOLERANCE,
        help=f"Maximum matching distance, greater than 0 and at most 1.0 (default: {DEFAULT_TOLERANCE}).",
    )
    identify.add_argument("--show", action="store_true", help="Also open the annotated image in the default viewer.")
    _add_demo_and_json(identify)
    identify.set_defaults(handler=handle_identify)

    pull = subparsers.add_parser(
        "pull-faces",
        help="Save one cropped image per detected face.",
        description="Detect faces, sort them in reading order and save each face as its own image.",
        epilog=(
            "Examples:\n"
            "  python -m face_recognition_examples pull-faces groups/team.png --demo --margin 8\n"
            "  python -m face_recognition_examples pull-faces group.jpg --output-dir output/faces --format png"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    pull.add_argument("image", help="Image containing the faces to crop.")
    pull.add_argument("--output-dir", default="output/faces", help="Folder for the cropped faces.")
    pull.add_argument("--margin", type=int, default=0, help="Extra pixels to keep around each face box (default: 0).")
    pull.add_argument("--prefix", default="face", help="File name prefix for crops, e.g. 'face' -> face-01.jpg.")
    pull.add_argument("--format", choices=("jpg", "png"), default="jpg", help="Output image format (default: jpg).")
    _add_demo_and_json(pull)
    pull.set_defaults(handler=handle_pull_faces)

    video = subparsers.add_parser(
        "video",
        help="Detect and optionally identify faces in a webcam feed or video file.",
        description=(
            "Real mode needs OpenCV, NumPy and face_recognition. It reads a webcam or video file, "
            "processes every Nth frame at a reduced scale and draws boxes and names. Press Q or Esc to quit. "
            "With --demo, the bundled synthetic frames are annotated and saved instead (no camera or OpenCV needed)."
        ),
        epilog=(
            "Examples:\n"
            "  python -m face_recognition_examples video --demo\n"
            "  python -m face_recognition_examples video --source 0 --known-dir known/\n"
            "  python -m face_recognition_examples video --source clip.mp4 --output output/annotated.mp4"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    video.add_argument("--source", default="0", help="Webcam index (default: 0) or path to a video file.")
    video.add_argument("--known-dir", help="Folder with one reference image per person; omit to only detect faces.")
    video.add_argument(
        "--tolerance",
        type=float,
        default=DEFAULT_TOLERANCE,
        help=f"Maximum matching distance, greater than 0 and at most 1.0 (default: {DEFAULT_TOLERANCE}).",
    )
    video.add_argument(
        "--scale",
        type=_scale_factor,
        default=0.25,
        help="Resize factor for detection, greater than 0 and at most 1.0 (default: 0.25).",
    )
    video.add_argument(
        "--every-n",
        type=_positive_int,
        default=2,
        help="Run detection on every Nth frame (default: 2).",
    )
    video.add_argument("--output", help="Optional path for saving the annotated video (real mode only).")
    video.add_argument(
        "--output-dir",
        default="output/demo-video",
        help="Folder for annotated synthetic frames in --demo mode (default: output/demo-video).",
    )
    video.add_argument(
        "--demo",
        action="store_true",
        help="Annotate the bundled synthetic frames instead of opening a camera (simulated detections).",
    )
    video.set_defaults(handler=handle_video)

    demo = subparsers.add_parser(
        "demo",
        help="Run every example offline on bundled synthetic avatars.",
        description=(
            "Run find-faces, face-match, identify, pull-faces and the video frame annotator on the bundled "
            "synthetic avatars. Detections are simulated from annotations.json, so no dlib or real photos are needed."
        ),
        epilog="Example:\n  python -m face_recognition_examples demo --output-dir output/demo",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    demo.add_argument("--output-dir", default="output/demo", help="Folder for demo outputs (default: output/demo).")
    demo.set_defaults(handler=handle_demo)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    raw_args = list(sys.argv[1:] if argv is None else argv)
    if not raw_args:
        parser.print_help()
        return 0
    args = parser.parse_args(raw_args)
    try:
        return int(args.handler(args))
    except (BackendError, ValueError, TypeError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        return 130
