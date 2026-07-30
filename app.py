from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np
from ultralytics import YOLO


PERSON_CLASS = 0
VEHICLE_CLASSES = {1, 2, 3, 5, 7}
TRACKED_CLASSES = sorted({PERSON_CLASS, *VEHICLE_CLASSES})


Point = Tuple[int, int]


@dataclass
class PedestrianTrack:
    first_seen: float
    last_seen: float
    entry_point: Point
    last_point: Point
    min_x: int
    max_x: int
    min_y: int
    max_y: int
    was_inside: bool = False
    completed: bool = False


@dataclass
class VehicleTrack:
    was_inside: bool = False
    counted_entry: bool = False


@dataclass
class Metrics:
    occupancy_frames: int = 0
    completed_crossings: int = 0
    vehicle_entries_while_occupied: int = 0
    visual_conflict_candidates: int = 0
    active_pedestrian_peak: int = 0
    conflict_pairs: set[tuple[int, int]] = field(default_factory=set)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Crosswalk monitoring with YOLO and ByteTrack."
    )
    parser.add_argument("--input", required=True, help="Path to the input video.")
    parser.add_argument(
        "--output",
        default="crosswalk_output.mp4",
        help="Path to the annotated output video.",
    )
    parser.add_argument(
        "--config",
        default="config.json",
        help="JSON file containing normalized polygon coordinates.",
    )
    parser.add_argument(
        "--validation",
        default=None,
        help="Optional JSON file with human-validated event metrics.",
    )
    parser.add_argument("--model", default="yolo11s.pt")
    parser.add_argument("--conf", type=float, default=0.30)
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def load_json(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as file:
        return json.load(file)


def scale_polygon(points: Iterable[Iterable[float]], width: int, height: int) -> np.ndarray:
    polygon = [
        (int(float(x) * width), int(float(y) * height))
        for x, y in points
    ]
    return np.asarray(polygon, dtype=np.int32)


def inside(point: Point, polygon: np.ndarray) -> bool:
    return cv2.pointPolygonTest(polygon, point, False) >= 0


def bottom_center(box: np.ndarray) -> Point:
    x1, y1, x2, y2 = box.astype(int)
    return int((x1 + x2) / 2), int(y2)


def label(frame: np.ndarray, text: str, origin: Point, scale: float = 0.52) -> None:
    x, y = origin
    (text_width, text_height), baseline = cv2.getTextSize(
        text,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        2,
    )
    cv2.rectangle(
        frame,
        (x - 5, y - text_height - 7),
        (x + text_width + 6, y + baseline + 3),
        (15, 18, 22),
        -1,
    )
    cv2.putText(
        frame,
        text,
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )


def draw_zone(frame: np.ndarray, polygon: np.ndarray, name: str) -> None:
    overlay = frame.copy()
    cv2.fillPoly(overlay, [polygon], (0, 190, 235))
    cv2.addWeighted(overlay, 0.08, frame, 0.92, 0, frame)
    cv2.polylines(frame, [polygon], True, (0, 190, 235), 2, cv2.LINE_AA)

    anchor = tuple(polygon[0])
    label(frame, name, (int(anchor[0]) + 8, max(28, int(anchor[1]) - 8)), 0.45)


def draw_dashboard(
    frame: np.ndarray,
    active_people: int,
    metrics: Metrics,
    occupancy_seconds: float,
) -> None:
    height, width = frame.shape[:2]
    panel_width = min(405, int(width * 0.34))
    x1, y1 = width - panel_width - 18, 18
    x2, y2 = width - 18, 270

    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (8, 12, 16), -1)
    cv2.addWeighted(overlay, 0.88, frame, 0.12, 0, frame)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (220, 220, 220), 2)

    cv2.putText(
        frame,
        "CROSSWALK MONITOR",
        (x1 + 18, y1 + 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.line(frame, (x1 + 18, y1 + 50), (x2 - 18, y1 + 50), (0, 190, 235), 2)

    rows = [
        ("Active pedestrians", f"{active_people:02d}"),
        ("Completed crossings", f"{metrics.completed_crossings:02d}"),
        ("Occupancy", f"{occupancy_seconds:04.1f} s"),
        ("Vehicle entries", f"{metrics.vehicle_entries_while_occupied:02d}"),
        ("Visual candidates", f"{metrics.visual_conflict_candidates:02d}"),
    ]

    y = y1 + 82
    for name, value in rows:
        cv2.putText(
            frame,
            name,
            (x1 + 18, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.51,
            (235, 235, 235),
            2,
            cv2.LINE_AA,
        )
        (value_width, _), _ = cv2.getTextSize(
            value,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            2,
        )
        cv2.putText(
            frame,
            value,
            (x2 - value_width - 18, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        y += 35

    status = "OCCUPIED" if active_people else "CLEAR"
    status_color = (0, 165, 230) if active_people else (55, 180, 105)
    cv2.rectangle(frame, (x1 + 18, y2 - 38), (x2 - 18, y2 - 12), status_color, -1)
    cv2.putText(
        frame,
        f"STATUS: {status}",
        (x1 + 30, y2 - 19),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.53,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )


def update_pedestrian(
    track_id: int,
    point: Point,
    in_crosswalk: bool,
    timestamp: float,
    frame_width: int,
    frame_height: int,
    tracks: Dict[int, PedestrianTrack],
    metrics: Metrics,
) -> None:
    track = tracks.get(track_id)

    if track is None:
        track = PedestrianTrack(
            first_seen=timestamp,
            last_seen=timestamp,
            entry_point=point,
            last_point=point,
            min_x=point[0],
            max_x=point[0],
            min_y=point[1],
            max_y=point[1],
            was_inside=in_crosswalk,
        )
        tracks[track_id] = track
        return

    track.last_seen = timestamp
    track.last_point = point
    track.min_x = min(track.min_x, point[0])
    track.max_x = max(track.max_x, point[0])
    track.min_y = min(track.min_y, point[1])
    track.max_y = max(track.max_y, point[1])

    if in_crosswalk:
        track.was_inside = True

    just_left = track.was_inside and not in_crosswalk
    horizontal_span = (track.max_x - track.min_x) / max(frame_width, 1)
    vertical_span = (track.max_y - track.min_y) / max(frame_height, 1)

    if just_left and not track.completed:
        enough_motion = horizontal_span >= 0.09 or vertical_span >= 0.08
        enough_time = timestamp - track.first_seen >= 0.4

        if enough_motion and enough_time:
            track.completed = True
            metrics.completed_crossings += 1


def write_summary(
    output_path: Path,
    metrics: Metrics,
    fps: float,
    validation: Optional[dict],
) -> None:
    automated = {
        "completed_crossings": metrics.completed_crossings,
        "crosswalk_occupancy_seconds": round(metrics.occupancy_frames / fps, 2),
        "vehicle_entries_while_occupied": metrics.vehicle_entries_while_occupied,
        "visual_conflict_candidates": metrics.visual_conflict_candidates,
        "peak_active_pedestrians": metrics.active_pedestrian_peak,
    }

    summary = {
        "automated_metrics": automated,
        "human_validated_metrics": validation,
        "method_note": (
            "Object detection and tracking are automated. "
            "Reported conflict candidates are image-space screening events, "
            "not calibrated TTC or confirmed near-misses."
        ),
    }

    output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    config = load_json(args.config)
    validation = load_json(args.validation) if args.validation else None

    input_path = Path(args.input)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open {input_path}")

    fps = float(capture.get(cv2.CAP_PROP_FPS)) or 30.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        capture.release()
        raise RuntimeError(f"Could not create {output_path}")

    crosswalk = scale_polygon(config["crosswalk"], width, height)
    conflict_zone = scale_polygon(config["conflict_zone"], width, height)

    model = YOLO(args.model)
    metrics = Metrics()
    pedestrian_tracks: Dict[int, PedestrianTrack] = {}
    vehicle_tracks: Dict[int, VehicleTrack] = {}

    frame_index = 0

    while True:
        ok, frame = capture.read()
        if not ok:
            break

        timestamp = frame_index / fps
        result = model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=TRACKED_CLASSES,
            conf=args.conf,
            iou=0.50,
            device=args.device,
            verbose=False,
        )[0]

        active_people: List[Tuple[int, Point]] = []
        vehicles_in_conflict_zone: List[Tuple[int, Point]] = []

        boxes = result.boxes
        if boxes is not None and boxes.id is not None:
            xyxy = boxes.xyxy.cpu().numpy()
            class_ids = boxes.cls.int().cpu().tolist()
            track_ids = boxes.id.int().cpu().tolist()
            confidences = boxes.conf.cpu().tolist()

            for box, class_id, track_id, confidence in zip(
                xyxy,
                class_ids,
                track_ids,
                confidences,
            ):
                point = bottom_center(box)
                in_crosswalk = inside(point, crosswalk)
                in_conflict_zone = inside(point, conflict_zone)

                x1, y1, x2, y2 = box.astype(int)
                color = (255, 255, 255) if class_id == PERSON_CLASS else (95, 205, 255)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

                name = "person" if class_id == PERSON_CLASS else "vehicle"
                label(frame, f"{name} #{track_id} {confidence:.2f}", (x1, max(24, y1 - 8)), 0.43)

                if class_id == PERSON_CLASS:
                    update_pedestrian(
                        track_id,
                        point,
                        in_crosswalk,
                        timestamp,
                        width,
                        height,
                        pedestrian_tracks,
                        metrics,
                    )
                    if in_crosswalk:
                        active_people.append((track_id, point))

                elif class_id in VEHICLE_CLASSES:
                    state = vehicle_tracks.setdefault(track_id, VehicleTrack())

                    if in_crosswalk and active_people and not state.was_inside:
                        if not state.counted_entry:
                            metrics.vehicle_entries_while_occupied += 1
                            state.counted_entry = True

                    state.was_inside = in_crosswalk

                    if in_conflict_zone:
                        vehicles_in_conflict_zone.append((track_id, point))

        if active_people:
            metrics.occupancy_frames += 1

        metrics.active_pedestrian_peak = max(
            metrics.active_pedestrian_peak,
            len(active_people),
        )

        diagonal = float(np.hypot(width, height))
        for person_id, person_point in active_people:
            if not inside(person_point, conflict_zone):
                continue

            for vehicle_id, vehicle_point in vehicles_in_conflict_zone:
                distance = float(np.hypot(
                    person_point[0] - vehicle_point[0],
                    person_point[1] - vehicle_point[1],
                ))
                pair = (person_id, vehicle_id)

                if distance <= 0.07 * diagonal and pair not in metrics.conflict_pairs:
                    metrics.conflict_pairs.add(pair)
                    metrics.visual_conflict_candidates += 1

        draw_zone(frame, crosswalk, "CROSSWALK ROI")
        draw_zone(frame, conflict_zone, "CONFLICT SCREENING ZONE")
        draw_dashboard(
            frame,
            len(active_people),
            metrics,
            metrics.occupancy_frames / fps,
        )

        cv2.putText(
            frame,
            "Image-space screening only — no calibrated speed or TTC",
            (22, height - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (235, 235, 235),
            1,
            cv2.LINE_AA,
        )

        writer.write(frame)
        frame_index += 1

    capture.release()
    writer.release()

    summary_path = output_path.with_suffix(".summary.json")
    write_summary(summary_path, metrics, fps, validation)

    print(f"Video:   {output_path}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
