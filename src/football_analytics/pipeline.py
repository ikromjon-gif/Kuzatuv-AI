"""Portable offline football video inference pipeline."""

from __future__ import annotations

import csv
from collections import Counter, defaultdict, deque
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from ultralytics import YOLO

from .ball_tracking import select_best_ball
from .camera_motion import estimate_camera_motion, histogram_distance
from .direction import get_direction
from .team_classification import classify_player


class FootballAnalyticsPipeline:
    """Run YOLO + ByteTrack on a recorded video and export annotated MP4/CSV."""

    def __init__(
        self,
        model_path: str = "yolo11x.pt",
        *,
        person_confidence: float = 0.25,
        ball_confidence: float = 0.10,
        tracker: str = "bytetrack.yaml",
        device: str | int = "auto",
        camera_cut_threshold: float = 0.55,
    ) -> None:
        self.model_path = model_path
        self.person_confidence = person_confidence
        self.ball_confidence = ball_confidence
        self.tracker = tracker
        self.device = device
        self.camera_cut_threshold = camera_cut_threshold

    def process(self, video_path: str | Path, output_video: str | Path, output_csv: str | Path) -> dict:
        video_path = Path(video_path)
        output_video = Path(output_video)
        output_csv = Path(output_csv)
        if not video_path.is_file():
            raise FileNotFoundError(f"Input video not found: {video_path}")

        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            raise ValueError(f"Could not open input video: {video_path}")

        fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        capture.release()
        if width <= 0 or height <= 0:
            raise ValueError("Input video has invalid dimensions")

        output_video.parent.mkdir(parents=True, exist_ok=True)
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(
            str(output_video),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
        )
        if not writer.isOpened():
            raise RuntimeError(f"Could not create output video: {output_video}")

        model = YOLO(self.model_path)
        model_device = None if self.device == "auto" else self.device
        stats = defaultdict(lambda: {
            "team_votes": Counter(), "frames": 0, "distance_px": 0.0,
            "speed_sum": 0.0, "speed_samples": 0, "max_speed": 0.0,
            "directions": Counter(),
        })
        previous_positions = {}
        previous_gray = None
        previous_frame = None
        ball_position = None
        frame_number = 0
        start = perf_counter()

        try:
            results = model.track(
                source=str(video_path),
                tracker=self.tracker,
                persist=True,
                stream=True,
                verbose=False,
                device=model_device,
                conf=min(self.person_confidence, self.ball_confidence),
            )
            for result in results:
                frame_number += 1
                frame = result.orig_img.copy()
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                camera_matrix, _, _, _, _, camera_reliable = estimate_camera_motion(previous_gray, gray)
                camera_cut = False
                if previous_frame is not None:
                    camera_cut = histogram_distance(previous_frame, frame) > self.camera_cut_threshold
                if camera_cut:
                    previous_positions.clear()
                previous_gray = gray
                previous_frame = frame.copy()

                ball_candidates = []
                if result.boxes is not None:
                    boxes = result.boxes.xyxy.cpu().numpy()
                    classes = result.boxes.cls.int().cpu().tolist()
                    confidences = result.boxes.conf.cpu().numpy()
                    ids = result.boxes.id.int().cpu().tolist() if result.boxes.id is not None else [-1] * len(boxes)

                    for box, class_id, confidence, track_id in zip(boxes, classes, confidences, ids):
                        x1, y1, x2, y2 = map(int, box)
                        x1, y1 = max(0, x1), max(0, y1)
                        x2, y2 = min(width - 1, x2), min(height - 1, y2)
                        if class_id == 0 and confidence >= self.person_confidence and track_id >= 0:
                            team = classify_player(frame, x1, y1, x2, y2)
                            foot = ((x1 + x2) / 2.0, float(y2))
                            row = stats[track_id]
                            row["team_votes"][team] += 1
                            row["frames"] += 1
                            previous = previous_positions.get(track_id)
                            if previous is not None and not camera_cut and camera_reliable:
                                inverse = cv2.invertAffineTransform(camera_matrix)
                                corrected = inverse @ np.array([foot[0], foot[1], 1.0], dtype=np.float32)
                                dx, dy = float(corrected[0] - previous[0]), float(corrected[1] - previous[1])
                                distance = float(np.hypot(dx, dy))
                                speed = distance * fps
                                if speed <= 2500:
                                    row["distance_px"] += distance
                                    row["speed_sum"] += speed
                                    row["speed_samples"] += 1
                                    row["max_speed"] = max(row["max_speed"], speed)
                                    row["directions"][get_direction(dx, dy)] += 1
                            previous_positions[track_id] = foot
                            color = (0, 220, 255) if team == "UNKNOWN" else (80, 180, 255)
                            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                            cv2.putText(frame, f"ID {track_id} | {team}", (x1, max(20, y1 - 8)),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2, cv2.LINE_AA)
                        elif class_id == 32 and confidence >= self.ball_confidence:
                            ball_candidates.append(((x1 + x2) // 2, (y1 + y2) // 2, float(confidence)))

                selected_ball = select_best_ball(ball_candidates, ball_position)
                if selected_ball is not None:
                    ball_position = (float(selected_ball[0]), float(selected_ball[1]))
                if ball_position is not None:
                    cv2.circle(frame, tuple(map(int, ball_position)), 7, (0, 220, 255), -1, cv2.LINE_AA)
                cv2.putText(frame, f"Football Analytics | Frame {frame_number}", (18, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
                writer.write(frame)
        finally:
            writer.release()

        rows = []
        for track_id, item in stats.items():
            if item["frames"] < 2:
                continue
            rows.append({
                "Track_ID": track_id,
                "Team": item["team_votes"].most_common(1)[0][0],
                "Frames_Tracked": item["frames"],
                "Distance_px": round(item["distance_px"], 1),
                "Average_Relative_Speed_px_s": round(item["speed_sum"] / item["speed_samples"], 1) if item["speed_samples"] else 0.0,
                "Max_Relative_Speed_px_s": round(item["max_speed"], 1),
                "Dominant_Direction": item["directions"].most_common(1)[0][0] if item["directions"] else "UNKNOWN",
            })
        rows.sort(key=lambda row: row["Distance_px"], reverse=True)
        with output_csv.open("w", newline="", encoding="utf-8") as file:
            fields = ["Track_ID", "Team", "Frames_Tracked", "Distance_px",
                      "Average_Relative_Speed_px_s", "Max_Relative_Speed_px_s", "Dominant_Direction"]
            writer_csv = csv.DictWriter(file, fieldnames=fields)
            writer_csv.writeheader()
            writer_csv.writerows(rows)

        return {
            "frames_processed": frame_number,
            "fps": fps,
            "duration_seconds": round(frame_number / fps, 2),
            "tracked_players": len(rows),
            "elapsed_seconds": round(perf_counter() - start, 2),
            "output_video": str(output_video),
            "output_csv": str(output_csv),
        }
