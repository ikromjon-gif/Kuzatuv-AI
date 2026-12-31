"""Command-line interface for offline football video analytics."""

from __future__ import annotations

import argparse
import json

from .pipeline import FootballAnalyticsPipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Analyze recorded football footage with YOLO + ByteTrack.")
    parser.add_argument("video", help="Input video path")
    parser.add_argument("--model", default="yolo11x.pt", help="Ultralytics model weights (default: yolo11x.pt)")
    parser.add_argument("--output-video", default="outputs/football_analytics.mp4")
    parser.add_argument("--output-csv", default="outputs/player_statistics.csv")
    parser.add_argument("--person-conf", type=float, default=0.25)
    parser.add_argument("--ball-conf", type=float, default=0.10)
    parser.add_argument("--tracker", default="bytetrack.yaml")
    parser.add_argument("--device", default="auto", help="auto, cpu, or a CUDA device index such as 0")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    device: str | int = int(args.device) if args.device.isdigit() else args.device
    pipeline = FootballAnalyticsPipeline(
        model_path=args.model,
        person_confidence=args.person_conf,
        ball_confidence=args.ball_conf,
        tracker=args.tracker,
        device=device,
    )
    print(json.dumps(pipeline.process(args.video, args.output_video, args.output_csv), indent=2))


if __name__ == "__main__":
    main()
