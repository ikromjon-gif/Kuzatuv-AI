"""Pure helpers for aggregating per-player tracking observations."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from typing import Any


def summarize_player_tracks(
    observations: Iterable[Mapping[str, Any]],
    *,
    min_frames: int = 1,
) -> list[dict[str, Any]]:
    """Aggregate frame-level observations into stable per-track summaries.

    Each observation may contain track_id, player_id, team, speed_px_s,
    acceleration_px_s2, distance_px, and direction. Missing numeric values
    are treated as zero; missing direction/team values become UNKNOWN.
    Tracks with fewer than min_frames observations are omitted.
    """
    if min_frames < 1:
        raise ValueError("min_frames must be at least 1")

    grouped: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    for item in observations:
        if "track_id" not in item:
            raise ValueError("Every observation must include track_id")
        grouped[int(item["track_id"])].append(item)

    summaries: list[dict[str, Any]] = []
    for track_id, frames in sorted(grouped.items()):
        if len(frames) < min_frames:
            continue

        def number(frame: Mapping[str, Any], key: str) -> float:
            value = frame.get(key, 0.0)
            return float(value) if value is not None else 0.0

        speeds = [number(frame, "speed_px_s") for frame in frames]
        accelerations = [number(frame, "acceleration_px_s2") for frame in frames]
        directions = Counter(str(frame.get("direction") or "UNKNOWN") for frame in frames)
        teams = Counter(str(frame.get("team") or "UNKNOWN") for frame in frames)
        first = frames[0]
        summaries.append({
            "track_id": track_id,
            "player_id": first.get("player_id", track_id),
            "team": teams.most_common(1)[0][0],
            "frames_tracked": len(frames),
            "distance_px": round(sum(number(frame, "distance_px") for frame in frames), 1),
            "average_relative_speed_px_s": round(sum(speeds) / len(speeds), 1),
            "max_relative_speed_px_s": round(max(speeds, default=0.0), 1),
            "average_acceleration_px_s2": round(sum(accelerations) / len(accelerations), 2),
            "max_acceleration_px_s2": round(max(accelerations, key=abs, default=0.0), 2),
            "dominant_direction": directions.most_common(1)[0][0],
        })

    return sorted(summaries, key=lambda row: row["distance_px"], reverse=True)