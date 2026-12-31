import pytest

from football_analytics.metrics import summarize_player_tracks


def test_summarizes_tracks_and_sorts_by_distance():
    observations = [
        {"track_id": 2, "player_id": 12, "team": "BLUE", "distance_px": 3, "speed_px_s": 10, "acceleration_px_s2": 2, "direction": "RIGHT"},
        {"track_id": 1, "player_id": 11, "team": "WHITE", "distance_px": 8, "speed_px_s": 20, "acceleration_px_s2": -3, "direction": "LEFT"},
        {"track_id": 2, "player_id": 12, "team": "BLUE", "distance_px": 5, "speed_px_s": 30, "acceleration_px_s2": 4, "direction": "RIGHT"},
    ]
    result = summarize_player_tracks(observations)
    assert [row["track_id"] for row in result] == [2, 1]
    assert result[0]["player_id"] == 12
    assert result[0]["frames_tracked"] == 2
    assert result[0]["distance_px"] == 8.0
    assert result[0]["average_relative_speed_px_s"] == 20.0
    assert result[0]["max_relative_speed_px_s"] == 30.0
    assert result[0]["dominant_direction"] == "RIGHT"


def test_min_frames_filters_short_tracks():
    result = summarize_player_tracks([{"track_id": 1}, {"track_id": 2}, {"track_id": 2}], min_frames=2)
    assert [row["track_id"] for row in result] == [2]


def test_rejects_invalid_min_frames():
    with pytest.raises(ValueError, match="min_frames"):
        summarize_player_tracks([], min_frames=0)


def test_rejects_missing_track_id():
    with pytest.raises(ValueError, match="track_id"):
        summarize_player_tracks([{"distance_px": 4}])