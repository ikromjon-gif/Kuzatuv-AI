import numpy as np

from football_analytics.ball_tracking import select_best_ball
from football_analytics.camera_motion import estimate_camera_motion, get_camera_compensated_motion
from football_analytics.direction import get_direction
from football_analytics.team_classification import classify_player, get_jersey_region


def test_direction_bins_and_stationary_threshold():
    assert get_direction(10, 0) == "RIGHT"
    assert get_direction(0, -10) == "UP"
    assert get_direction(0, 0) == "STATIONARY"


def test_ball_selection_prefers_confidence_without_history():
    assert select_best_ball([(10, 10, 0.4), (50, 50, 0.9)], None) == (50, 50, 0.9)


def test_ball_selection_uses_position_continuity():
    candidates = [(12, 10, 0.4), (100, 100, 0.99)]
    assert select_best_ball(candidates, (10, 10)) == (12, 10, 0.4)


def test_ball_selection_empty_candidates():
    assert select_best_ball([], None) is None


def test_camera_motion_initial_state():
    matrix, status, scale, dx, dy, reliable = estimate_camera_motion(None, np.zeros((32, 32), dtype=np.uint8))
    assert matrix.shape == (2, 3)
    assert status == "INITIALIZING"
    assert scale == 1.0
    assert (dx, dy) == (0.0, 0.0)
    assert reliable is False


def test_camera_compensation_identity_transform():
    delta = get_camera_compensated_motion((10, 20), (13, 24), np.eye(2, 3, dtype=np.float32))
    assert delta == (3.0, 4.0)


def test_jersey_region_and_unknown_classification():
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    assert get_jersey_region(frame, 0, 0, 5, 5) is None
    assert classify_player(frame, 10, 10, 50, 90) == "UNKNOWN"
