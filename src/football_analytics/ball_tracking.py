"""Ball candidate selection helper."""

import math


def select_best_ball(candidates, previous_position):
    """Select a plausible ball detection using confidence and position continuity."""
    if not candidates:
        return None
    if previous_position is None:
        return max(candidates, key=lambda candidate: candidate[2])

    best = None
    best_score = float("-inf")
    for x, y, confidence in candidates:
        distance = math.dist(previous_position, (x, y))
        score = confidence * 100 - distance * 0.08
        if score > best_score:
            best_score = score
            best = (x, y, confidence)
    return best
