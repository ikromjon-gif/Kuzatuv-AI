"""Direction classification for camera-compensated image-plane movement."""

import math

def get_direction(

    dx,
    dy,

    threshold=2.0

):

    if (

        abs(dx) < threshold
        and
        abs(dy) < threshold

    ):

        return "STATIONARY"


    angle = math.degrees(

        math.atan2(
            -dy,
            dx
        )
    )


    if angle < 0:

        angle += 360


    if (
        angle >= 337.5
        or
        angle < 22.5
    ):

        return "RIGHT"


    if angle < 67.5:

        return "UP-RIGHT"


    if angle < 112.5:

        return "UP"


    if angle < 157.5:

        return "UP-LEFT"


    if angle < 202.5:

        return "LEFT"


    if angle < 247.5:

        return "DOWN-LEFT"


    if angle < 292.5:

        return "DOWN"


    return "DOWN-RIGHT"


# ============================================================