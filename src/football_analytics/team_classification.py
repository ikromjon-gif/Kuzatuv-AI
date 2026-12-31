"""HSV jersey-region sampling and heuristic team classification."""

import cv2
import numpy as np

def get_jersey_region(

    frame,
    x1,
    y1,
    x2,
    y2

):

    w = x2 - x1
    h = y2 - y1


    if w < 10 or h < 20:

        return None


    rx1 = x1 + int(
        w * 0.18
    )

    rx2 = x2 - int(
        w * 0.18
    )

    ry1 = y1 + int(
        h * 0.20
    )

    ry2 = y1 + int(
        h * 0.55
    )


    rx1 = max(
        0,
        rx1
    )

    ry1 = max(
        0,
        ry1
    )

    rx2 = min(
        frame.shape[1],
        rx2
    )

    ry2 = min(
        frame.shape[0],
        ry2
    )


    crop = frame[
        ry1:ry2,
        rx1:rx2
    ]


    if crop.size == 0:

        return None


    return crop


# ============================================================
# 15. TEAM CLASSIFICATION
# ============================================================

def classify_player(

    frame,
    x1,
    y1,
    x2,
    y2

):

    crop = get_jersey_region(

        frame,
        x1,
        y1,
        x2,
        y2
    )


    if crop is None:

        return "UNKNOWN"


    hsv = cv2.cvtColor(

        crop,

        cv2.COLOR_BGR2HSV
    )


    total = (

        crop.shape[0]
        *
        crop.shape[1]
    )


    if total == 0:

        return "UNKNOWN"


    # WHITE
    white_mask = cv2.inRange(

        hsv,

        np.array([
            0,
            0,
            160
        ]),

        np.array([
            180,
            75,
            255
        ])
    )


    # BLUE
    blue_mask = cv2.inRange(

        hsv,

        np.array([
            90,
            70,
            40
        ]),

        np.array([
            145,
            255,
            255
        ])
    )


    # GREEN
    green_mask = cv2.inRange(

        hsv,

        np.array([
            35,
            35,
            70
        ]),

        np.array([
            90,
            255,
            255
        ])
    )


    # RED
    red1 = cv2.inRange(

        hsv,

        np.array([
            0,
            70,
            60
        ]),

        np.array([
            12,
            255,
            255
        ])
    )


    red2 = cv2.inRange(

        hsv,

        np.array([
            165,
            70,
            60
        ]),

        np.array([
            180,
            255,
            255
        ])
    )


    red_mask = cv2.bitwise_or(
        red1,
        red2
    )


    scores = {

        "IRAN":
            cv2.countNonZero(
                white_mask
            ) / total,

        "UZBEKISTAN":
            cv2.countNonZero(
                blue_mask
            ) / total,

        "GOALKEEPER":
            cv2.countNonZero(
                green_mask
            ) / total,

        "REFEREE":
            cv2.countNonZero(
                red_mask
            ) / total
    }


    best_class = max(

        scores,

        key=scores.get
    )


    if scores[
        best_class
    ] < 0.12:

        return "UNKNOWN"


    return best_class


# ============================================================