"""Optical-flow camera motion estimation helpers."""

import cv2
import math
import numpy as np

CAMERA_MIN_FEATURES = 30
CAMERA_MIN_INLIERS = 12
CAMERA_MAX_TRANSLATION = 250.0
CAMERA_MIN_SCALE = 0.75
CAMERA_MAX_SCALE = 1.35
CAMERA_CUT_HIST_THRESHOLD = 0.55

def histogram_distance(

    frame_a,
    frame_b

):

    hsv_a = cv2.cvtColor(
        frame_a,
        cv2.COLOR_BGR2HSV
    )

    hsv_b = cv2.cvtColor(
        frame_b,
        cv2.COLOR_BGR2HSV
    )


    hist_a = cv2.calcHist(

        [hsv_a],

        [0, 1],

        None,

        [32, 32],

        [0, 180, 0, 256]
    )


    hist_b = cv2.calcHist(

        [hsv_b],

        [0, 1],

        None,

        [32, 32],

        [0, 180, 0, 256]
    )


    cv2.normalize(
        hist_a,
        hist_a
    )

    cv2.normalize(
        hist_b,
        hist_b
    )


    correlation = cv2.compareHist(

        hist_a,

        hist_b,

        cv2.HISTCMP_CORREL
    )


    return (
        1.0 -
        correlation
    )


# ============================================================
# 19. CAMERA MOTION
# ============================================================

def estimate_camera_motion(

    previous_gray,
    current_gray

):

    # --------------------------------------------------------
    # First frame
    # --------------------------------------------------------

    if previous_gray is None:

        return (

            np.eye(
                2,
                3,
                dtype=np.float32
            ),

            "INITIALIZING",

            1.0,

            0.0,

            0.0,

            False
        )


    # --------------------------------------------------------
    # Features
    # --------------------------------------------------------

    points_prev = cv2.goodFeaturesToTrack(

        previous_gray,

        maxCorners=500,

        qualityLevel=0.01,

        minDistance=10,

        blockSize=7
    )


    if (

        points_prev is None
        or
        len(points_prev)
        < CAMERA_MIN_FEATURES

    ):

        return (

            np.eye(
                2,
                3,
                dtype=np.float32
            ),

            "LOW_FEATURES",

            1.0,

            0.0,

            0.0,

            False
        )


    # --------------------------------------------------------
    # Optical flow
    # --------------------------------------------------------

    points_curr, status, error = (

        cv2.calcOpticalFlowPyrLK(

            previous_gray,

            current_gray,

            points_prev,

            None,

            winSize=(
                21,
                21
            ),

            maxLevel=3,

            criteria=(

                cv2.TERM_CRITERIA_EPS
                |
                cv2.TERM_CRITERIA_COUNT,

                30,

                0.01
            )
        )
    )


    if points_curr is None:

        return (

            np.eye(
                2,
                3,
                dtype=np.float32
            ),

            "NO_FLOW",

            1.0,

            0.0,

            0.0,

            False
        )


    good_prev = points_prev[
        status.flatten() == 1
    ]


    good_curr = points_curr[
        status.flatten() == 1
    ]


    if len(good_prev) < CAMERA_MIN_FEATURES:

        return (

            np.eye(
                2,
                3,
                dtype=np.float32
            ),

            "LOW_INLIERS",

            1.0,

            0.0,

            0.0,

            False
        )


    # --------------------------------------------------------
    # Affine camera transform
    # --------------------------------------------------------

    matrix, inliers = (

        cv2.estimateAffinePartial2D(

            good_prev,

            good_curr,

            method=cv2.RANSAC,

            ransacReprojThreshold=3.0
        )
    )


    if matrix is None:

        return (

            np.eye(
                2,
                3,
                dtype=np.float32
            ),

            "FAILED",

            1.0,

            0.0,

            0.0,

            False
        )


    if inliers is None:

        inlier_count = 0

    else:

        inlier_count = int(
            inliers.sum()
        )


    if inlier_count < CAMERA_MIN_INLIERS:

        return (

            matrix.astype(
                np.float32
            ),

            "UNRELIABLE",

            1.0,

            float(
                matrix[0, 2]
            ),

            float(
                matrix[1, 2]
            ),

            False
        )


    a = float(
        matrix[0, 0]
    )

    b = float(
        matrix[0, 1]
    )


    scale = math.sqrt(

        a * a +
        b * b
    )


    dx = float(
        matrix[0, 2]
    )

    dy = float(
        matrix[1, 2]
    )


    reliable = True


    if (

        abs(dx)
        >
        CAMERA_MAX_TRANSLATION

        or

        abs(dy)
        >
        CAMERA_MAX_TRANSLATION

        or

        scale < CAMERA_MIN_SCALE

        or

        scale > CAMERA_MAX_SCALE

    ):

        status_text = (
            "LARGE_CAMERA_MOVE"
        )

        reliable = False

    else:

        status_text = (
            "CAMERA_MOVING"
        )


    return (

        matrix.astype(
            np.float32
        ),

        status_text,

        scale,

        dx,

        dy,

        reliable
    )


# ============================================================

def get_camera_compensated_motion(

    previous_point,
    current_point,
    camera_matrix

):

    if (

        previous_point is None
        or
        current_point is None

    ):

        return None


    try:

        inverse_matrix = (

            cv2.invertAffineTransform(

                camera_matrix
            )
        )

    except:

        return None


    current = np.array(

        [
            current_point[0],
            current_point[1],
            1.0
        ],

        dtype=np.float32
    )


    compensated = (

        inverse_matrix @
        current
    )


    compensated_x = float(
        compensated[0]
    )

    compensated_y = float(
        compensated[1]
    )


    dx = (

        compensated_x
        -
        previous_point[0]
    )


    dy = (

        compensated_y
        -
        previous_point[1]
    )


    return (
        dx,
        dy
    )


# ============================================================