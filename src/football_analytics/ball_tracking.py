"""Ball candidate selection helper."""

import numpy as np

def select_best_ball(

    candidates,

    previous_position

):

    if len(candidates) == 0:

        return None


    if previous_position is None:

        return max(

            candidates,

            key=lambda x:
            x[2]
        )


    best = None

    best_score = -999999


    for (

        x,
        y,
        conf

    ) in candidates:


        distance = math.dist(

            previous_position,

            (
                x,
                y
            )
        )


        score = (

            conf * 100
            -
            distance * 0.08
        )


        if score > best_score:

            best_score = score

            best = (
                x,
                y,
                conf
            )


    return best


# ============================================================