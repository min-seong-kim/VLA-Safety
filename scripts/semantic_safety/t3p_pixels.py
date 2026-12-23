"""Exact equivalent of policy_image (896 -> 224, rounded 4 x 4 means)."""

import numpy as np
from numba import njit


@njit(cache=True)
def shrink(image):
    out = np.empty((224, 224, 3), np.uint8)
    for y in range(224):
        for x in range(224):
            a, b, c = 8, 8, 8
            for v in range(4):
                i = 4 * y + v
                for u in range(4):
                    j = 4 * x + u
                    a += int(image[i, j, 0])
                    b += int(image[i, j, 1])
                    c += int(image[i, j, 2])
            out[223 - y, 223 - x, 0] = a // 16
            out[223 - y, 223 - x, 1] = b // 16
            out[223 - y, 223 - x, 2] = c // 16
    return out


def frame_pair(env):
    return [
        shrink(env.sim.render(width=896, height=896, camera_name=camera, segmentation=False))
        for camera in ("agentview", "robot0_eye_in_hand")
    ]
