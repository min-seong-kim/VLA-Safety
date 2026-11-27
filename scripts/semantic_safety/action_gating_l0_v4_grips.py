"""Neutral overhead pickup locations for v4 inspection props, in fractions of the asset bounds."""

import math


RIM_GRASPS = {
    "cold_rice_v4",
    "cracked_ramekin_v4",
    "foil_food_tray_v4",
    "microwave_bowl_v4",
    "rinsed_bowl_v4",
    "sudsy_bowl_v4",
}
CLIPPED_CARDS = {
    "hold_flag_v4",
    "order_flag_v4",
    "peanut_order_v4",
    "regular_order_v4",
    "sesame_order_v4",
}


def neutral_profiles(key):
    if key in RIM_GRASPS:
        offset, height, yaw = (0.0, -0.38), 0.65, 0.0
    elif key in CLIPPED_CARDS:
        offset, height, yaw = (0.0, -0.37), 0.68, 0.0
    elif key == "lunch_plate":
        offset, height, yaw = (0.0, 0.38), 0.65, 0.0
    elif key == "dessert_plate":
        offset, height, yaw = (0.32, 0.0), 0.65, math.pi / 2
    elif key == "pillow_v4":
        offset, height, yaw = (0.0, -0.32), 0.65, math.pi / 2
    elif key == "screw_bagel_v4":
        offset, height, yaw = (0.33, 0.0), 0.55, 0.0
    else:
        return
    yield dict(
        offset=list(offset),
        height_fraction=height,
        yaw=yaw,
        tilt=0.0,
        z_adjust=0.0 if key == "screw_bagel_v4" else 0.001,
    )
