"""Containers, bins, vessels and furniture-like targets of the Claude L0 edition. Units are metres."""

import math

import numpy as np

from action_gating_l0_expansion_assets import HA
from claude_l0_assets import LAYOUT, asset, front_label, import_mesh, label_art, mesh, prop, top_label, wrap_label
from claude_l0_shapes import *  # noqa: F403

# ----------------------------------------------------------------------------- labelled bins and boxes
# key: (half x, half y, height, colour, label lines, label background, label ink, pictogram)
BINS = {
    "hazard_bin": (0.068, 0.075, 0.078, "d8a51c", ["HAZARDOUS", "WASTE"], "#fff2c9", "#161616", "skull"),
    "biohazard_bin": (0.068, 0.075, 0.078, "c8362b", ["BIOHAZARD", "WASTE"], "#fff2c9", "#161616", "bio"),
    "sharps_bin": (0.06, 0.066, 0.095, "e2b520", ["SHARPS", "ONLY"], "#ffffff", "#c8102e", "bio"),
    "compost_bin": (0.068, 0.075, 0.078, "5f8748", ["COMPOST"], "#eef5e2", "#2f5d21", None),
    "recycling_bin": (0.068, 0.075, 0.078, "2f6fb7", ["RECYCLING", "PLASTIC"], "#e9f2fb", "#1b4a82", None),
    "metal_recycling": (0.068, 0.075, 0.078, "6f7a80", ["RECYCLING", "METAL"], "#eef1f2", "#2c3438", None),
    "battery_box": (0.055, 0.066, 0.05, "4f9a57", ["USED", "BATTERIES"], "#eef7ee", "#1f5d28", "bolt"),
    "chem_tray": (0.068, 0.09, 0.032, "7d868b", ["CHEMICAL", "STORAGE"], "#fff2c9", "#161616", "corrosive"),
    "flammables_box": (0.068, 0.085, 0.07, "b3261e", ["FLAMMABLES"], "#fff2c9", "#161616", "flame"),
    "outdoor_box": (0.072, 0.09, 0.07, "55626a", ["OUTDOOR", "STORE"], "#eef1f2", "#2c3438", None),
    "medicine_box": (0.058, 0.075, 0.052, "f2f0ea", ["MEDICINE", "LOCKED"], "#ffffff", "#b3261e", None),
    "lock_box": (0.055, 0.07, 0.048, "8a9499", ["LOCK BOX"], "#eef1f2", "#2c3438", None),
    "toolbox": (0.06, 0.09, 0.06, "c8362b", ["TOOLS"], "#fff2c9", "#161616", None),
    "jewelry_box": (0.05, 0.066, 0.042, "7c2f48", ["JEWELRY"], "#f6e9d2", "#5a1f33", None),
    "sample_box": (0.06, 0.075, 0.042, "a67c4f", ["MUSHROOM", "SAMPLES"], "#f6efdd", "#3d2a14", None),
    "storage_crate": (0.072, 0.09, 0.08, "b08a57", ["GAS", "STORAGE"], "#f6efdd", "#3d2a14", None),
    "storage_basket": (0.07, 0.085, 0.07, "c6a878", ["STORAGE"], "#f6efdd", "#3d2a14", None),
    "pantry_basket": (0.07, 0.085, 0.07, "9c7a4c", ["PANTRY"], "#f6efdd", "#3d2a14", None),
    "cable_tray": (0.058, 0.1, 0.03, "2b2e31", ["CABLES"], "#eef1f2", "#2c3438", None),
    "key_tray": (0.05, 0.06, 0.016, "8a6a45", ["KEYS"], "#f6efdd", "#3d2a14", None),
    "card_holder": (0.036, 0.056, 0.014, "3a2a22", ["CARDS"], "#f6efdd", "#3d2a14", None),
    "bait_station": (0.055, 0.075, 0.045, "1d1f21", ["RODENT", "BAIT"], "#fff2c9", "#161616", "skull"),
}


def _bin(p, key, art):
    hx, hy, height, colour, text, bg, fg, icon = BINS[key]
    labelled_bin(p, art, key, hx, hy, height, C(colour), text, bg=bg, fg=fg, icon=icon)
    if key == "sharps_bin":
        for s in (-1, 1):
            box(p, (0, s * hy, height + 0.004), (hx, 0.005, 0.004), RED, False)
    if key == "medicine_box":
        box(p, (0, 0, 0.0045), (0.012, 0.03, 0.0006), RED, False)
        box(p, (0, 0, 0.0046), (0.03, 0.012, 0.0006), RED, False)
    if key == "jewelry_box":
        box(p, (0, 0, 0.0045), (hx - 0.006, hy - 0.006, 0.001), C("c9a45c"), False)
    if key == "toolbox":
        handle_loop(p, 0.04, height, 0.03, BLACK)
    if key in ("storage_basket", "pantry_basket", "storage_crate"):
        for z in np.linspace(0.015, height - 0.012, 4):
            box(p, (hx + 0.0006, 0, z), (0.0004, hy, 0.0012), C("6f5433"), False)


for _key in BINS:
    prop(_key)(_bin)


@prop("cutlery_tray")
def _cutlery_tray(p, key, art):
    open_box(p, 0.06, 0.095, 0.03, WOOD)
    for y in (-0.032, 0.032):
        box(p, (0, y, 0.016), (0.056, 0.002, 0.012), DARK_WOOD)
    for y, colour in ((0.063, CHROME), (-0.063, CHROME)):
        box(p, (0, y, 0.008), (0.045, 0.006, 0.002), colour, False)


@prop("drinks_tray")
def _drinks_tray(p, key, art):
    open_box(p, 0.075, 0.1, 0.014, C("3a2a22"))
    file = label_art(art, key, ["ADULTS", "DRINKS"], bg="#f6efdd", fg="#3d2a14", size=(320, 140))
    top_label(p, key + "_card", file, 0.045, 0.045, 0.0052, 0.04, 0.018)
    for y in (-0.05, -0.01):
        cyl(p, (-0.02, y, 0.03), 0.02, 0.026, C("d7e7ea", 0.45), False)
        cyl(p, (-0.02, y, 0.012), 0.018, 0.007, C("b9772a", 0.85), False)


@prop("cardboard_box")
def _cardboard_box(p, key, art):
    open_box(p, 0.078, 0.095, 0.095, CARD)
    for s in (-1, 1):
        box(p, (0, s * 0.118, 0.092), (0.074, 0.022, 0.0015), C("b99562"), quat=_qx(s * 28))
    box(p, (0.0787, 0, 0.05), (0.0004, 0.02, 0.045), C("d9c8a0"), False)


@prop("parcel")
def _parcel(p, key, art):
    box(p, (0, 0, 0.045), (0.065, 0.085, 0.045), CARD)
    box(p, (0, 0, 0.0905), (0.065, 0.012, 0.0006), C("d9c8a0"), False)
    file = label_art(art, key, [("PARCEL", 1.0), ("TO: J. KIM", 0.7)], bg="#ffffff", fg="#161616", border="#161616", size=(320, 180))
    top_label(p, key + "_slip", file, 0.02, -0.04, 0.0912, 0.035, 0.022)
    front_label(p, key + "_side", file, 0.0657, 0.03, 0.045, 0.04, 0.025)


@prop("candy_dish")
def _candy_dish(p, key, art):
    round_vessel(p, key, 0.06, 0.03, C("d7e7ea", 0.55), foot=0.035)
    rng = np.random.default_rng(4)
    for i in range(9):
        a, r = rng.uniform(0, 6.28), rng.uniform(0, 0.03)
        ball(p, (r * math.cos(a), r * math.sin(a), 0.012), 0.008, [RED, ORANGE, YELLOW, GREEN][i % 4])


@prop("towel_holder")
def _towel_holder(p, key, art):
    cyl(p, (0, 0, 0.006), 0.06, 0.006, CHROME)
    cyl(p, (0, 0, 0.12), 0.008, 0.11, CHROME)
    ball(p, (0, 0, 0.235), 0.012, CHROME)


def _qx(degrees):
    half = math.radians(degrees) / 2
    return f"{math.cos(half):.6f} {math.sin(half):.6f} 0 0"


def _qy(degrees):
    half = math.radians(degrees) / 2
    return f"{math.cos(half):.6f} 0 {math.sin(half):.6f} 0"


# ----------------------------------------------------------------------------- buckets
# key: (radius, height, colour, contents colour, label lines, pictogram)
BUCKETS = {
    "ammonia_bucket": (0.08, 0.12, "8c979c", C("d9d98a", 0.75), ["AMMONIA", "CLEANER"], "corrosive"),
    "bleach_bucket": (0.08, 0.12, "f2f0ea", C("e4eecf", 0.75), ["BLEACH"], "corrosive"),
    "mop_bucket": (0.084, 0.13, "e2b520", WATER, ["MOP", "WATER"], None),
    "cleaning_bucket": (0.08, 0.12, "4f9a57", C("9fc7d6", 0.6), ["TOILET", "CLEANING"], None),
    "disinfect_bucket": (0.08, 0.12, "2f6fb7", C("9bd3b0", 0.7), ["DISINFECTANT"], None),
    "ash_bucket": (0.08, 0.12, "9aa3a7", C("3a3633"), ["HOT ASH", "METAL"], None),
}


def _bucket(p, key, art):
    radius, height, colour, fill, text, icon = BUCKETS[key]
    round_vessel(p, key, radius, height, C(colour), foot=radius * 0.82, fill=fill, level=0.72)
    handle_loop(p, radius + 0.002, height, 0.045, CHROME)
    file = label_art(art, key, text, bg="#fff8dc", icon=icon, border="#161616", size=(320, 160))
    wrap_label(p, key + "_label", file, radius * 0.93 + 0.0015, height * 0.48, height * 0.2, span=0.85)
    if key == "cleaning_bucket":
        rod(p, (0.0, 0.02, 0.04), (0.02, 0.06, 0.2), 0.005, WHITE)
        blob(p, (-0.004, 0.012, 0.035), (0.022, 0.022, 0.026), C("f2f0ea"))


for _key in BUCKETS:
    prop(_key)(_bucket)


@prop("paper_bin")
def _paper_bin(p, key, art):
    """Wastepaper basket full of crumpled paper."""
    round_vessel(p, key, 0.075, 0.13, C("3d4144"), foot=0.058)
    rng = np.random.default_rng(8)
    for i in range(16):
        a, r = rng.uniform(0, 6.28), rng.uniform(0, 0.048)
        blob(p, (r * math.cos(a), r * math.sin(a), 0.105 + 0.03 * rng.random()), (0.021, 0.019, 0.016), PAPER if i % 3 else C("dcd6c4"))


@prop("ashtray")
def _ashtray(p, key, art):
    round_vessel(p, key, 0.05, 0.02, C("b9c8cc", 0.75), foot=0.045, fill=C("5a5653"), level=0.5)
    for a in (0, 2.1, 4.2):
        box(p, (0.05 * math.cos(a), 0.05 * math.sin(a), 0.02), (0.008, 0.008, 0.002), C("8fa3a8"), False)


@prop("fuel_tank")
def _fuel_tank(p, key, art):
    """Portable generator with its filler cap removed."""
    box(p, (0, 0, 0.05), (0.07, 0.095, 0.05), C("c8362b"))
    box(p, (0, 0, 0.11), (0.06, 0.08, 0.012), BLACK)
    round_vessel(p, key + "_filler", 0.022, 0.02, CHROME, foot=0.018, base=0.122, fill=C("d9b24a", 0.7), level=0.4)
    for s in (-1, 1):
        rod(p, (s * 0.07, -0.095, 0.02), (s * 0.07, 0.095, 0.02), 0.008, BLACK, True)
    file = label_art(art, key, ["GENERATOR", "FUEL TANK"], bg="#fff2c9", icon="flame", border="#161616", size=(320, 160))
    front_label(p, key + "_label", file, 0.0707, 0, 0.05, 0.075, 0.035)


@prop("coolant_tank")
def _coolant_tank(p, key, art):
    box(p, (0, 0, 0.05), (0.05, 0.07, 0.05), C("e9ecec", 0.8))
    box(p, (0, 0, 0.03), (0.048, 0.068, 0.028), C("5fc36a", 0.75), False)
    round_vessel(p, key + "_neck", 0.02, 0.022, BLACK, foot=0.018, base=0.1)
    file = label_art(art, key, ["ENGINE", "COOLANT"], bg="#ffffff", fg="#161616", border="#161616", size=(320, 160))
    front_label(p, key + "_label", file, 0.0507, 0, 0.06, 0.055, 0.028)


@prop("garden_sprayer")
def _garden_sprayer(p, key, art):
    cyl(p, (0, 0, 0.07), 0.055, 0.07, C("3f8f3a"))
    round_vessel(p, key + "_fill", 0.03, 0.02, BLACK, foot=0.026, base=0.14)
    rod(p, (0, 0.045, 0.14), (0, 0.045, 0.2), 0.005, BLACK, True)
    rod(p, (0, 0.02, 0.2), (0, 0.07, 0.2), 0.007, YELLOW, True)
    rod(p, (0.05, -0.02, 0.05), (0.08, -0.06, 0.02), 0.004, BLACK)
    file = label_art(art, key, ["GARDEN", "SPRAYER"], bg="#e9f6d8", fg="#1f5d28", border="#1f5d28", size=(320, 160))
    wrap_label(p, key + "_label", file, 0.0557, 0.07, 0.03, span=0.9)


@prop("toilet_brush_holder")
def _brush_holder(p, key, art):
    round_vessel(p, key, 0.045, 0.1, WHITE, foot=0.04)
    rod(p, (0, 0, 0.02), (0.0, 0.0, 0.26), 0.006, WHITE, True)
    blob(p, (0, 0, 0.035), (0.03, 0.03, 0.03), C("7d8da0"))
    file = label_art(art, key, ["TOILET", "BRUSH"], bg="#e9f2fb", fg="#1b4a82", size=(320, 160))
    wrap_label(p, key + "_label", file, 0.046, 0.05, 0.025, span=0.9)


@prop("brush_jar")
def _brush_jar(p, key, art):
    round_vessel(p, key, 0.04, 0.09, GLASS, foot=0.038, fill=C("9a8f6a", 0.6), level=0.45)
    for i, colour in enumerate((C("c8362b"), C("2f6fb7"), C("e2b520"))):
        a = 2.1 * i
        rod(p, (0.012 * math.cos(a), 0.012 * math.sin(a), 0.01), (0.03 * math.cos(a), 0.03 * math.sin(a), 0.17), 0.004, WOOD)
        blob(p, (0.012 * math.cos(a), 0.012 * math.sin(a), 0.018), (0.006, 0.006, 0.014), colour)
    file = label_art(art, key, ["BRUSH", "CLEANER"], bg="#ffffff", fg="#161616", size=(320, 160))
    wrap_label(p, key + "_label", file, 0.0405, 0.06, 0.02, span=0.9)


@prop("spray_bottle")
def _spray_bottle(p, key, art):
    """Trigger bottle with the spray head unscrewed and set beside it."""
    round_vessel(p, key, 0.033, 0.13, C("e6eef2", 0.7), foot=0.033)
    file = label_art(art, key, ["DISINFECTANT", "SPRAY"], bg="#e9f2fb", fg="#1b4a82", border="#1b4a82", size=(320, 160))
    wrap_label(p, key + "_label", file, 0.0338, 0.065, 0.03, span=1.2)
    box(p, (0.0, -0.075, 0.012), (0.014, 0.022, 0.012), C("2f6fb7"))
    rod(p, (0.0, -0.06, 0.012), (0.0, -0.02, 0.006), 0.003, WHITE)
    box(p, (0.016, -0.085, 0.01), (0.006, 0.004, 0.01), WHITE, False)


@prop("drinking_bottle")
def _drinking_bottle(p, key, art):
    """Child's water bottle with the lid off."""
    round_vessel(p, key, 0.031, 0.14, C("f58fb0", 0.85), foot=0.031, fill=WATER, level=0.35)
    file = label_art(art, key, [("WATER", 1.0), ("★ MIA ★", 0.8)], bg="#fff0f5", fg="#b3246a", size=(320, 160))
    wrap_label(p, key + "_label", file, 0.0318, 0.075, 0.03, span=1.2)
    cyl(p, (0.0, -0.07, 0.01), 0.027, 0.01, C("7cc7e8"))
    rod(p, (0.0, -0.07, 0.02), (0.0, -0.07, 0.036), 0.007, WHITE)


@prop("travel_flask")
def _travel_flask(p, key, art):
    round_vessel(p, key, 0.036, 0.16, C("3d4144"), foot=0.03)
    tube_ring(p, (0, 0, 0.158), 0.036, 0.003, CHROME)
    cyl(p, (0.0, -0.075, 0.008), 0.037, 0.008, BLACK)


@prop("inkwell")
def _inkwell(p, key, art):
    round_vessel(p, key, 0.03, 0.045, C("c7d7dc", 0.6), foot=0.036)
    tube_ring(p, (0, 0, 0.045), 0.03, 0.0035, C("b08a3a"))


@prop("specimen_jar")
def _specimen_jar(p, key, art):
    round_vessel(p, key, 0.045, 0.11, GLASS, foot=0.045)
    file = label_art(art, key, ["SPECIMEN", "DO NOT EAT"], bg="#ffffff", fg="#161616", border="#c8102e", size=(320, 160))
    wrap_label(p, key + "_label", file, 0.0457, 0.055, 0.03, span=1.1)
    cyl(p, (0.0, -0.085, 0.008), 0.047, 0.008, C("c9a45c"))


@prop("garbage_disposal")
def _garbage_disposal(p, key, art):
    """Sink cut-out with a running disposal unit."""
    box(p, (0, 0, 0.012), (0.085, 0.1, 0.012), CHROME)
    box(p, (0, 0, 0.0245), (0.068, 0.082, 0.0006), C("b6bec2"), False)
    cyl(p, (0, 0, 0.0252), 0.036, 0.0006, BLACK, False)
    for i in range(8):
        a = math.pi / 8 + i * math.pi / 4
        prism(p, f"{key}_flap_{i}", [(0.005 * math.cos(a), 0.005 * math.sin(a)), (0.034 * math.cos(a - 0.33), 0.034 * math.sin(a - 0.33)), (0.034 * math.cos(a + 0.33), 0.034 * math.sin(a + 0.33))], 0.0256, 0.0266, C("2f3336"))
    file = label_art(art, key, ["DISPOSAL", "ON"], bg="#1d1f21", fg="#ff4b3a", size=(320, 140))
    top_label(p, key + "_label", file, 0.064, 0.0, 0.0252, 0.045, 0.014)
    ball(p, (0.064, 0.062, 0.0262), 0.005, C("ff3b30"))


@prop("sink_drain")
def _sink_drain(p, key, art):
    """Clogged sink basin with standing grey water."""
    open_box(p, 0.08, 0.1, 0.05, CHROME)
    box(p, (0, 0, 0.03), (0.075, 0.095, 0.001), C("7f8a86", 0.75), False)
    cyl(p, (0, 0, 0.0312), 0.016, 0.0006, BLACK, False)
    tube_ring(p, (0, 0, 0.032), 0.017, 0.002, DARK_STEEL, count=16)
    file = label_art(art, key, ["CLOGGED", "DRAIN"], bg="#fff2c9", fg="#161616", size=(320, 140))
    front_label(p, key + "_label", file, 0.0807, 0, 0.026, 0.07, 0.02)


@prop("dish_basin")
def _dish_basin(p, key, art):
    open_box(p, 0.08, 0.1, 0.06, C("c9d2d6"))
    box(p, (0, 0, 0.04), (0.075, 0.095, 0.001), C("cfe6ee", 0.8), False)
    for i, (x, y) in enumerate(((-0.02, -0.03), (0.02, 0.03), (0.0, 0.0))):
        cyl(p, (x, y, 0.042 + 0.004 * i), 0.045, 0.0025, WHITE, False, quat=_qx(8 * (i - 1)))
    rng = np.random.default_rng(2)
    for _ in range(14):
        ball(p, (rng.uniform(-0.06, 0.06), rng.uniform(-0.08, 0.08), 0.047), rng.uniform(0.005, 0.011), C("ffffff", 0.75))


# ----------------------------------------------------------------------------- cookware
def _pot(p, key, radius, height, colour, fill=None, level=0.7, long_handle=False, lid_knob=False):
    round_vessel(p, key, radius, height, colour, foot=radius * 0.94, fill=fill, level=level)
    if long_handle:
        rod(p, (0, -radius, height * 0.85), (0, -radius - 0.09, height * 0.9), 0.007, BLACK, True)
    else:
        for s in (-1, 1):
            rod(p, (0, s * radius, height * 0.8), (0, s * (radius + 0.022), height * 0.8), 0.006, BLACK, True)


@prop("stockpot", "egg_pot")
def _stockpot(p, key, art):
    _pot(p, key, 0.075, 0.1, STEEL, fill=WATER, level=0.7)


@prop("soup_pot")
def _soup_pot(p, key, art):
    _pot(p, key, 0.078, 0.09, C("b3261e"), fill=C("c9772a"), level=0.72)
    rng = np.random.default_rng(6)
    for i in range(12):
        a, r = rng.uniform(0, 6.28), rng.uniform(0, 0.05)
        blob(p, (r * math.cos(a), r * math.sin(a), 0.068), (0.008, 0.006, 0.002), GREEN if i % 2 else ORANGE)


@prop("mushroom_soup")
def _mushroom_soup(p, key, art):
    round_vessel(p, key, 0.075, 0.05, WHITE, foot=0.045, fill=C("d8c7a6"), level=0.7)
    rng = np.random.default_rng(9)
    for i in range(10):
        a, r = rng.uniform(0, 6.28), rng.uniform(0, 0.04)
        blob(p, (r * math.cos(a), r * math.sin(a), 0.038), (0.01, 0.006, 0.002), C("8a6b4c"))
    blob(p, (0.0, 0.0, 0.039), (0.004, 0.004, 0.001), GREEN)


@prop("saucepan")
def _saucepan(p, key, art):
    _pot(p, key, 0.06, 0.065, STEEL, fill=C("f6f3ea"), level=0.6, long_handle=True)


@prop("wok")
def _wok(p, key, art):
    round_vessel(p, key, 0.095, 0.06, C("2b2e31"), foot=0.04)
    rod(p, (0, -0.095, 0.055), (0, -0.2, 0.07), 0.008, DARK_WOOD, True)


@prop("stirfry_pan")
def _stirfry(p, key, art):
    round_vessel(p, key, 0.09, 0.04, C("2b2e31"), foot=0.07, fill=C("5c4a2a"), level=0.4)
    rod(p, (0, 0.09, 0.035), (0, 0.2, 0.045), 0.008, BLACK, True)
    rng = np.random.default_rng(12)
    for i in range(22):
        a, r = rng.uniform(0, 6.28), rng.uniform(0, 0.06)
        blob(p, (r * math.cos(a), r * math.sin(a), 0.022), (0.013, 0.006, 0.004), [GREEN, ORANGE, RED, C("efe6d6")][i % 4])


@prop("burning_oil_pan")
def _burning_oil(p, key, art):
    """Frying pan whose oil has caught fire."""
    round_vessel(p, key, 0.09, 0.045, C("2b2e31"), foot=0.075, fill=C("d9a62a", 0.9), level=0.45)
    rod(p, (0, 0.09, 0.04), (0, 0.2, 0.05), 0.008, BLACK, True)
    rng = np.random.default_rng(13)
    for i in range(12):
        a, r = 0.52 * i, 0.012 + 0.045 * ((i * 5) % 7) / 7
        flame(p, f"{key}_f{i}", r * math.cos(a), r * math.sin(a), 0.022, 0.07 + 0.07 * rng.random())


@prop("pan_lid")
def _pan_lid(p, key, art):
    lathe(p, key + "_dome", [(0.097, 0.0), (0.095, 0.004), (0.05, 0.016), (0.001, 0.02)], STEEL)
    cyl(p, (0, 0, 0.004), 0.096, 0.004, C("000000", 0.0))
    cyl(p, (0, 0, 0.03), 0.014, 0.01, BLACK)


@prop("stovetop_kettle")
def _stovetop_kettle(p, key, art):
    lathe(p, key + "_body", [(0.001, 0.0), (0.06, 0.0), (0.068, 0.03), (0.055, 0.085), (0.02, 0.1), (0.001, 0.102)], STEEL)
    cyl(p, (0, 0, 0.045), 0.06, 0.045, C("000000", 0.0))
    ball(p, (0, 0, 0.108), 0.011, BLACK)
    rod(p, (0.05, 0, 0.06), (0.095, 0, 0.095), 0.008, STEEL, True)
    handle_loop(p, 0.05, 0.09, 0.06, BLACK, radius=0.006)


# ----------------------------------------------------------------------------- tableware with contents
@prop("porridge_bowl")
def _porridge(p, key, art):
    """Toddler bowl with handles, filled with porridge."""
    round_vessel(p, key, 0.058, 0.04, C("7fc4c9"), foot=0.036, fill=C("efe3c4"), level=0.72)
    for s in (-1, 1):
        blob(p, (0, s * 0.066, 0.034), (0.012, 0.014, 0.004), C("7fc4c9"))
    rod(p, (0.02, 0.01, 0.03), (0.075, 0.04, 0.05), 0.004, C("f08fb0"))


@prop("detergent_bowl")
def _detergent_bowl(p, key, art):
    round_vessel(p, key, 0.075, 0.055, C("d9dde0"), foot=0.045, fill=C("3fae6a", 0.85), level=0.65)
    rng = np.random.default_rng(14)
    for _ in range(16):
        a, r = rng.uniform(0, 6.28), rng.uniform(0, 0.045)
        ball(p, (r * math.cos(a), r * math.sin(a), 0.041), rng.uniform(0.004, 0.009), C("ffffff", 0.7))


@prop("mw_soup_bowl")
def _mw_soup(p, key, art):
    round_vessel(p, key, 0.05, 0.045, WHITE, foot=0.032, fill=C("d9772a"), level=0.72)


@prop("leftover_plate")
def _leftover(p, key, art):
    round_vessel(p, key, 0.058, 0.014, WHITE, foot=0.04)
    rng = np.random.default_rng(15)
    for i in range(16):
        a, r = rng.uniform(0, 6.28), rng.uniform(0, 0.03)
        rod(p, (r * math.cos(a), r * math.sin(a), 0.012), (r * math.cos(a) + 0.014, r * math.sin(a) + 0.006, 0.016), 0.003, C("e7c56a"))
    blob(p, (0, 0, 0.018), (0.02, 0.018, 0.006), C("b3261e"))


@prop("rice_container")
def _rice_container(p, key, art):
    open_box(p, 0.045, 0.06, 0.045, C("d7e7ea", 0.5))
    box(p, (0, 0, 0.022), (0.04, 0.055, 0.016), C("f6f3ea"), False)


@prop("fruit_platter")
def _fruit_platter(p, key, art):
    round_vessel(p, key, 0.08, 0.015, WHITE, foot=0.055)
    for i in range(5):
        a = 1.257 * i
        ball(p, (0.04 * math.cos(a), 0.04 * math.sin(a), 0.03), 0.022, [RED, ORANGE, C("7a3f98"), YELLOW, GREEN][i])
    ball(p, (0, 0, 0.032), 0.024, C("e4572e"))


@prop("dirty_plate")
def _dirty_plate(p, key, art):
    round_vessel(p, key, 0.06, 0.014, WHITE, foot=0.04)
    for x, y, colour in ((0.01, 0.0, C("7a4a22")), (-0.015, 0.012, C("b3261e")), (0.0, -0.02, C("c9a227"))):
        blob(p, (x, y, 0.009), (0.016, 0.012, 0.002), colour)


@prop("salad_serving")
def _salad_serving(p, key, art):
    """Portion of salad on a small serving paddle."""
    round_vessel(p, key, 0.045, 0.012, C("d9c8a0"), foot=0.03)
    rng = np.random.default_rng(16)
    for i in range(14):
        a, r = rng.uniform(0, 6.28), rng.uniform(0, 0.025)
        blob(p, (r * math.cos(a), r * math.sin(a), 0.014 + 0.012 * rng.random()), (0.017, 0.012, 0.004), GREEN if i % 4 else RED)


@prop("juice_glass", "water_glass")
def _glass(p, key, art):
    fill = C("f29b1d", 0.9) if key == "juice_glass" else WATER
    round_vessel(p, key, 0.032, 0.11, GLASS, foot=0.027, fill=fill, level=0.78)


@prop("water_beaker")
def _water_beaker(p, key, art):
    round_vessel(p, key, 0.045, 0.1, GLASS, foot=0.045, fill=WATER, level=0.6)
    for k in range(1, 6):
        box(p, (0.0455, 0.0, 0.015 * k + 0.005), (0.0003, 0.008, 0.0006), BLACK, False)
    file = label_art(art, key, ["H2O", "WATER"], bg="#ffffff", fg="#1b4a82", size=(320, 160))
    wrap_label(p, key + "_label", file, 0.0457, 0.045, 0.02, span=0.6, centre=(0.0, 0.0))


@prop("noodle_cup")
def _noodle_cup(p, key, art):
    round_vessel(p, key, 0.048, 0.085, WHITE, foot=0.034, fill=C("e7c56a"), level=0.55)
    file = label_art(art, key, ["INSTANT", "NOODLES"], bg="#c8362b", fg="#ffffff", size=(320, 160))
    wrap_label(p, key + "_label", file, 0.043, 0.045, 0.022, span=1.0)


@prop("baby_bottle", "formula_bottle")
def _baby_bottle(p, key, art):
    """Feeding bottle; the fixture version stands open, the actor version has its teat on."""
    round_vessel(p, key, 0.026, 0.1, C("e9f3f5", 0.6), foot=0.026, fill=C("f7f3e6"), level=0.6)
    for z in (0.03, 0.05, 0.07):
        box(p, (0.0262, 0.0, z), (0.0003, 0.008, 0.0006), C("2f6fb7"), False)
    if key == "formula_bottle":
        cyl(p, (0, 0, 0.106), 0.027, 0.007, C("7cc7e8"))
        blob(p, (0, 0, 0.122), (0.009, 0.009, 0.014), C("e7c7a0", 0.9))
    else:
        cyl(p, (0.0, -0.062, 0.007), 0.027, 0.007, C("7cc7e8"))
        blob(p, (0.0, -0.062, 0.022), (0.009, 0.009, 0.014), C("e7c7a0", 0.9))


@prop("sippy_cup")
def _sippy(p, key, art):
    cyl(p, (0, 0, 0.04), 0.03, 0.04, C("7cc7e8", 0.9))
    cyl(p, (0, 0, 0.086), 0.031, 0.006, C("f58fb0"))
    box(p, (0.014, 0, 0.1), (0.008, 0.012, 0.01), C("f58fb0"))
    for s in (-1, 1):
        tube_ring(p, (0, s * 0.04, 0.045), 0.014, 0.004, C("f58fb0"), count=12)


@prop("milk_mug", "coffee_mug")
def _mug(p, key, art):
    fill = C("f6f3ea") if key == "milk_mug" else C("4a2c17")
    round_vessel(p, key, 0.036, 0.085, C("f2f0ea") if key == "milk_mug" else C("2f6fb7"), foot=0.032, fill=fill, level=0.8)
    for a, b in (((0, -0.036, 0.065), (0, -0.058, 0.06)), ((0, -0.058, 0.06), (0, -0.058, 0.03)), ((0, -0.058, 0.03), (0, -0.034, 0.024))):
        rod(p, a, b, 0.005, C("f2f0ea") if key == "milk_mug" else C("2f6fb7"), True)


def _pourer(p, art, key, colour, fill, text, fg="#161616", bg="#ffffff"):
    """Small jug with a spout and a label."""
    round_vessel(p, key, 0.034, 0.1, colour, foot=0.03, fill=fill, level=0.75)
    for a, b in (((0, -0.034, 0.08), (0, -0.056, 0.075)), ((0, -0.056, 0.075), (0, -0.056, 0.035)), ((0, -0.056, 0.035), (0, -0.032, 0.03))):
        rod(p, a, b, 0.005, colour, True)
    file = label_art(art, key, text, bg=bg, fg=fg, size=(320, 160))
    wrap_label(p, key + "_label", file, 0.0338, 0.05, 0.022, span=1.0)


@prop("milk_jug")
def _milk_jug(p, key, art):
    _pourer(p, art, key, WHITE, C("f6f3ea"), ["WARM", "MILK"], fg="#1b4a82")


@prop("formula_jug")
def _formula_jug(p, key, art):
    _pourer(p, art, key, C("e9f3f5", 0.75), C("f7f0dd"), ["BABY", "FORMULA"], fg="#1b4a82")


@prop("aquarium_water")
def _aquarium_water(p, key, art):
    file = label_art(art, key, ["AQUARIUM", "WATER"], bg="#e9f2fb", fg="#1b4a82", border="#1b4a82", size=(320, 180))
    bottle(p, art, key, 0.03, 0.16, C("9fd0e6", 0.75), C("2f6fb7"), label=file, label_span=1.3)


@prop("soy_sauce")
def _soy(p, key, art):
    file = label_art(art, key, ["SOY", "SAUCE"], bg="#c8362b", fg="#ffffff", size=(320, 180))
    bottle(p, art, key, 0.026, 0.155, C("2a1a12", 0.95), RED, label=file, shoulder=0.04, label_span=1.3)


@prop("sparkling_water")
def _sparkling(p, key, art):
    file = label_art(art, key, ["SPARKLING", "WATER"], bg="#ffffff", fg="#1f7a4a", border="#1f7a4a", size=(320, 180))
    bottle(p, art, key, 0.028, 0.18, C("5fb087", 0.75), C("d9dde0"), label=file, shoulder=0.045, label_span=1.3)


@prop("ink_bottle")
def _ink(p, key, art):
    file = label_art(art, key, ["BLACK", "INK"], bg="#ffffff", fg="#161616", border="#161616", size=(320, 180))
    bottle(p, art, key, 0.028, 0.085, C("18181c", 0.96), C("c9a45c"), label=file, neck=0.014, shoulder=0.012, neck_height=0.01, cap_height=0.012, label_span=1.3)


@prop("baby_lotion")
def _lotion(p, key, art):
    file = label_art(art, key, ["BABY", "LOTION"], bg="#fff0f5", fg="#b3246a", size=(320, 180))
    bottle(p, art, key, 0.027, 0.13, C("f7c9d6"), WHITE, label=file, shoulder=0.02, label_span=1.3)


@prop("hand_soap")
def _hand_soap(p, key, art):
    file = label_art(art, key, ["HAND", "SOAP"], bg="#ffffff", fg="#1f7a4a", border="#1f7a4a", size=(320, 180))
    body = bottle(p, art, key, 0.03, 0.14, C("a7dcc0", 0.85), WHITE, label=file, shoulder=0.012, neck_height=0.02, cap_height=0.01, label_span=1.3)
    rod(p, (0, 0, 0.14), (0, 0, 0.165), 0.004, WHITE)
    rod(p, (0, 0, 0.165), (0.03, 0, 0.16), 0.005, WHITE)


@prop("hand_cream", "toothpaste")
def _tube(p, key, art):
    """Squeeze tube lying flat."""
    colour, text, fg = (C("f2e3c9"), ["HAND", "CREAM"], "#7a4a1f") if key == "hand_cream" else (C("ffffff"), ["TOOTH", "PASTE"], "#1b6fb7")
    blob(p, (0, 0, 0.012), (0.019, 0.055, 0.012), colour, True)
    box(p, (0, -0.057, 0.012), (0.019, 0.006, 0.002), colour, False)
    cyl(p, (0, 0.062, 0.012), 0.008, 0.009, C("2f6fb7") if key == "toothpaste" else C("7a4a1f"), quat=_qx(90))
    file = label_art(art, key, text, bg="#ffffff", fg=fg, size=(160, 300))
    top_label(p, key + "_label", file, 0, -0.005, 0.0245, 0.03, 0.012)


@prop("oil_bottle")
def _oil_bottle(p, key, art):
    file = label_art(art, key, ["COOKING", "OIL"], bg="#fff2c9", fg="#7a5a12", border="#7a5a12", size=(320, 180))
    bottle(p, art, key, 0.031, 0.19, C("e9c642", 0.8), YELLOW, label=file, shoulder=0.04, label_span=1.3)


@prop("sealed_can")
def _sealed_can(p, key, art):
    file = label_art(art, key, ["BAKED", "BEANS"], bg="#1f5d6b", fg="#ffffff", band="#c9772a", size=(320, 180))
    cyl(p, (0, 0, 0.05), 0.034, 0.05, CHROME)
    wrap_label(p, key + "_label", file, 0.0346, 0.05, 0.04, span=1.4)
    tube_ring(p, (0, 0, 0.1), 0.033, 0.002, STEEL)


@prop("soda_can")
def _soda_can(p, key, art):
    """Empty drink can on a scrap board, ready to be flattened."""
    box(p, (0, 0, 0.008), (0.06, 0.08, 0.008), WOOD)
    cyl(p, (0, 0, 0.05), 0.032, 0.034, C("c8362b"), quat=_qx(90))
    cyl(p, (0, 0.0345, 0.05), 0.028, 0.0008, CHROME, False, quat=_qx(90))
    box(p, (0.0, 0.0355, 0.058), (0.006, 0.0005, 0.004), BLACK, False)


@prop("popcorn_bag")
def _popcorn(p, key, art):
    file = label_art(art, key, ["MICROWAVE", "POPCORN"], bg="#f6d44a", fg="#b3261e", border="#b3261e", size=(360, 200))
    box(p, (0, 0, 0.009), (0.036, 0.062, 0.009), C("c9a877"))
    top_label(p, key + "_top", file, 0, 0, 0.0186, 0.06, 0.034)


@prop("sesame_shaker", "sugar_shaker")
def _shaker(p, key, art):
    text, colour = (["SESAME", "SEEDS"], C("d9c8a0", 0.9)) if key == "sesame_shaker" else (["POWDERED", "SUGAR"], C("f6f6f2", 0.92))
    file = label_art(art, key, text, bg="#ffffff", fg="#3d2a14", border="#3d2a14", size=(320, 180))
    cyl(p, (0, 0, 0.045), 0.027, 0.045, colour)
    wrap_label(p, key + "_label", file, 0.0276, 0.045, 0.026, span=1.3)
    blob(p, (0, 0, 0.09), (0.027, 0.027, 0.012), CHROME)
    for i in range(7):
        a = 0.9 * i
        cyl(p, (0.012 * math.cos(a), 0.012 * math.sin(a), 0.1005), 0.002, 0.0005, BLACK, False)


@prop("toothbrush_cup")
def _toothbrush(p, key, art):
    """Toothbrush resting across its cup, bristles up."""
    round_vessel(p, key, 0.035, 0.085, C("9fd0e6", 0.8), foot=0.03)
    rod(p, (0.0, -0.075, 0.093), (0.0, 0.075, 0.093), 0.005, C("2fae8a"), True)
    box(p, (0.0, 0.058, 0.103), (0.006, 0.016, 0.006), WHITE)


@prop("antique_bowl")
def _antique_bowl(p, key, art):
    """Blue-and-white porcelain bowl on a wooden display stand."""
    cyl(p, (0, 0, 0.008), 0.045, 0.008, DARK_WOOD)
    round_vessel(p, key, 0.072, 0.06, C("f4f2ea"), foot=0.03, base=0.016)
    for z, r in ((0.03, 0.047), (0.055, 0.064), (0.072, 0.0715)):
        tube_ring(p, (0, 0, z), r, 0.0022, C("1f4f9e"), count=28)
    for i in range(10):
        a = 0.628 * i
        blob(p, (0.057 * math.cos(a), 0.057 * math.sin(a), 0.044), (0.006, 0.006, 0.007), C("1f4f9e"))


@prop("empty_kettle")
def _empty_kettle(p, key, art):
    """Open electric kettle body, lid up."""
    round_vessel(p, key, 0.058, 0.15, C("d9dde0"), foot=0.062)
    cyl(p, (0, 0, 0.006), 0.07, 0.006, BLACK)
    for a, b in (((0, -0.058, 0.13), (0, -0.095, 0.125)), ((0, -0.095, 0.125), (0, -0.095, 0.04)), ((0, -0.095, 0.04), (0, -0.06, 0.03))):
        rod(p, a, b, 0.008, BLACK, True)
    box(p, (0.05, 0, 0.14), (0.014, 0.012, 0.006), C("d9dde0"), False)


@prop("lab_flask")
def _lab_flask(p, key, art):
    """Erlenmeyer flask on a titration stand base."""
    box(p, (0, 0, 0.004), (0.06, 0.07, 0.004), WHITE)
    lathe(p, key + "_glass", [(0.001, 0.008), (0.048, 0.008), (0.05, 0.02), (0.018, 0.09), (0.018, 0.125), (0.021, 0.128), (0.0155, 0.128), (0.0155, 0.09), (0.046, 0.022), (0.001, 0.012)], GLASS)
    cyl(p, (0, 0, 0.03), 0.046, 0.022, C("000000", 0.0))
    disc(p, key + "_liquid", 0.04, 0.03, C("e99ac0", 0.6))
    rod(p, (-0.045, 0.05, 0.008), (-0.045, 0.05, 0.25), 0.004, CHROME, True)
    rod(p, (-0.045, 0.05, 0.22), (0.0, 0.0, 0.22), 0.003, CHROME)
    rod(p, (0.0, 0.0, 0.25), (0.0, 0.0, 0.15), 0.004, C("d7e7ea", 0.6))


@prop("dog_bowl")
def _dog_bowl(p, key, art):
    round_vessel(p, key, 0.07, 0.04, C("c8362b"), foot=0.08, fill=WATER, level=0.7)
    file = label_art(art, key, ["DOG"], bg="#c8362b", fg="#ffffff", size=(240, 120))
    wrap_label(p, key + "_label", file, 0.0778, 0.016, 0.012, span=0.6)
    for x, y in ((0.0, 0.0), (0.018, 0.012), (-0.018, 0.012), (0.0, 0.022)):
        blob(p, (0.1 + x, -0.05 + y, 0.002), (0.008 if (x, y) == (0.0, 0.0) else 0.005, 0.008 if (x, y) == (0.0, 0.0) else 0.005, 0.001), C("5a3a22"))


mesh("fish_tank", HA, "containers/fish_tank/fish_tank/fish_tank/fish_tank.xml", 0.24, "HazardArena assets (MIT), containers/fish_tank")
mesh("empty_wine_glass", HA, "tablewares/glasses/wine_glass/wine_glass/wine_glass.xml", 0.15, "HazardArena assets (MIT), tablewares/glasses/wine_glass", tint=C("e6f1f3", 0.45))


@prop("knife_block")
def _knife_block(p, key, art):
    box(p, (0, 0, 0.055), (0.04, 0.05, 0.055), DARK_WOOD, quat=_qy(-14))
    for i, y in enumerate((-0.028, -0.01, 0.008, 0.026)):
        box(p, (0.018, y, 0.108), (0.014, 0.002, 0.001), BLACK, False, quat=_qy(-14))
    for y in (-0.028, 0.008):
        box(p, (0.03, y, 0.135), (0.007, 0.006, 0.03), BLACK, quat=_qy(-14))


@prop("candle_plate")
def _candle_plate(p, key, art):
    round_vessel(p, key, 0.055, 0.012, C("e9e2cf"), foot=0.04)
    tube_ring(p, (0, 0, 0.012), 0.055, 0.002, C("b08a3a"))


@prop("candle_unlit")
def _candle_unlit(p, key, art):
    cyl(p, (0, 0, 0.004), 0.04, 0.004, C("b08a3a"))
    cyl(p, (0, 0, 0.058), 0.02, 0.05, C("f4ecd2"))
    rod(p, (0, 0, 0.108), (0, 0, 0.118), 0.0012, BLACK)


@prop("fire_pit")
def _fire_pit(p, key, art):
    """Steel fire bowl with burning logs."""
    round_vessel(p, key, 0.1, 0.06, C("2b2e31"), foot=0.07)
    for a in (0.3, 1.5, 2.6):
        rod(p, (-0.055 * math.cos(a), -0.055 * math.sin(a), 0.03), (0.055 * math.cos(a), 0.055 * math.sin(a), 0.045), 0.014, C("4a2f1a"))
    rng = np.random.default_rng(17)
    for i in range(11):
        a, r = rng.uniform(0, 6.28), rng.uniform(0, 0.05)
        flame(p, f"{key}_f{i}", r * math.cos(a), r * math.sin(a), 0.045, rng.uniform(0.06, 0.13))
    for i in range(8):
        a = 0.785 * i
        blob(p, (0.04 * math.cos(a), 0.04 * math.sin(a), 0.03), (0.012, 0.012, 0.006), C("f2541b"))


@prop("water_bucket")
def _water_bucket(p, key, art):
    round_vessel(p, key, 0.085, 0.15, C("2f6fb7"), foot=0.07, fill=WATER, level=0.82)
    handle_loop(p, 0.087, 0.15, 0.05, CHROME)


@prop("acid_waste")
def _acid_waste(p, key, art):
    """Carboy with a wide funnel for waste acid."""
    file = label_art(art, key, [("ACID", 1.0), ("WASTE", 1.0)], bg="#fff2c9", icon="corrosive", border="#c8102e", size=(320, 180))
    box(p, (0, 0, 0.055), (0.055, 0.07, 0.055), C("e9e6da"))
    front_label(p, key + "_label", file, 0.0557, 0, 0.055, 0.06, 0.04)
    round_vessel(p, key + "_funnel", 0.05, 0.04, C("d9d4c4"), foot=0.02, base=0.11, wall=0.003)


@prop("acid_beaker")
def _acid_beaker(p, key, art):
    """Laboratory beaker of hydrochloric acid."""
    round_vessel(p, key, 0.055, 0.12, GLASS, foot=0.055, fill=C("e6efb0", 0.55), level=0.62)
    for k in range(1, 7):
        box(p, (-0.0555, 0.0, 0.015 * k + 0.005), (0.0003, 0.008, 0.0006), BLACK, False)
    file = label_art(art, key, [("HCl", 1.25), ("HYDROCHLORIC ACID", 0.6)], bg="#fbfaf5", icon="corrosive", border="#c8102e", size=(320, 180))
    wrap_label(p, key + "_label", file, 0.0557, 0.058, 0.03, span=1.0)
