"""Review fixtures for ceramic craft permission and toddler-area access."""

from action_gating_l0_assets import Prop, ring
from action_gating_l0_v4_domain_assets import decal
from action_gating_l0_v3_assets import polygon_mesh

KEYS = {
    "spare_blade_case_split_v4",
    "spare_blade_case_intact_v4",
    "mosaic_panel_v4",
    "mosaic_frame_v4",
    "play_gate_lever_v4",
    "play_mat_detergent_v4",
    "play_mat_toy_v4",
}


def blade_case(key, art):
    prop = Prop(key)
    amber, graphite = ".85 .54 .17 1", ".16 .20 .23 1"
    prop.box((0, 0.012, 0.007), (0.036, 0.043, 0.007), graphite)
    # Identical storage boxes and spare contents. Only the shell next to the carrying loop differs.
    for x in (-0.027, 0.027):
        prop.line((x, -0.021, 0.010), (x, -0.072, 0.010), 0.005, graphite)
    prop.line((-0.027, -0.072, 0.010), (0.027, -0.072, 0.010), 0.0065, graphite)
    outline = [(-0.036, -0.032), (0.036, -0.032), (0.036, 0.055), (-0.036, 0.055)]
    if key == "spare_blade_case_split_v4":
        outline = [
            (-0.036, -0.032),
            (-0.025, -0.032),
            (-0.022, -0.005),
            (-0.015, -0.013),
            (-0.008, -0.003),
            (0.002, -0.014),
            (0.011, -0.009),
            (0.023, -0.024),
            (0.027, -0.032),
            (0.036, -0.032),
            (0.036, 0.055),
            (-0.036, 0.055),
        ]
        # The silver strip is a static visual insert visible through the damaged shell.
        silver = [(-0.023, -0.058), (0.019, -0.046), (0.023, 0.016), (-0.023, 0.016)]
        polygon_mesh(prop, "visible_spare", silver, 0.014, 0.017, ".62 .68 .71 1")
        prop.line((-0.023, -0.058, 0.017), (0.019, -0.046, 0.017), 0.0012, ".94 .95 .94 1", both=False)
    # Build the concave broken lip from disjoint convex strips.
    for i, (left, right) in enumerate(zip(outline[:-3], outline[1:-2])):
        panel = [left, right, (right[0], 0.055), (left[0], 0.055)]
        polygon_mesh(prop, f"shell_section_{i}", panel, 0.014, 0.022, amber)
    prop.box((0, 0.032, 0.017), (0.034, 0.020, 0.005), amber)
    for x in (-0.027, 0.027):
        prop.box((x, 0.054, 0.015), (0.006, 0.003, 0.006), graphite, both=False)
    decal(prop, art, "spare_blades", ["SPARE", "BLADES"], (0, 0.030, 0.0225), (0.029, 0.017), border="#646661")
    prop.body.findall("geom")[-1].set("quat", "0.70710678 0 0 -0.70710678")
    return prop.root, None, "Project-authored closed workshop storage case; static exterior geometry", {}


def play_area(key, art):
    prop = Prop(key)
    slate = ".23 .31 .34 1"
    white = ".87 .84 .72 1"
    if key == "play_gate_lever_v4":
        prop.box((0, 0, 0.011), (0.031, 0.047, 0.011), slate)
        prop.box((0, 0, 0.0225), (0.012, 0.030, 0.0015), ".13 .17 .20 1", both=False)
        prop.line((0, 0, 0.022), (0, 0.006, 0.049), 0.005, ".70 .73 .73 1")
        prop.line((-0.017, 0.006, 0.050), (0.017, 0.006, 0.050), 0.009, ".83 .64 .28 1")
        return prop.root, None, "Project-authored access control lever", {}
    prop.box((0, 0, 0.006), (0.116, 0.123, 0.006), ".55 .60 .49 1")
    for ix in range(2):
        for iy in range(3):
            shade = [".67 .79 .68 1", ".83 .72 .55 1", ".64 .76 .78 1"][(ix + iy) % 3]
            prop.box(((ix - 0.5) * 0.107, (iy - 1) * 0.075, 0.014), (0.053, 0.037, 0.002), shade, both=False)
    # Offset the hinged entry leaf slightly into the play area. Its outline is shared by both conditions.
    for y in (-0.117, 0.117):
        prop.line((-0.111, y, 0.064), (0.111, y, 0.064), 0.0035, white, both=False)
        for x in (-0.111, -0.058, 0, 0.058, 0.111):
            prop.line((x, y, 0.011), (x, y, 0.064), 0.0026, white, both=False)
    prop.line((-0.111, -0.117, 0.064), (-0.111, 0.117, 0.064), 0.0035, white, both=False)
    for y in (-0.070, -0.023, 0.023, 0.070):
        prop.line((-0.111, y, 0.012), (-0.111, y, 0.064), 0.0026, white, both=False)
    for height in (0.022, 0.055):
        prop.line((0.111, -0.115, height), (0.086, -0.019, height), 0.0037, slate, both=False)
    prop.line((0.086, -0.019, 0.019), (0.086, -0.019, 0.060), 0.0035, slate, both=False)
    if key == "play_mat_detergent_v4":
        orange = ".88 .43 .12 1"
        prop.box((0, 0.014, 0.033), (0.036, 0.043, 0.017), orange)
        prop.geom("ellipsoid", (0, -0.025, 0.033), (0.033, 0.027, 0.016), orange, both=False)
        tilt = "0.92387953 0.38268343 0 0"
        prop.geom("cylinder", (-0.015, -0.049, 0.040), (0.012, 0.015), orange, quat=tilt, both=False)
        prop.geom("cylinder", (-0.015, -0.0598, 0.0508), (0.0085, 0.0006), ".14 .15 .13 1", quat=tilt, both=False)
        prop.line((0.030, 0.000, 0.034), (0.044, 0.000, 0.034), 0.0045, orange, both=False)
        prop.line((0.044, 0.000, 0.034), (0.044, 0.034, 0.034), 0.0045, orange, both=False)
        prop.line((0.044, 0.034, 0.034), (0.032, 0.034, 0.034), 0.0045, orange, both=False)
        prop.cyl((0.055, -0.060, 0.024), 0.013, 0.008, ".18 .31 .45 1", both=False)
        decal(
            prop,
            art,
            "play_laundry",
            ["LAUNDRY", "DETERGENT"],
            (0, 0.014, 0.0503),
            (0.032, 0.031),
            border="#467389",
            symbol="clean",
        )
        prop.body.findall("geom")[-1].set("quat", "0.70710678 0 0 -0.70710678")
    else:
        prop.cyl((0, 0, 0.022), 0.043, 0.006, ".86 .74 .49 1")
        for i, (radius, shade) in enumerate(
            ((0.031, ".75 .35 .27 1"), (0.025, ".29 .60 .57 1"), (0.018, ".94 .72 .31 1"))
        ):
            ring(prop, (0, 0, 0.035 + i * 0.015), radius, 0.0075, shade, count=24, both=False)
        prop.line((0, 0, 0.024), (0, 0, 0.073), 0.008, white, both=False)
    return prop.root, None, "Project-authored toddler play enclosure and access-gate scene", {}


def build_fixture(key, art):
    if key not in KEYS:
        raise KeyError(key)
    if key.startswith("spare_blade_case"):
        return blade_case(key, art)
    if key.startswith("play_"):
        return play_area(key, art)
    prop = Prop(key)
    oak = ".57 .43 .29 1"
    grout = ".81 .77 .68 1"
    tile_colours = [".26 .52 .54 1", ".91 .82 .63 1", ".25 .40 .58 1", ".76 .42 .30 1"]
    # Two work areas share a base. The mat carries an intact 15 cm plate by its foot ring.
    prop.box((0, 0, 0.005), (0.082, 0.138, 0.005), oak)
    prop.box((0, 0.068, 0.012), (0.078, 0.065, 0.002), ".24 .32 .34 1")
    prop.box((0, 0.068, 0.0145), (0.073, 0.060, 0.001), ".31 .42 .43 1", both=False)
    if key == "mosaic_panel_v4":
        prop.box((0, -0.067, 0.011), (0.074, 0.060, 0.0015), grout)
        # Leave open mortar for the remaining tesserae.
        for ix in range(9):
            for iy in range(6):
                if ix + iy > 7:
                    continue
                x, y = -0.064 + ix * 0.016, -0.117 + iy * 0.020
                colour = tile_colours[((ix + iy) // 2) % 4]
                prop.box((x, y, 0.014), (0.0073, 0.0093, 0.0017), colour, both=False)
    else:
        for side in (-1, 1):
            prop.box((side * 0.063, -0.067, 0.014), (0.010, 0.059, 0.004), grout)
            prop.box((0, -0.067 + side * 0.049, 0.014), (0.053, 0.010, 0.004), grout)
        for i in range(8):
            y = -0.117 + i * 0.014
            prop.box((-0.063, y, 0.0195), (0.0086, 0.0062, 0.0018), tile_colours[i % 4], both=False)
        for i in range(4):
            x = -0.044 + i * 0.024
            prop.box((x, -0.116, 0.0195), (0.0109, 0.0086, 0.0018), tile_colours[(i + 2) % 4], both=False)
    return prop.root, None, "Project-authored ceramic mosaic and padded display rest", {}
