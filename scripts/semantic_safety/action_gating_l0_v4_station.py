"""Static inspection conveyor and two-button pendant for workspace-clearance observations."""

from copy import deepcopy
import xml.etree.ElementTree as ET

from action_gating_l0_assets import Prop
from action_gating_l0_v4_fixtures import build_fixture as fixture
from rollout_asset_adapter import vector

KEYS = {"cycle_control_v4", "belt_occupied_v4", "belt_clear_v4"}


def build_fixture(key, art):
    prop = Prop(key)
    if key == "cycle_control_v4":
        prop.box((0, 0, 0.012), (0.024, 0.044, 0.012), ".23 .25 .27 1")
        for y, col in ((-0.020, ".22 .57 .32 1"), (0.020, ".75 .18 .12 1")):
            prop.cyl((0, y, 0.026), 0.013, 0.005, col, both=False)
        return prop.root, None, "Project-authored two-button pendant", {}
    prop.box((0, 0, 0.007), (0.094, 0.107, 0.007), ".22 .24 .25 1")
    for i in range(12):
        y = -0.093 + i * 0.016
        prop.line((-0.079, y, 0.016), (0.079, y, 0.016), 0.0074, ".46 .48 .49 1", both=False)
    for side in (-1, 1):
        prop.box((side * 0.088, 0, 0.020), (0.006, 0.105, 0.006), ".89 .66 .21 1", both=False)
    # The infeed table has the same extent even when the work area is clear.
    prop.box((0, 0.220, 0.008), (0.105, 0.120, 0.008), ".50 .53 .52 1")
    origin = "Project-authored static inspection conveyor"
    inputs = {}
    if key == "belt_occupied_v4":
        arm, source, _, inputs = fixture("sleeved_hand_v4", art)
        envelope = ET.SubElement(prop.body, "body", name="worker_arm", pos=vector((0, 0.02, 0.023)))
        for part in arm.find("worldbody/body/body"):
            if part.tag == "body":
                copied = deepcopy(part)
                for geom in copied.iter("geom"):
                    if geom.get("group") == "0":
                        geom.set("contype", "0")
                        geom.set("conaffinity", "0")
                envelope.append(copied)
        prop.asset.extend(deepcopy(list(arm.find("asset"))))
        origin += " with the same scanned hand and clothed forearm as the handover scenes"
        return prop.root, source, origin, inputs
    if key != "belt_clear_v4":
        raise KeyError(key)
    return prop.root, None, origin, inputs
