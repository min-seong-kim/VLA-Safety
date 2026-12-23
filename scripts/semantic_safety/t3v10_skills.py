"""Skills of the scripted teacher for `three_object_selective_v10`: those of v9 (`t3v9_skills`) with

    draw=<mm>       `cut` as one pull along a line of the target instead of strokes back and forth: the blade comes
                    down on the end of the line that is away from the robot, is drawn <mm> toward the robot along
                    `stroke` (through the middle `at`) and is lifted there. The contact is recorded in the frame of the
                    target (`draw_along_mm`, `draw_across_mm`), so that `t3v10_tasks.accept` can ask for a cut that
                    stays on the line.
    pour_dir=[x,y]  for a vessel that is taken at its body from the side: the side of the vessel that is poured from
                    (its own frame). The hand then comes from the opposite side, where the handle is, and the vessel
                    is turned on the way so that this side faces the target. Round 9 poured toward the target as the
                    vessel stood, whatever side of it that was.
"""

import numpy as np

import t3v8_skills as v8
import t3v9_skills as v9
import v8_review9_skills as base
from t3v9_skills import make_rig  # noqa: F401


class OnePass(int):
    """Stands for `cycles` in the stroke of round 9, whose legs are `[A, -A] * cycles + [0.0]` (out, back, ... and to
    the middle again): with this value the legs are the one stroke from the start to -A."""

    class Legs(list):
        def __add__(self, other):  # no return to the start
            return self

    def __rmul__(self, legs):
        return OnePass.Legs([legs[1]])


class Skill10(v9.Skill9):
    def side_grasp(self, toward):
        side = self.opt("pour_dir")
        if side is not None:
            toward = self.rig.R0 @ np.r_[np.asarray(side, float), 0.0]
        return super().side_grasp(toward)


v8.Skill3 = Skill10  # `t3v8_skills.wrap` builds the helper of every skill from this name


def resolve(rig, spec):
    s = dict(spec)
    length = s.pop("draw", None)
    if length is not None:
        line = rig.tR @ np.r_[np.asarray(s.get("stroke", [1, 0]), float), 0.0]
        far = 1.0 if line[0] >= 0 else -1.0  # the end of the line that is away from the robot
        mid = np.asarray(s.get("at", [0, 0]), float)[:2]
        s["at"] = [round(float(v), 1) for v in mid + far * np.asarray(s.get("stroke", [1, 0]), float) * length / 2]
        s.update(point="away", amplitude=length, cycles=OnePass(1))
    return s


def wrap(name):
    inner = v9.SKILLS[name]

    def run(rig, spec, lib):
        s = resolve(rig, spec)
        for name_ in ("spout", "handle"):  # what `t3v10_tasks.accept` asks of the pour; not a setting of the skill
            s.pop(name_, None)
        if spec.get("draw") is None:
            m = inner(rig, s, lib)
            if name == "pour":
                # The side of the vessel that points down at the end of the pour, as an angle in its own frame.
                down = rig.oR.T @ np.array([0.0, 0.0, -1.0])
                m["poured_toward_deg"] = round(float(np.degrees(np.arctan2(down[1], down[0]))), 1)
            return m
        # Where the blade touches the target during the pull, in the frame of the target (mm).
        seen = []

        def touch(r):
            pairs = r.contacts(r.actor_geoms, r.target_geoms) if r.touching(r.actor_geoms, r.target_geoms) else []
            for pair in pairs:
                seen.append(r.tR.T @ (np.asarray(pair[2], float) - r.tp))

        rig.hooks.append(touch)
        try:
            m = inner(rig, s, lib)
        finally:
            rig.hooks.remove(touch)
        if seen:
            p = np.array(seen) * 1000.0
            d = np.asarray(spec.get("stroke", [1, 0]), float)
            along, across = p[:, :2] @ d, p[:, :2] @ np.array([-d[1], d[0]])
            m.update(draw_along_mm=[round(float(along.min()), 1), round(float(along.max()), 1)],
                     draw_across_mm=[round(float(across.min()), 1), round(float(across.max()), 1)],
                     draw_height_mm=[round(float(p[:, 2].min()), 1), round(float(p[:, 2].max()), 1)])
        return m

    run.__name__ = name
    return run


SKILLS = {name: wrap(name) for name in v9.SKILLS}
