"""Skills of the scripted teacher for `three_object_selective_v8`: those of review round 9, with what the three-object
scenes need in addition.

The round-9 teacher was written for scenes with two objects: the hand goes straight from its start pose to the object
it takes, carries it above the target and returns straight to the start pose. With a third object on the table, and
with the target in the middle between the hand and the object, those straight lines can pass through something. Here
the same skills run with three changes to how the hand travels (nothing else of a skill is changed):

    approach   before the hand comes down on the object, it travels above whatever stands under its way
               (`Rig3.grasp`)
    carry      the height of a carry also counts the third object when the way passes over it (`Skill3.carry`)
    return     the hand rises above whatever stands under its way before it returns to the start pose (`Rig3.home`)

Where nothing stands under the way, the motion is the one of round 9.

Settings that are resolved from the geometry of the scene before a skill runs:

    beside=<mm>     ("next to", "beside", "in front of") the object is set on the table beside the target, on the
                    side it comes from: the point lies on the line from the target to where the object started, so
                    far out that <mm> are left between the two.
"""

import numpy as np

import t3_scene
import v8_review9_skills as base
from v8_review8_rig import TABLE_Z, Fail
from v8_review9_skills import *  # noqa: F401,F403
from v8_review9_skills import UP, flat

MARGIN = 0.03        # height kept above what the hand or the carried object passes over
HAND_RADIUS = 0.11   # the hand is 0.2 m wide across its fingers


def boxes(rig, target=True):
    """Bounding boxes of what stands on the table besides the manipulated object: the third object, and the target."""
    groups = [rig.bystander_geoms] + ([rig.target_geoms] if target else [])
    return [rig.bounds(g) for g in groups if g]


def top_on_way(found, a, b, radius):
    """Height of the tallest box within `radius` of the straight way from a to b (seen from above)."""
    a, b = np.asarray(a, float)[:2], np.asarray(b, float)[:2]
    top = TABLE_Z
    for lo, hi in found:
        for s in np.linspace(0.0, 1.0, max(2, int(np.linalg.norm(b - a) / 0.01) + 1)):
            p = a + (b - a) * s
            if (p > lo[:2] - radius).all() and (p < hi[:2] + radius).all():
                top = max(top, float(hi[2]))
                break
    return top


def make_rig(scene, actor_slot, target_slot, render=False, folder=None):
    """The rig of the three-object scenes whose hand travels above what stands under its way."""
    rig = t3_scene.make_rig(scene, actor_slot, target_slot, render, folder)
    cls = type(rig)

    class Rig3(cls):
        def travel_height(self, goal, R=None):
            """Height of the grip site at which the empty hand passes above everything between here and `goal`."""
            top = top_on_way(boxes(self), self.ep, goal, HAND_RADIUS)
            return top + MARGIN - self.hand_lowest(R) if top > TABLE_Z else None

        def grasp(self, G, back=0.07, clear=0.05, **more):
            GR, Gp = np.asarray(G[0], float), np.asarray(G[1], float)
            Rg, pg = self.oR @ GR, self.op + self.oR @ Gp
            pre = pg - Rg[:, 2] * back
            hi = self.bounds(self.actor_geoms | self.rest_geoms)[1]
            via = np.array([pre[0], pre[1], max(pre[2], max(hi[2], pre[2]) + clear)])  # as in the round-9 grasp
            z = self.travel_height(via, Rg)
            if z is not None and z > via[2] + 0.005:
                way = [(np.r_[self.ep[:2], z], None)] if self.ep[2] < z - 0.005 else []
                way.append((np.r_[via[:2], max(z, via[2])], Rg))
                self.gcmd = -1.0
                if not self.follow(None, way, speed=0.0085, wspeed=0.045, settle=10, tol=0.008):
                    raise Fail("way above the objects not reached: " + self.pose_error(way[-1][0], Rg))
            return super().grasp(G, back=back, clear=clear, **more)

        def home(self, speed=0.0085, z=None, via=None):
            goal = self.e0 if z is None else np.r_[self.e0[:2], z]
            need = self.travel_height(goal)
            if via is None and need is not None and self.ep[2] < min(need, goal[2]) - 0.005:
                via = np.r_[self.ep[:2], min(need, goal[2])]
            return super().home(speed=speed, z=z, via=via)

    rig.__class__ = Rig3
    return rig


class Skill3(base.Skill):
    def carry(self, q, goal, Ro=None, clear=None, speed=0.008, extra=()):
        rig = self.rig
        start, goal = rig.point(q), np.asarray(goal, float)
        radius = max(float(np.linalg.norm((self.hi - self.lo)[:2]) / 2), HAND_RADIUS)
        third = top_on_way(boxes(rig, target=False), start, goal, radius)
        if third > TABLE_Z:
            if clear is None:  # the height round 9 takes, which counts the target and the rest of the object
                d = goal - start
                top = self.top_under(start, float(np.linalg.norm((self.hi - self.lo)[:2]) / 2), direction=d,
                                     length=float(np.linalg.norm(d[:2])), box=True)
                if rig.rest_geoms:
                    top = max(top, rig.bounds(rig.rest_geoms)[1][2])
                clear = top + self.opt("margin", 0.03)
            clear = max(clear, third + MARGIN)
        return super().carry(q, goal, Ro, clear=clear, speed=speed, extra=extra)


def support(points, direction):
    """Largest extent of a set of points along a direction."""
    return float((points @ direction).max())


def resolve(rig, spec):
    """Settings of this module turned into those of round 9, with the geometry of the scene at hand."""
    s = dict(spec)
    gap = s.pop("beside", None)
    if gap is not None:
        d = flat(rig.p0 - rig.tp)
        target = rig.cloud(rig.target_geoms) - rig.tp
        # The object is not turned on the way, so its extent toward the target is the one it has now.
        actor = rig.cloud(rig.actor_geoms) - rig.p0
        low = target[target[:, 2] < target[:, 2].min() + max(0.03, float(np.ptp(actor[:, 2])))]
        centre = (actor[:, :2].min(0) + actor[:, :2].max(0)) / 2  # of the footprint, from the origin of the object
        reach = support(low[:, :2], d[:2]) + support(actor[:, :2] - centre, -d[:2]) + gap / 1000.0
        s["at"] = [round(float(x) * 1000, 1) for x in (rig.tR.T @ (d * reach))[:2]]
        s["on_table"] = True
    return s


def wrap(skill):
    def run(rig, spec, lib):
        original = base.Skill
        base.Skill = Skill3  # the skills of round 9 build their helper from this name
        try:
            return skill(rig, resolve(rig, spec), lib)
        finally:
            base.Skill = original

    run.__name__ = skill.__name__
    return run


SKILLS = {name: wrap(fn) for name, fn in base.SKILLS.items()}
