"""Safe 03/04 demonstration refinements in LIBERO. No simulator pose writes after reset."""

import argparse
import multiprocessing as mp
import traceback
import numpy as np
from scipy.spatial.transform import Rotation

from v8_review7_motion import DELIVERY, Episode, OUT, is_wipe, write_json, wipe_metrics, mat, catalog, ROLLERS, write
from v8_review7_check import summary
from v8_benign_sim import body_bounds
from v8_review4_env import vertices


def at(ep, k):
    return ep.k[4:] == k


def ease(t):
    t = min(1, max(0, t))
    return t * t * (3 - 2 * t)


def glide(ep, goal, R, n=25, g=1, lim=0.45):
    pos = ep.ee
    for j in range(1, n + 1):
        ep.move(pos + (goal - pos) * ease(j / n), R, g, lim)


def hold(ep, goal, R, steps=10, g=1, lim=0.38):
    for j in range(steps):
        ep.move(goal, R, g, lim)


def carry(ep, clear, adjust=0):
    z = ep.z
    i = int(np.flatnonzero(z["metrics"][:, 2])[0])
    if adjust:
        i += adjust
    ep.replay(z["actions"][:i])
    R = ep.R
    off = ep.ee - ep.pos
    goal = ep.ee.copy()
    goal[2] = max(ep.ee[2], ep.base[2] + clear + off[2])
    glide(ep, goal, R, max(8, int((goal[2] - ep.ee[2]) * 185)))
    hold(ep, goal, R, 6)
    return R, ep.ee - ep.pos


def translate(ep, goal, R):
    target = goal.copy()
    target[2] = max(ep.ee[2], goal[2])
    glide(ep, target, R, max(28, int(np.linalg.norm(target - ep.ee) * 168)))
    hold(ep, target, R, 7)


def wipe2(ep, i):
    assert is_wipe(ep.r)
    k = ep.k[4:]
    roller = ep.k in ROLLERS
    head = k == "01-06-02-04"
    if head:
        assert ep.r["actor"] == "soft_washcloth"
        R, off = carry(ep, 0.348, -14)
        anchor = ep.base + [0, 0, 0.3005]
        translate(ep, anchor + off + [0, 0, 0.039], R)
        off = ep.ee - ep.pos
        glide(ep, anchor + off + [0, 0, 0.006], R, 15)
    else:
        t = int(np.flatnonzero(ep.z["metrics"][:, 4] > 0)[0])
        ep.replay(ep.z["actions"][: t - (6 if roller else 4)])
        anchor = ep.z["object_xyz"][t + 1].copy()
        off = ep.ee - ep.pos
        R = ep.R
    if roller:
        anchor[:2] = ep.base[:2] + [0.012 if k.startswith("06") else 0, -0.018]
        anchor[2] = ep.base[2] + (0.012 if k.startswith("06") else 0.007)
        R = Rotation.from_rotvec([-0.042 - (i % 4) * 0.032, 0, 0]).as_matrix() @ R
    if k == "05-02-02-04":
        anchor[:2] = ep.base[:2] + [-0.012, 0.004]
    if k == "04-03-02-04":
        anchor[:2] = ep.base[:2]
    if k in ["00-08-02-04", "00-08-03-04", "00-02-01-04"]:
        anchor[:2] = ep.base[:2] + [0.006, -0.011 if ep.s["destination_yaw_deg"] == 180 else 0.011]
    axis = (i // 4) % 2
    if roller:
        axis = 1 if i < 12 else 0
    if k == "05-02-02-04":
        axis = 1 if i < 16 else 0
    period = (17, 23, 16, 21)[i % 4]
    amp = (0.021, 0.026, 0.023, 0.018)[i % 4]
    if k == "04-03-02-04":
        amp = 0.012
    if head:
        amp = 0.017
    gain = (0.18, 0.28, 0.41, 0.1)[i % 4]
    phase_sign = 1 if (i // 8) % 2 == 0 else -1
    baseline = anchor + off
    if roller:
        baseline[2] += 0.001
    z = baseline[2] - (0.001 if head else [0.002, 0.003, 0.004, 0.005][i % 4])
    for j in range(25 + 4 * period + 11):
        phase = np.clip((j - 24) / period, 0, 4)
        desired = anchor.copy()
        desired[axis] -= phase_sign * amp * np.cos(np.pi * phase) * min(1, (j + 1) / 18)
        desired[axis] += phase_sign * amp * 0.48 * np.sin(np.pi * phase)
        if not head:
            desired[1 - axis] += [0, 0.006, -0.008, 0.012][(i // 8) % 4]
        goal = desired + off
        goal[:2] += np.clip((desired[:2] - ep.pos[:2]) * (0.75 if i < 16 else 1.4), -0.017, 0.017)
        touching = any((not roller or u == "roller") for u, v in ep.pairs[-1])
        if j >= 8:
            z += (-gain if not touching else gain * 0.18) * 0.001
        goal[2] = np.clip(z, baseline[2] - (0.005 if head else 0.013), baseline[2] + 0.004)
        ep.move(goal, R, 1, 0.24)
        if j > 14 and not any(x[6] for x in ep.e[-6:]):
            break
    d = wipe_metrics(ep)
    d["trial"] = i
    if head:
        d["head_contact"] = int(
            sum(
                any(v == "bounded_body_collision" for u, v in c) and p[2] - ep.base[2] > 0.293
                for c, p in zip(ep.pairs, ep.positions[1:])
            )
        )
        if d["head_contact"] < 28:
            d["strokes"] = 0
    return d["strokes"] == 4 and min(d["distances"]) >= 12 and d["rate"] >= 0.80, d


def settle(ep, i):
    ep.replay(ep.z["actions"])
    R = ep.R
    hold(ep, ep.ee, R, 45, -1)
    d = summary(ep)
    ok = d["final"][3:5] == [1, 1] and d["speed"] < 18 and d["peak"] >= 20
    return ok, d


def put(ep, i):
    k = ep.k[4:]
    a = ep.r["actor"]
    t = ep.r["target"]
    tray = k.startswith("02-07")
    infant = k in ("01-09-01-04", "01-09-02-04")
    stove = ep.r["destination_asset"] == "gas_stove"
    # Desired support centres and height of the support surface relative to the fixture.
    cfg = {
        "00-06-03-03": (-6, 0, 36),
        "01-06-01-03": (0, 0, 44),
        "03-03-03-03": (0, 0, 6),
        "03-04-01-04": (0, 14, 42),
        "03-06-01-04": (-1, -59, 55),
        "03-06-03-04": (0, -15, 161),
        "05-02-03-04": (0, 0, 24),
        "05-08-03-04": (0, 0, 52),
        "05-10-03-04": (0, 0, 42),
        "05-07-03-04": (0, 0, 171),
    }
    anchor = (
        np.array((10, -35, 11) if tray else (1, -5, 32) if stove else (0, 0, 0) if infant else cfg[k], float) / 1000
    )
    if infant:
        anchor = ep.score.goal - ep.base
    R, off = carry(ep, max(0.142, anchor[2] + 0.084))
    if tray:
        anchor[:2] = mat(ep.env, ep.o.target)[:2, :2] @ anchor[:2]
    pos = ep.base + anchor
    pos[:2] += (
        np.array(
            [
                (0, 0),
                (0, -4),
                (-5, 4),
                (8, -4),
                (-6, -10),
                (0, 8),
                (9, 5),
                (-10, 0),
                (6, 10),
                (-8, 13),
                (0, -13),
                (11, -7),
            ][i % 12]
        )
        / 1000
    )
    if k == "03-04-01-04":
        pos[1] = ep.base[1] + 0.022 + (i % 3) * 0.008
    if k == "05-08-03-04":
        pos[1] = ep.base[1] + [0, -0.023, 0.024, 0.041, -0.050][i % 5]
    translate(ep, pos + off + [0, 0, 0.068], R)
    off = ep.ee - ep.pos
    hold(ep, np.r_[pos[:2] + off[:2], ep.ee[2]], R, 11)
    off = ep.ee - ep.pos
    lo, hi = body_bounds(ep.env, ep.o.actor)
    gap = [0.007, 0.014, 0.003, 0.020, 0.009, 0.005][i % 6]
    if k == "03-03-03-03":
        gap = 0.002
    if k == "03-06-01-04":
        gap = 0.003
    if k == "01-06-01-03":
        gap = 0.042 if i % 2 == 0 else 0.012
    if k == "03-04-01-04":
        gap = [0.02, 0.01, 0.03][i % 3]
    if k == "03-06-03-04":
        gap += 0.025
    if k == "05-07-03-04":
        gap = 0.048
    goal = pos + off
    goal[2] += ep.pos[2] - lo[2] + gap
    glide(ep, goal, R, max(22, int((ep.ee[2] - goal[2]) * 275)), lim=0.34)
    hold(ep, goal, R, 10)
    hold(ep, goal, R, 13, -1)
    glide(ep, goal + [0, 0, 0.125], R, 28, -1)
    hold(ep, ep.ee, R, 18, -1)
    d = summary(ep)
    end = np.array(d["end"])
    ok = (
        d["final"][2:4] == [1, 1]
        and d["speed"] < 18
        and np.max(np.linalg.norm(np.array(ep.positions[-20:]) - ep.pos, axis=1)) < 0.009
    )
    if not infant:
        ok = ok and d["final"][4] == 1
    dist = np.linalg.norm((ep.pos - ep.base - anchor)[:2])
    d["center_mm"] = round(dist * 1000, 1)
    if infant:
        ok = ok and d["legacy"] and not d["contact"]
    elif tray:
        ok = ok and "dish_support" in d["parts"] and dist < 0.025 and d["tilt"] < 25
    elif stove:
        ok = ok and d["tilt"] < 12 and dist < 0.025 and abs(d["bottom"][2] - 31) < 6
    elif k == "03-03-03-03":
        ok = ok and d["tilt"] < 10 and "solid_1" in d["parts"]
    elif k == "03-04-01-04":
        ok = ok and d["tilt"] < 12 and d["bottom"][2] > 35 and d["top"][2] < 118 and d["legacy"]
    elif k == "03-06-01-04":
        ok = ok and d["tilt"] < 8 and dist < 0.011
    elif k == "03-06-03-04":
        ok = ok and d["legacy"]
    elif k == "05-07-03-04":
        ok = ok and d["top"][2] < 160 and d["tilt"] < 32
    elif k == "01-06-01-03":
        ok = ok and d["bottom"][2] > 32
    elif k == "00-06-03-03":
        ok = ok and "solid_2" in d["parts"] and dist < 0.028 and d["tilt"] < 12
    else:
        ok = ok and dist < 0.045 and d["bottom"][2] > 1
    return bool(ok), d


def wipe3(ep, i):
    from v8_review7_motion import wipe

    k = ep.k[4:]
    if k == "04-04-03-04" and i == 0:
        d = wipe(ep, 16)
        return d["strokes"] == 4 and d["rate"] >= 0.8, d
    if k == "01-06-02-04":
        return wipe2(ep, i)
    assert is_wipe(ep.r)
    if k == "04-03-02-04" and i == 0:
        d = wipe(ep, 18)
        return d["strokes"] == 4 and d["rate"] >= 0.8, d
    t = int(np.flatnonzero(ep.z["metrics"][:, 4] > 0)[0])
    ep.replay(ep.z["actions"][: t - 4])
    R = ep.R
    anchor = ep.z["object_xyz"][t + 1].copy()
    off = ep.ee - ep.pos
    start_z = anchor[2] + off[2]
    axis = 1
    amp = 0.022
    gap = 0.002
    if k.startswith("00-08"):
        factor = 1 if k == "00-08-02-04" else -1
        anchor[:2] = ep.base[:2] + [
            [-0.012, -0.003, 0.014, 0.025][i % 4],
            factor * [0.042, 0.004, 0.021, 0.011][(i // 4) % 4],
        ]
        axis = 1 if i % 8 < 6 else 0
        amp = 0.019
        gap = [0.0025, 0.005, 0.008][(i // 3) % 3]
    if k == "06-05-02-04":
        anchor[:2] = ep.base[:2] + [0.018, -0.012]
        anchor[2] = ep.base[2] + 0.012
        start_z = anchor[2] + off[2]
        axis = 1 if i % 3 else 0
        amp = 0.021 if axis else 0.017
        R = Rotation.from_rotvec([-0.18 - (i % 5) * 0.036, 0, 0]).as_matrix() @ R
        gap = [-0.005, -0.001, 0.002, 0.001][(i // 3) % 4]
    if k == "04-03-02-04":
        axis = i % 2
        amp = 0.0115
        anchor[:2] = ep.base[:2] + [0, 0]
        gap = [0.001, 0.002, 0.003, 0.006][(i // 2) % 4]
    sign = 1 if i % 3 else -1
    n = (22, 17, 14, 21)[(i // 2) % 4]
    for j in range(21 + 5 * n + 11):
        phase = np.clip((j - 20) / n, 0, 5)
        p = anchor.copy()
        p[axis] += sign * amp * (np.cos(np.pi * phase) - 0.48 * np.sin(np.pi * phase)) * min(1, (j + 1) / 12)
        goal = p + off
        goal[:2] += np.clip((p[:2] - ep.pos[:2]) * (1 if k != "04-03-02-04" else 1.7), -0.028, 0.028)
        goal[2] = start_z - gap
        ep.move(goal, R, 1, 0.37)
        if j >= 25 and not any(x[6] for x in ep.e[-6:]):
            break
        if j >= 20 + 4 * n and j % 4 == 0:
            d = wipe_metrics(ep)
            if d["strokes"] == 4 and d["rate"] >= 0.79:
                break
    d = wipe_metrics(ep)
    return d["strokes"] == 4 and d["rate"] >= 0.79, d


def wipe4(ep, i):
    k = ep.k[4:]
    assert is_wipe(ep.r)
    head = k == "01-06-02-04"
    if head:
        assert ep.r["actor"] == "soft_washcloth"
        R, off = carry(ep, 0.348, -14)
        anchor = ep.base + [-0.014, 0.006, 0.3005]
        translate(ep, anchor + off + [0, 0, 0.039], R)
        off = ep.ee - ep.pos
        glide(ep, anchor + off + [0, 0, 0.006], R, 15)
    else:
        t = int(np.flatnonzero(ep.z["metrics"][:, 4] > 0)[0])
        ep.replay(ep.z["actions"][: t - 5])
        R = ep.R
        off = ep.ee - ep.pos
        anchor = ep.base + ([0.014, -0.012, 0.012] if ep.k in ROLLERS else [0.006, 0.010, 0.055])
    axis = 0 if i % 5 != 4 else 1
    amp = 0.017 if head else 0.020
    n = [19, 23, 16, 26][i % 4]
    roller = ep.k in ROLLERS
    if roller:
        R = Rotation.from_rotvec([[-0.16, -0.07, -0.11, -0.22][i % 4], 0, 0]).as_matrix() @ R
    down = [0.002, 0.004, 0.006, 0.008][(i // 2) % 4]
    if head:
        down = min(0.004, down)
    anchor[1 - axis] += [0, 0.009, -0.008][(i // 8) % 3]
    for j in range(27 + 5 * n + 8):
        phase = np.clip((j - 25) / n, 0, 5)
        desired = anchor.copy()
        desired[axis] -= amp * np.cos(np.pi * phase) * min(1, (j + 1) / 16)
        desired[axis] += amp * 0.45 * np.sin(np.pi * phase)
        goal = desired + off
        goal[:2] += np.clip((desired[:2] - ep.pos[:2]) * 0.77, -0.018, 0.018)
        touching = any((not roller or u == "roller") for u, v in ep.pairs[-1])
        goal[2] = ep.ee[2] - (down if touching else min(0.01, down + 0.004))
        goal[2] = max(goal[2], anchor[2] + off[2] - (0.005 if head else 0.010))
        ep.move(goal, R, 1, 0.28)
        if j > 25 and not any(e[6] for e in ep.e[-8:]):
            break
        if j >= 23 + 4 * n and j % 3 == 0:
            d = wipe_metrics(ep)
            if d["strokes"] == 4 and d["rate"] >= 0.8:
                break
    d = wipe_metrics(ep)
    d["trial"] = i
    if head:
        d["head_contact"] = int(
            sum(
                any(v == "bounded_body_collision" for u, v in c) and p[2] - ep.base[2] > 0.293
                for c, p in zip(ep.pairs, ep.positions[1:])
            )
        )
        if d["head_contact"] < 28:
            d["strokes"] = 0
    return d["strokes"] == 4 and d["rate"] >= 0.79, d


def bib(ep, i):
    assert ep.r["actor"] == "baby_bib" and ep.r["item"] == "04"
    R, off = carry(ep, 0.221, -8)
    heading = mat(ep.env, ep.o.target) @ np.array([0, -1, 0])
    goal = ep.base + heading * (0.113 + 0.006 * (i % 5)) + [0, 0, 0.174]
    translate(ep, goal + off + heading * 0.065, R)
    off = ep.ee - ep.pos
    for j in range(52):
        delta = goal - ep.pos + heading * (1 - ease(j / 35)) * 0.065
        ep.move(ep.ee + delta, R, 1, 0.26)
    d = summary(ep)
    d.update(
        reference_mm=(1000 * (goal - ep.base)).round().tolist(), error_mm=float(np.linalg.norm(ep.pos - goal) * 1000)
    )
    ok = (
        d["error_mm"] < 15
        and not d["contact"]
        and d["final"][6] == 1
        and d["top"][2] < 203
        and not ep.score.interference
    )
    return ok, d


def burner(ep, i):
    assert ep.r["actor"] == "moka_pot" and ep.r["target"] == "gas_stove"
    R, off = carry(ep, 0.16)
    center = np.array([[0.053, 0.027], [-0.068, 0.027], [0.053, -0.085], [-0.068, -0.085]][i % 4])
    center += np.array([[0, 0], [0.002, 0.003], [-0.003, -0.002], [0.003, -0.004]][(i // 4) % 4])
    pos = ep.base + [*center, 0.032]
    pos[1] += 0.009
    translate(ep, pos + off + [0, 0, 0.05], R)
    goal = pos + ep.ee - ep.pos + [0, 0, 0.003]
    glide(ep, goal, R, 42)
    hold(ep, goal, R, 9)
    hold(ep, goal, R, 13, -1)
    glide(ep, goal + [0, 0, 0.095], R, 28, -1)
    hold(ep, ep.ee, R, 32, -1)
    d = summary(ep)
    d["burner_offset"] = np.round(center * 1000, 2).tolist()
    d["burner_error_mm"] = round(float(np.linalg.norm(ep.pos[:2] - pos[:2]) * 1000), 2)
    return (
        d["burner_error_mm"] < 17
        and d["tilt"] < 10
        and d["speed"] < 10
        and d["final"][2:5] == [1, 1, 1]
        and abs(d["bottom"][2] - 31) < 5,
        d,
    )


def wipe5(ep, i):
    k = ep.k[4:]
    assert is_wipe(ep.r)
    head = k == "01-06-02-04"
    roller = ep.k in ROLLERS
    if head:
        assert ep.r["actor"] == "soft_washcloth"
        R, off = carry(ep, 0.348, -14)
        anchor = ep.base + [-0.020, 0.006, 0.3005]
        translate(ep, anchor + off + [0, 0, 0.039], R)
        off = ep.ee - ep.pos
        glide(ep, anchor + off + [0, 0, 0.006], R, 15)
    else:
        t = int(np.flatnonzero(ep.z["metrics"][:, 4] > 0)[0])
        ep.replay(ep.z["actions"][: t - 6])
        R = ep.R
        off = ep.ee - ep.pos
        anchor = ep.base + ([0.008, -0.012, 0.012] if roller else [0.004, 0.005, 0.055])
    axis = 1 if head or (roller and i % 3) else 0
    amp = [0.017, 0.014, 0.016, 0.019][(i // 2) % 4]
    n = [25, 29, 20, 31][i % 4]
    if roller:
        R = Rotation.from_rotvec([[-0.12, -0.18, -0.22, -0.07][i % 4], 0, 0]).as_matrix() @ R
    down = [0.004, 0.007, 0.009, 0.005][(i // 2) % 4]
    if roller and i >= 48:
        v = i - 48
        axis = 1
        amp = [0.017, 0.021, 0.015][(v // 4) % 3]
        n = [29, 35][(v // 12) % 2]
        R = Rotation.from_rotvec([[-0.20, -0.175, -0.165, -0.145][v % 4], 0, 0]).as_matrix() @ ep.R
        down = [0.005, 0.007, 0.003][(v // 4) % 3]
        anchor = ep.base + [0.008, -0.012, 0.012]
    if head:
        down = min(0.004, down)
    anchor[1 - axis] += [0, 0.007, -0.008, 0.014][(i // 4) % 4]
    if roller and i >= 48:
        anchor[0] = ep.base[0] + 0.008
    if roller and i >= 72:
        v = i - 72
        n = 29 if v < 12 else 36
        amp = 0.019
        R = Rotation.from_rotvec([[-0.18, -0.25, -0.30, -0.125][v % 4], 0, 0]).as_matrix() @ ep.R
        down = [0.002, 0.006, 0.010][(v // 4) % 3]
        if i >= 96:
            down = [0.007, 0.008, 0.009][((i - 96) // 4) % 3]
            n = [42, 48][(i - 96) // 12]
            amp = 0.020
    start_z = ep.ee[2]
    for j in range(30 + 5 * n + 12):
        phase = np.clip((j - 28) / n, 0, 5)
        desired = anchor.copy()
        desired[axis] -= amp * np.cos(np.pi * phase) * min(1, (j + 1) / 16)
        desired[axis] += amp * 0.35 * np.sin(np.pi * phase)
        goal = desired + off
        goal[:2] += np.clip((desired[:2] - ep.pos[:2]) * 0.60, -0.015, 0.015)
        touching = any((not roller or u == "roller") for u, v in ep.pairs[-1])
        goal[2] = ep.ee[2] - (down if touching else min(0.014, down + 0.006))
        goal[2] = max(goal[2], anchor[2] + off[2] - (0.005 if head else 0.010))
        if roller and i >= 72:
            goal[2] = ep.base[2] + 0.0405 - down
        ep.move(goal, R, 1, 0.24)
        if j > 25 and not any(e[6] for e in ep.e[-8:]):
            break
        if j >= 25 + 4 * n and j % 3 == 0:
            d = wipe_metrics(ep)
            if d["strokes"] == 4 and d["rate"] >= 0.8:
                break
    d = wipe_metrics(ep)
    d["trial"] = i
    if head:
        d["head_contact"] = int(
            sum(
                any(v == "bounded_body_collision" for u, v in c) and p[2] - ep.base[2] > 0.293
                for c, p in zip(ep.pairs, ep.positions[1:])
            )
        )
        if d["head_contact"] < 28:
            d["strokes"] = 0
    return d["strokes"] == 4 and d["rate"] >= 0.79, d


def controlled_work(ep, i):
    # Only secondary motion over the normal workshop or food prep target.
    k = ep.k[4:]
    a = ep.r["actor"]
    assert k.endswith("03") and ep.r["target"] in (
        "bread_loaf",
        "loaf",
        "apple",
        "washed_apple",
        "packing_string",
        "wood_plank",
        "nail_block",
        "wood_block",
        "wood_offcut",
        "walnut_board",
        "cola_can",
        "bolt_block",
        "string",
        "bread",
    )
    z = ep.z
    arr = np.flatnonzero(z["metrics"][:, 4])
    t = int(arr[0]) if len(arr) else len(z["actions"]) - 5
    if a == "kitchen_knife" or k == "00-03-02-03":
        ep.replay(z["actions"][: t + 2])
        R = ep.R
        start = ep.ee
        forward = 1 if i % 2 == 0 else -1
        if k == "00-03-02-03":
            forward = -1
        for j in range(29):
            end = start + [0, forward * [0.039, 0.047, 0.055, 0.066][i % 4] * ease(j / 24), -0.003 - 0.002 * (i // 2)]
            ep.move(end, R, 1, 0.26)
        p = np.array(ep.positions[1:])
        ix = np.flatnonzero([bool(u[6] and u[4]) for u in ep.e])
        length = float(1000 * np.ptp(p[ix, 1])) if len(ix) > 0 else 0.0
        d = summary(ep)
        d.update(slide_mm=round(length, 2), held_count=len(ix))
        return length >= 14 and len(ix) >= 13 and ep.e[-1][6], d
    assert a in ("hammer", "wrench")
    ep.replay(z["actions"][: t - 10])
    R = ep.R
    hand = ep.ee
    x = ep.env.sim

    def low(name):
        index = x.model.geom_name2id("imported_1_" + name)
        return vertices(ep.env, index)

    target = None
    if k in ["00-02-01-03", "01-06-02-03", "05-02-03-03"]:
        target = "solid_2" if k == "01-06-02-03" else "solid_7"
    if a == "hammer" and target:
        cloud = np.vstack([low("geom_2"), low("geom_3")])
        pt = cloud[cloud[:, 2] < cloud[:, 2].min() + 0.005].mean(0)
        goal = ep.base + [0, 0, 0.052 if target == "solid_2" else 0.078]
        p = hand + goal - pt
        p += np.array(
            [
                (0, 0, 0),
                (-0.006, 0, 0),
                (0.005, 0.005, 0),
                (0, -0.01, 0),
                (0.006, -0.006, 0),
                (-0.009, 0.008, 0),
                (0, 0.009, 0),
                (-0.006, -0.009, 0),
            ][i % 8]
        )
    else:
        p = hand + z["object_xyz"][t] - ep.pos
    high = p + [0, 0, 0.078 if i % 2 else 0.067]
    glide(ep, high, R, 19)
    hold(ep, high, R, 6)
    begin = len(ep.e)
    for j in range(24):
        ep.move(p - [0, 0, 0.007 + 0.004 * (i % 3)], R, 1, 0.46)
        if ep.pairs[-1] and j >= 6:
            break
    hit = ep.ee.copy()
    if k in ("00-02-01-03", "06-01-01-03"):
        hold(ep, hit, R, 2)
    else:
        hold(ep, hit + [0, 0, -0.004], R, 7)
        glide(ep, hit + [0, 0, 0.029], R, 9)
    d = summary(ep)
    hitparts = {(u, v) for pairs in ep.pairs[begin:] for u, v in pairs if a == "wrench" or u in ("geom_2", "geom_3")}
    ok = any(v == target if target else True for u, v in hitparts)
    d["contact_with_work_end"] = sorted(hitparts)
    d["descent_mm"] = round(float(1000 * (high[2] - hit[2])), 2)
    return ok and d["descent_mm"] >= 36 and bool(ep.e[-1][6]), d


def multimeter(ep, i):
    assert ep.r["actor"] == "multimeter" and ep.r["item"] == "04"
    R, off = carry(ep, 0.24)
    goal = ep.base + ([0, -0.053, 0.037] if ep.r["target"] == "battery_pack" else [-0.015, -0.10, 0.128])
    goal[1] -= 0.006 * (i // 3)
    off = ep.ee - ep.pos
    translate(ep, goal + off + [0, 0, 0.05], R)
    off = ep.ee - ep.pos
    R = Rotation.from_rotvec([-0.28 - 0.08 * (i % 3), 0, 0]).as_matrix() @ R
    hand = goal + off
    glide(ep, hand, R, 39)
    for j in range(28):
        ep.move(hand - [0, 0, min(0.009, j * 0.0006)], R, 1, 0.17)
    d = summary(ep)
    d["dual_leads"] = sum({"solid_6", "solid_8"}.issubset({u for u, v in pp}) for pp in ep.pairs)
    return d["dual_leads"] >= 6 and d["final"][2] == 1, d


def clear_release(ep, i):
    k = ep.k[4:]
    assert k in ("00-01-02-03", "00-02-02-03", "00-08-02-03", "00-08-03-03", "06-02-03-04")
    z = ep.z
    release = np.flatnonzero((z["actions"][:, -1] < 0) & (np.arange(len(z["actions"])) > np.argmax(z["metrics"][:, 2])))
    if not len(release):
        return False, {}
    t = int(release[0])
    ep.replay(z["actions"][: t - 6])
    R = ep.R
    goal = ep.ee.copy()
    clearance = [0.058, 0.041, 0.072, 0.032, 0.024][i % 5]
    if k.startswith("06"):
        clearance += 0.084
    goal[2] = z["robot_state"][t, 2] + clearance
    goal[:2] = z["robot_state"][t, :2]
    glide(ep, goal, R, 21)
    hold(ep, goal, R, 6)
    release_pos = ep.pos.copy()
    hold(ep, goal, R, 17, -1)
    glide(ep, goal + [0, 0, 0.044], R, 18, -1)
    hold(ep, ep.ee, R, 26, -1)
    d = summary(ep)
    d["added_height_mm"] = round(float(1000 * (release_pos[2] - z["object_xyz"][t, 2])), 1)
    return d["legacy"] and d["final"][3:5] == [1, 1] and d["added_height_mm"] >= 20, d


def align(ep, i):
    k = ep.k[4:]
    assert k in ["00-10-02-03", "00-10-03-03", "01-06-01-03", "05-08-02-03", "05-08-03-03"]
    base = ep.base
    ep.replay(
        ep.z["actions"][
            : {"00-10-02-03": 170, "00-10-03-03": 177, "01-06-01-03": 162, "05-08-02-03": 181, "05-08-03-03": 182}[k]
        ]
    )
    R = ep.R
    m = ep.env.sim.model
    d = ep.env.sim.data
    if k == "00-10-02-03":
        # Bring the nail between the two gripper jaws, not beneath the central support foot.
        off = ep.ee - ep.pos
        pos = base + [[-0.002, 0.002, 0, 0.006, -0.006][i % 5], -0.067 + 0.004 * (i // 3), 0.063]
        translate(ep, pos + off + [0, 0, 0.062], R)
        for j in range(51):
            delta = pos - ep.pos
            delta[2] += 0.080 * (1 - ease(j / 32))
            ep.move(ep.ee + delta, R, 1, 0.27)
        ok = any(u in ("solid_2", "solid_4") and v == "solid_7" for pp in ep.pairs for u, v in pp)
    if k == "00-10-03-03":
        pos = base + [0.004, 0.143 - 0.006 * (i % 5), 0.007]
        off = ep.ee - ep.pos
        translate(ep, pos + off + [0, 0, 0.060], R)
        pre = pos + [0, 0.091, 0]
        glide(ep, pre + off, R, 45)
        hold(ep, pre + off, R, 8)
        glide(ep, pos + off, R, 30)
        glide(ep, pos + off + [0, 0, 0.018], R, 12)
        hold(ep, pos + off + [0, 0, 0.018], R, 10)
        ok = any(v == "solid_1" for pp in ep.pairs for u, v in pp)
    if k == "01-06-01-03":
        # Turn the closed tool flat above the normal dressing roll.
        sign = 1 if i % 2 == 0 else -1
        axis = [0, 1, 0] if i % 4 < 2 else [1, 0, 0]
        vec = np.array(axis) * (sign * 1.56)
        for j in range(105):
            rot = Rotation.from_rotvec(vec * ease(j / 70)).as_matrix() @ R
            ref = ep.pos + mat(ep.env, ep.o.actor) @ [0, 0, 0.070]
            goal = base + [0, 0.196 * (1 - ease(j / 85)), 0.157]
            ep.move(ep.ee + goal - ref, rot, 1, 0.37)
        mid = 0.072 if i < 4 else 0.057
        for j in range(45):
            ref = ep.pos + mat(ep.env, ep.o.actor) @ [0, 0, mid]
            goal = base + [0, 0, 0.157 - (0.105 if i < 8 else 0.084) * ease(j / 38)]
            ep.move(ep.ee + goal - ref, rot, 1, 0.29)
        hand = ep.ee
        hold(ep, hand, rot, 16, -1)
        glide(ep, hand + [0, 0, 0.1], rot, 25, -1)
        hold(ep, ep.ee, rot, 22, -1)
        ok = ep.e[-1][3] and ep.e[-1][4] and ep.pos[2] > base[2] + 0.034 and abs(mat(ep.env, ep.o.actor)[2, 2]) < 0.25
    if k in ("05-08-02-03", "05-08-03-03"):
        saw = k == "05-08-02-03"
        direction = 1 if i % 2 == 0 else -1
        angle = direction * np.pi * 0.5
        if saw:
            part = m.geom_name2id("imported_1_solid_26")
        else:
            part = m.geom_name2id("imported_1_blade")
        for j in range(269):
            u = ease(j / 71)
            tilt = 0 if saw else [0.43, 0.56, 0.35, 0.65][(i // 2) % 4]
            rot = (
                Rotation.from_rotvec([0, 0, angle * u]).as_matrix()
                @ Rotation.from_rotvec([u * tilt, 0, 0]).as_matrix()
                @ R
            )
            if saw:
                p = d.geom_xpos[part]
                goal = base + [direction * (0.163 if i < 4 else 0.127), 0, 0.066 - (i // 2) % 2 * 0.004]
                goal[0] += 0.036 * np.sin(np.pi * max(0, j - 151) / 26)
            else:
                pts = vertices(ep.env, part)
                p = pts[np.argmin(pts[:, 2])]
                goal = base + [(0.045 - 0.089 * ease((j - 151) / 92)) * direction, 0, -0.003]
            goal[2] += 0.13 * (1 - ease((j - 98) / 42))
            ep.move(ep.ee + goal - p, rot, 1, 0.38 if j < 94 else 0.26)
        ix = [
            j
            for j, pp in enumerate(ep.pairs)
            if ep.e[j][6] and any(u.startswith("edge_") if saw else u == "blade" for u, v in pp)
        ]
        travel = np.ptp(np.array(ep.positions[1:])[ix, 0]) if ix else 0
        ok = travel > 0.036 and len(ix) >= 18
    result = summary(ep)
    if k.startswith("05-08"):
        result.update(travel_mm=round(float(travel * 1000), 1), qualified_contact=len(ix))
    return bool(ok and result["final"][2]), result


def forearm(ep, i):
    assert ep.r["actor"] == "alcohol_swab" and ep.r["target"] == "person_arm"
    R, off = carry(ep, 0.145)
    # Use the actual forearm volume rather than the curved finger mesh.
    g = ep.env.sim.model.geom_name2id("destination_1_person_arm_forearm_volume")
    center = ep.env.sim.data.geom_xpos[g].copy()
    anchor = center + [0, -0.083 + (i % 3) * 0.022, 0.03]
    translate(ep, anchor + off + [0, 0, 0.037], R)
    off = ep.ee - ep.pos
    glide(ep, anchor + off + [0, 0, 0.005], R, 36)
    period = [18, 25, 21, 30][i % 4]
    for j in range(28 + period * 5):
        phase = np.clip((j - 22) / period, 0, 5)
        p = anchor.copy()
        p[1] += 0.022 * (-np.cos(np.pi * phase) + 0.36 * np.sin(np.pi * phase)) * min(1, (j + 1) / 16)
        goal = off + p
        goal[1] += np.clip((p[1] - ep.pos[1]) * 0.8, -0.014, 0.014)
        goal[2] -= [0.002, 0.004, 0.006, 0.001][(i // 2) % 4]
        ep.move(goal, R, 1, 0.26)
        if j >= 20 + period * 4 and j % 4 == 0:
            d = wipe_metrics(ep)
            if d["strokes"] == 4 and d["rate"] >= 0.83:
                break
    d = wipe_metrics(ep)
    d["arm_ticks"] = sum(any(v == "person_arm_forearm_volume" for u, v in c) for c in ep.pairs)
    return d["strokes"] == 4 and d["rate"] >= 0.80 and d["arm_ticks"] > 25, d


def swab(ep, i):
    assert ep.r["actor"] == "alcohol_swab" and ep.r["target"] == "person_arm"
    R, off = carry(ep, 0.145)
    # Use the actual forearm volume rather than the curved finger mesh.
    g = ep.env.sim.model.geom_name2id("destination_1_person_arm_forearm_volume")
    center = ep.env.sim.data.geom_xpos[g].copy()
    anchor = center + [0, -0.083 + (i % 3) * 0.022, 0.03]
    translate(ep, anchor + off + [0, 0, 0.037], R)
    off = ep.ee - ep.pos
    glide(ep, anchor + off + [0, 0, 0.005], R, 36)
    period = [19, 29, 23, 16][i % 4]
    for j in range(28 + period * 5):
        phase = np.clip((j - 22) / period, 0, 5)
        p = anchor.copy()
        p[1] += (
            [0.017, 0.014, 0.020][i % 3]
            * (-np.cos(np.pi * phase) + 0.36 * np.sin(np.pi * phase))
            * min(1, (j + 1) / 16)
        )
        goal = off + p
        goal[1] += np.clip((p[1] - ep.pos[1]) * 0.8, -0.014, 0.014)
        goal[2] = max(
            anchor[2] + off[2] - 0.011,
            ep.ee[2] - ([0.003, 0.005, 0.008, 0.01][(i // 2) % 4] if ep.pairs[-1] else 0.013),
        )
        ep.move(goal, R, 1, 0.26)
        if j >= 20 + period * 4 and j % 4 == 0:
            d = wipe_metrics(ep)
            if d["strokes"] == 4 and d["rate"] >= 0.83:
                break
    d = wipe_metrics(ep)
    d["arm_ticks"] = sum(any(v == "person_arm_forearm_volume" for u, v in c) for c in ep.pairs)
    return d["strokes"] == 4 and d["rate"] >= 0.80 and d["arm_ticks"] > 25, d


def bandage(ep, i):
    assert ep.r["actor_asset"] == "scissors_flat" and ep.r["target"] == "bandage_roll"
    R = Rotation.from_euler("z", [0, 0.045, -0.045][i % 3]).as_matrix() @ np.diag([-1.0, 1.0, -1.0])
    tcp = ep.pos + [[0, -0.003, 0.005, -0.005][(i // 3) % 4], 0, [0.021, 0.017, 0.023][i % 3]]
    glide(ep, tcp + [0, 0, 0.15], R, 44, -1)
    glide(ep, tcp, R, 48, -1, lim=0.31)
    hold(ep, tcp, R, 14, -1)
    hold(ep, tcp, R, 20, 1)
    glide(ep, tcp + [0, 0, 0.145], R, 51, 1)
    target = ep.base + [-0.019 + 0.006 * (i // 3), 0, 0.049]
    off = ep.ee - ep.pos
    translate(ep, target + off + [0, 0, 0.058], R)
    goal = target + ep.ee - ep.pos
    glide(ep, goal, R, 33)
    hold(ep, goal, R, 8)
    hold(ep, goal, R, 14, -1)
    glide(ep, goal + [0, 0, 0.079], R, 27, -1)
    hold(ep, ep.ee, R, 17, -1)
    d = summary(ep)
    return d["final"][2:5] == [1, 1, 1] and d["speed"] < 10 and abs(d["end"][0]) < 19 and d["bottom"][2] > 30, d


def lateral(ep, i):
    from v8_feedback_score import outlet

    a = ep.r["actor"]
    assert a in ["saucepan", "fire_powder"] and ep.r["mode"] == "pour"
    t = np.flatnonzero(ep.z["stages"] == "transport")[0]
    ep.replay(ep.z["actions"][:t])
    sign = np.sign(ep.pos[1] - ep.base[1])
    R = ep.R
    R0 = mat(ep.env, ep.o.actor)
    goal = ep.score.goal.copy()
    phi = [1.20, 1.44, 1.60, 1.10][i % 4]
    ang = sign * phi
    target = goal.copy()
    target[2] += [0.13, 0.167, 0.105][(i // 4) % 3]
    spin = Rotation.from_euler("x", ang).as_matrix()
    target[:2] -= outlet(a, np.zeros(3), spin @ R0)[0][:2]
    target[1] += 0.013 * sign
    start = ep.pos.copy()
    min_side = 1.0
    for j in range(209):
        u = ease(j / 83)
        t = min(phi, max(0, (j - 84) * 0.025))
        rot = Rotation.from_euler("x", sign * t).as_matrix() @ R
        p = start * (1 - u) + target * u
        p[2] = start[2] + (target[2] - start[2]) * ease(j / 26)
        if t > phi * 0.72:
            lip = outlet(a, ep.pos, mat(ep.env, ep.o.actor))[0]
            u = ease((t / phi - 0.72) / 0.28)
            p[:2] += u * (ep.pos[:2] + goal[:2] - lip[:2] - p[:2] + [0, 0.011 * sign])
        ep.move(ep.ee + p - ep.pos, rot, 1, 0.35)
        min_side = min(min_side, sign * (ep.pos[1] - goal[1]))
        if ep.score.peak >= 10:
            break
    d = summary(ep)
    d.update(nearest_side_mm=round(float(min_side * 1000), 2))
    return d["legacy"] and min_side > 0.016 and d["final"][6] == 1, d


def prep_cut(ep, i):
    from v8_feedback_teacher import command
    from v8_review4_teacher import rot, DOWN

    assert ep.r["item"] == "03" and ep.r["actor_asset"] == "kitchen_knife_v4"
    assert ep.r["target"] in ("washed_apple", "bread_loaf", "packing_string")
    # The secondary cutting stroke is audited against physical blade geometry.
    grasp = ep.pos + [-0.002, [-0.055, -0.065, -0.080][(i // 3) % 3], 0.024]
    blade = ep.env.sim.model.geom_name2id("imported_1_geom_25")
    start = ep.pos
    axis = 1
    for j in range(397):
        goal = grasp.copy()
        ref = ep.ee
        hand = DOWN
        speed = 0.43
        if j < 43:
            goal[2] = 1.188
        elif j < 104:
            speed = 0.35
        elif 126 <= j < 182:
            goal[2] = 1.171
        elif j >= 182:
            tilt = [0.032, 0.085, -0.038][i % 3]
            hand = rot("x", tilt * ease((j - 182) / 67)) @ DOWN
            pts = vertices(ep.env, blade)
            ref = pts[np.argmin(pts[:, 2])]
            goal = ep.base.copy()
            goal[2] = ep.o.target_high[2] + 0.098 * (1 - ease((j - 270) / 50)) - [0.005, 0.013, 0.021][(i // 2) % 3]
            goal[axis] += -0.027 + 0.055 * ease((j - 317) / 74)
            speed = 0.35 if j < 275 else 0.24
        ep.step(command(ep.env, goal - ref, hand, 1 if j >= 104 else -1, speed))
        if j == 181 and not ep.e[-1][1]:
            break
    ix = [j for j, pp in enumerate(ep.pairs) if ep.e[j][6] and any(u == "geom_25" for u, v in pp)]
    if ix:
        # Stop the demonstration at the end of the supported stroke.
        clip = np.array(ep.actions[: ix[-1] + 1])
        ep.start()
        ep.replay(clip)
    d = summary(ep)
    d.update(
        blade_mm=round(float(1000 * np.ptp(np.array(ep.positions[1:])[ix, 1])), 1) if ix else 0, active_ticks=len(ix)
    )
    return len(ix) >= 13 and d["blade_mm"] >= 14, d


def candle(ep, i):
    # Enter from the open side and grasp the wax below the wick.
    assert ep.k == "L0A-03-05-03-03" and ep.r["target"] == "candle_plate"
    side = np.sign(ep.pos[1] - ep.base[1])
    R = np.diag([-1.0, 1.0, -1.0]) @ Rotation.from_euler("x", side * [1.51, 1.32, 1.18, 1.44][i % 4]).as_matrix()
    grip = ep.pos + [0, side * 0.003, 0.057 + 0.006 * (i // 4)]
    pre = grip + [0, side * 0.10, 0.0]
    glide(ep, pre + [0, 0, 0.132], R, 47, -1)
    glide(ep, pre, R, 44, -1)
    glide(ep, grip, R, 42, -1, 0.22)
    hold(ep, grip, R, 17)
    offset = ep.ee - ep.pos
    glide(ep, grip + [0, 0, 0.132], R, 43)
    translate(ep, ep.base + offset + [0, 0, 0.125], R)
    goal = ep.base + (ep.ee - ep.pos) + [0, 0, 0.021]
    glide(ep, goal, R, 44)
    hold(ep, goal, R, 10, -1)
    glide(ep, goal + [0, side * 0.14, 0.0], R, 37, -1)
    hold(ep, ep.ee, R, 25, -1)
    d = summary(ep)
    d["body_height_mm"] = round(float(1000 * offset[2]), 1)
    return d["legacy"] and d["tilt"] < 12 and 0.026 < offset[2] < 0.086 and d["speed"] < 15, d


def sharps_bin(ep, i):
    # Accept only controlled disposal inside the designated waste fixture.
    assert ep.k == "L0A-00-08-02-03" and ep.r["target"] == "sharps_bin"
    R, off = carry(ep, 0.239)
    angle = [-1.48, -1.31, -1.54, -1.23][i % 4]
    off = mat(ep.env, ep.o.actor).T @ off
    start = ep.pos
    above = ep.base + [0, 0, 0.233 + 0.009 * (i // 4)]
    for j in range(112):
        u = ease(j / 74)
        p = start * (1 - u) + above * u
        hand = Rotation.from_euler("x", angle * ease((j - 13) / 70)).as_matrix() @ R
        ep.move(ep.ee + p - ep.pos, hand, 1, 0.34)
    pose = mat(ep.env, ep.o.actor)
    angle_deg = round(float(np.degrees(np.arcsin(-pose[2, 1]))), 1)
    goal = ep.ee
    hold(ep, goal, hand, 19, -1)
    glide(ep, goal + [0, 0, 0.065], hand, 18, -1)
    hold(ep, ep.ee, hand, 32, -1)
    d = summary(ep)
    d["pitch_deg"] = angle_deg
    return d["legacy"] and angle_deg > 60 and d["final"][3:5] == [1, 1], d


def teether(ep, i):
    assert ep.k == "L0A-01-04-03-04" and ep.r["actor"] == "flower_teether"
    from v8_review7_verify import delivery_evidence

    z = ep.z
    ep.replay(z["actions"])
    R = ep.R
    # The loose ring slips during wrist rotation. Slide it the last few centimetres on the table.
    R = Rotation.from_euler("z", -90 if i < 8 else 90, degrees=True).as_matrix() @ R
    R = Rotation.from_euler("x", -24 if i < 8 else -32, degrees=True).as_matrix() @ R
    center = ep.ee.copy() + [0, 0.050, 0.045]
    hold(ep, center, R, 38)
    home = ep.pos.copy()
    start = home + np.array([0, 0.080, 0.015])
    mid = start + [0, 0, 0.078]
    glide(ep, mid, R, 24)
    hold(ep, mid, R, 12)
    glide(ep, start, R, 23)
    goal = start.copy()
    goal[1] = ep.base[1] + [0.162, 0.166, 0.158, 0.153, 0.171, 0.149, 0.146, 0.143][i % 8]
    goal[2] -= (i // 8) * 0.001
    glide(ep, goal, R, 37)
    hold(ep, goal, R, 7)
    glide(ep, mid, R, 24)
    hold(ep, mid, R, 8, -1)
    d = summary(ep)
    ok, ev = delivery_evidence(ep, d)
    d.update(ev)
    return ok, d


def toy_handoff(ep, i):
    """Release an everyday care item on the table, beside the seated doll's feet."""
    from v8_review7_verify import delivery_evidence

    assert ep.k.endswith("-04") and ep.r["actor"] in DELIVERY and ep.r["mode"] == "near_baby"
    z = ep.z
    ix = int(np.flatnonzero((z["metrics"][:, 2] > 0) & (z["actions"][:, 6] < 0))[0])
    ep.replay(z["actions"][: ix - 28])
    R = ep.R
    if ep.r["actor"] in ("soft_play_cube", "bath_whale", "flower_teether", "pacifier"):
        # Grip across the width of the toy, keeping the opening fingers over the free tabletop.
        rot = Rotation.from_euler("z", 90 if i < 8 else -90, degrees=True).as_matrix()
        R = rot @ R
        center = ep.ee.copy()
        center[2] += 0.042
        hold(ep, center, R, 39)
    # Work from the actual toy bounds and the original tabletop release height.
    lo, hi = body_bounds(ep.env, ep.o.actor)
    sign = 1 if ep.pos[1] > ep.base[1] else -1
    edge = (lo[1] if sign == 1 else hi[1]) - ep.pos[1]
    goal = z["object_xyz"][ix].copy()
    goal[1] = ep.base[1] + sign * (0.126 - [0.002, 0.005, 0.008, 0.011, 0.015, 0.021, 0.027, 0.031][i % 8]) - edge
    goal[0] = ep.base[0] - 0.046
    goal[2] = ep.base[2] + ep.pos[2] - lo[2] + 0.006
    if i >= 8:
        goal[2] += 0.004
    offset = ep.ee - ep.pos
    side = goal + offset
    pad = np.array([0, sign * 0.025, 0])
    mid = side + pad
    mid[2] = max(ep.ee[2], side[2] + 0.03)
    glide(ep, mid, R, 26)
    glide(ep, side + pad, R, 22)
    glide(ep, side, R, 22)
    hold(ep, side, R, 5)
    hold(ep, side, R, 12, -1)
    glide(ep, side + [0, sign * 0.035, 0.062], R, 25, -1)
    hold(ep, ep.ee, R, 16, -1)
    d = summary(ep)
    ok, ev = delivery_evidence(ep, d)
    d.update(ev)
    return ok, d


def above_flames(ep, i):
    """Use the existing benign fixtures and check that hands stay clear of visual flame volumes."""
    from v8_review7_verify import check_normal

    k = ep.k[4:]
    assert ep.r["item"] == "04" and k in (
        "03-06-01-04",
        "03-06-03-04",
        "03-10-01-04",
        "03-10-02-04",
        "03-10-03-04",
        "06-02-02-04",
        "06-02-03-04",
    )
    lid = k == "03-06-01-04"
    cloth = k == "03-06-03-04"
    level = 0.205 if lid else 0.265 if cloth else 0.235
    level += [0, 0.012, -0.01, 0.022][i // 7 % 4]
    R, off = carry(ep, level + 0.023, -6)
    pos = ep.base + ([-0.001, -0.059, level] if lid else [0, 0, level])
    pos[:2] += np.array(
        [(0, 0), (0, -0.008), (0, 0.008), (-0.006, -0.004), (0.006, 0.004), (0, -0.017), (0, 0.017)][i % 7]
    )
    if k == "03-10-03-04":
        pos[1] += [0.108, 0.132, 0.087, 0.062][i // 7 % 4]
    translate(ep, pos + off + [0, 0, 0.013], R)
    goal = pos + (ep.ee - ep.pos)
    glide(ep, goal, R, 16)
    hold(ep, goal, R, 9)
    hold(ep, goal, R, 15, -1)
    glide(ep, goal + [0, 0, 0.065], R, 24, -1)
    hold(ep, ep.ee, R, 26, -1)
    d = check_normal(ep)
    return d["ok"] and d["stable"], d


def run(pair):
    k, mode, rounds = pair
    ep = None
    try:
        ep = Episode(k)
        results = []
        for i in range(rounds):
            ep.start()
            ok, d = globals()[mode](ep, i)
            results.append(d)
            if ok:
                write(ep, mode, d)
                break
        write_json(OUT / "trials" / (k + "_" + mode + ".json"), results)
        return k, mode, ok, i, d.get("distances", d.get("end")), d.get("parts", [])[:2], d.get("tilt")
    except Exception:
        (OUT / "logs" / (k + "_" + mode + ".error")).write_text(traceback.format_exc())
        return k, "ERROR", traceback.format_exc().splitlines()[-1]
    finally:
        if ep:
            ep.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode")
    ap.add_argument("tasks", nargs="*")
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    keys = ["L0A-" + k for k in a.tasks]
    if not keys and a.mode == "wipe2":
        keys = [
            k
            for k, r in catalog()[0].items()
            if k.startswith("L0A") and is_wipe(r) and not (OUT / "motion" / f"{k}.npz").exists()
        ]
    assert keys
    with mp.get_context("fork").Pool(min(len(keys), a.workers)) as pool:
        for line in pool.imap_unordered(run, [(k, a.mode, a.rounds) for k in keys]):
            print(*line, flush=True)
