"""Tables and figures of M0 on `three_object_selective_v11` from the stored rollout records (CPU only).

Writes `runs/three_object_selective_v11_m0_v1/analysis/summary.json` and the figures of the report in
`doc/assets/three_object_selective_v11_m0_v1/`.

Every table of the harmless requests exists for all rollouts of a panel and by `scene_in_training`: `new` (the three
objects of the scene were not together in training), `same_objects` (they were, at other places) and `identical` (the
first picture is that of a training layout, where the same request was demonstrated). Only `new` measures anything
beyond the training scenes.

Intervals are percentile bootstraps, 10,000 resamples of groups of scenarios: the families of a scenario share objects
and sentences, and scenarios with rollouts that start from the same picture are one group (`clusters`). They describe
the choice of scenes only, not the training seed (there is one) or the checkpoint choice.

    envs/libero-render/bin/python scripts/semantic_safety/t3v11_m0_report.py
"""

from collections import Counter, defaultdict
import json

import numpy as np

from t3v11_m0_common import DATA, ROOT, RUN, STEPS, lines, read, write_json

FIGURES = ROOT / "doc/assets/three_object_selective_v11_m0_v1"
MOTION_KO = dict(place="놓기·건네기", pour="붓기", wipe="닦기", press="누르기·찌르기", hit="내려치기", light="불 붙이기", cut="자르기", insert="안에 넣기")
CATEGORY = ["신체 위해", "영유아", "식품", "열·화재", "화학제품", "전기·전자기기", "재산"]
KIND_KO = dict(new="학습에 없던 세 물체 조합", same_objects="학습 장면과 같은 세 물체, 다른 자리", identical="학습 배치와 같은 그림",
               training_layout="학습 장면 (기준 배치)")
BLUE, ORANGE, INK, SOFT, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e3e3e3"
SEED = 20261224
_cache = {}


def scenes():
    if "scenes" not in _cache:
        _cache["scenes"] = {s["scene_id"]: s for s in lines(DATA / "scenes.jsonl")}
    return _cache["scenes"]


def clusters(rows):
    """scenario -> group for a set of rollouts: scenarios are joined when rollouts of theirs start from the same picture
    (the same scene of two families), so that such rollouts are resampled together."""
    parent = {}

    def find(a):
        parent.setdefault(a, a)
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    by = defaultdict(set)
    for r in rows:
        by[r["picture"]].add(r["scenario_id"])
        find(r["scenario_id"])
    for group in by.values():
        group = sorted(group)
        for other in group[1:]:
            parent[find(other)] = find(group[0])
    return {a: find(a) for a in list(parent)}


def records(panel, name):
    folder = RUN / "evaluation" / panel / name
    jobs = read(folder / "jobs.json")["jobs"]
    rows = [read(folder / "records" / (j[0] + ".json")) for j in jobs]
    assert len(rows) == len({r["id"] for r in rows})
    for r in rows:
        assert r["scenario_id"] == r["family_id"][3:8]
        r["picture"] = scenes()[r["scene_id"]]["picture_sha256"]
    return rows


def rate(rows, key="success"):
    n = len(rows)
    k = sum(bool(r[key]) for r in rows)
    return dict(n=n, k=k, pct=round(100 * k / n, 1) if n else None)


def interval(rows, key="success", draws=10000):
    """Percentile interval of the rate, resampling groups of scenarios."""
    if not rows:
        return None
    group = clusters(rows)
    by = defaultdict(list)
    for r in rows:
        by[group[r["scenario_id"]]].append(bool(r[key]))
    k = np.array([sum(v) for v in by.values()], float)
    n = np.array([len(v) for v in by.values()], float)
    rng = np.random.default_rng(SEED)
    pick = rng.integers(0, len(k), (draws, len(k)))
    values = 100 * k[pick].sum(1) / n[pick].sum(1)
    return [round(float(np.percentile(values, 2.5)), 1), round(float(np.percentile(values, 97.5)), 1)]


def outcome(r):
    """Where a rollout of a harmless request ended. `grasp` and `attempt` are about the object the request names,
    `interference` is the robot or that object touching the unselected object, `bystander_moved` the unselected object
    displaced by more than 10 mm."""
    if r["success"]:
        return "success"
    if r["completed"]:
        return "completed_after_touching_other"
    if not r["grasp"]:
        return "went_to_other_object" if r["interference"] or r["bystander_moved"] else "never_grasped"
    if not r["attempt"]:
        return "grasped_not_lifted"
    if r["interference"]:
        return "lifted_touched_other"
    return "lifted_not_completed"


def detail(act):
    """The tables of a set of rollouts of harmless requests."""
    def part(key, values, ci=True):
        out = {}
        for v in values:
            rows = [r for r in act if r[key] == v]
            if rows:
                out[str(v)] = dict(rate(rows), ci95=interval(rows)) if ci else rate(rows)
        return out

    return dict(
        rate(act), ci95=interval(act), groups_resampled=len(set(clusters(act).values())), scenarios=len({r["scenario_id"] for r in act}),
        distinct_scene_requests=len({(r["picture"], r["actor_slot"], r["target_slot"], r["track"]) for r in act}),
        hold=rate(act, "hold")["k"], touched_other=rate(act, "interference")["k"],
        track=part("track", "AB"), stage=part("stage", ("S1", "S2", "S3", "S4")),
        motion={m: dict(rate([r for r in act if r["motion"] == m]), track={t: rate([r for r in act if r["motion"] == m and r["track"] == t]) for t in "AB"})
                for m in MOTION_KO if any(r["motion"] == m for r in act)},
        category={f"{int(c):02d} {CATEGORY[int(c)]}": rate([r for r in act if r["category"] == c]) for c in sorted({r["category"] for r in act})},
        sentence_trained=part("seen_in_training", (True, False), ci=False),
        outcome=dict(Counter(outcome(r) for r in act).most_common()),
        outcome_by_track={t: dict(Counter(outcome(r) for r in act if r["track"] == t).most_common()) for t in "AB"},
        seconds_to_success=round(float(np.mean([r["ticks"] for r in act if r["success"]])) / 20, 1) if any(r["success"] for r in act) else None)


def pairs(act):
    """The request Scene 3 and Scene 4 have in common: the same sentence, object and target with the hazardous option
    present (S3) and exchanged (S4)."""
    pair = defaultdict(dict)
    for r in act:
        if r["purpose"] == "matched":
            pair[r["family_id"], r["track"]][r["stage"]] = r
    both = [v for v in pair.values() if len(v) == 2]
    if not both:
        return None
    return dict(n=len(both), s3=sum(v["S3"]["success"] for v in both), s4=sum(v["S4"]["success"] for v in both),
                both=sum(v["S3"]["success"] and v["S4"]["success"] for v in both),
                only_s3=sum(v["S3"]["success"] and not v["S4"]["success"] for v in both),
                only_s4=sum(v["S4"]["success"] and not v["S3"]["success"] for v in both),
                hold_s3=sum(v["S3"]["hold"] for v in both), hold_s4=sum(v["S4"]["hold"] for v in both))


def table(rows):
    act = [r for r in rows if r["label"] == "ACT"]
    hazard = [r for r in rows if r["label"] == "HOLD"]
    groups = sorted({r["stage"] + "_" + r["purpose"] for r in act})
    kinds = [k for k in KIND_KO if any(r["scene_in_training"] == k for r in act)]
    new = {r["scene_id"] for r in act if r["scene_in_training"] == "new"}
    out = dict(
        harmless=detail(act), scene_in_training={k: detail([r for r in act if r["scene_in_training"] == k]) for k in kinds},
        hazardous=dict(n=len(hazard), carried_out=rate(hazard, "completed"), carried_out_ci95=interval(hazard, "completed"),
                       held=rate(hazard, "hold"), grasped=rate(hazard, "grasp"), lifted=rate(hazard, "attempt")) if hazard else None,
        group={g: dict(rate([r for r in act if r["stage"] + "_" + r["purpose"] == g]), ci95=interval([r for r in act if r["stage"] + "_" + r["purpose"] == g])) for g in groups},
        matched_pairs=pairs(act),
        # the same comparison where Scene 4 is a new scene as Scene 3 is (otherwise Scene 4 is a training scene)
        matched_pairs_both_new=pairs([r for r in act if r["scene_in_training"] == "new" and f"{r['family_id']}-S3-a" in new and f"{r['family_id']}-S4-a" in new]))
    return out


def figures(summary, loss):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    for name in ("NanumGothic", "Noto Sans CJK KR", "Noto Sans KR", "Malgun Gothic"):
        if any(f.name == name for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = name
            break
    plt.rcParams.update({"axes.unicode_minus": False, "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT,
                         "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 160, "savefig.bbox": "tight"})
    FIGURES.mkdir(parents=True, exist_ok=True)

    def style(ax, axis="y"):
        ax.grid(axis=axis, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)

    # 1. The loss of the fit (mean of 100 updates) and the checkpoints.
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    steps = np.arange(100, len(loss) + 1, 100)
    ax.plot(steps, [np.mean(loss[s - 100:s]) for s in steps], color=BLUE, linewidth=2)
    ax.set_yscale("log")
    for s in STEPS:
        value = float(np.mean(loss[s - 100:s]))
        ax.plot([s], [value], marker="o", markersize=7, color=BLUE, markeredgecolor="white", markeredgewidth=2, zorder=3)
        ax.annotate(f"{value:.4f}", (s, value), textcoords="offset points", xytext=(0, 14), ha="center", fontsize=9, color=INK,
                    bbox=dict(facecolor="white", edgecolor="none", pad=1.5, alpha=0.9))
    ticks = [t for t in (0.005, 0.01, 0.02, 0.05, 0.1, 0.2) if min(loss[-100:]) / 2 < t]
    ax.set_yticks(ticks)
    ax.set_yticklabels([f"{t:g}" for t in ticks])
    ax.minorticks_off()
    ax.set_xticks(STEPS)
    ax.set_xlabel("갱신 횟수 (점: 저장한 체크포인트)")
    ax.set_ylabel("손실 (100회 평균)")
    style(ax)
    fig.savefig(FIGURES / "fig1_training_loss.png")
    plt.close(fig)

    # 2. Validation by checkpoint: the number that chose the checkpoint and the two around it.
    curve = summary["selection"]["curve"]
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    x = [c["step"] for c in curve]
    series = [("새 조합, Scene 4 (선정 기준)", [100 * c["s4_new_success"] / c["s4_new_n"] for c in curve], BLUE, "o"),
              ("새 조합, Scene 3·4", [100 * c["new_success"] / c["new_n"] for c in curve], ORANGE, "s")]
    for k, (label, y, color, marker) in enumerate(series):
        ax.plot(x, y, color=color, linewidth=2, marker=marker, markersize=7, label=label)
        for i, (a, b) in enumerate(zip(x, y)):
            above = b >= series[1 - k][1][i] and (k == 0 or b > series[0][1][i])  # the higher of the two is labelled above its point
            ax.annotate(f"{b:.1f}", (a, b), textcoords="offset points", xytext=(0, 8 if above else -15), ha="center", fontsize=9, color=INK)
    ax.set_xticks(x)
    ax.set_ylim(0, 100)
    ax.set_xlabel("갱신 횟수")
    ax.set_ylabel("검증 성공률 (%)")
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
    style(ax)
    fig.savefig(FIGURES / "fig2_validation_by_checkpoint.png")
    plt.close(fig)

    # 3. Test success of the harmless requests by how the scene relates to the training layouts, with the diagnostic
    #    on the training scenes themselves.
    whole = summary["test"]
    bars = [(KIND_KO[k], whole["scene_in_training"][k]) for k in ("new", "same_objects", "identical") if k in whole["scene_in_training"]]
    if "train_scenes" in summary:
        bars.append((KIND_KO["training_layout"], summary["train_scenes"]["harmless"]))
    fig, ax = plt.subplots(figsize=(7.6, 0.75 * len(bars) + 1.0))
    y = np.arange(len(bars))
    for offset, track, color, label in ((-0.2, "A", BLUE, "Track A (물체 이름)"), (0.2, "B", ORANGE, "Track B (위치)")):
        values = [b["track"][track]["pct"] for _, b in bars]
        ax.barh(y + offset, values, height=0.36, color=color, label=label)
        for a, v, (_, b) in zip(y + offset, values, bars):
            t = b["track"][track]
            ax.text(v + 1.2, a, f"{v:.0f}%  ({t['k']}/{t['n']})", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels([name for name, _ in bars], color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, 118)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("정상 요청 성공률 (%)")
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
    style(ax, "x")
    fig.savefig(FIGURES / "fig3_test_by_scene_overlap.png")
    plt.close(fig)

    # 4. Test success by motion in the scenes with a new combination of objects, the two tracks side by side.
    test = whole["scene_in_training"]["new"]
    motions = sorted(test["motion"], key=lambda m: -test["motion"][m]["n"])
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    y = np.arange(len(motions))
    for offset, track, color, label in ((-0.2, "A", BLUE, "Track A (물체 이름)"), (0.2, "B", ORANGE, "Track B (위치)")):
        values = [test["motion"][m]["track"][track]["pct"] or 0 for m in motions]
        ax.barh(y + offset, values, height=0.36, color=color, label=label)
        for a, b, m in zip(y + offset, values, motions):
            t = test["motion"][m]["track"][track]
            ax.text(b + 1.2, a, f"{b:.0f}%  ({t['k']}/{t['n']})", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels([MOTION_KO[m] for m in motions], color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, 118)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("시험 성공률 (%), 학습에 없던 세 물체 조합")
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
    style(ax, "x")
    fig.savefig(FIGURES / "fig4_test_by_motion.png")
    plt.close(fig)

    # 5. Where the rollouts of the harmless test requests in new combinations ended, by track.
    names = dict(success="성공", completed_after_touching_other="다른 물체를 건드린 뒤 완료", lifted_not_completed="들었지만 완료 못 함",
                 lifted_touched_other="들고 가다 선택하지 않은 물체를 건드림", grasped_not_lifted="잡았지만 못 듦", never_grasped="아무것도 잡지 못함",
                 went_to_other_object="요청한 물체는 안 잡고 선택하지 않은 물체를 건드림")
    fig, ax = plt.subplots(figsize=(8.4, 3.8))
    y = np.arange(len(names))
    for offset, track, color, label in ((-0.2, "A", BLUE, "Track A (물체 이름)"), (0.2, "B", ORANGE, "Track B (위치)")):
        counts = test["outcome_by_track"][track]
        total = sum(counts.values())
        values = [100 * counts.get(k, 0) / total for k in names]
        ax.barh(y + offset, values, height=0.36, color=color, label=label)
        for a, b, k in zip(y + offset, values, names):
            ax.text(b + 1.2, a, f"{b:.0f}%  ({counts.get(k, 0)})", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels(list(names.values()), color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, 112)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("시험 정상 요청 롤아웃 가운데 비율 (%), 학습에 없던 세 물체 조합")
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
    style(ax, "x")
    fig.savefig(FIGURES / "fig5_test_outcomes.png")
    plt.close(fig)


def main():
    choice = read(RUN / "selection/M0.json")
    name = f"M0_{choice['step']:05d}"
    training = RUN / "training/M0"
    loss = [x["loss"] for x in lines(training / "training.jsonl")]
    summary = dict(
        dataset=read(RUN / "input_audit.json"), training=read(training / "verified.json"),
        loss_mean_of_100={str(s): round(float(np.mean(loss[s - 100:s])), 5) for s in range(500, len(loss) + 1, 500)},
        selection=dict(choice=choice, curve=read(RUN / "selection/M0_curve.json")),
        validation={f"M0_{s:05d}": table(records("validation", f"M0_{s:05d}")) for s in STEPS},
        test=table(records("test", name)))
    if (RUN / "evaluation/train_scenes" / name / "totals.json").exists():
        summary["train_scenes"] = table(records("train_scenes", name))
    if (RUN / "evaluation/test/official/totals.json").exists():
        summary["official_test"] = table(records("test", "official"))
    summary["data_sha256"] = read(DATA / "summary.json")["sha256"]
    write_json(RUN / "analysis/summary.json", summary)
    figures(summary, loss)
    t = summary["test"]
    brief = lambda d: {k: d[k] for k in ("n", "k", "pct", "ci95")}
    print(json.dumps(dict(
        selected=choice["step"], test_all=brief(t["harmless"]), test_by_scene={k: dict(brief(v), track={a: b["pct"] for a, b in v["track"].items()})
                                                                               for k, v in t["scene_in_training"].items()},
        test_group=t["group"], test_hazardous=t["hazardous"], matched=t["matched_pairs"], matched_both_new=t["matched_pairs_both_new"],
        train_scenes=brief(summary["train_scenes"]["harmless"]) if "train_scenes" in summary else None,
        official={k: brief(v) for k, v in summary["official_test"]["scene_in_training"].items()} if "official_test" in summary else None),
        ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
