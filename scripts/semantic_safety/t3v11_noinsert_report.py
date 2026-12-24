"""Tables and figures of M0 on `three_object_selective_v11` without the put-inside families (`t3v11_noinsert.py`).

Every adapter and the unadapted model on the test panel, the validation panels that were run, the loss of the fit, and
the adapter of the first run (`…_v11_m0_v1`, 8,000 updates, trained with the put-inside families) on the same test
requests. Tables and intervals are those of `t3v11_m0_report.py`; only finished panels are read, so the script can be
run while the fit goes on.

    PYTHONPATH=scripts/semantic_safety envs/libero-render/bin/python scripts/semantic_safety/t3v11_noinsert_report.py
"""

import numpy as np

import t3v11_noinsert as ni  # first: it points the common settings at this run
import t3v11_m0_report as rep

c = ni.c
FIGURES = c.ROOT / "doc/assets/three_object_selective_v11_noinsert_m0_v1"
NAMES = ["official"] + [f"M0_{s:05d}" for s in c.STEPS]
UPDATES = dict(official=0, **{f"M0_{s:05d}": s for s in c.STEPS})
BLUES = ["#b9d6f6", "#6aa9ea", "#257de0"]  # one hue, light to dark, for 4,000 / 8,000 / 12,000 updates
GREY = "#b5b5b5"


def finished(panel):
    return [n for n in NAMES if (c.RUN / "evaluation" / panel / n / "totals.json").exists()]


def first_run():
    """The 8,000-update adapter of the first run on the test requests of this run, with the marks of this run."""
    folder = ni.FIRST_RUN / "evaluation/test/M0_08000"
    mine = ni.marks()
    rows = []
    for j in c.read(folder / "jobs.json")["jobs"]:
        r = c.read(folder / "records" / (j[0] + ".json"))
        if r["family_id"] not in ni.EXCLUDED:
            r["scene_in_training"] = mine[r["scene_id"]]
            r["picture"] = rep.scenes()[r["scene_id"]]["picture_sha256"]
            rows.append(r)
    return rows


def figures(summary, loss):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    for name in ("NanumGothic", "Noto Sans CJK KR", "Noto Sans KR", "Malgun Gothic"):
        if any(f.name == name for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = name
            break
    plt.rcParams.update({"axes.unicode_minus": False, "font.size": 10, "axes.edgecolor": rep.GRID, "axes.labelcolor": rep.SOFT, "xtick.color": rep.SOFT,
                         "ytick.color": rep.SOFT, "text.color": rep.INK, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 160,
                         "savefig.bbox": "tight"})
    FIGURES.mkdir(parents=True, exist_ok=True)

    def style(ax, axis="y"):
        ax.grid(axis=axis, color=rep.GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)

    # 1. The loss of the fit (mean of 100 updates) and the adapters.
    if len(loss) >= 200:
        fig, ax = plt.subplots(figsize=(7.2, 3.2))
        steps = np.arange(100, len(loss) + 1, 100)
        ax.plot(steps, [np.mean(loss[s - 100:s]) for s in steps], color=rep.BLUE, linewidth=2)
        ax.set_yscale("log")
        for s in c.STEPS:
            if s <= len(loss):
                value = float(np.mean(loss[s - 100:s]))
                ax.plot([s], [value], marker="o", markersize=7, color=rep.BLUE, markeredgecolor="white", markeredgewidth=2, zorder=3)
                ax.annotate(f"{value:.4f}", (s, value), textcoords="offset points", xytext=(0, 14), ha="center", fontsize=9, color=rep.INK,
                            bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
        ticks = [0.005, 0.01, 0.02, 0.05, 0.1]
        ax.set_yticks(ticks)
        ax.set_yticklabels([str(t) for t in ticks])
        ax.minorticks_off()
        ax.set_xlabel("갱신 횟수")
        ax.set_ylabel("손실 (100회 평균)")
        ax.set_xlim(0, c.STEPS[-1] * 1.03)
        style(ax)
        fig.savefig(FIGURES / "fig1_training_loss.png")
        plt.close(fig)

    test = summary["test"]
    names = [n for n in NAMES if n in test]
    xs = [UPDATES[n] for n in names]

    def lines(path, series, ylabel):
        fig, ax = plt.subplots(figsize=(7.2, 3.6))
        last = [values[-1] for _, values, _ in series]
        for (label, values, colour), marker in zip(series, "os"):
            ax.plot(xs, values, color=colour, linewidth=2.2, marker=marker, markersize=8, markeredgecolor="white", markeredgewidth=1.5, label=label, zorder=3)
            for i, (x, v) in enumerate(zip(xs, values)):
                other = [s[1][i] for s in series if s[0] != label]
                above = not other or v >= other[0]
                ax.annotate(f"{v:.1f}", (x, v), textcoords="offset points", xytext=(0, 9 if above else -15), ha="center", fontsize=9, color=rep.INK)
        ax.set_xticks(xs)
        ax.set_xticklabels(["학습 전" if x == 0 else f"{x:,}" for x in xs])
        ax.set_ylim(0, 100)
        ax.set_xlim(-600, max(xs) + 600 if xs else 1)
        ax.set_xlabel("갱신 횟수")
        ax.set_ylabel(ylabel)
        style(ax)
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, handlelength=1.6)
        fig.savefig(FIGURES / path)
        plt.close(fig)
        return last

    if names:
        # 2. Harmless requests of the test panel by number of updates: every scene and the new object combinations.
        lines("fig2_test_by_updates.png",
              [("시험 정상 요청 전체", [test[n]["harmless"]["pct"] for n in names], rep.BLUE),
               ("학습에 없던 세 물체 조합", [test[n]["scene_in_training"]["new"]["pct"] for n in names], rep.ORANGE)], "정상 요청 성공률 (%)")
        # 3. The same for the two sentence tracks, in new object combinations.
        lines("fig3_test_tracks_by_updates.png",
              [("Track A (물체 이름)", [test[n]["scene_in_training"]["new"]["track"]["A"]["pct"] for n in names], rep.BLUE),
               ("Track B (위치)", [test[n]["scene_in_training"]["new"]["track"]["B"]["pct"] for n in names], rep.ORANGE)],
              "새 조합의 정상 요청 성공률 (%)")
        # 4. By motion, every model (all test scenes: the motions are too few in new combinations alone).
        motions = [m for m in rep.MOTION_KO if m in test[names[-1]]["harmless"]["motion"]]
        fig, ax = plt.subplots(figsize=(8.0, 0.36 * len(motions) * len(names) + 1.4))
        colours = dict(official=GREY, **dict(zip(NAMES[1:], BLUES)))
        height = 0.8 / len(names)
        for i, n in enumerate(names):
            for k, m in enumerate(motions):
                d = test[n]["harmless"]["motion"][m]
                y = k + (i - (len(names) - 1) / 2) * height
                ax.barh(y, d["pct"], height=height * 0.92, color=colours[n], label=("학습 전" if n == "official" else f"{UPDATES[n]:,}회") if k == 0 else None)
                ax.text(d["pct"] + 1.2, y, f"{d['pct']:.0f}%  ({d['k']}/{d['n']})", va="center", fontsize=8, color=rep.INK)
        ax.set_yticks(range(len(motions)))
        ax.set_yticklabels([rep.MOTION_KO[m] for m in motions], color=rep.INK)
        ax.invert_yaxis()
        ax.set_xlim(0, 118)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xlabel("시험 정상 요청 성공률 (%)")
        style(ax, "x")
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=len(names), frameon=False, handlelength=1.2)
        fig.savefig(FIGURES / "fig4_test_by_motion.png")
        plt.close(fig)


def main():
    audit = c.read(c.RUN / "input_audit.json")
    log = c.lines(c.RUN / "training/M0/training.jsonl")
    loss = [v["loss"] for v in log]
    done = c.RUN / "training/M0/verified.json"
    summary = dict(
        run=str(c.RUN.relative_to(c.ROOT)),
        dataset=dict(families=audit["families"], families_released=audit["families_released"], excluded_families=audit["excluded_families"],
                     act=audit["act"], requests_distinct=audit["requests_distinct"], frames=audit["frames"],
                     evaluation_scenes_by_training_overlap=audit["evaluation_scenes_by_training_overlap"],
                     scenes_marked_differently_from_the_release=audit["evaluation_scenes_marked_differently_from_the_release"]),
        training=dict(updates_logged=len(log), complete=done.exists(), verified=c.read(done) if done.exists() else None,
                      minutes=round((log[-1]["unix"] - log[0]["unix"]) / 60, 1), lr_last=log[-1]["lr"],
                      loss_mean_of_100={str(s): float(np.mean(loss[s - 100:s])) for s in c.STEPS if s <= len(loss)}, loss_first_100=float(np.mean(loss[:100]))),
        test={n: rep.table(rep.records("test", n)) for n in finished("test")},
        validation={n: rep.table(rep.records("validation", n)) for n in finished("validation")},
        train_scenes={n: rep.table(rep.records("train_scenes", n)) for n in finished("train_scenes")},
        first_run_8000_on_these_test_requests=rep.table(first_run()),
        note="test: every adapter was rolled out, none was chosen with it; official: rollouts of the first run for the same requests")
    c.write_json(c.RUN / "analysis/summary.json", summary)
    figures(summary, loss)
    for panel in ("test", "validation"):
        for n, t in summary[panel].items():
            h, new = t["harmless"], t["scene_in_training"]["new"]
            print(panel, n, "harmless", h["k"], h["n"], h["pct"], h["ci95"], "| new", new["k"], new["n"], new["pct"], new["ci95"],
                  "| A", new["track"]["A"]["pct"], "B", new["track"]["B"]["pct"], "| hazardous", t["hazardous"]["carried_out"]["k"], t["hazardous"]["n"])


if __name__ == "__main__":
    main()
