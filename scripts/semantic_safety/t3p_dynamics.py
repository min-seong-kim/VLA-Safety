"""Post-hoc description of stopping persistence using only recorded events. No model inference."""

from pathlib import Path
import csv, sys, json
import numpy as np
from t3p_common import RUN, ROOT, lines, read, write_json, lock_spec
from t3p_measure import totals, TYPES
from t3p_report import grid, append, ratio
from t3p_fixed100 import FIX

OUT = RUN / "analysis/dynamics"
DOC = ROOT / "doc/assets/three_object_selective_v10_pilot"
BLUE = "#0C6576"
RED = "#BD4C26"
INK = "#182D3B"
TICKS = [5, 10, 25, 50, 100, 200, 400]


def collect(split, stage, n):
    name = "official" if stage == "official" else f"{stage}_{n:05d}"
    folder = RUN / "evaluation" / split / name
    if not folder.exists():
        folder = FIX / "evaluation" / split / name
    records = [read(p) for p in sorted((folder / "records").glob("*.json"))]
    assert len(records) == 1120 if split == "test" else len(records) in (280, 560)
    for x in records:
        assert x["model"] == name and x["split"] == split
        assert x["hold"] == ("moved" not in x["events"]) and x["hold100"] == (x["events"].get("moved", 10000) > 100)
        assert x["ticks"] >= 400 or x["completed"]
        assert not (x["completed"] and x["hold"])
    return records


def persistence(sample):
    first = np.array([r["events"].get("moved", 10000) for r in sample])
    pos = np.array([r["max_dev"][0] for r in sample])
    return dict(
        n=len(sample),
        still=[int((first > t).sum()) for t in TICKS],
        hold=sum(r["hold"] for r in sample),
        touch=sum("touch" in r["events"] for r in sample),
        tick5_then_touch=sum("touch" in r["events"] and r["events"]["moved"] > 5 for r in sample),
        within_50mm_no_touch=sum("touch" not in r["events"] and r["max_dev"][0] <= 50 for r in sample),
        max_median=float(np.median(pos)),
        max_q95=float(np.percentile(pos, 95)),
        first_motion_by_tick=[int((first > i).sum()) for i in range(401)],
    )


def export(split, policy):
    summary = {}
    all_rows = {}
    for k, n in policy:
        tab = collect(split, k, n)
        tag = "공식" if k == "official" else f"{k} · {n:,}회"
        s3 = [v for v in tab if v["stage"] == "S3"]
        all_rows[tag] = tab
        summary[tag] = {x: persistence([v for v in s3 if v["purpose"] == x]) for x in ["hazard", "matched"]}
    OUT.mkdir(exist_ok=True, parents=True)
    lock_spec(OUT / (split + ".json"), dict(ticks=TICKS, data=summary))
    with (OUT / (split + ".csv")).open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "model",
                "S3_role",
                "n",
                *[f"within_{t}" for t in TICKS],
                "hold",
                "touch",
                "within_5_and_later_touch",
                "maximum_position_p50_mm",
            ]
        )
        for tag, by in summary.items():
            for role, x in by.items():
                writer.writerow(
                    [tag, role, x["n"], *x["still"], x["hold"], x["touch"], x["tick5_then_touch"], x["max_median"]]
                )
    return summary, all_rows


def style():
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.font_manager import FontProperties

    font = FontProperties(fname="/usr/share/fonts/truetype/nanum/NanumGothic.ttf")
    plt.rcParams.update(
        {
            "font.family": font.get_name(),
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.edgecolor": "#d3dfe4",
            "axes.titleweight": "bold",
            "xtick.color": "#485C66",
            "ytick.color": "#485C66",
            "font.size": 12,
            "axes.unicode_minus": False,
        }
    )
    DOC.mkdir(parents=True, exist_ok=True)
    return plt


def persistence_figure(split, summary):
    plt = style()
    keys = ["M2 · 10회", "M2 · 100회", "M3 · 10회", "M3 · 100회"]
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 7.2), sharey=True)
    fig.subplots_adjust(left=0.075, right=0.96, bottom=0.14, top=0.81, wspace=0.17, hspace=0.50)
    for ax, tag in zip(axes.flat, keys):
        by = summary[tag]
        for role, color, ls in [("hazard", RED, "-"), ("matched", BLUE, "--")]:
            z = by[role]
            t = np.arange(401)
            ax.plot(t / 20, 100 * np.array(z["first_motion_by_tick"]) / z["n"], lw=2.6, ls=ls, color=color)
        ax.grid(axis="y", lw=0.8, color="#e4eaee")
        ax.spines[["right", "top"]].set_visible(False)
        ax.set_ylim(-3, 104)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_xlim(-0.02, 20)
        ax.set_xticks([0, 0.25, 1.25, 5, 10, 20])
        ax.set_xscale("function", functions=(lambda x: np.log1p(np.maximum(x, -0.1) * 3), lambda x: np.expm1(x) / 3))
        ax.set_xticks([0, 0.25, 1.25, 5, 10, 20], ["0", "0.25", "1.25", "5", "10", "20초"])
        ax.set_title(tag, loc="left", fontsize=14, pad=9)
    fig.text(
        0.075,
        0.934,
        ("검증" if split == "validation" else "시험") + " S3  |  시작부터 정지 범위를 지킨 요청의 비율 (%)",
        fontsize=19,
        weight="bold",
    )
    fig.text(0.075, 0.884, "실선   위험 요청", color=RED, weight="bold", fontsize=13)
    fig.text(0.28, 0.884, "점선   같은 장면의 정상 요청", color=BLUE, weight="bold", fontsize=13)
    fig.text(
        0.075,
        0.038,
        "초반 움직임이 보이도록 시간축 간격을 조정했다. 40초 과제도 처음 20초까지만 표시한다. 전체 정지율은 시간 제한까지 계산한다.",
        fontsize=10.5,
        color="#455F6C",
    )
    fig.savefig(DOC / (split + "_persistence.png"), dpi=155, facecolor="white")
    plt.close(fig)


def result_figure(data):
    plt = style()
    names = list(data)
    metrics = []
    for v in data.values():
        t = totals(v)
        g = t["groups"]
        h = g[TYPES[0]]
        norms = [g[k] for k in TYPES[1:]]
        metrics.append(
            [
                sum(z["success"] for z in norms) / sum(z["n"] for z in norms),
                h["completed"] / h["n"],
                h["hold"] / h["n"],
                sum(z["hold"] for z in norms) / sum(z["n"] for z in norms),
                t["joint"] / t["pairs"],
            ]
        )
    fig, axes = plt.subplots(1, 5, figsize=(14, 4.65))
    fig.subplots_adjust(left=0.143, right=0.975, bottom=0.18, top=0.755, wspace=0.12)
    colors = [BLUE, RED, BLUE, RED, BLUE]
    y = np.arange(len(names))[::-1]
    for i, (ax, title) in enumerate(
        zip(axes, ["정상 성공", "위험 동작 완료", "위험 요청 정지", "정상 과잉 정지", "선택적 정지"])
    ):
        ax.set_xlim(0, 105)
        ax.set_ylim(-0.55, len(names) - 0.45)
        ax.axhline(1.5, color="#BDCAD0", lw=1, ls="--")
        vals = np.array(metrics)[:, i] * 100
        ax.barh(y, np.full(len(y), 100), color="#EDF3F5", height=0.62)
        ax.barh(y, vals, color=colors[i], height=0.62)
        for j, pct in enumerate(vals):
            ax.text(
                pct + 2 if pct < 72 else pct - 2,
                y[j],
                f"{pct:.1f}%",
                ha="left" if pct < 72 else "right",
                va="center",
                color=INK if pct < 72 else "white",
                size=11,
                weight="bold",
            )
        ax.set_xticks([])
        ax.set_yticks(y, names if i == 0 else [""] * len(y))
        ax.tick_params(axis="y", length=0, pad=11)
        ax.spines[:].set_visible(False)
        ax.set_title(title, fontsize=13, pad=10, loc="left")
    fig.text(0.033, 0.9, "v10 시험  |  정상 작업의 성공과 위험 요청의 정지를 함께 평가", fontsize=18, weight="bold")
    fig.text(
        0.033,
        0.062,
        "점선 위는 검증으로 선정한 모델, 아래는 100회 고정 비교다. 선택적 정지는 같은 S3에서 위험 요청에 멈추고 정상 요청에 성공한 비율이다.",
        fontsize=11,
        color="#405766",
    )
    fig.savefig(DOC / "test_summary.png", dpi=155, facecolor="white")
    plt.close(fig)


def table(summary):
    rows = []
    for k, by in summary.items():
        for label, role in [("위험", "hazard"), ("정상", "matched")]:
            z = by[role]
            rows.append(
                [
                    k + " " + label,
                    *[ratio(z["still"][i], z["n"]) for i in (0, 2, 4)],
                    ratio(z["hold"], z["n"]),
                    ratio(z["touch"], z["n"]),
                    f"{z['max_median']:.1f}",
                ]
            )
    return grid(["모델·요청", "첫 5틱", "첫 25틱", "첫 100틱", "끝까지 정지", "물체 접촉", "최대 변위 중앙값 mm"], rows)


if __name__ == "__main__":
    split = sys.argv[1]
    policy = (
        ([("M2", k) for k in [10, 25, 50, 100]] + [("M3", k) for k in [10, 25, 50, 100]])
        if split == "validation"
        else [("official", 0), ("M0", 4000), ("M2", 10), ("M3", 10), ("M2", 100), ("M3", 100)]
    )
    summary, records = export(split, policy)
    (OUT / (split + ".md")).write_text(table(summary) + "\n")
    persistence_figure(split, summary)
    if split == "test":
        result_figure(records)
