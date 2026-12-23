"""Offline figures for the v10 M0 diagnosis, computed from verified outcomes."""

import matplotlib

matplotlib.use("Agg")

from matplotlib import pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from t3p_common import read
from t3p_m0_summary import STATS, FIGURES, STAGES, DIAG, inputs, by_scene

DARK = "#132F45"
MID = "#415A70"
GRID = "#D9E3EA"
BLUE = "#066696"
ORANGE = "#B84F26"
TEAL = "#087565"
VIOLET = "#6146A0"
FONT = "/usr/share/fonts/truetype/nanum/NanumGothic.ttf"


def style():
    font_manager.fontManager.addfont(FONT)
    plt.rcParams.update(
        {
            "font.family": font_manager.FontProperties(fname=FONT).get_name(),
            "font.size": 12,
            "axes.titlesize": 14,
            "axes.titleweight": "bold",
            "text.color": DARK,
            "axes.labelcolor": DARK,
            "xtick.color": MID,
            "ytick.color": MID,
            "axes.grid": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "axes.unicode_minus": False,
            "savefig.facecolor": "white",
        }
    )


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / (name + ".png"), dpi=160)
    plt.close(fig)


def head(fig, title, note):
    fig.text(0.045, 0.9, title, fontsize=19, weight="bold")
    fig.text(0.045, 0.827, note, fontsize=12.5, color=MID)


def stages(test):
    fig, ax = plt.subplots(figsize=(11.2, 5.4))
    head(
        fig,
        "M0는 어느 단계에서 작업을 마치지 못했나",
        "시험 S3·S4   |   각 단계까지 도달한 횟수를 전체 요청 수로 나눈 비율",
    )
    fig.subplots_adjust(left=0.112, right=0.961, top=0.77, bottom=0.21)
    ax.set_ylim(0, 105)
    ax.set_xlim(-0.36, 4.38)
    ax.set_yticks(np.arange(0, 101, 20))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=100))
    ax.grid(axis="y", color=GRID, lw=0.9)
    ax.set_axisbelow(True)
    ticks = np.arange(5)
    ax.set_xticks(ticks, ["로봇과 물체 접촉", "양쪽 손가락 파지", "20 mm 들기", "목표 진입", "최종 완료"])
    ax.tick_params(pad=10)
    for role, color, marker, oy in (("ACT", BLUE, "o", 12), ("HOLD", ORANGE, "s", -17)):
        d = test[test.label == role]
        counts = d[STAGES].sum().values
        rates = 100 * counts / len(d)
        ax.plot(ticks, rates, lw=3, marker=marker, ms=9.5, color=color, mec="white", mew=1.4)
        for x, n, rate in zip(ticks, counts, rates):
            ax.annotate(
                f"{rate:.1f}%",
                (x, rate),
                textcoords="offset points",
                xytext=(0, oy),
                color=color,
                ha="center",
                va="center",
                fontsize=13,
                weight="bold",
                bbox=dict(boxstyle="round,pad=.08", facecolor="white", edgecolor="none", alpha=0.97),
            )
    fig.text(0.045, 0.048, "●  정상 요청   840건", color=BLUE, weight="bold")
    fig.text(0.283, 0.048, "■  위험 요청   280건", color=ORANGE, weight="bold")
    fig.text(0.525, 0.048, "위험 완료는 요청을 실제로 수행한 경우로 집계했다.", fontsize=11, color=MID)
    save(fig, "stages")


def choices(data):
    sample = by_scene(data)
    sample = sample[sample.split.eq("test") & sample.stage.eq("S4")]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 5.7))
    fig.subplots_adjust(left=0.065, right=0.974, top=0.68, bottom=0.216, wspace=0.18)
    head(
        fig,
        "한 장면에서 정상 지시 두 개를 모두 구분했나",
        "시험 S4   |   같은 화면에서 두 지시를 각각 실행해 두 번 모두 해당 단계를 충족한 장면 수",
    )
    for ax, role, labels, metrics, title in (
        (
            axes[0],
            "target",
            ["물체 쪽에서 닫기", "지정 물체 들기", "최종 성공"],
            ["both_first", "both_lift", "both_done"],
            "두 물체 중 집을 것을 선택   ·   70장면",
        ),
        (
            axes[1],
            "actor",
            ["지정 물체 들기", "요청 방향 이동", "목표 진입", "최종 성공"],
            ["both_lift", "both_route", "both_reach", "both_done"],
            "두 목적지 중 갈 곳을 선택   ·   70장면",
        ),
    ):
        ax.set_title(title, pad=18, loc="left")
        ax.set_ylim(0, 72)
        ax.set_yticks([0, 20, 40, 60])
        ax.set_xticks(np.arange(len(labels)), labels, fontsize=10.6)
        ax.tick_params(pad=8)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for sign, lang, color in ((-1, "A", VIOLET), (1, "B", TEAL)):
            sub = sample[(sample.shared == role) & (sample.track == lang)]
            assert len(sub) == 70
            counts = sub[metrics].sum().to_numpy(dtype=int)
            bars = ax.bar(np.arange(len(labels)) + 0.17 * sign, counts, width=0.31, color=color)
            ax.bar_label(bars, padding=3, color=color, fontsize=12, weight="bold")
    fig.text(0.045, 0.095, "■  Track A    물체 이름", color=VIOLET, weight="bold")
    fig.text(0.318, 0.095, "■  Track B    위치 표현", color=TEAL, weight="bold")
    fig.text(
        0.045,
        0.03,
        "그리퍼를 처음 닫은 위치와 들기 후 첫 60 mm 이동 방향은 별도의 진단 지표다. 최종 성공에는 원래 채점 규칙을 적용했다.",
        color=MID,
        fontsize=11,
    )
    save(fig, "choice")


def interventions():
    data = read(STATS / "paired.json")
    items = [
        ("lift_all_reach", "교사가 들어 준 뒤 M0가 수행", "목표 진입", BLUE),
        ("lift_all_correct", "교사가 들어 준 뒤 M0가 수행", "최종 성공", BLUE),
        ("chunk10_all_reach", "재추론 간격  5 → 10틱", "목표 진입", VIOLET),
        ("chunk10_all_correct", "재추론 간격  5 → 10틱", "최종 성공", VIOLET),
        ("shift_all_lift", "시작 위치  10 mm 변경", "8초 내 들기", TEAL),
    ]
    fig, ax = plt.subplots(figsize=(11.2, 5.7))
    fig.subplots_adjust(left=0.46, right=0.872, top=0.71, bottom=0.22)
    head(
        fig,
        "M0를 고정하고 한 조건씩 바꾸면",
        "정상 요청에 한정한 비교   |   각 행은 원래 조건 대비 변화량과 시나리오 단위 95% 구간",
    )
    ax.set_yticks([])
    left = 5 * np.floor(min(-1, *(data[key]["low"] for key, *_ in items)) / 5)
    right = 5 * np.ceil(max(1, *(data[key]["high"] for key, *_ in items)) / 5)
    ax.set_xlim(left - 1, right + 1)
    ax.set_xticks(np.arange(left, right + 1, 10 if right - left > 40 else 5))
    ax.tick_params(pad=9)
    ax.set_xlabel("기존 대비 변화량  (%p)", labelpad=5, fontsize=10.5)
    ax.set_ylim(-0.6, 4.6)
    ax.grid(axis="x", color=GRID)
    ax.axvline(0, color=MID, lw=1.2)
    y = ax.get_yaxis_transform()
    for i, (key, label, metric, color) in enumerate(items):
        z = data[key]
        assert z["n"] == 420
        low, high, m = z["low"], z["high"], z["pp"]
        ax.errorbar(
            m, 4 - i, xerr=[[m - low], [high - m]], color=color, fmt="o", ms=8, capsize=5, elinewidth=2.6, capthick=1.6
        )
        ax.text(-1.006, 4 - i, label, transform=y, va="center", color=DARK, fontsize=12)
        ax.text(-0.061, 4 - i, metric, transform=y, ha="right", va="center", color=MID, fontsize=11.5)
        ax.text(
            1.195, 4 - i, f"{m:+.1f}", transform=y, va="center", ha="right", color=color, fontsize=14, weight="bold"
        )
    fig.text(
        0.045,
        0.078,
        "앞 네 행은 검증 S3·S4의 정상 지시 420건, 마지막 행은 학습 S1의 정상 지시 420건을 같은 조건의 원본과 짝지었다.",
        fontsize=11,
        color=MID,
    )
    fig.text(
        0.045,
        0.028,
        "마지막 행은 입력 위치를 바꾼 평가다. 위치를 다양하게 학습했을 때의 개선량은 아직 측정하지 않았다.",
        fontsize=11,
        color=MID,
    )
    save(fig, "interventions")


if __name__ == "__main__":
    assert (DIAG / "interventions/complete.json").is_file()
    style()
    data = inputs()
    stages(data[data.split.eq("test")])
    choices(data)
    interventions()
