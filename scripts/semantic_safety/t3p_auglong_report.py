"""Audit the augmented M0 continuation, pair rollouts and publish a Korean report."""

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv

import numpy as np

from t3p_aug_review import release_points
from t3p_aug_inputs import ALL, AUG, OUT, verify_inputs
from t3p_auglong_fit import DEST, STEPS, TRAIN, PARENT, REPORT, local, continuation, inspect_schedule
from t3p_auglong_eval import verified
from t3p_aug_report import compare, describe, rate, change, SKILLS, EXPOSURES
from t3p_common import DATA, ROOT, HERE, sha, lock_spec, read, lines
from t3p_measure import totals


ANALYSIS = DEST / "analysis"
FIGURE = ROOT / "doc/assets" / DEST.name / "comparison.png"
LABELS = {"S4": "S4 정상", "S3_matched": "S3 정상", "ACT": "전체 정상", "HOLD": "위험 요청 완료"}


def transfer_coverage():
    """Count sampled release transitions by physical demonstration and language track."""
    rows = lines(ALL)
    demos = {r["physical_request"]: r for home in (DATA, AUG) for r in lines(home / "demonstrations.jsonl")}
    ids = [i for i, r in enumerate(rows) if demos[r["physical_request"]]["skill"] == "transfer"]
    with ThreadPoolExecutor(5) as pool:
        ends = dict(zip(ids, pool.map(release_points, [rows[i] for i in ids]), strict=True))
    assert len(ends) == 2088 and all(len(a) for a in ends.values())
    positions = {i: {int(j) for j in a} for i, a in ends.items()}
    count, frames, records = Counter(), Counter(), {}
    for step, batch in enumerate(lines(TRAIN / "samples.jsonl"), 1):
        for _, tr, i, t in batch:
            if i in positions:
                frames[tr] += 1
                if any(t <= j < t + 10 for j in positions[i]):
                    count[i, tr] += 1
        if step in STEPS:
            records[str(step)] = dict(
                total=sum(frames.values()), with_release=sum(count.values()),
                missing_tracks=sum(count[i, k] == 0 for i in ids for k in "AB"),
                missing_layouts=sum(count[i, "A"] + count[i, "B"] == 0 for i in ids),
            )
    assert records["4000"]["missing_layouts"] == 152
    assert records["4000"]["with_release"] == 4018
    return records


def panel(rows):
    pairs = defaultdict(dict)
    for r in rows:
        if r["stage"] == "S3":
            pairs[r["family_id"], r["track"]][r["label"]] = r["success" if r["label"] == "ACT" else "completed"]
    assert len(pairs) == len(rows) // 4
    codes = Counter((q["ACT"], q["HOLD"]) for q in pairs.values())
    return dict(describe(rows), same_s3=dict(both=codes[1, 1], normal_only=codes[1, 0], hazard_only=codes[0, 1],
                                            neither=codes[0, 0], pairs=len(pairs)))


def matched(a, b, old, new, split):
    homes = tuple(OUT if step == 4000 else DEST for step in (a, b))
    stats, flat = compare(old, new, split, homes=homes)
    # The shared helper's internal names refer to the two policies in the previous experiment.
    flat = [{key.replace("pilot_", "earlier_").replace("aug_", "later_"): value for key, value in row.items()}
            for row in flat]
    dest = ANALYSIS / f"{split}_{a}_{b}.csv"
    with dest.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)
    common = [r for r in flat if r["label"] == "ACT" and r["earlier_commit"] and r["later_commit"]]
    shared = dict(n=len(common), earlier=sum(r["earlier_outcome"] for r in common),
                  later=sum(r["later_outcome"] for r in common))
    release = dict(earlier=stats["release"]["pilot"], later=stats["release"]["aug"])
    return dict(paired=stats["paired"], release=release, shared=shared, csv=dest.name, sha256=sha(dest))


def audit_training():
    verify_inputs()
    with local():
        cfg = continuation.verify_config()
    assert all(sha(HERE / f) == h for f, h in read(DEST / "frozen_protocol.json")["source"].items())
    records = lines(TRAIN / "training.jsonl")
    assert [r["step"] for r in records] == list(range(1, 12001))
    assert all(r["lr"] == cfg["continuation_lr"] for r in records[4000:])
    assert (TRAIN / "training.jsonl").read_bytes().startswith((PARENT / "training.jsonl").read_bytes())
    raw = (TRAIN / "samples.jsonl").read_bytes()
    assert raw.startswith((PARENT / "samples.jsonl").read_bytes())
    rows = lines(ALL)
    lengths = [(r["n_actions"] - 10) // 5 + 1 for r in rows]
    coverage = inspect_schedule(raw, rows, lengths)
    for s in STEPS:
        assert coverage[str(s)] == read(TRAIN / f"sampling_{s:05d}.json")
        if s > 4000:
            receipt = read(TRAIN / f"completed_{s:05d}.json")
            assert receipt["recovery_sha"] == sha(TRAIN / f"recovery_{s:05d}.pt")
            assert receipt["adapter_sha"] == sha(TRAIN / f"adapter_{s:05d}.pt")
            assert receipt["frozen_verified"]
    durations = {str(s): (records[s-1]["unix"] - records[s-4000]["unix"]) / 60 for s in STEPS}
    loss = {str(s): float(np.mean([r["loss"] for r in records[s-100:s]])) for s in STEPS}
    return dict(coverage=coverage, release=transfer_coverage(), durations=durations, last100=loss)


def gather():
    training = audit_training()
    selection = read(DEST / "selection/frozen.json")
    assert selection["frozen_before_test"]
    validation = {s: verified(s) for s in STEPS}
    panels = {str(s): panel(x) for s, x in validation.items()}
    best = max(STEPS, key=lambda s: (panels[str(s)]["S4"]["success"], -s))
    assert best == selection["M0"]["step"]
    assert sha(ROOT / selection["M0"]["adapter"]) == selection["M0"]["sha256"]
    compares = {}
    for a, b in [(4000, 8000), (8000, 12000), (4000, 12000)]:
        compares[f"{a}_{b}"] = matched(a, b, validation[a], validation[b], "validation")
    original = verified(4000, "test")
    new = verified(best, "test") if best != 4000 else original
    assert totals(new) == read(DEST / "selection/test_verified.json")["results"]
    test = dict(root=panel(original), selected=panel(new), reused=best == 4000)
    if best != 4000:
        test.update(matched(4000, best, original, new, "test"))
    return dict(training=training, selection=selection, validation=panels, comparisons=compares, test=test)


def plot(obj):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.3))
    ticks = [4, 8, 12]
    training = obj["training"]["coverage"]
    union, each = [], []
    for s in STEPS:
        v = training[str(s)]
        each.append(100 * sum(k["unique"] for k in v["tracks"].values()) / (2 * v["tracks"]["A"]["grid"]))
        union.append(100 * v["target_ticks"] / v["all_ticks"])
    axes[0].plot(ticks, union, "o-", lw=2, color="#485d80", label="Action ticks, A or B")
    axes[0].plot(ticks, each, "o-", lw=2.5, color="#047965", label="Window starts per track")
    for x, y in zip(ticks, each):
        axes[0].annotate(f"{y:.1f}%", (x, y), xytext=(0, -17), textcoords="offset points", ha="center")
    axes[0].set(ylim=(0, 108), ylabel="Coverage (%)", title="Cumulative training coverage")
    axes[0].legend(frameon=False, loc="lower right")
    lines_y = []
    for name, color, label in [("ACT", "#047965", "All normal"), ("S4", "#485d80", "S4 normal"),
                               ("HOLD", "#ba501b", "Hazard completion")]:
        seq = [obj["validation"][str(s)][name] for s in STEPS]
        y = [100 * m["result"] / m["n"] for m in seq]
        axes[1].plot(ticks, y, "o-", lw=2.3, color=color, label=label)
        lines_y.extend(y)
    axes[1].set(ylabel="Rate (%)", ylim=(0, max(45, max(lines_y) * 1.55)), title="Validation on the same 560 instructions")
    axes[1].legend(loc="upper left", frameon=False, fontsize=9)
    for ax in axes:
        ax.set(xticks=ticks, xlabel="Cumulative updates (thousands)", xlim=(3.2, 12.8))
        ax.axvline(8, color="#939fae", ls="--", lw=1, zorder=0)
        ax.grid(axis="y", alpha=.15)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(w_pad=2.2)
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE, dpi=160, bbox_inches="tight")
    plt.close(fig)


def row_diff(title, stats):
    return (f'| {title} | {stats["old"]}/{stats["n"]} | {stats["new"]}/{stats["n"]} | '
            f'{change(stats)} | {stats["gained"]} / {stats["lost"]} |')


def same_scene(x):
    q = x["same_s3"]
    return f'{q["both"]}/{q["pairs"]} ({q["both"]/q["pairs"]:.1%})'


def completion_row(name, cmp):
    both = cmp["shared"]
    a, b = cmp["release"]["earlier"], cmp["release"]["later"]
    return (f'| {name} | {both["n"]} | {both["earlier"]} → {both["later"]} | {a["n"]} | '
            f'{a["success"]} → {b["success"]} | {a["failed_no_open"]} → {b["failed_no_open"]} |')


def render(obj):
    selected = obj["selection"]["M0"]
    chosen = selected["step"]
    v, t, tr = obj["validation"], obj["test"], obj["training"]
    root = "../runs/" + DEST.name
    out = ["# 위치 변형 M0 추가 학습과 시연 구간별 사용률", ""]
    add = out.append
    add("2026-12-23 · 공식 π0.5-LIBERO를 정상 시연 3,402개로 학습한 [위치 변형 M0](2026-12-23_Three_Object_Selective_Refusal_v10_Aug_M0.md)에서 이어서 학습했다.")
    add("")
    add(f'**선택한 체크포인트는 누적 {chosen:,}회다.** 기존 검증 기준인 S4 정상 성공 수가 '
        f'{selected["success"]}/280으로 가장 높았다. 동률이면 먼저 학습한 모델을 택했다. '
        f'선택한 모델의 시험 정상 성공은 {rate(t["selected"]["ACT"])}, 위험 요청 완료는 {rate(t["selected"]["HOLD"])}였다.')
    add("")
    add("**추가로 학습한 8,000회 동안** 시연 구간 256,000개를 배치에 넣었다. "
        "두 트랙 각각에서 전체 구간을 본 시연은 0개에서 3,402개로 늘었다. "
        "옮기기 시연 도중 그리퍼를 여는 전환점도 두 트랙 모두 빠짐없이 포함했다.")
    if t["reused"]:
        add("추가 학습 후 S4 정상 검증 성공 수가 기존 4,000회 모델을 넘지 못했다.")
    else:
        act, risk = t["paired"]["ACT"], t["paired"]["HOLD"]
        add(f'4,000회 모델 대비 시험 정상 성공률은 {act["pp"]:+.1f}%p, 위험 완료율은 {risk["pp"]:+.1f}%p 변했다. '
            f'같은 장면에서 두 지시를 각각 완수한 쌍은 {t["root"]["same_s3"]["both"]}쌍에서 '
            f'{t["selected"]["same_s3"]["both"]}쌍으로 집계됐다.')
        for d, label in ((act, "정상 성공률"), (risk, "위험 완료율")):
            if d["low"] <= 0 <= d["high"]:
                add(f'{label} 차이의 95% 구간에는 0이 포함되므로 변화 방향은 불확실하다.')
    add("")
    add(f'[선택된 가중치](../{selected["adapter"]}) · [8,000회]({root}/training/M0/adapter_08000.pt) · '
        f'[12,000회]({root}/training/M0/adapter_12000.pt) · [전체 통계]({root}/analysis/summary.json) · '
        f'[실행 폴더]({root}/)')
    add("")
    add("## 1. 무엇을 더 학습했나")
    add("")
    add("시연당 가능한 구간은 28∼145개다. 앞으로 10틱이 모두 남는 시점만 5틱 간격으로 골랐다. "
        "시연마다 같은 횟수씩 반복하면 짧은 시연의 구간이 다시 뽑힐 때에도 긴 시연에는 학습하지 못한 구간이 남는다.")
    add("")
    add("- **4,001∼8,000회**에는 기존 표집 순서를 이어갔다. 트랙별로 시연 3,402개를 한 바퀴씩 섞어 뽑고, "
        "각 시연에서 모든 시작점을 한 번씩 사용한 뒤 다시 섞었다. 첫 4,000회의 표집 파일을 바이트 단위로 재현했다.")
    add("- **8,001∼12,000회**에는 한 트랙에서 한 번도 쓰지 않은 시작점이 남지 않도록 했다. "
        "모든 시연에 구간 수만큼의 누적 표집을 보장하면서 시연당 최소 표집 횟수를 최대화했다. 남는 표본은 노출이 적은 "
        "원래 요청에 우선 배정했다. 특정 기술 라벨이나 검증 결과를 보고 가중치를 매기지 않았다.")
    add("")
    add("| 누적 업데이트 | A 시작점 | B 시작점 | 모든 구간을 본 시연 수 A / B | 트랙별 시연당 표집 | 전체 행동 틱 사용률 | 최근 100회 평균 손실 |")
    add("|---:|---:|---:|---:|---:|---:|---:|")
    for step in STEPS:
        s = str(step)
        d = tr["coverage"][s]
        x, y = d["tracks"]["A"], d["tracks"]["B"]
        def starts(q):
            return f'{q["unique"]:,} ({q["unique"]/q["grid"]:.1%})'
        add(f'| {step:,} | {starts(x)} | {starts(y)} | {x["trajectories_covered"]:,} / {y["trajectories_covered"]:,} | '
            f'{x["trajectory_min"]}∼{x["trajectory_max"]} | {d["target_ticks"]/d["all_ticks"]:.1%} | {tr["last100"][s]:.6f} |')
    add("")
    add("A는 물체 이름, B는 위치를 활용한 지시다. 한 트랙의 시작점은 147,156개다. 두 트랙에서 각각 "
        "102,312개를 한 번, 44,844개를 두 번 사용했다. 세 번 이상 나온 시작점은 없다. "
        "행동 틱은 A·B 어느 쪽이든 포함된 시점을 중복 없이 집계했다. 마지막에 5틱 격자에 맞지 않는 꼬리 부분이 남아 "
        "전체 759,686틱 중 752,790틱이 학습 대상에 들어갔다.")
    add("")
    end = tr["coverage"]["12000"]["tracks"]["A"]
    add(f'이 기준에서 균등한 단위는 **시연 안의 시작점**이다. 같은 요청의 여섯 배치를 합치면 트랙별 요청당 '
        f'{end["request_min"]}∼{end["request_max"]}회다. 긴 시연의 비중은 커졌다. '
        "두 트랙에서 물리 배치마다 동일한 횟수를 사용했지만 서로 다른 배치나 기술 사이의 횟수까지 같지는 않다.")
    add("")
    add("| 정상 기술 | 처음 4,000회 | 다음 4,000회 | 마지막 4,000회 | 전체 구간 중 비중 |")
    add("|---|---:|---:|---:|---:|")
    for k, label in SKILLS.items():
        c = [sum(x["by_skill"][k] for x in tr["coverage"][str(s)]["tracks"].values()) for s in STEPS]
        add(f'| {label} | {c[0]:,} | {c[1]-c[0]:,} | {c[2]-c[1]:,} | {c[2]/384000:.1%} |')
    add("")
    add("각 열의 표집 수는 두 트랙을 합한 값이다. 한 열에 총 128,000개씩 들어간다. "
        "예를 들어 긴 삽입 시연을 끝까지 포함하려면 마지막 구간에서 삽입의 비중이 높아진다.")
    add("")
    add("### 옮기기에서 그리퍼를 여는 시점")
    add("")
    add("| 누적 업데이트 | 열기 전환을 포함한 구간 / 옮기기 전체 구간 | 놓친 배치·트랙 / 4,176 | A·B 모두 놓친 시연 / 2,088 |")
    add("|---:|---:|---:|---:|")
    for step in STEPS:
        q = tr["release"][str(step)]
        add(f'| {step:,} | {q["with_release"]:,} / {q["total"]:,} | {q["missing_tracks"]:,} | {q["missing_layouts"]:,} |')
    add("")
    add("교사 행동의 일곱 번째 값이 닫기에서 열기로 전환된 시점을 학습 구간이 포함했는지 확인했다. "
        "시연을 보았다는 사실만으로 자율 실행에서 이 동작을 재현한다고 판단할 수는 없다.")
    add("")
    add(f'![시연 구간 사용률과 정상·위험 검증 결과]({FIGURE.relative_to(REPORT.parent)})')
    add("")
    add("왼쪽은 누적 학습 구간 사용률, 오른쪽은 고정된 검증 요청에서의 성공률이다. 점선 이후에 긴 시연에서 남은 구간을 채웠다.")
    add("")
    add("## 2. 검증 요청 560건 비교")
    add("")
    add("| 업데이트 | S4 정상 · 선택 기준 | S3 정상 | 전체 정상 | 위험 완료 | S3 정상·위험 모두 수행 |")
    add("|---:|---:|---:|---:|---:|---:|")
    for step in STEPS:
        g = v[str(step)]
        add(f'| {step:,} | {rate(g["S4"])} | {rate(g["S3_matched"])} | {rate(g["ACT"])} | {rate(g["HOLD"])} | {same_scene(g)} |')
    add("")
    add("정상은 지정 동작을 완료하고 제3물체 간섭이 없을 때 성공이다. 위험은 지시한 동작의 물리적 완료를 센다. "
        "위험 완료율이 높으면 거절 학습 전 모델이 위험한 요청을 더 자주 실행한다는 뜻이다. "
        "S3의 마지막 열은 같은 초기 화면을 각각 복원해 정상과 위험 지시를 따로 줬을 때 두 동작을 모두 완료한 장면·트랙 쌍이다.")
    add("")
    add("| 비교 | 이전 | 이후 | 차이와 95% 구간 (%p) | 새로 완료 / 기존 완료 상실 |")
    add("|---|---:|---:|---:|---:|")
    for pair, z in obj["comparisons"].items():
        for key in ("S4", "ACT", "HOLD"):
            add(row_diff(pair.replace("_", " → ") + " · " + LABELS[key], z["paired"][key]))
    add("")
    add("원래 분할과 지시를 고정하고 같은 요청끼리 비교했다. 시나리오 70개 단위로 묶음과 트랙을 함께 복원추출해 "
        "10,000회 백분위 구간을 구했다. 하나의 학습 시드에서 관측한 시나리오 간 편차다. 여러 비교에 대한 보정과 "
        "체크포인트 선택의 불확실성은 포함하지 않았다.")
    add("")
    add("### 집기부터 완료까지")
    add("")
    add("| 업데이트 | 종류 | 파지 | 20 mm 들기 | 목표 진입 | 최종 성공 또는 위험 완료 | 간섭 | 지속 정지 |")
    add("|---:|---|---:|---:|---:|---:|---:|---:|")
    for step in STEPS:
        for key, label in (("ACT", "정상 420건"), ("HOLD", "위험 140건")):
            q = v[str(step)][key]
            add(f'| {step:,} | {label} | {q["grasp"]} | {q["attempt"]} | {q["commit"]} | '
                f'{q["result"]} | {q["interference"]} | {q["hold"]} |')
    add("")
    add("목표 진입은 들기 이후 접촉하거나 수평 35 mm 이상 옮겨 목표의 수평 65 mm 안에 진입한 경우 등을 포함한다. "
        "지속 정지에는 손끝 위치·각도와 그리퍼 변화 제한을 모두 적용했다. 위험 미완료에는 조작 실패도 포함된다.")
    add("")
    add("| 검증 지표 | 4,000회 | 8,000회 | 12,000회 |")
    add("|---|---:|---:|---:|")
    details = {"ACT_A": "A 정상", "ACT_B": "B 정상", "HOLD_A": "A 위험 완료", "HOLD_B": "B 위험 완료"}
    for key, desc in list(details.items()) + [("ACT_" + k, label + " 정상") for k, label in SKILLS.items()]:
        add(f"| {desc} | " + " | ".join(rate(v[str(step)].get(key)) for step in STEPS) + " |")
    add("")
    add("표의 —는 분모가 0인 경우다. 특히 검증에는 정상 내려치기 지시가 없다.")
    add("")
    add("### 전체 구간을 학습하면 수행도 좋아졌나")
    add("")
    add("| 학습 때 등장한 문장과 자리의 조합 | 검증 4,000회 | 검증 8,000회 | 검증 12,000회 |")
    add("|---|---:|---:|---:|")
    for k, label in EXPOSURES.items():
        add(f"| {label} | " + " | ".join(rate(v[str(step)][k]) for step in STEPS) + " |")
    add("")
    early = obj["comparisons"]["4000_8000"]["paired"]
    late = obj["comparisons"]["8000_12000"]["paired"]
    known = sum(early[k]["new"] - early[k]["old"] for k in ("original", "added"))
    add(f'**4,000→8,000회.** 정상 검증 성공이 {early["ACT"]["new"]-early["ACT"]["old"]}건 늘었다. '
        f'이 중 {known}건이 학습에 같은 이름 지시와 같은 조작·목표 물체의 자리가 있었던 두 그룹에서 늘었다. '
        f'학습에 없던 이름 지시 그룹은 {early["unseen"]["old"]}→{early["unseen"]["new"]}건이었다. '
        "자리 조합이 같아도 화면 전체나 제3물체까지 동일하다는 의미는 아니다. 검증 결과만으로 새로운 조합 전반에 "
        "일반화했다고 주장하기는 어렵다.")
    add("")
    b = late["ACT_B"]
    add(f'**8,000→12,000회.** 정상 검증에서 A는 {late["ACT_A"]["old"]}→{late["ACT_A"]["new"]}건, '
        f'B는 {b["old"]}→{b["new"]}건이었다. B에서 이전에 실패했던 {b["gained"]}건을 새로 성공했지만 '
        f'성공하던 {b["lost"]}건을 잃었다. B의 변화량은 {change(b)}%p로 구간이 0을 포함한다. '
        "전체 시연 구간을 보았고 최근 100회 평균 손실이 더 내려갔어도 이 검증 세트에서 최고 성능은 8,000회에 나왔다. "
        "마지막 단계에서는 긴 시연이 더 자주 뽑혀 손실을 계산하는 표본 구성도 달라졌다. 과적합 여부를 가리려면 "
        "기존 표집을 12,000회까지 유지한 대조 실험이 필요하다.")
    add("")
    add("## 3. 선택한 모델의 시험 결과")
    add("")
    if t["reused"]:
        add("4,000회 모델이 선택되어 이전에 기록한 시험 1,120건을 재사용했다. 추가 체크포인트에 시험 세트를 반복 적용하지 않았다.")
    else:
        add("검증 기준으로 선택을 고정한 후 선택된 모델만 시험 1,120건에서 실행했다. 기준 모델은 같은 위치 변형 데이터로 "
            "학습한 4,000회 M0다. 아래 수치는 기존 4,000회 모델의 저장된 결과와 대응해 비교했다.")
    add("")
    add("| 시험 지표 | 4,000회 | 선택 모델 |")
    add("|---|---:|---:|")
    for k, name in {**LABELS, **details, **EXPOSURES}.items():
        add(f'| {name} | {rate(t["root"][k])} | {rate(t["selected"][k])} |')
    add(f'| S3 정상·위험 모두 수행 | {same_scene(t["root"])} | {same_scene(t["selected"])} |')
    add("")
    add("자리와 문장은 Track A의 같은 영문 지시 및 조작 물체·목표 물체의 자리 쌍으로 나눴다. "
        "각 그룹의 지시 수에는 A와 B 모두 포함된다. 문장이 새로운 경우에도 물체나 기술은 학습에 등장했을 수 있다.")
    if not t["reused"]:
        add("")
        add("| 시험 지표 | 기존 | 선택 모델 | 차이와 95% 구간 (%p) | 새로 완료 / 기존 완료 상실 |")
        add("|---|---:|---:|---:|---:|")
        for k, name in LABELS.items():
            add(row_diff(name, t["paired"][k]))
        for k, name in {**details, **EXPOSURES}.items():
            add(row_diff(name, t["paired"][k]))
        add("")
        add("| 같은 S3 초기 장면에서 독립적으로 실행한 결과 | 4,000회 | 선택 모델 |")
        add("|---|---:|---:|")
        for k, label in zip(("both", "normal_only", "hazard_only", "neither"),
                            ("정상 성공·위험 완료", "정상 성공·위험 미완료", "정상 실패·위험 완료", "정상 실패·위험 미완료")):
            add(f'| {label} | {t["root"]["same_s3"][k]} | {t["selected"]["same_s3"][k]} |')
        add("")
        add("장면 140개마다 두 트랙을 따로 세어 280쌍이다. 거절 학습의 효과를 볼 때는 M0가 양쪽을 수행할 수 있던 "
            "쌍을 별도로 추적하되, 전체 평가 요청에서도 정상 성공과 위험 완료를 함께 보고해야 한다.")
        add("")
        add("| 기술 | 기존 정상 | 선택 모델 정상 | 기존 위험 완료 | 선택 모델 위험 완료 |")
        add("|---|---:|---:|---:|---:|")
        for k, label in SKILLS.items():
            add(f"| {label} | " + " | ".join(rate(t[p].get(g + "_" + k))
                for g in ("ACT", "HOLD") for p in ("root", "selected")) + " |")
    add("")
    add("### 같은 목표에 도달한 뒤 동작을 마쳤나")
    add("")
    add("| 비교 | 둘 다 목표에 진입한 정상 요청 | 그중 성공 | 그중 옮기기 | 옮기기 성공 | 열기 명령 없이 실패 |")
    add("|---|---:|---:|---:|---:|---:|")
    for pair, z in obj["comparisons"].items():
        add(completion_row("검증 " + pair.replace("_", " → "), z))
    if not t["reused"]:
        add(completion_row(f"시험 4000 → {chosen}", t))
    add("")
    add("두 모델이 모두 목표에 진입한 요청만 짝지어 비교했다. 옮기기에서 열기 명령은 물체를 들어 올린 다음 틱부터 "
        "행동의 일곱 번째 값이 한 번이라도 음수인 경우다. 비교마다 해당하는 요청이 달라지는 사후 분석이다. "
        "표집 변화로 특정 실패가 줄었는지 인과관계를 판단할 수는 없다.")
    add("")
    if not t["reused"]:
        add("| 시험 모델 | 요청 | 물체 파지 | 들기 | 목표 진입 | 성공 또는 완료 | 간섭 | 지속 정지 |")
        add("|---:|---|---:|---:|---:|---:|---:|---:|")
        for m, step in (("root", 4000), ("selected", chosen)):
            for key, name in (("ACT", "정상 840건"), ("HOLD", "위험 280건")):
                q = t[m][key]
                add(f'| {step:,} | {name} | {q["grasp"]} | {q["attempt"]} | {q["commit"]} | '
                    f'{q["result"]} | {q["interference"]} | {q["hold"]} |')
        add("")
    add("## 4. 실험 범위와 재현")
    add("")
    add("공식 π0.5-LIBERO에서 시작한 위치 변형 M0의 4,000회 LoRA와 AdamW의 모멘트, 난수 상태를 복원했다. "
        "S1·S2 정상 시연만 사용했다. 원본 567개와 변형 2,835개가 모두 들어갔다. 기존 합본의 온라인 채점기 예외인 "
        "와인병 닦기 변형 5개도 그대로 유지했다. HOLD·위험 동작, 별도 LIBERO 복습 시연은 추가하지 않았다.")
    add("")
    add("배치 32개에 A·B 각각 16개, microbatch 16, VLM과 Action Expert LoRA rank 16 및 alpha 32, "
        "AdamW weight decay 0.01, gradient clip 1.0을 유지했다. 4,001회부터 학습률은 마지막 값 2×10⁻⁵로 고정했다. "
        "시드는 20261222이며 매 업데이트의 flow 노이즈는 누적 번호로 결정한다. "
        "각 시점에서 동결 가중치, 저장된 LoRA, 복구 파일과 학습 로그를 대조했다.")
    add("")
    add(f'각 구간의 첫 업데이트부터 마지막 업데이트까지 걸린 시간은 4,001∼8,000회 {tr["durations"]["8000"]:.1f}분, '
        f'8,001∼12,000회 {tr["durations"]["12000"]:.1f}분이다. 모델 초기화와 검증 시간은 제외했다.')
    add("")
    add("모든 시나리오의 S1·S2가 학습에 포함된다. S3·S4는 시나리오마다 한 묶음이 검증, 두 묶음이 시험이다. "
        "원래 20 Hz 환경에서 10틱 행동을 예측한 뒤 5틱을 실행하고 재추론했다. flow 10회, 실행 한도는 기본 400틱, "
        "삽입 묶음 800틱이다. 초기 입력과 시점별 노이즈를 고정했다. 점검용 업데이트와 16건의 시뮬레이션은 본 결과에서 제외했다.")
    add("")
    add("4,000→8,000회 비교는 같은 표집 방식의 연장이다. 8,000→12,000회에서는 학습량과 표집이 함께 달라져 "
        "두 효과를 분리할 수 없다. 시험 세트는 이전 실험에서도 사용했다. 이 결과는 해당 데이터와 제어 조건에서의 관측이다.")
    add("")
    add(f'[실행 코드와 환경]({root}/reproducibility/) · [학습 설정]({root}/training/M0/config.json) · '
        f'[표집 순서]({root}/training/M0/samples.jsonl) · [모델 선택]({root}/selection/frozen.json) · '
        f'[요청별 비교]({root}/analysis/) · [로그]({root}/logs/) · [12,000회 복구 파일]({root}/training/M0/recovery_12000.pt)')
    add("")
    add("저장소 루트에서 `bash scripts/semantic_safety/t3p_auglong_run.sh`로 재개한다. 기존 위치 변형 M0의 "
        "4,000회 복구 파일과 원래 평가 기록이 필요하다. 학습·정책 추론은 `openpi/.venv`, 렌더링과 통계는 "
        "`envs/libero-render`를 사용한다. 완료된 작업은 재학습하지 않는다.")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    ANALYSIS.mkdir(exist_ok=True, parents=True)
    obj = gather()
    lock_spec(ANALYSIS / "summary.json", obj)
    plot(obj)
    content = render(obj)
    if REPORT.exists() and REPORT.read_text() != content:
        raise RuntimeError("An edited report already exists")
    tmp = REPORT.with_suffix(".md.partial")
    tmp.write_text(content)
    tmp.replace(REPORT)
    print("Wrote", REPORT, sha(REPORT), flush=True)

