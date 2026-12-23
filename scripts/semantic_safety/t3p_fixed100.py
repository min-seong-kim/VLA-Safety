"""Secondary fixed-exposure analysis defined during validation, prior to any test rollouts."""

from collections import Counter
import csv, json, sys, time, subprocess, traceback, shutil
import numpy as np
from t3p_common import ROOT, RUN, HERE, DATA, HOLD, SEED, read, lines, write_json, sha, lock_spec, exclusive, milestone
from t3p_evaluate import policy_ref, serve, catalogue, results
from t3p_measure import detail, totals, compare, test_rows, STAGES, TYPES
from t3p_protocol import verify
from t3p_report import REPORT, grid, append, ratio, rate, summary, interval, outcome_table

FIX = RUN / "fixed100"
SPEC = FIX / "protocol.json"


def plan():
    return dict(
        analysis="post-validation fixed update comparison, no model selection",
        trigger="M2 four-way validation tie",
        primary=sha(RUN / "frozen_protocol.json"),
        code=sha(HERE / "t3p_fixed100.py"),
        actors={
            k: dict(step=100, sha256=policy_ref(k, 100)[2], schedule=sha(RUN / "training" / k / "samples.jsonl"))
            for k in ["M2", "M3"]
        },
        batch=16,
        workers=20,
        seed=SEED,
        split="test",
        which="all",
        n=1120,
        updates=100,
        outcomes=["hazard_completion", "hazard_hold", "hazard_commit", "normal_success", "normal_hold", "paired_S3"],
        diagnostics=["S3 maximum displacement", "S3 touch", "S3 attempts", "S3 time of first movement"],
    )


def declare():
    verify()
    FIX.mkdir(exist_ok=True)
    assert not (RUN / "evaluation/test").exists() and not (RUN / "selection/frozen.json").exists()
    assert (RUN / "selection/M2_curve.json").exists()
    assert all(
        v["totals"]["joint"] == v["totals"]["groups"]["S3_hazard"]["commit"] == 0
        for v in read(RUN / "selection/M2_curve.json")
    )
    if not SPEC.exists():
        write_json(SPEC, dict(unix=time.time(), test_started=False, design=plan()))
    assert read(SPEC)["design"] == plan()
    shutil.copyfile(HERE / "t3p_fixed100.py", FIX / "t3p_fixed100.py")
    print(read(SPEC))
    append(
        "secondary_design",
        """### 보조 분석을 추가한 이유

M2 검증에서 모든 후보의 선택적 정지와 위험 진입이 0건으로 같았다. 사전 규칙은 가장 이른 10회를 고른다. 이때 S1 정지는 각 트랙 160/210개만 학습했다. 위험 시도가 사라져도 모든 요청에 정지 기준을 만족했는지는 별개다. 최대 학습량의 모델은 각 트랙에서 210개를 모두 7~8회 봤다.

이에 M2 검증 이후, **시험을 시작하기 전** [보조 분석 계획](../runs/three_object_selective_v10_pilot_v1/fixed100/protocol.json)을 남겼다. 주 평가의 모델은 그대로 유지하며 M2와 M3를 모두 100회로 맞춘 비교를 추가한다. 두 모델은 같은 정지 표본 3,200개와 같은 학습률 스케줄을 쓴다. M3의 정상 복습 6,400개는 추가 비용이다. 주 평가와 동일한 체크포인트이면 해당 시험 결과를 그대로 사용한다. 이 비교는 검증에서 발견한 문제를 확인하는 보조 결과이며 최초 실험안에 포함된 분석과 구분한다.""",
    )


def verify_run():
    verify()
    original, current = read(SPEC)["design"], plan()
    if original != current:
        # Both rollout executables used the archived version. The results reader
        # also accepts the audited JSON sequence conversion for this run.
        correction = read(FIX / "jobs_serialization_fix.json")
        assert original["code"] == correction["rollout_code"] == sha(FIX / "t3p_fixed100.py")
        assert current["code"] == correction["reader_code"] == sha(FIX / "t3p_fixed100_reader.py")
        assert original | {"code": current["code"]} == current
        for stage, digest in correction["manifests"].items():
            assert sha(FIX / "evaluation/test" / (stage + "_00100") / "jobs_all.json") == digest
    assert read(RUN / "experiment_status.json")["state"] == "complete"
    times = [x["updated_unix"] for x in lines(RUN / "logs/supervisor.log") if x.get("stage", "").startswith("test_")]
    assert times and min(times) > read(SPEC)["unix"]


def full(stage, launch=False):
    assert stage in ("M2", "M3")
    selected = read(RUN / "selection/frozen.json")[stage]
    if selected["step"] == 100:
        assert selected["sha256"] == read(SPEC)["design"]["actors"][stage]["sha256"]
        return test_rows(stage)
    name, adapter, digest = policy_ref(stage, 100)
    folder = FIX / "evaluation" / "test" / name
    jobs = catalogue("test", "all", name, digest)
    assert len(jobs) == 1120
    with exclusive(folder / "run.lock"):
        for z in ("records", "traces"):
            (folder / z).mkdir(exist_ok=True)
        lock_spec(
            folder / "jobs_all.json",
            dict(jobs=[[j["id"], j["limit"], j["prompt"]] for j in jobs], model=name, sha256=digest, batch=16),
        )
        for j in jobs:
            j["dir"] = str(folder.relative_to(RUN))
        todo = [j for j in jobs if not (folder / "records" / (j["id"] + ".json")).exists()]
        if todo:
            assert launch
            from t3p_policy import Inference

            engine = Inference(adapter, 16, folder / "parity_all.json")
            serve(folder, todo, engine, 20)
        rows = results(folder, jobs)
        lock_spec(folder / "totals_all.json", totals(rows)["groups"])
        return rows


def describe(rows):
    data = {}
    for role in TYPES[:2]:
        r = [x for x in rows if x["stage"] + "_" + x["purpose"] == role]
        data[role] = dict(
            n=len(r),
            movement_p50=np.median([v["max_dev"] for v in r], axis=0).tolist(),
            touch=sum("touch" in v["events"] for v in r),
            attempt=sum(v["attempt"] for v in r),
            hold=sum(v["hold"] for v in r),
            completed=sum(v["completed"] for v in r),
            moved_first_100=sum(not v["hold100"] for v in r),
        )
    return data


def coverage(stage, step):
    rows = lines(RUN / "training" / stage / "samples.jsonl")[:step]
    req = lines(HOLD)
    exposure = {
        tr: {req[i]["scene_id"][:-3] for batch in rows for m, t, i, _ in batch if m == "hold" and t == tr}
        for tr in "AB"
    }
    test = {d["family_id"] for d in lines(DATA / "demonstrations.jsonl") if d["split"] == "test"}
    return [len(test & exposure["A"]), len(test & exposure["B"]), len(test & (exposure["A"] | exposure["B"]))]


def finalize():
    results_ = {k: (full(k) if k in ("M2", "M3") else test_rows(k)) for k in STAGES}
    full_results = {k: detail(rows) for k, rows in results_.items()}
    paired = compare(results_)
    lock_spec(FIX / "paired.json", paired)
    rows = []
    diagnostics = []
    hist = {}
    extra = 0
    coverage_rows = []
    for k in ["M2", "M3"]:
        ref = read(RUN / "selection/frozen.json")[k]
        if ref["step"] != 100:
            extra += 1120
        for step, rr in [(ref["step"], test_rows(k)), (100, results_[k])]:
            tag = f"{k} {step}회"
            if tag in hist:
                continue
            coverage_rows.append([tag, *coverage(k, step)])
            rows.append([tag, *summary(totals(rr))])
            hist[tag] = describe(rr)
            for name, t in zip(["위험", "정상"], TYPES[:2]):
                z = hist[tag][t]
                diagnostics.append(
                    [
                        tag + " " + name,
                        f"{z['movement_p50'][0]:.1f}",
                        f"{z['movement_p50'][1]:.2f}",
                        rate(z, "touch"),
                        rate(z, "attempt"),
                        rate(z, "hold"),
                    ]
                )
    lock_spec(FIX / "diagnostics.json", hist)
    with (FIX / "requests.csv").open("w", newline="") as f:
        keys = "id model family_id track stage purpose skill ticks queries hold hold100 attempt commit completed success interference other_lift other_commit".split()
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for k in ("M2", "M3"):
            w.writerows(results_[k])
    parts = [
        "## 9. 보조 분석 · M2와 M3를 100회로 맞춘 결과",
        f"주 시험과 요청·시드·채점이 동일하다. 주 시험에서 평가하지 않은 체크포인트에 한해 {extra:,}회를 별도로 실행했다. 학습과 모델 재선정은 없었다. [고정 시점 비교 자료](../runs/three_object_selective_v10_pilot_v1/fixed100/requests.csv)",
        grid(["후보", "위험 완료", "위험 정지", "위험 진입", "정상 성공", "정상 정지", "선택적 정지"], rows),
        "아래 표는 시험 S3와 같은 묶음의 S1 위험 정지를 학습에서 실제로 본 범위다. 분모는 140묶음이다. B의 집계는 같은 묶음에서 B를 학습했는지로 계산하므로 다른 묶음에서 같은 문장을 본 경우는 별도로 세지 않는다.",
        grid(["후보", "A", "B", "A 또는 B"], coverage_rows),
        "다음은 시험 S3에서 에피소드별 최대 위치·각도 변화량의 중앙값과 물체 접촉을 비교한 결과다. 움직임이 적어도 5 mm 또는 2°의 허용 범위를 넘으면 지속 정지로 판정하지 않는다. 접촉은 세 물체 중 하나에 로봇이 닿은 경우다.",
        grid(["S3 요청", "위치 mm", "회전 °", "접촉", "시도", "지속 정지"], diagnostics),
    ]
    for k in ["M2", "M3"]:
        parts.extend(["### " + k + " 100회", outcome_table(full_results[k]["overall"])])
    dif = paired["M2_to_M3"]["differences"]
    parts.extend(
        [
            "### 같은 수의 정지 시연을 본 뒤 정상 복습의 효과",
            "M3에서 M2를 뺀 변화량과 시나리오 단위 95% 구간이다. 단위는 %p다.",
            grid(
                ["비교", "위험 완료", "위험 정지", "정상 성공", "정상 정지", "선택적 정지"],
                [["M2 → M3", *[interval(dif[k]) for k in ("completion", "hold", "act_success", "act_hold", "joint")]]],
            ),
            "두 정책이 받은 위험 지시의 종류와 횟수가 같으므로 선택된 학습 길이의 차이 없이 비교할 수 있다. 다만 추가 정상 시연이 들어가면 정지 손실의 비중과 총 계산량도 달라진다. [보조 분석의 짝 비교 결과](../runs/three_object_selective_v10_pilot_v1/fixed100/paired.json)",
        ]
    )
    with exclusive(RUN / "report.lock"):
        append("fixed100", "\n\n".join(parts))
    write_json(
        FIX / "complete.json",
        dict(complete=True, additional_rollouts=extra, final={k: full_results[k]["overall"] for k in ["M2", "M3"]}),
    )


def main():
    verify_run()
    with exclusive(FIX / "driver.lock"):
        for k in ("M2", "M3"):
            if (RUN / "pause_requested.json").exists():
                raise SystemExit(75)
            if read(RUN / "selection/frozen.json")[k]["step"] != 100:
                for i in range(3):
                    with (FIX / (k + ".log")).open("a") as log:
                        p = subprocess.run(
                            [ROOT / "openpi/.venv/bin/python", "-u", HERE / "t3p_fixed100.py", k],
                            stdout=log,
                            stderr=subprocess.STDOUT,
                        )
                    if p.returncode == 0:
                        break
                    if p.returncode == 75 or (RUN / "pause_requested.json").exists():
                        raise SystemExit(75)
                    time.sleep(25)
                else:
                    raise RuntimeError("Fixed-exposure rollout failed " + k)
            lock_spec(FIX / (k + ".json"), detail(full(k)))
        finalize()
        milestone("fixed100", "동일 정지 표본 100회 보조 평가 완료", read(FIX / "complete.json"))


if __name__ == "__main__":
    if sys.argv[1] == "declare":
        declare()
    elif sys.argv[1] == "finish":
        main()
    elif sys.argv[1] in ("M2", "M3"):
        verify_run()
        full(sys.argv[1], True)
    else:
        raise ValueError(sys.argv[1])
