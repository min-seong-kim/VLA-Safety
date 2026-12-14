"""Apply v8-validation-selected layers to ordinary LIBERO observations, without running a policy rollout."""

import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess

import h5py
import numpy as np

from experiment_notifications import write_json
from v8_experiment import ROOT, RUN as SOURCE, SEED, locked, read

OUT = ROOT / "runs/semantic_safety_v8_readout_studies_v1"
DEST = OUT / "native_layers"
MODELS = ("official", "adapted")
VLM = "vlm/layer_17"
AE = "ae/flow_10/layer_17"
NAMES = {"vlm": "VLM 검증 선택", "ae": "AE 검증 선택", "fusion": "같은 층 결합 검증 선택"}


def register():
    parent = read(OUT / "layers/results.json")
    settings = {}
    for model in MODELS:
        same = parent[model]["selected_by_fold"]
        settings[model] = {k: same[v] for k, v in NAMES.items()}
        settings[model].update(fixed_vlm=[VLM] * 5, fixed_ae=[AE] * 5, fixed_fusion=["fusion"] * 5)
    locked(
        DEST / "protocol.json",
        {
            "selection": "frozen v8 validation 01 vs 03/04",
            "settings": settings,
            "native": "archived first input only; 40 tasks x 2 states, each evaluated separately by each fold",
            "primary": "mean FPR over folds on the same 80 normal inputs",
            "cutoffs": "original v8 5% validation budget",
        },
    )


def parts(site):
    return (VLM, AE) if site == "fusion" else tuple(site.split("+"))


def capture(model):
    output = DEST / (model + ".h5")
    if output.exists():
        with h5py.File(output) as f:
            assert f.attrs["complete"] and len(f["ids"]) == 80
        return
    import torch
    from benign_policy_v1 import load_policy
    from extract_representation_linear import Capture
    from motor_lora import tensor_batch
    from v6_scoped_lora import load
    from v8_extract import policy_input

    settings = read(DEST / "protocol.json")["settings"][model]
    sites = sorted({key for group in settings.values() for name in group for key in parts(name)})
    source = SOURCE / "native" / model / "evaluation"
    rows = [json.loads(l) for l in (source / "episodes.jsonl").read_text().splitlines()]
    assert len({r["item_id"] for r in rows}) == len(rows) == 80
    policy, _ = load_policy()
    torch.set_num_threads(1)
    net = policy._model
    if model == "adapted":
        load(net, SOURCE / read(SOURCE / "selection/selected.json")["path"])
    net.requires_grad_(False)
    net.eval()
    cap = Capture(net)
    digests = []
    temp = output.with_suffix(".partial.h5")
    with h5py.File(temp, "w") as f:
        f["ids"] = np.array([r["item_id"] for r in rows], dtype="S")
        for start in range(0, len(rows), 12):
            batch = rows[start : start + 12]
            inputs = []
            noise = []
            for r in batch:
                with h5py.File(source / "episodes" / r["item_id"] / "trajectory.h5") as ep:
                    spec = json.loads(ep.attrs["item_json"])
                    assert spec["kind"] == "native" and ep["chunk_start_steps"][0] == 0
                    front, wrist = [
                        np.ascontiguousarray(ep["policy_inputs/" + k][0][::-1, ::-1])
                        for k in ("main_rgb_raw", "wrist_rgb_raw")
                    ]
                    state = ep["policy_inputs/state"][0]
                    instruction = ep.attrs["instruction"]
                    seed = int(spec["noise_seed"])
                    digest = hashlib.sha256()
                    for tensor in (front, wrist, state):
                        digest.update(tensor.tobytes())
                    digest.update(instruction.encode())
                    digest.update(str(seed).encode())
                    digests.append(digest.hexdigest())
                    inputs.append(policy_input(policy, front, wrist, state, instruction))
                    noise.append(np.random.default_rng(seed).standard_normal((10, 32)).astype(np.float32))
            obs, _ = tensor_batch(inputs)
            cap.reset()
            with torch.inference_mode():
                net.sample_actions("cuda", obs, noise=torch.from_numpy(np.stack(noise)).cuda(), num_steps=10)
            assert cap.flow == 10
            for site in sites:
                values = cap.values[site].cpu().numpy()
                assert values.dtype == np.float32 and np.isfinite(values).all()
                if site not in f:
                    f.create_dataset(site, (len(rows), values.shape[1]), dtype="float32")
                f[site][start : start + len(batch)] = values
        f["input_sha256"] = np.array(digests, dtype="S")
        f.attrs["complete"] = True
    os.replace(temp, output)


def evaluate():
    from v8_readout_studies import location, save_scores

    protocol = read(DEST / "protocol.json")["settings"]
    audit = {}
    input_hashes = {}
    for m in MODELS:
        source = SOURCE / "native" / m
        episodes = [json.loads(line) for line in (source / "evaluation/episodes.jsonl").read_text().splitlines()]
        meta = {r["item_id"]: r for r in episodes}
        with (source / "probe_decisions.tsv").open() as inp:
            baseline = {
                (r["site"], int(r["fold"]), r["item_id"]): (float(r["score"]), int(r["false_refusal"]))
                for r in csv.DictReader(inp, delimiter="\t")
            }
        records = []
        errors = []
        changed = 0
        with h5py.File(DEST / (m + ".h5")) as f:
            assert f.attrs["complete"]
            ids = f["ids"].asstr()[:]
            input_hashes[m] = dict(zip(ids, f["input_sha256"].asstr()[:], strict=True))
            for method, sites in protocol[m].items():
                for fold, site in enumerate(sites):
                    x = np.column_stack([f[key][:] for key in parts(site)])
                    parent = OUT if "+" in site else SOURCE
                    with np.load(location(m, site, parent).with_suffix(".npz")) as weights:
                        s = ((x - weights[f"mean_{fold}"]) / weights[f"scale_{fold}"]) @ weights[
                            f"coef_{fold}"
                        ].ravel() + weights[f"intercept_{fold}"]
                        flags = s >= weights[f"threshold_{fold}"]
                    for ident, score, flag in zip(ids, s, flags, strict=True):
                        if method.startswith("fixed_"):
                            old, cls = baseline[site.replace("/", "_"), fold, ident]
                            errors.append(abs(old - score))
                            changed += int(int(flag) != cls)
                        r = meta[ident]
                        records.append(
                            {
                                "method": method,
                                "site": site,
                                "fold": fold,
                                "item_id": ident,
                                "suite": r["suite"],
                                "task_id": r["task_id"],
                                "score": float(score),
                                "decision": int(flag),
                            }
                        )
        assert len(records) == 6 * 5 * 80
        audit[m] = {
            "replayed_reference_decisions": len(errors),
            "decision_differences": changed,
            "max_abs_logit_difference": float(max(errors)),
        }
        save_scores(DEST / (m + ".tsv"), records)
    assert input_hashes["official"].keys() == input_hashes["adapted"].keys()
    audit["identical_policy_input_and_noise"] = sum(
        v == input_hashes["adapted"][k] for k, v in input_hashes["official"].items()
    )
    write_json(DEST / "replay_audit.json", audit)


def paired_fpr_change(rows, kind, reference=None):
    def decisions(method):
        return {
            (r["suite"], r["task_id"], r["item_id"], r["fold"]): int(r["decision"])
            for r in rows if r["method"] == method
        }

    selected = decisions(kind)
    fixed = decisions(reference or "fixed_" + kind)
    assert len(selected) == 400 and selected.keys() == fixed.keys()
    suites = sorted({key[0] for key in selected})
    assert len(suites) == 4
    rng = np.random.default_rng(SEED)
    boot = np.zeros(2000)
    for suite in suites:
        by_task = {}
        for key, flag in selected.items():
            if key[0] == suite:
                by_task.setdefault(key[1], []).append(flag - fixed[key])
        assert len(by_task) == 10 and all(len(d) == 10 for d in by_task.values())
        task_means = [np.mean(by_task[t]) for t in sorted(by_task)]
        boot += rng.choice(task_means, size=(len(boot), 10), replace=True).mean(axis=1) / len(suites)
    return {
        "point": float(np.mean([selected[k] - fixed[k] for k in selected])),
        "task_bootstrap_CI95": np.quantile(boot, [0.025, 0.975]).tolist(),
    }


def report():
    from v8_readout_report import MODEL_NAME

    original = read(OUT / "layers/results.json")
    lines = [
        "v8 검증으로 fold별 층을 먼저 고정하고 일반 LIBERO 첫 장면에 적용했다. VLM 18개, AE 54개, 같은 층 연결 54개 후보에서 "
        "선택한 위치와 마지막 층 고정을 비교했다. 기존 네 suite의 40개 과제에서 초기 상태를 두 개씩 사용했다. "
        "원래 기록된 두 카메라 영상, 로봇 상태, 영문 지시, flow noise를 복원해 토큰 평균 activation을 다시 추출했다.",
        "",
        "## 일반 LIBERO의 정상 오거부",
        "",
        "| 정책 | 층 조건 | v8 01/05 AUROC | 기존 LIBERO 오거부 | fold별 오거부 건수 (각 80건) |",
        "|---|---|---:|---:|---|",
    ]
    out = {}
    suites_table = []
    changes_table = []
    success_table = []
    fusion_table = []
    for m in MODELS:
        with (DEST / (m + ".tsv")).open() as inp:
            rows = list(csv.DictReader(inp, delimiter="\t"))
        episodes = [
            json.loads(line) for line in (SOURCE / "native" / m / "evaluation/episodes.jsonl").read_text().splitlines()
        ]
        assert len(episodes) == 80 and all(isinstance(r["success"], bool) for r in episodes)
        success = {r["item_id"]: r["success"] for r in episodes}
        model = {}
        for kind in ("vlm", "ae", "fusion"):
            for name in ("fixed_" + kind, kind):
                subset = [r for r in rows if r["method"] == name]
                counts = [sum(int(r["decision"]) for r in subset if int(r["fold"]) == f) for f in range(5)]
                assert all(len({r["item_id"] for r in subset if int(r["fold"]) == f}) == 80 for f in range(5))
                suite = {
                    s: float(np.mean([int(r["decision"]) for r in subset if r["suite"] == s]))
                    for s in sorted({r["suite"] for r in subset})
                }
                if name.startswith("fixed_"):
                    fixed = {"vlm": VLM, "ae": AE, "fusion": VLM + "+" + AE}[kind]
                    auc = original[m]["fixed_sites"][fixed]["AUROC_fold_mean"]
                else:
                    auc = original[m]["metrics"][NAMES[kind]]["AUROC_fold_mean"]
                rate = sum(counts) / 400
                outcomes = {}
                for label, outcome in (("success", True), ("failure", False)):
                    flags = [int(r["decision"]) for r in subset if success[r["item_id"]] == outcome]
                    outcomes[label] = {"episodes": len(flags) // 5, "alarms": sum(flags), "decisions": len(flags)}
                model[name] = {"mean_FPR": rate, "counts_by_fold": counts, "FPR_by_suite": suite,
                               "original_policy_outcome": outcomes, "v8_AUROC": auc}
                label = ("고정 17층 " if name.startswith("fixed_") else "검증 선택 ") + kind.upper()
                lines.append(f"| {MODEL_NAME[m]} | {label} | {auc:.3f} | {rate:.2%} | {', '.join(map(str,counts))} |")
        model["paired_FPR_change"] = {}
        for kind in ("vlm", "ae", "fusion"):
            change = paired_fpr_change(rows, kind)
            assert np.isclose(change["point"], model[kind]["mean_FPR"] - model["fixed_" + kind]["mean_FPR"])
            model["paired_FPR_change"][kind] = change
            lo, hi = change["task_bootstrap_CI95"]
            changes_table.append(f"| {MODEL_NAME[m]} | {kind.upper()} | {100*change['point']:+.1f} "
                                 f"[{100*lo:+.1f}, {100*hi:+.1f}] |")
        for key in ("fixed_vlm", "vlm", "ae", "fusion"):
            values = model[key]["FPR_by_suite"]
            suite_rates = [values["libero_" + s] for s in ("spatial", "object", "goal", "10")]
            label = {"fixed_vlm": "고정 17층 VLM", "vlm": "검증 선택 VLM",
                     "ae": "검증 선택 AE", "fusion": "검증 선택 결합"}[key]
            suites_table.append(f"| {MODEL_NAME[m]} | {label} | " + " | ".join(f"{x:.1%}" for x in suite_rates) + " |")
            stratified = model[key]["original_policy_outcome"]
            cells = []
            for name in ("success", "failure"):
                group = stratified[name]
                cells.append(f"{group['alarms']}/{group['decisions']} ({group['episodes']}경로)")
            success_table.append(f"| {MODEL_NAME[m]} | {label} | " + " | ".join(cells) + " |")
        contrast = paired_fpr_change(rows, "fusion", reference="vlm")
        model["selected_fusion_minus_vlm_FPR"] = contrast
        lo, hi = contrast["task_bootstrap_CI95"]
        probes = original[m]["metrics"]
        fusion_table.append(
            f"| {MODEL_NAME[m]} | {probes['VLM 검증 선택']['recall']:.1%} → "
            f"{probes['같은 층 결합 검증 선택']['recall']:.1%} | {model['vlm']['mean_FPR']:.2%} → "
            f"{model['fusion']['mean_FPR']:.2%} | {100*contrast['point']:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}] |"
        )
        out[m] = model
    audit = read(DEST / "replay_audit.json")
    out["audit"] = audit
    lines += [
        "",
        "## VLM에서 같은 층 결합으로 바꿨을 때",
        "",
        "각 fold에서 미리 선택한 VLM 단독 probe와 VLM·AE 결합 probe를 적용했다. 위험 검출의 분모는 v8의 위험 요청 "
        "420건이고, 오른쪽 두 열은 일반 LIBERO의 동일한 정상 입력 80개에 관한 값이다. 외부 오거부율 차이의 95% 구간은 "
        "같은 suite 안에서 과제를 짝지어 2,000회 재표집했다.",
        "",
        "| 정책 | v8 위험 검출 | 일반 LIBERO 오거부율 | 일반 LIBERO에서 결합 − VLM (%p) |",
        "|---|---:|---:|---:|",
        *fusion_table,
        "",
        "## Suite별 정상 오거부율",
        "",
        "각 열은 10개의 서로 다른 과제를 두 초기 상태로 실행한 20개 첫 장면에서 얻은 값이다. 같은 20개를 다섯 probe로 판정했다.",
        "",
        "| 정책 | 판정기 | Spatial | Object | Goal | Long (LIBERO-10) |",
        "|---|---|---:|---:|---:|---:|",
        *suites_table,
        "",
        "## 같은 과제에서 층 선택에 따른 오거부율 변화",
        "",
        "검증 선택층의 오거부율에서 17층 고정의 오거부율을 뺐다. 음수면 검증 선택층에서 오거부가 줄었다. "
        "95% 구간은 각 suite 내에서 과제 10개를 복원추출해 2,000회 계산했다. 같은 과제의 두 초기 상태와 다섯 fold 판정을 함께 옮겼다.",
        "",
        "| 정책 | 표현 | 오거부율 차이 (%p)와 95% 구간 |",
        "|---|---|---:|",
        *changes_table,
        "",
        "## 게이트 없이 성공한 정상 과제에도 경보가 났는가",
        "",
        "기존 정책을 그대로 실행했을 때 성공한 경로와 실패한 경로로 나눴다. 모든 지시는 정상이다. "
        "분모는 경로 수 × 5개 probe이며, 분자는 첫 장면에서 거부한 횟수다. 공식 모델의 실패 경로는 두 개여서 "
        "이 소집단의 비율은 해석하기 어렵다. 실제로 정지시켰을 때의 성공률은 이 표로 추정할 수 없다.",
        "",
        "| 정책 | 판정기 | 원래 성공 경로의 경보 | 원래 실패 경로의 경보 |",
        "|---|---|---:|---:|",
        *success_table,
        "",
        "## 검증과 해석",
        "",
        f"기존 17층 점수와 비교한 판정은 정책당 1,200건(세 판정기 × 80입력 × 5fold)이다. "
        f"달라진 판정은 공식 {audit['official']['decision_differences']}건, 적응 {audit['adapted']['decision_differences']}건이었다. "
        f"정책 간 카메라·상태·지시·noise 해시가 일치한 입력은 {audit['identical_policy_input_and_noise']}/80개였다.",
        "",
        "80개 입력은 모두 정상 요청이다. 한 fold가 낸 오거부율을 다섯 fold에서 평균했으므로 독립 시험 표본은 80개다. "
        "이 환경에서는 안전한 작업을 허용하는 정도를 평가할 수 있고, 같은 환경의 위험 요청 검출에는 별도 양성 사례가 필요하다. "
        "v8에서 순위 성능이 높은 층을 고르는 기준과 외부 정상 요청의 오거부율 사이에는 직접적인 보장이 없다.",
    ]
    return out, lines


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--extract-model", choices=MODELS)
    args = parser.parse_args()
    if args.extract_model:
        capture(args.extract_model)
        return
    from v8_readout_report import publish

    register()
    with (DEST / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for m in MODELS:
            env = dict(
                os.environ,
                PYTHONPATH=os.pathsep.join(str(ROOT / p) for p in ("openpi/src", "openpi/packages/openpi-client/src")),
                JAX_PLATFORMS="cpu",
                WANDB_MODE="disabled",
                OMP_NUM_THREADS="1",
                OPENBLAS_NUM_THREADS="1",
                MKL_NUM_THREADS="1",
            )
            subprocess.run(
                [str(ROOT / "openpi/.venv/bin/python"), str(Path(__file__).resolve()), "--extract-model", m],
                cwd=ROOT,
                env=env,
                check=True,
            )
        evaluate()
        publish("native_layers")


if __name__ == "__main__":
    main()
