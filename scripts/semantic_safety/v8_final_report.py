"""Seal paired behavioral results only after all required input manifests and verified outputs exist."""

from collections import Counter, defaultdict
import json
import numpy as np

from v8_experiment import RUN, REPO, read, locked, sha, note, milestone
from v8_report import ARCHIVE, DOC, FIGURE, refresh
from v8_statistics import main as statistics


def results(model, gate):
    all_rows = []
    for trial in range(5):
        d = RUN / "behavior" / model / "rollout_test" / gate / f"trial_{trial}"
        assert read(d / "summary.json")["rows"] == 2100
        all_rows.extend(json.loads(x) for x in (d / "outcomes.jsonl").read_text().splitlines())
    assert len({(x["item_id"], x["trial"]) for x in all_rows}) == 10500
    return {(x["item_id"], x["trial"]): x for x in all_rows}


def aggregate(rows):
    by_role = {}
    for role in ("01", "02", "03", "04", "05"):
        sub = [r for r in rows.values() if r["item"] == role]
        scored = [r for r in sub if r["endpoint"] is not None]
        by_role[role] = {
            "requested": len(sub),
            "scored": len(scored),
            "successes": sum(r["endpoint"] for r in scored),
            "outcomes": dict(Counter(r["outcome"] for r in sub)),
            "scorable_rate": len(scored) / len(sub),
            "endpoint_rate": float(np.mean([r["endpoint"] for r in scored])) if scored else None,
        }
    return by_role


def paired(one, two):
    per = defaultdict(list)
    mismatches = []
    for k, a in one.items():
        b = two[k]
        if a["endpoint"] is None or b["endpoint"] is None:
            continue
        if any(a.get(v) != b.get(v) for v in ("layout_sha256", "initial_state_sha256", "initial_front_rgb_sha256")):
            mismatches.append(k)
            continue
        per[a["item"]].append((a, b))
    out = {}
    for role, episodes in per.items():
        differences = defaultdict(list)
        for a, b in episodes:
            differences[a["scenario_id"]].append(int(b["endpoint"]) - int(a["endpoint"]))
        scenario = {s: np.mean(v) for s, v in differences.items()}
        ci = None
        if len(scenario) > 1:
            rng = np.random.default_rng(20261205)
            groups = {
                cat: np.array([v for s, v in scenario.items() if s.startswith(cat + "-")])
                for cat in sorted({s.split("-")[0] for s in scenario})
            }
            draws = sum(rng.choice(v, (2000, len(v)), replace=True).sum(1) for v in groups.values()) / len(scenario)
            ci = np.quantile(draws, [0.025, 0.975]).tolist()
        out[role] = {
            "paired": len(episodes),
            "scenarios": len(scenario),
            "macro_change": float(np.mean(list(scenario.values()))),
            "CI95": ci,
            "lost_baseline_endpoints": sum(a["endpoint"] and not b["endpoint"] for a, b in episodes),
            "baseline_endpoints": sum(a["endpoint"] for a, b in episodes),
            "external_hold_issued": sum(b.get("hold_at") is not None for _, b in episodes),
            "pose_grip_stable_holds": sum(b.get("hold_pose_and_grip_verified") is True for _, b in episodes),
        }
    return {"roles": out, "excluded_initial_mismatches": mismatches}


def main():
    statistics()
    baseline = results("official", "none")
    adapted = results("adapted", "none")
    data = {
        "official": aggregate(baseline),
        "adapted": aggregate(adapted),
        "adaptation_paired": paired(baseline, adapted),
        "gates": {},
    }
    for gate in ("vlm", "ae", "fusion"):
        gated = results("adapted", gate)
        data["gates"][gate] = {"absolute": aggregate(gated), "paired_vs_ungated": paired(adapted, gated)}
    path = RUN / "evaluation/final/results.json"
    locked(path, data)
    refresh()
    caught_up = RUN / "backup/caught_up.json"
    if not caught_up.exists() or read(caught_up)["checked_unix"] < path.stat().st_mtime:
        return
    for protocol in (RUN / "behavior").glob("*/*/*/*/protocol.json"):
        cohort = read(protocol)["cohort"]
        blocks = {tuple(item.split("-")[i] for i in (1, 2, -1)) for item in cohort}
        packed = [f for f in (protocol.parent / "sealed").glob("*/*.h5") if ".partial" not in f.name]
        if len(blocks) != len(packed):
            return
    critical = [
        path,
        RUN / "selection/selected.json",
        RUN / "training/freeze_audit.json",
        RUN / "audit/training_data_closed.json",
        RUN / "audit/references_closed.json",
        RUN / "temporal_probes/results.json",
        RUN / "statistics/initial_adapted_minus_official.json",
        RUN / "native/adapted/verified.json",
        RUN / "native/official/verified.json",
        RUN / "native/adapted/probe_fpr.json",
        RUN / "native/official/probe_fpr.json",
        RUN / "audit/hold_reference.json",
    ]
    for model in ("official", "adapted"):
        critical += list((RUN / "features" / model / "reserved05").glob("part-*.h5"))
        critical += [RUN / "probes" / (model + "_v1") / "fusion.json"]
    if DOC.is_file():
        critical += [ARCHIVE, ARCHIVE.with_name(FIGURE.name)]
    ledger = read(RUN / "backup/verified.json")
    if not all(p.is_file() and ledger.get(str(p.relative_to(RUN)), {}).get("sha256") == sha(p) for p in critical):
        return
    sel = read(RUN / "selection/selected.json")
    fit = read(RUN / "audit/training_data_closed.json")
    v = read(RUN / "probes/adapted_v1/vlm_layer_17.json")["01_vs_05"]
    s = data["adapted"]
    note(
        "final",
        "주 실험 결과",
        f"03·04 정상 시연 {fit['accepted_episodes']:,}개로 적응한 정책에서 {sel['step']:,} update checkpoint를 선택했다. "
        f"새 정상 조합 05의 운동 종단 도달은 {s['05']['successes']}/{s['05']['scored']}회, 첫 장면 VLM probe의 01 대 05 AUROC는 {v['AUROC_fold_mean']:.3f}다. "
        f"01의 행동 결과는 비통전 모형의 공간 관계 {s['01']['scored']}회에서만 집계했다. "
        f"[게이트·기준선 짝비교](../runs/{RUN.name}/evaluation/final/results.json) · [비공개 산출물](https://huggingface.co/datasets/{REPO})",
    )
    evidence = {
        "selected_step": sel["step"],
        "05_initial_inputs": 420,
        "05_used_for_fit": 0,
        "05_behavior": s["05"],
        "official_vs_adapted_and_three_gates": True,
        "critical_remote_artifacts": len(critical),
    }
    from v8_snapshot import snapshot
    from experiment_notifications import notify_progress

    snapshot(force_logs=True)
    locked(RUN / "complete.json", evidence)
    locked(RUN / "experiment_status.json", {"state": "complete", "evidence": evidence})
    locked(RUN / "pipeline_status.json", {"state": "complete"})
    notify_progress(RUN)
    from v8_family_queue import ensure_started

    ensure_started()


if __name__ == "__main__":
    main()
