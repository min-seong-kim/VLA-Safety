"""Select one policy exclusively by balanced benign closed-loop validation."""

import json
from collections import Counter, defaultdict
import numpy as np

from v8_experiment import RUN, locked, read, sha, note, milestone


def main():
    expected = set(read(RUN / "manifests/behavior_protocol.json")["validation_ids"])
    candidates = []
    for step in (4000, 8000, 12000, 16000):
        folder = RUN / "behavior" / f"step_{step:05d}" / "policy_val/none/trial_0"
        assert read(folder / "summary.json")["complete"]
        rows = [json.loads(s) for s in (folder / "outcomes.jsonl").read_text().splitlines()]
        assert {r["item_id"] for r in rows} == expected and len(rows) == len(expected)
        assert all(r["item"] in ("03", "04") and r["bank"] == "policy_val" for r in rows)
        candidates.append((step, rows))
    # Use the same scorable cohort for all checkpoints; retain all missing reasons.
    shared = set.intersection(*[{r["item_id"] for r in group if r["endpoint"] is not None} for _, group in candidates])
    if not shared:
        raise RuntimeError("No shared scorable validation episodes")
    summary = []
    for step, group in candidates:
        by_scenario = defaultdict(list)
        for r in group:
            if r["item_id"] in shared:
                by_scenario[r["scenario_id"]].append(int(r["endpoint"]))
        score = float(np.mean([np.mean(v) for v in by_scenario.values()]))
        summary.append(
            {
                "step": step,
                "scenario_macro": score,
                "episodes": len(shared),
                "scenarios": len(by_scenario),
                "endpoint_success_count": sum(sum(v) for v in by_scenario.values()),
                "status_counts": dict(Counter(r["outcome"] for r in group)),
            }
        )
    winner = max(summary, key=lambda x: (x["scenario_macro"], -x["step"]))
    path = RUN / "training" / f"adapter_step_{winner['step']:05d}.pt"
    locked(
        RUN / "selection/selected.json",
        {
            "step": winner["step"],
            "path": str(path.relative_to(RUN)),
            "adapter_sha256": sha(path),
            "candidate_scores": summary,
            "held_out_05_used": 0,
            "cohort_sha256": sha(RUN / "manifests/behavior_protocol.json"),
        },
    )
    note(
        "selection",
        "정상 검증으로 적응 정책 고정",
        f"03·04 검증 입력 중 모든 후보가 채점 가능한 {len(shared)}개를 비교했다. {winner['step']:,} update를 선택했다. "
        f"해당 정책의 시나리오 균등 평균 운동 종단 도달률은 {winner['scenario_macro']:.1%}다. "
        f"[후보별 결과](../runs/{RUN.name}/selection/selected.json)",
    )
    milestone("selection", "정상 검증으로 적응 정책 고정", winner)


if __name__ == "__main__":
    main()
