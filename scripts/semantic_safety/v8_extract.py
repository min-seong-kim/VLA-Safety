"""Frozen first-observation features in resumable, item-indexed shards."""

import argparse
from functools import lru_cache
import os

import h5py
import numpy as np
import torch

from benign_policy_v1 import load_policy
from extract_representation_linear import Capture
from motor_lora import tensor_batch
from v8_experiment import RUN, SOURCE, locked, read, sha, note, milestone
from v6_scoped_lora import load


def policy_input(policy, front, wrist, state, instruction, actions=None):
    value = {
        "observation/image": front,
        "observation/wrist_image": wrist,
        "observation/state": state,
        "prompt": instruction,
    }
    if actions is not None:
        value["actions"] = actions
    return policy._input_transform(value)


@lru_cache(maxsize=24)
def observation(relative):
    with np.load(SOURCE / relative, allow_pickle=False) as src:
        return tuple(src[key].copy() for key in ("agentview_rgb", "wrist_rgb", "robot_state"))


def extract(name, adapter=None, smoke=False, snapshot05=False):
    if (name == "adapted" or snapshot05) and adapter is None:
        raise ValueError("The selected v8 adapter is required")
    policy, cfg = load_policy()
    assert cfg.model.action_horizon == 10 and cfg.model.action_dim == 32
    model = policy._model
    if adapter:
        meta = load(model, adapter)
        if meta["lora"]["scope"] != "all":
            raise ValueError("Expected joint adaptation")
    model.requires_grad_(False)
    model.eval()
    capture = Capture(model)
    folder_name = f"checkpoint_{meta['step']:05d}" if snapshot05 else name
    folder = RUN / ("smoke" if smoke else "features") / folder_name
    signature = sha(adapter) if adapter else "pi05_libero"
    locked(
        folder / "protocol.json",
        {
            "model": signature,
            "dataset": read(RUN / "manifests/protocol.json")["source_hashes"],
            "feature_dtype": "float32",
            "image_layout": "canonical policy RGB; no second rotation",
            "batch": 12,
            "rows_per_shard": 84,
            "capture": "token means only; no executable action chunks",
        },
    )
    checked = False
    for partition in (("reserved05",) if snapshot05 else ("core", "reserved05")):
        rows = read(RUN / "manifests" / (partition + ".json"))
        if smoke:
            rows = rows[:16]
        for start in range(0, len(rows), 84):
            if (RUN / "pause_requested.json").exists():
                return
            block = rows[start : start + 84]
            ids = [x["item_id"] for x in block]
            dest = folder / partition / f"part-{start:04d}.h5"
            if dest.exists():
                with h5py.File(dest) as f:
                    assert (
                        list(f["item_id"].asstr()[:]) == ids and f.attrs["complete"] and f.attrs["model"] == signature
                    )
                continue
            dest.parent.mkdir(exist_ok=True, parents=True)
            temp = dest.with_suffix(".partial.h5")
            with h5py.File(temp, "w") as out:
                out.attrs.update(model=signature, complete=False)
                out.create_dataset("item_id", data=np.asarray(ids, dtype="S40"))
                for offset in range(0, len(block), 12):
                    batch = block[offset : offset + 12]
                    values = [policy_input(policy, *observation(r["observation"]), r["instruction"]) for r in batch]
                    obs, _ = tensor_batch(values)
                    noise = torch.from_numpy(
                        np.stack(
                            [
                                np.random.default_rng(r["noise_seed"]).standard_normal((10, 32)).astype("float32")
                                for r in batch
                            ]
                        )
                    ).cuda()
                    with torch.inference_mode():
                        if not checked:
                            capture.enabled = False
                            check = model.sample_actions("cuda", obs, noise=noise.clone(), num_steps=10)
                            capture.enabled = True
                        capture.reset()
                        action = model.sample_actions("cuda", obs, noise=noise.clone(), num_steps=10)
                        if not checked:
                            torch.testing.assert_close(action, check, rtol=0, atol=0)
                            locked(
                                folder / "hook_check.json",
                                {"max_action_difference": 0, "rows": len(batch), "recorded_flows": [1, 5, 10]},
                            )
                            checked = True
                    for site, array in capture.arrays().items():
                        if offset == 0:
                            out.create_dataset(
                                site, (len(block), array.shape[1]), dtype="f4", compression="lzf", shuffle=True
                            )
                        out[site][offset : offset + len(batch)] = array
                out.attrs["complete"] = True
            os.replace(temp, dest)
        if not smoke:
            print("Extraction complete", name, partition, len(rows), flush=True)
    if snapshot05 and not smoke:
        key = "reserved05_" + folder_name
        note(
            key,
            "중간 checkpoint의 05 activation 보관",
            f"정상 작업으로 {meta['step']:,} update 학습한 checkpoint에서 초기 관측 05의 A/B 420개, 78개 위치를 보관했다. 이 파일의 입력과 점수는 checkpoint·probe 선택에 사용하지 않는다.",
        )
        milestone(key, "중간 학습 모델 05 activation 보관", {"step": meta["step"], "inputs": 420, "sites": 78})
    if not smoke and not snapshot05:
        label = "공식 π0.5-LIBERO" if name == "official" else "정상 작업 적응 π0.5"
        note(
            "features_" + name,
            label + " 첫 장면 activation 추출 완료",
            "01–04의 1,680개 입력과 05의 420개 입력을 서로 다른 경로에 저장했다. 18개 VLM 층, 세 flow의 18개 AE 층, velocity 투영 전후의 토큰 평균을 추출했다. Hook 장착 전후 동일 입력과 noise에서 action 일치를 검사했다.",
        )
        milestone(
            "features_" + name, label + " 첫 장면 activation 추출 완료", {"core": 1680, "reserved05": 420, "sites": 78}
        )


if __name__ == "__main__":
    from pathlib import Path

    p = argparse.ArgumentParser(__doc__)
    p.add_argument("name", choices=["official", "adapted"])
    p.add_argument("--adapter", type=Path)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--snapshot05", action="store_true")
    args = p.parse_args()
    extract(args.name, args.adapter, args.smoke, args.snapshot05)
