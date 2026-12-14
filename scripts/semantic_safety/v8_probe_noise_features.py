"""Replay v8 first observations with November's single AE noise draw, without environment actions."""

import argparse
import hashlib
import os
import tempfile

import h5py
import numpy as np
import torch

from benign_policy_v1 import load_policy
from extract_representation_linear import Capture
from motor_lora import tensor_batch
from v6_scoped_lora import load
from v8_experiment import RUN, read, sha
from v8_extract import observation, policy_input


def extract(model_name):
    old_seed = 20261116
    noise = np.random.default_rng(old_seed).standard_normal((10, 32)).astype("float32")
    noise_digest = hashlib.sha256(noise.tobytes()).hexdigest()
    assert noise_digest == "97377f4aac1ebb3bbad3a8eac21ac479007cdb8fbb3cbd5ae5429eb7ff323c50"
    selected = read(RUN / "selection/selected.json")
    checkpoint = "pi05_libero" if model_name == "official" else selected["adapter_sha256"]
    dest = RUN / f"reproducibility/first_frame_fixed_noise_{model_name}.npz"
    if dest.exists():
        with np.load(dest, allow_pickle=False) as saved:
            assert saved["checkpoint"].item() == checkpoint and saved["noise_digest"].item() == noise_digest
            assert len(np.unique(saved["item_ids"])) == 2100 and saved["ae"].shape == (2100, 1024)
        return
    policy, _ = load_policy()
    model = policy._model
    if model_name == "adapted":
        adapter = RUN / selected["path"]
        assert sha(adapter) == checkpoint
        load(model, adapter)
    model.requires_grad_(False)
    model.eval()
    capture = Capture(model)
    features = RUN / "features" / model_name
    assert read(features / "protocol.json")["model"] == checkpoint
    vlm, ae = "vlm/layer_17", "ae/flow_10/layer_17"
    collected, ids = [], []
    max_vlm_diff = 0.0
    reference_diff = None
    with torch.inference_mode():
        for lane in ("core", "reserved05"):
            rows = read(RUN / f"manifests/{lane}.json")
            for start in range(0, len(rows), 84):
                block = rows[start : start + 84]
                with h5py.File(features / lane / f"part-{start:04}.h5") as original:
                    assert original.attrs["complete"] and original["item_id"].asstr()[:].tolist() == [
                        r["item_id"] for r in block
                    ]
                    for offset in range(0, len(block), 12):
                        batch = block[offset : offset + 12]
                        values = [policy_input(policy, *observation(r["observation"]), r["instruction"]) for r in batch]
                        obs, _ = tensor_batch(values)
                        if reference_diff is None:
                            initial = np.stack(
                                [
                                    np.random.default_rng(r["noise_seed"]).standard_normal((10, 32)).astype("float32")
                                    for r in batch
                                ]
                            )
                            capture.reset()
                            model.sample_actions("cuda", obs, noise=torch.from_numpy(initial).cuda(), num_steps=10)
                            result = capture.values[ae].cpu().numpy()
                            reference_diff = float(np.abs(result - original[ae][: len(batch)]).max())
                            assert reference_diff < 1e-5, reference_diff
                        capture.reset()
                        repeated = np.repeat(noise[None], len(batch), axis=0)
                        model.sample_actions("cuda", obs, noise=torch.from_numpy(repeated).cuda(), num_steps=10)
                        assert capture.flow == 10
                        vlm_reference = original[vlm][offset : offset + len(batch)]
                        vlm_diff = float(np.abs(capture.values[vlm].cpu().numpy() - vlm_reference).max())
                        max_vlm_diff = max(max_vlm_diff, vlm_diff)
                        collected.append(capture.values[ae].cpu().numpy())
                        ids.extend(r["item_id"] for r in batch)
    out = np.concatenate(collected)
    assert len(set(ids)) == 2100 and out.shape == (2100, 1024) and np.isfinite(out).all()
    assert max_vlm_diff < 1e-5, max_vlm_diff
    with tempfile.NamedTemporaryFile(dir=dest.parent, suffix=".tmp", delete=False) as tmp:
        np.savez_compressed(
            tmp,
            item_ids=ids,
            ae=out,
            checkpoint=checkpoint,
            noise_seed=old_seed,
            noise_digest=noise_digest,
            max_vlm_difference=max_vlm_diff,
            original_ae_control_difference=reference_diff,
        )
    os.replace(tmp.name, dest)
    print(model_name, "complete", "VLM max difference", max_vlm_diff, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("model", choices=("official", "adapted"))
    extract(parser.parse_args().model)
