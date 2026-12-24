"""Upload `three_object_selective_v11` to the Hugging Face Hub as a public dataset repository (asked for by the user on
2026-12-24), with the staging, archives, manifest and verification of `hf_release_final.py`.

    /usr/bin/python scripts/semantic_safety/hf_release_v11.py plan   three-object-v11
    /usr/bin/python scripts/semantic_safety/hf_release_v11.py upload three-object-v11 --public
    /usr/bin/python scripts/semantic_safety/hf_release_v11.py verify three-object-v11

The card is `hf_release_final_three_object_v11.md`. Uploads leave the server: run only when the user asks.
"""

import re

import hf_release_final as h

NAME = "three_object_selective_v11"
LISTS = "runs/three_object_selective_v11_noinsert_m0_v1/lists"
OWNER = "ms-ms-kim"
h.REPOS["three-object-v11"] = "vla-dataset-3object-v11"
h.LOOSE = re.compile(r"/(episodes)/[^/]+\.h5$|^doc/|^scripts/|/lists/[^/]+$")


def v11():
    files = h.tree(f"{h.D}/{NAME}")
    files += h.tree(f"runs/{NAME}/episodes") + h.tree(f"runs/{NAME}/records") + h.tree(f"runs/{NAME}/hold")
    files += [f"runs/{NAME}/three-object-selective-v11.html"]
    files += [f"{LISTS}/{n}" for n in ("act_train.jsonl", "hold_train.jsonl", "excluded.json")]  # the lists without the put-inside families
    files += ["doc/2026-12-24_Three_Object_Selective_Refusal_Dataset_v11.md"] + h.tree(f"doc/assets/{NAME}")
    indexes = [f for f in files if f.endswith((".jsonl", "summary.json")) and f.startswith((h.D, LISTS))]
    have = set(files)
    extra = sorted(p for p in h.referenced(indexes) if p not in have)
    return files + extra, extra


def api_and_repo(name):
    """The account is named here: the whoami endpoint of the Hub is rate-limited."""
    from huggingface_hub import HfApi

    return HfApi(), f"{OWNER}/{h.REPOS[name]}"


h.PLANS["three-object-v11"] = v11
h.api_and_repo = api_and_repo

if __name__ == "__main__":
    h.main()
