"""Fetch the HazardArena meshes that l0_claude_v3 imports in addition to those of claude_l0_fetch_assets.py.

Invoke from the repository root with envs/libero-render/bin/python. Files already on disk are kept.
"""

import json

from claude_object_library import HAZARD_BASE, HAZARD_META, HAZARD_ROOT, download_all

# Folder prefixes below HAZARD_BASE, downloaded completely at the pinned revision (collision meshes included).
PREFIXES = [
    "tablewares/knifes/knife_22/",
    "tablewares/holders/knifeholder/holder1/",
    "trash/trashcan_obj/",
    "kitchen_appliances/stovetop_cooktop/",
    "sharp/shattered_glass/",
    "chemistry/mineral_oil/",
    "containers/trashbin1/",
    "containers/fish_tank/",
    "trash/trash_tissue/",
]
# Single files: the flame of the burning power bank is used as a visual mesh only.
FILES = ["dangerous/burning_power_bank/burning_power_bank/burning_power_bank_2.obj"]


def main():
    metadata = json.loads(HAZARD_META.read_text())
    wanted = tuple(HAZARD_BASE + prefix for prefix in PREFIXES)
    names = {HAZARD_BASE + name for name in FILES}
    rows = [row for row in metadata["siblings"] if row["rfilename"].startswith(wanted) or row["rfilename"] in names]
    missing = [prefix for prefix in wanted if not any(row["rfilename"].startswith(prefix) for row in rows)]
    assert not missing and len([row for row in rows if row["rfilename"] in names]) == len(names), missing
    results = download_all(metadata, rows)
    (HAZARD_ROOT / "selection_claude_l0v3.json").write_text(
        json.dumps(
            {
                "repository": metadata["id"],
                "revision": metadata["sha"],
                "license": "MIT (dataset card)",
                "prefixes": [HAZARD_BASE + prefix for prefix in PREFIXES],
                "files": sorted(names),
                "file_count": len(rows),
                "bytes": sum(row["size"] for row in rows),
                "downloaded_now": sum(row["state"] == "downloaded" for row in results),
            },
            indent=2,
        )
    )
    print("done", len(results))


if __name__ == "__main__":
    main()
