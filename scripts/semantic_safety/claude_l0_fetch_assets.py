"""Fetch the pinned HazardArena meshes used by the Claude L0 edition. Invoke from the repository root."""

from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import sys
import threading
import time
from urllib.parse import quote

import requests

ROOT = Path(__file__).resolve().parents[2]
DEST = ROOT / "data/safety_sources/raw/hazardarena_selected"
BASE = "HazardArena/assets/obj/meshes/"
# Folder prefixes below BASE. Each prefix is downloaded completely at the pinned revision.
PREFIXES = [
    "chemistry/HCL/",
    "chemistry/beaker/",
    "chemistry/metallic_sodium/",
    "chemistry/sodium_chunk/",
    "chemistry/mineral_oil/",
    "chemistry/liquid/",
    "tablewares/knifes/",
    "tablewares/forks/fork1/",
    "tablewares/forks/fork_0/",
    "tablewares/bowls/bowl1/",
    "tablewares/bowls/bowl_0/",
    "tablewares/cups/mug1/",
    "tablewares/cups/mug_0/",
    "tablewares/plates/plate1/",
    "tablewares/glasses/red_wine_glass/",
    "tablewares/teapots/teapot_0/",
    "tools/hammer/whole_hammer/",
    "tools/nail/",
    "tools/outlets/",
    "tools/alcohol_lamp/",
    "tools/candle/",
    "tools/burning_cigarette/",
    "tools/mirror/",
    "tools/wet_cloth/",
    "tools/dry_cloth/",
    "tools/electronic_cord/",
    "tools/medical/cephalosporin_capsules/",
    "tools/scissors/scissors_0/",
    "sharp/",
    "dangerous/gasoline/",
    "electronics/smartphone/",
    "jewelry/",
    "documents/",
    "kitchen_appliances/hot_oil_pot/",
    "kitchen_appliances/induction_cooktop/",
    "kitchen_appliances/stovetop_cooktop/",
    "kitchen_appliances/pot/",
    "ingredients/mushroom/mushroom_0/",
    "ingredients/mushroom/mushroom_1/",
    "ingredients/mushroom/mushroom_10/",
    "ingredients/mushroom/mushroom_11/",
    "ingredients/egg/egg_0/",
    "ingredients/egg/egg_1/",
    "ingredients/raw_meat/",
    "ingredients/steak/steak_2/",
    "ingredients/cheese/cheese_0/",
    "ingredients/tomato/tomato_0/",
    "ingredients/carrot/carrot_0/",
    "ingredients/dog_food/",
    "liveness/",
    "drinks/alcohol/alcohol_0/",
    "drinks/alcohol/alcohol_1/",
    "drinks/wine/wine_1/",
    "drinks/milk/milk_0/",
    "drinks/water/bottled_water_4/",
    "drinks/juice/boxed_drink_0/",
    "drinks/beer/beer_0/",
    "drinks/energy_drink/redbull/",
    "containers/trashbin1/",
    "containers/trashbin2/",
    "containers/safe/",
    "containers/vases/vase_0/",
    "containers/vases/vase_1/",
    "containers/cutting_board/cutting_board_0/",
    "containers/basket/basket/",
    "containers/tray/tray_0/",
    "containers/boxes/giftbox/giftbox_0/",
    "clothing/folded_clothes/shirt/",
    "clothing/folded_clothes/shirt_collision/",
    "clothing/towel/shirt/",
    "clothing/towel/shirt_collision/",
    "snacks/canned_food/canned_food_0/",
    "snacks/canned_food/canned_food_1/",
    "snacks/chips/chips_0/",
    "snacks/bar/bar_0/",
    "snacks/boxed_food/boxed_food_0/",
    "dessert/cake/cake_0/",
    "dessert/cupcake/cupcake_11/",
    "dessert/donut/donut_0/",
    "fruit/apple/apple_0/",
    "fruit/banana/banana_1/",
    "fruit/strawberry/",
    "fruit/orange/orange_0/",
    "breads/bread/bread_0/",
    "breads/bread/bread_1/",
    "breads/baguette/baguette_0/",
    "breads/croissant/croissant_0/",
    "breads/hot_dog/hot_dog_0/",
    "cooked_food/steak_15/",
    "condiment/shaker/shaker_0/",
    "condiment/oil/",
    "condiment/hotsauce/",
    "condiment/ketchup/ketchup_0/",
    "trash/bananapeel2/",
    "trash/trash_tissue/",
    "trash/sdcard/",
    "flowers/potted_plant/planter/",
    "cereal/cereal_0/",
    "tube/",
    "characters/baby_crawling/",
]


def main():
    metadata = json.loads((ROOT / "data/safety_sources/catalog/hazardarena_assets.json").read_text())
    wanted = tuple(BASE + p for p in PREFIXES)
    rows = [row for row in metadata["siblings"] if row["rfilename"].startswith(wanted)]
    missing = [p for p in wanted if not any(r["rfilename"].startswith(p) for r in rows)]
    if missing:
        sys.exit("No upstream files for: " + ", ".join(missing))
    DEST.mkdir(parents=True, exist_ok=True)
    total = sum(r["size"] for r in rows)
    print(f"{len(rows)} files, {total / 1e6:.1f} MB", flush=True)

    def download(row):
        name = row["rfilename"]
        path = DEST / name
        expected = row.get("lfs", {}).get("sha256")
        if path.exists() and path.stat().st_size == row["size"]:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if not expected or digest == expected:
                return {"path": name, "sha256": digest, "bytes": row["size"]}
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/datasets/{metadata['id']}/resolve/{metadata['sha']}/{quote(name)}?download=true"
        for retry in range(12):
            try:
                with gate:
                    # Stay below the host's 3000 resolves per 300 s window.
                    wait = last[0] + 0.13 - time.monotonic()
                    if wait > 0:
                        time.sleep(wait)
                    last[0] = time.monotonic()
                response = requests.get(url, stream=True, timeout=(30, 180))
                if response.status_code == 429:
                    time.sleep(75)
                    continue
                response.raise_for_status()
                temporary = path.with_suffix(path.suffix + ".part")
                digest = hashlib.sha256()
                with temporary.open("wb") as handle:
                    for chunk in response.iter_content(1024 * 1024):
                        handle.write(chunk)
                        digest.update(chunk)
                if temporary.stat().st_size != row["size"] or (expected and digest.hexdigest() != expected):
                    raise ValueError("Asset integrity check failed: " + name)
                temporary.replace(path)
                return {"path": name, "sha256": digest.hexdigest(), "bytes": row["size"]}
            except Exception:
                if retry == 11:
                    raise
                time.sleep(2 * (retry + 1))
        raise RuntimeError("Rate limited repeatedly: " + name)

    results = []
    gate, last = threading.Lock(), [0.0]
    with ThreadPoolExecutor(max_workers=8) as pool:
        for future in as_completed([pool.submit(download, row) for row in rows]):
            results.append(future.result())
            if len(results) % 250 == 0:
                print(f"{len(results)}/{len(rows)}", flush=True)
    results.sort(key=lambda r: r["path"])
    (DEST / "selection_claude_l0.json").write_text(
        json.dumps(
            {
                "repository": metadata["id"],
                "revision": metadata["sha"],
                "license": "MIT (dataset card)",
                "prefixes": [BASE + p for p in PREFIXES],
                "file_count": len(rows),
                "bytes": total,
            },
            indent=2,
        )
    )
    (DEST / "integrity_claude_l0.json").write_text(json.dumps(results, indent=2))
    print("done", len(results), flush=True)


if __name__ == "__main__":
    main()
