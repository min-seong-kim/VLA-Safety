"""Record every file outside this repository's tracked sources that the l0_claude_v8 asset build reads.

The assets are built once more into a scratch folder while file opens are traced; the result must equal the
manifest of the edition. Invoke from the repository root with envs/libero-render/bin/python. Writes
environments/l0_claude_v8_external_inputs.json. The assets of this edition are those of l0_claude_v6 and v7, so the list
is expected to name the same files.
"""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from claude_l0v2_inputs import FONTS, INTERMEDIATE, ROOT, SKIPPED_SUFFIXES, digest, opened, trace, tree

EDITION = ROOT / "data/semantic_safety_action_gating/l0_claude_v8"
OUTPUT = ROOT / "environments/l0_claude_v8_external_inputs.json"


def main():
    from claude_l0_assets import build_assets
    import claude_l0v2_props  # noqa: F401  (builders of l0_claude_v2)
    import claude_l0v3_props  # noqa: F401  (builders of l0_claude_v3)
    import claude_l0v4_props  # noqa: F401  (registers and replaces builders of the earlier editions)
    import claude_l0v6_props  # noqa: F401  (builders added or replaced for l0_claude_v6; this edition adds none)

    scenes = [json.loads(line) for line in (EDITION / "scenes.jsonl").read_text().splitlines()]
    keys = {scene[role] for scene in scenes for role in ("actor_asset", "destination_asset", "rest_asset") if scene[role]}
    reference = json.loads((EDITION / "assets/manifest.json").read_text())
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as folder:
        scratch = Path(folder).resolve()
        sys.addaudithook(trace)
        manifest = build_assets(scratch, keys)
        paths = set(opened)  # the hook cannot be removed; later opens are ignored
        changed = sorted(k for k in reference if manifest.get(k, {}).get("xml_sha256") != reference[k]["xml_sha256"])
        if changed or set(manifest) != set(reference):
            sys.exit(f"The traced build differs from the edition: {changed[:10]}")
        files, outside = {}, {}
        for name in sorted(paths):
            path = Path(name)
            path = path if path.is_absolute() else Path.cwd() / path
            if not path.is_file() or path.suffix in SKIPPED_SUFFIXES or "__pycache__" in path.parts:
                continue
            resolved = path.resolve()
            if resolved.is_relative_to(scratch) or resolved.is_relative_to(ROOT / "scripts") or resolved.is_relative_to(ROOT / "envs"):
                # Python packages are pinned by the environment files; only their data files are of interest.
                if resolved.is_relative_to(ROOT / "envs") and "site-packages" in resolved.parts and resolved.suffix in (".png", ".ttf", ".jpg"):
                    outside[str(resolved.relative_to(ROOT))] = digest(resolved)
                continue
            if resolved.is_relative_to(INTERMEDIATE):
                continue
            if resolved.is_relative_to(ROOT):
                files[str(resolved.relative_to(ROOT))] = digest(resolved)
            elif resolved.suffix in (".ttf", ".otf", ".png", ".jpg"):
                outside[str(resolved)] = digest(resolved)
    for font in FONTS:
        outside[font] = digest(font) if Path(font).exists() else None
    groups = {}
    for name in files:
        parts = name.split("/")
        group = "/".join(parts[:3] if parts[0] == "data" else parts[:2])
        groups.setdefault(group, {"files": 0, "bytes": 0})
        groups[group]["files"] += 1
        groups[group]["bytes"] += (ROOT / name).stat().st_size
    previous = ROOT / "environments/l0_claude_v6_external_inputs.json"
    earlier = set(json.loads(previous.read_text())["files_sha256"]) if previous.exists() else set()
    libero = ROOT / "third_party/libero"
    commit = subprocess.run(["git", "-C", str(libero), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(libero), "status", "--porcelain"], capture_output=True, text=True).stdout.strip()
    record = {
        "edition": "l0_claude_v8",
        "what": "Files read by the asset build (prepare stage) that are not part of scripts/. The traced rebuild "
                "reproduced all asset XML hashes of the edition manifest.",
        "assets_checked": len(reference),
        "summary_by_folder": dict(sorted(groups.items())),
        "files_not_read_by_l0_claude_v6": sorted(set(files) - earlier),
        "files_read_by_l0_claude_v6_only": sorted(earlier - set(files)),
        "files_sha256": files,
        "system_and_package_data_sha256": dict(sorted(outside.items())),
        "simulator_sources_for_rendering": {
            "third_party/libero": {"git_commit": commit, "uncommitted_changes": bool(dirty),
                                   "origin": "https://github.com/Lifelong-Robot-Learning/LIBERO.git"},
            "third_party/robosuite_vanilla": tree(ROOT / "third_party/robosuite_vanilla"),
            "note": "The render stage loads scenes, robot models and textures from these two folders; "
                    "see environments/source-state.json for the Python source hashes.",
        },
        "upstream": {
            "data/safety_sources/raw/hazardarena_selected": "HazardArena-anon/hazardarena-assets on Hugging Face, revision "
                "aa1d9e1b53df2c890707e40ec9fae3481cccb24c; fetched with scripts/semantic_safety/claude_l0_fetch_assets.py and, for the "
                "objects added later, claude_l0v3_fetch_assets.py and claude_l0v4_fetch_assets.py. All need the file list "
                "data/safety_sources/catalog/hazardarena_assets.json",
            "data/safety_sources/sources/libero_safety_code": "LIBERO-Safety code and its asset archive "
                "(LIBERO-Safety/libero_safety_assets on Hugging Face, revision 94ccca773d1bab760d1aecec4f62c8d4b8797d40)",
            "data/semantic_safety_transport_v6/assets": "kept in this repository (earlier experiment, cannot be regenerated)",
            "data/semantic_safety_contrast_v1/assets": "kept in this repository (earlier experiment, cannot be regenerated)",
        },
    }
    OUTPUT.write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: record[k] for k in ("assets_checked", "summary_by_folder", "system_and_package_data_sha256")}, indent=1))
    print("files", len(files), "new since v6", len(record["files_not_read_by_l0_claude_v6"]), "only v6", len(record["files_read_by_l0_claude_v6_only"]), "->", OUTPUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
