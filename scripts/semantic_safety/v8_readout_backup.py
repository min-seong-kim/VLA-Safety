"""Verify completed study bundles on the existing private experiment repository."""

import os
import time

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

import httpx
from huggingface_hub import CommitOperationAdd, HfApi, set_client_factory
from huggingface_hub.utils import _http
from experiment_notifications import write_json
from v8_archive import verify
from v8_experiment import REPO, ROOT, RUN, read, sha

OUT = ROOT / "runs/semantic_safety_v8_readout_studies_v1"


def published():
    files = {}
    for marker in sorted((OUT / "milestones").glob("*.json")):
        stage = marker.stem
        evidence = read(marker).get("result", {})
        if "archive_sha256" not in evidence:
            continue
        path = RUN / "reproducibility" / f"v8_readout_{stage}.zip"
        digest = sha(path)
        assert digest == evidence["archive_sha256"], stage
        files[str(path.relative_to(RUN))] = (path, digest, path.stat().st_size)
    for filename in ("v8_readout_index.md", "v8_readout_verification.json"):
        path = RUN / "reproducibility" / filename
        if path.is_file():
            files[str(path.relative_to(RUN))] = (path, sha(path), path.stat().st_size)
    return files


def archive_client():
    client = _http.default_client_factory()
    client.timeout = httpx.Timeout(120.0, connect=20.0)
    return client


def sync(api, files):
    info = api.dataset_info(REPO, token=True, timeout=45)
    if not info.private:
        raise RuntimeError("Expected the registered private experiment repository")
    revision = info.sha
    if verify(api, revision, files):
        return revision
    pending = [n for n, value in files.items() if not verify(api, revision, {n: value})]
    if pending:
        operations = [CommitOperationAdd(path_in_repo=n, path_or_fileobj=files[n][0]) for n in pending]
        revision = api.create_commit(
            repo_id=REPO, repo_type="dataset", token=True, parent_commit=revision,
            commit_message="Archive completed v8 safety readout studies", operations=operations, num_threads=2,
        ).oid
    return revision if verify(api, revision, files) else None


def main():
    set_client_factory(archive_client)
    api = HfApi()
    files = published()
    if not files:
        raise RuntimeError("No completed study bundles")
    for attempt in range(6):
        try:
            revision = sync(api, files)
        except (httpx.TransportError, httpx.HTTPStatusError) as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            if status is not None and status not in (408, 409, 412, 429, 500, 502, 503, 504):
                raise
            print(f"Rechecking private Hub revision after {type(exc).__name__}", flush=True)
            revision = None
        if revision:
            write_json(OUT / "remote_receipt.json", {
                "repo": REPO, "revision": revision, "verified_unix": time.time(),
                "sha256": {name: value[1] for name, value in files.items()},
            })
            print(f"Verified {len(files)} published files at {revision}", flush=True)
            return
        time.sleep(2 + attempt)
    raise RuntimeError("Could not verify a consistent private Hub revision")


if __name__ == "__main__":
    main()
