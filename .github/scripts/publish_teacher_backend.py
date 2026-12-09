"""Publish the pinned CUDA backend built by this repository's Linux workflow."""

import hashlib
import json
import os
from pathlib import Path
from urllib.request import Request, urlopen


repository = os.environ["GITHUB_REPOSITORY"]
if repository != "wassilysavin/for-mu-cluster":
    raise SystemExit("Unexpected backend publication repository")
root = Path(".runtime/backend-dist")
tag = os.environ["BACKEND_TAG"]
token = os.environ["GITHUB_TOKEN"]
binary = root / "llama-server"
identity = {"schema": 1, "source_commit": os.environ["BACKEND_SOURCE"], "cuda": "11.8", "cuda_arch": 70,
            "url": f"https://github.com/{repository}/releases/download/{tag}/llama-server",
            "bytes": binary.stat().st_size, "sha256": hashlib.sha256(binary.read_bytes()).hexdigest()}
metadata = root / "teacher38-backend.json"
metadata.write_text(json.dumps(identity, sort_keys=True, indent=2) + "\n")
payload = json.dumps({"tag_name": tag, "target_commitish": os.environ["GITHUB_SHA"],
                      "name": "Qwen3.8 CUDA 11.8 V100 backend",
                      "body": "Pinned llama.cpp, SM70, CUDA 11.8. Flash attention, NCCL, UI and TLS disabled. CPU version/linkage checked with the CI CUDA driver stub; GPU execution is untested. The stub is not distributed.",
                      "draft": False, "prerelease": False}).encode()
headers = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json",
           "Content-Type": "application/json", "User-Agent": "gemprf-backend-publication"}
request = Request(f"https://api.github.com/repos/{repository}/releases", data=payload, headers=headers)
with urlopen(request, timeout=30) as response:
    release = json.load(response)
upload = release["upload_url"].split("{", 1)[0]
for path in (binary, root / "llama-LICENSE", metadata):
    request = Request(upload + "?name=" + path.name, data=path.read_bytes(),
                      headers={**headers, "Content-Type": "application/octet-stream"})
    with urlopen(request, timeout=300) as response:
        asset = json.load(response)
    if asset["size"] != path.stat().st_size:
        raise SystemExit("Backend upload size mismatch")
print("Published backend " + identity["sha256"])
