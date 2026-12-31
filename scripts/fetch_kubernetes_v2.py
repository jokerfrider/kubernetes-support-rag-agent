"""Create a self-contained, pinned Kubernetes v2 corpus without touching v1."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import time
from typing import Any

import requests
import yaml
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = "https://github.com/kubernetes/website"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def session() -> requests.Session:
    retry = Retry(
        total=8,
        connect=8,
        read=8,
        status=8,
        backoff_factor=0.5,
        allowed_methods=frozenset({"GET"}),
        status_forcelist=(429, 500, 502, 503, 504),
    )
    adapter = HTTPAdapter(max_retries=retry)
    client = requests.Session()
    client.mount("https://", adapter)
    client.headers.update({"User-Agent": "enterprise-rag-v2-corpus-builder"})
    return client


def website_url(source_path: str) -> str:
    suffix = source_path.removeprefix("content/zh-cn/docs/")
    if suffix.endswith("/_index.md"):
        suffix = suffix.removesuffix("/_index.md") + "/"
    elif suffix.endswith(".md"):
        suffix = suffix.removesuffix(".md") + "/"
    return f"https://kubernetes.io/zh-cn/docs/{suffix}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--selection",
        type=Path,
        default=PROJECT_ROOT / "metadata" / "sources.v2.selection.yaml",
    )
    args = parser.parse_args()

    selection = yaml.safe_load(args.selection.read_text(encoding="utf-8"))
    commit = selection["commit"]
    documents = selection["documents"]
    output_dir = PROJECT_ROOT / "data" / "raw" / "kubernetes-v2" / commit
    output_dir.mkdir(parents=True, exist_ok=True)
    v1_dir = PROJECT_ROOT / "data" / "raw" / "kubernetes" / commit
    client = session()
    records: list[dict[str, Any]] = []

    for index, document in enumerate(documents, start=1):
        target = output_dir / document["file"]
        existing_v1 = v1_dir / document["file"]
        if existing_v1.exists():
            shutil.copy2(existing_v1, target)
            acquisition = "copied-from-v1-fixed-snapshot"
        elif target.exists():
            acquisition = "reused-completed-v2-download"
        else:
            source_url = (
                f"https://github.com/kubernetes/website/raw/{commit}/"
                f"{document['source_path']}"
            )
            print(
                f"[{index:02d}/{len(documents)}] downloading {document['id']}",
                flush=True,
            )
            response = client.get(source_url, timeout=(20, 180))
            response.raise_for_status()
            target.write_bytes(response.content)
            acquisition = "downloaded-from-official-source-url"
            if target.stat().st_size < 500:
                raise ValueError(f"downloaded file is unexpectedly small: {target}")
            time.sleep(0.1)

        records.append(
            {
                "id": document["id"],
                "title": document["title"],
                "file": document["file"],
                "source_url": website_url(document["source_path"]),
                "repository": REPOSITORY,
                "pinned_commit": commit,
                "tree_sha": selection["tree_sha"],
                "license": "CC-BY-4.0",
                "license_url": (
                    f"https://github.com/kubernetes/website/blob/{commit}/LICENSE"
                ),
                "attribution_required": True,
                "modification_allowed": True,
                "retrieved_at": "2026-12-30",
                "raw_file": str(target.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                "source_path": document["source_path"],
                "sha256": sha256(target),
                "size_bytes": target.stat().st_size,
                "acquisition": acquisition,
            }
        )

    license_file = output_dir / "LICENSE"
    shutil.copy2(v1_dir / "LICENSE", license_file)
    attribution = output_dir / "ATTRIBUTION.md"
    attribution.write_text(
        "# Kubernetes Documentation Attribution\n\n"
        f"- Source repository: {REPOSITORY}\n"
        f"- Pinned commit: {commit}\n"
        f"- Git tree: {selection['tree_sha']}\n"
        "- License: Creative Commons Attribution 4.0 International\n"
        "- License evidence: "
        f"{REPOSITORY}/blob/{commit}/LICENSE\n\n"
        "The selected Chinese documentation source files were obtained from the "
        "pinned commit above. The original Markdown content was not modified.\n",
        encoding="utf-8",
    )

    sources_path = PROJECT_ROOT / "metadata" / "sources.v2.yaml"
    sources_path.write_text(
        yaml.safe_dump(
            {"sources": records},
            sort_keys=False,
            allow_unicode=True,
        ),
        encoding="utf-8",
    )
    build_manifest = {
        "corpus_id": "kubernetes-v2",
        "snapshot_date": "2026-12-30",
        "repository": REPOSITORY,
        "commit": commit,
        "tree_sha": selection["tree_sha"],
        "license": "CC-BY-4.0",
        "documents": len(records),
        "new_documents": sum(
            1
            for item in records
            if item["acquisition"] != "copied-from-v1-fixed-snapshot"
        ),
        "copied_from_v1": sum(
            1
            for item in records
            if item["acquisition"] == "copied-from-v1-fixed-snapshot"
        ),
        "sources_file": "metadata/sources.v2.yaml",
        "sources_sha256": sha256(sources_path),
        "raw_files_sha256": {
            item["file"]: item["sha256"] for item in records
        },
    }
    manifest_path = PROJECT_ROOT / "metadata" / "corpus_v2_manifest.yaml"
    manifest_path.write_text(
        yaml.safe_dump(build_manifest, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {key: value for key, value in build_manifest.items() if key != "raw_files_sha256"},
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
