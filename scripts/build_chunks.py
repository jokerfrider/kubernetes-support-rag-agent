"""Build deterministic JSONL chunks from registered Markdown sources."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import statistics
import sys
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.markdown_chunker import chunk_document  # noqa: E402


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a YAML mapping")
    return data


def source_registry(
    external_path: Path,
    synthetic_path: Path,
) -> list[dict[str, Any]]:
    """Load licensed external documents and original synthetic Markdown files."""

    registry: list[dict[str, Any]] = []

    external = load_yaml(external_path)
    for item in external.get("sources", []):
        registry.append(
            {
                "doc_id": item["id"],
                "title": item["title"],
                "raw_file": item["raw_file"],
                "source_path": item.get("source_path"),
                "source_url": item.get("source_url"),
                "pinned_commit": item.get("pinned_commit"),
                "license": item.get("license"),
                "synthetic": False,
            }
        )

    synthetic = load_yaml(synthetic_path)
    for item in synthetic.get("synthetic_sources", []):
        raw_file = item.get("file", "")
        if not raw_file.endswith(".md"):
            continue
        registry.append(
            {
                "doc_id": item["id"],
                "title": item["title"],
                "raw_file": raw_file,
                "source_path": raw_file,
                "source_url": None,
                "pinned_commit": None,
                "license": item.get("license"),
                "synthetic": True,
            }
        )

    return registry


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_report(
    registry: list[dict[str, Any]],
    chunks: list[dict[str, Any]],
    *,
    min_chars: int,
    max_chars: int,
    overlap_chars: int,
) -> dict[str, Any]:
    sizes = [chunk["char_count"] for chunk in chunks]
    per_document = Counter(chunk["doc_id"] for chunk in chunks)
    sections_per_document = Counter(chunk["doc_id"] for chunk in {
        (
            chunk["doc_id"],
            chunk["section_id"],
        ): chunk
        for chunk in chunks
    }.values())

    return {
        "pipeline_version": "1.0.0",
        "parameters": {
            "min_chars": min_chars,
            "max_chars": max_chars,
            "overlap_chars": overlap_chars,
        },
        "source_documents": len(registry),
        "chunks": len(chunks),
        "sections": sum(sections_per_document.values()),
        "external_documents": sum(1 for item in registry if not item["synthetic"]),
        "synthetic_documents": sum(1 for item in registry if item["synthetic"]),
        "characters": {
            "min": min(sizes) if sizes else 0,
            "mean": round(statistics.mean(sizes), 2) if sizes else 0,
            "median": statistics.median(sizes) if sizes else 0,
            "p95": sorted(sizes)[max(0, int(len(sizes) * 0.95) - 1)] if sizes else 0,
            "max": max(sizes) if sizes else 0,
        },
        "chunks_per_document": dict(sorted(per_document.items())),
        "sections_per_document": dict(sorted(sections_per_document.items())),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "config" / "chunking.yaml",
    )
    parser.add_argument(
        "--sources",
        type=Path,
        default=PROJECT_ROOT / "metadata" / "sources.yaml",
    )
    parser.add_argument(
        "--synthetic-sources",
        type=Path,
        default=PROJECT_ROOT / "metadata" / "synthetic_sources.yaml",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "chunks.jsonl",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=PROJECT_ROOT / "reports" / "chunking_report.json",
    )
    args = parser.parse_args()

    config = load_yaml(args.config)
    min_chars = int(config.get("min_chars", 1))
    max_chars = int(config["max_chars"])
    overlap_chars = int(config["overlap_chars"])
    registry = source_registry(
        args.sources.resolve(),
        args.synthetic_sources.resolve(),
    )
    chunks: list[dict[str, Any]] = []

    for item in registry:
        source_file = PROJECT_ROOT / item["raw_file"]
        markdown = source_file.read_text(encoding="utf-8")
        chunks.extend(
            chunk_document(
                markdown,
                doc_id=item["doc_id"],
                title=item["title"],
                source_metadata=item,
                min_chars=min_chars,
                max_chars=max_chars,
                overlap_chars=overlap_chars,
            )
        )

    chunk_ids = [chunk["chunk_id"] for chunk in chunks]
    if len(chunk_ids) != len(set(chunk_ids)):
        raise ValueError("duplicate chunk_id values were generated")

    write_jsonl(args.output, chunks)
    report = build_report(
        registry,
        chunks,
        min_chars=min_chars,
        max_chars=max_chars,
        overlap_chars=overlap_chars,
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"documents={report['source_documents']}")
    print(f"sections={report['sections']}")
    print(f"chunks={report['chunks']}")
    print(f"output={args.output}")
    print(f"report={args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

