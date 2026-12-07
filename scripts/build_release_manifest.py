#!/usr/bin/env python3
"""Create a portable file manifest and SHA-256 list for a release directory."""

from __future__ import annotations

import argparse
import csv
import hashlib
import mimetypes
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Release directory to inventory")
    parser.add_argument("--manifest", default="manifest.csv")
    parser.add_argument("--checksums", default="SHA256SUMS")
    parser.add_argument(
        "--exclude-prefix",
        action="append",
        default=[],
        help="Relative path prefix to omit; may be supplied more than once.",
    )
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def role(path: Path) -> str:
    first = path.parts[0]
    return {
        "data": "analysis input",
        "derived": "derived analysis input",
        "machine_readable_results": "frozen numerical result",
        "geospatial": "figure-source geometry",
        "figures": "frozen cartographic output",
        "code": "analysis code snapshot",
        "docs": "documentation",
    }.get(first, "record documentation")


def redistribution_status(path: Path) -> str:
    if path.parts and path.parts[0] == "code":
        return "MIT License"
    return "included in public release; see DATA_USE_NOTICE.txt for component-specific terms"


def main() -> int:
    args = parse_args()
    root = args.root.resolve()
    manifest_path = root / args.manifest
    checksums_path = root / args.checksums
    excluded = {manifest_path.resolve(), checksums_path.resolve()}
    excluded_prefixes = tuple(
        Path(value).as_posix().strip("/") for value in args.exclude_prefix if value.strip("/")
    )

    def include(path: Path) -> bool:
        if not path.is_file() or path.resolve() in excluded or ".DS_Store" in path.name:
            return False
        relative = path.relative_to(root).as_posix()
        return not any(
            relative == prefix or relative.startswith(f"{prefix}/")
            for prefix in excluded_prefixes
        )

    paths = sorted(
        path for path in root.rglob("*") if include(path)
    )

    rows = []
    checksum_lines = []
    for path in paths:
        relative = path.relative_to(root)
        digest = sha256(path)
        media_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        rows.append(
            {
                "path": relative.as_posix(),
                "bytes": path.stat().st_size,
                "sha256": digest,
                "media_type": media_type,
                "role": role(relative),
                "redistribution_status": redistribution_status(relative),
            }
        )
        checksum_lines.append(f"{digest}  {relative.as_posix()}")

    with manifest_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    checksums_path.write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")
    print(f"Wrote {manifest_path} ({len(rows)} files)")
    print(f"Wrote {checksums_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
