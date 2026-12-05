"""Download the pinned FPL raw files and write a manifest.

Usage (from the repository root):
    python -m src.download_data

Raw data is stored under data/raw/<season>/ and is not committed.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

from src import config


def read_csv_with_fallback(path: Path) -> tuple[pd.DataFrame, str]:
    """Read a CSV as UTF-8, falling back to Latin-1 if needed."""
    for encoding in ("utf-8", "latin-1"):
        try:
            frame = pd.read_csv(path, encoding=encoding, low_memory=False)
            return frame, encoding
        except UnicodeDecodeError:
            continue
    raise RuntimeError(f"Could not read {path} as UTF-8 or Latin-1")


def sha256_bytes(content: bytes) -> str:
    """Return the SHA-256 checksum of downloaded bytes."""
    return hashlib.sha256(content).hexdigest()


def download_file(url: str, destination: Path) -> tuple[bytes | None, str | None]:
    """Download one file. Return (content, error); error is None on success."""
    try:
        response = requests.get(
            url,
            timeout=60,
            headers={"User-Agent": "fpl-course-project/1.0"},
        )
    except requests.RequestException as exc:
        return None, f"request failed: {exc}"

    if response.status_code == 404:
        return None, "HTTP 404 (file not in the pinned repository snapshot)"
    if response.status_code != 200:
        return None, f"HTTP {response.status_code}"
    if not response.content:
        return None, "empty response"

    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(response.content)
    return response.content, None


def manual_instructions(missing: list[dict]) -> None:
    """Print clear instructions for files that could not be downloaded."""
    if not missing:
        return

    print("\nManual download instructions")
    print("----------------------------")
    print("Some files were not available at the pinned commit.")
    print("Download the missing files from the GitHub repository and place them here:")
    for item in missing:
        print(f"  {item['path']}  ({item['reason']})")

    seasons = sorted({item["season"] for item in missing})
    print("\nSeason folders:")
    for season in seasons:
        print(f"  {config.DATA_REPO_URL}/tree/{config.DATA_COMMIT_SHA}/data/{season}")
    print("\nKeep the same file names and sub-folders (for example gws/merged_gw.csv).")


def main() -> None:
    """Download all configured files and write data/raw/MANIFEST.json."""
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)

    entries: list[dict] = []
    missing: list[dict] = []

    for season in config.SEASONS:
        for label, relative_file in config.SEASON_FILES.items():
            url = f"{config.RAW_BASE_URL}/{season}/{relative_file}"
            destination = config.RAW_DIR / season / relative_file
            print(f"Downloading {season} {label}: {url}")

            content, error = download_file(url, destination)
            if error is not None:
                print(f"  WARNING: {error}")
                missing.append(
                    {
                        "season": season,
                        "file": label,
                        "path": destination.as_posix(),
                        "url": url,
                        "reason": error,
                    }
                )
                continue

            rows = None
            encoding = None
            try:
                frame, encoding = read_csv_with_fallback(destination)
                rows = int(len(frame))
            except Exception as exc:  # keep going; the audit will report the problem
                print(f"  WARNING: downloaded file could not be read: {exc}")

            entries.append(
                {
                    "season": season,
                    "file": label,
                    "path": destination.as_posix(),
                    "url": url,
                    "downloaded_at": datetime.now(timezone.utc).isoformat(
                        timespec="seconds"
                    ),
                    "sha256": sha256_bytes(content),
                    "rows": rows,
                    "encoding": encoding,
                }
            )
            print(f"  saved {destination.as_posix()} ({rows} rows, {encoding})")

    manifest = {
        "source": config.DATA_REPO_URL,
        "commit_sha": config.DATA_COMMIT_SHA,
        "commit_sha_date": config.DATA_COMMIT_DATE,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "files": entries,
        "missing": missing,
    }
    config.MANIFEST_PATH.write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )

    print(
        f"\nWrote {config.MANIFEST_PATH.as_posix()} "
        f"({len(entries)} files, {len(missing)} missing)."
    )
    manual_instructions(missing)


if __name__ == "__main__":
    main()
