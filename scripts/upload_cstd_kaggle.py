#!/usr/bin/env python3
"""Upload CSTD dataset to Kaggle using Bearer token (KGAT_ format)."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
import zipfile
from pathlib import Path

import requests

KAGGLE_API = "https://www.kaggle.com/api/v1"
DATASET_SLUG = "cstd-controlnet-bridge-neurips-2026-review"
DATASET_TITLE = "CSTD ControlNet Bridge NeurIPS 2026 Review"


def _headers(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _create_dataset_with_blob(token: str, username: str, title: str, slug: str, is_private: bool, blob_token: str) -> dict:
    """Create dataset and attach the already-uploaded blob in one call."""
    url = f"{KAGGLE_API}/datasets/create/new"
    payload = {
        "ownerSlug": username,
        "slug": slug,
        "title": title,
        "licenseName": "CC BY 4.0",
        "isPrivate": is_private,
        "files": [{"token": blob_token}],
        "convertToCsv": False,
    }
    r = requests.post(url, json=payload, headers=_headers(token))
    r.raise_for_status()
    return r.json()


def _add_dataset_version(token: str, username: str, slug: str, blob_token: str, notes: str) -> dict:
    """Add a new version to an existing dataset."""
    url = f"{KAGGLE_API}/datasets/{username}/{slug}/versions"
    payload = {
        "versionNotes": notes,
        "files": [{"token": blob_token}],
        "convertToCsv": False,
        "deleteOldVersions": False,
    }
    r = requests.post(url, json=payload, headers=_headers(token))
    r.raise_for_status()
    return r.json()


def _blob_upload_start(token: str, filename: str, size: int) -> dict:
    url = f"{KAGGLE_API}/blobs/upload"
    payload = {
        "type": "dataset",
        "name": filename,
        "lastModifiedEpochSeconds": int(time.time()),
    }
    r = requests.post(url, json=payload, headers=_headers(token))
    r.raise_for_status()
    return r.json()


def _upload_file_to_blob(create_url: str, file_path: Path, token: str) -> None:
    """PUT the file content to the GCS signed URL returned by Kaggle."""
    size = file_path.stat().st_size
    print(f"  uploading {file_path.name} ({size / 1e9:.2f} GB) …")
    with file_path.open("rb") as f:
        r = requests.put(create_url, data=f, headers={"Content-Type": "application/octet-stream"})
    r.raise_for_status()
    print(f"  upload complete.")


def _create_dataset_version(token: str, username: str, slug: str, blob_tokens: list[dict], notes: str) -> dict:
    url = f"{KAGGLE_API}/datasets/{username}/{slug}/versions"
    payload = {
        "versionNotes": notes,
        "files": [{"token": b["token"]} for b in blob_tokens],
        "convertToCsv": False,
        "deleteOldVersions": False,
    }
    r = requests.post(url, json=payload, headers=_headers(token))
    r.raise_for_status()
    return r.json()


def _zip_cstd(dataset_root: Path, out_path: Path) -> None:
    """Zip the CSTD dataset together with the release metadata and sample pack."""
    include_files = [
        "README.md",
        "LICENSE",
        "CITATION.cff",
        "dataset-metadata.json",
        "metadata.json",
        "croissant.json",
        "manifest.csv",
        "sample_manifest.csv",
        "source_assets.csv",
        "checksums.sha256",
    ]
    include_dirs = ["images", "regions", "edges", "samples", "artifacts"]
    files_to_zip: list[Path] = []

    for rel in include_files:
        path = dataset_root / rel
        if path.is_file():
            files_to_zip.append(path)

    for sd in include_dirs:
        d = dataset_root / sd
        if d.is_dir():
            files_to_zip.extend(sorted(p for p in d.rglob("*") if p.is_file()))

    total = len(files_to_zip)
    print(f"Zipping {total} files into {out_path} …")
    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
        for i, fp in enumerate(files_to_zip, 1):
            arcname = fp.relative_to(dataset_root)
            zf.write(fp, arcname)
            if i % 1000 == 0:
                print(f"  zipped {i}/{total}")
    size_gb = out_path.stat().st_size / 1e9
    print(f"Zip complete: {size_gb:.2f} GB")


def main() -> int:
    parser = argparse.ArgumentParser(description="Upload CSTD to Kaggle via Bearer token.")
    parser.add_argument("--token", default=os.environ.get("KAGGLE_API_TOKEN") or os.environ.get("KAGGLE_KEY", ""), help="KGAT_ API token")
    parser.add_argument("--username", default=os.environ.get("KAGGLE_USERNAME", "architexanonymous"))
    parser.add_argument("--dataset-root", type=Path, default=Path("datasets/CSTD"))
    parser.add_argument("--zip-path", type=Path, default=Path("/tmp/cstd_upload.zip"))
    parser.add_argument("--private", action="store_true", default=False)
    parser.add_argument("--skip-zip", action="store_true", help="Reuse existing zip at --zip-path")
    args = parser.parse_args()

    if not args.token:
        print("ERROR: provide --token or set KAGGLE_API_TOKEN (or KAGGLE_KEY)", file=sys.stderr)
        return 1

    # 1. zip
    if args.skip_zip and args.zip_path.exists():
        print(f"Reusing existing zip: {args.zip_path}")
    else:
        _zip_cstd(args.dataset_root.resolve(), args.zip_path)

    # 2. start blob upload (get GCS signed URL)
    print("Starting blob upload …")
    blob_meta = _blob_upload_start(
        token=args.token,
        filename=args.zip_path.name,
        size=args.zip_path.stat().st_size,
    )
    blob_token = blob_meta.get("token", "")
    print(f"  blob token: {blob_token[:40]}…")
    create_url = blob_meta.get("createUrl") or blob_meta.get("create_url")
    if not create_url:
        print(f"  full response: {blob_meta}", file=sys.stderr)
        return 1

    # 3. PUT file to GCS
    _upload_file_to_blob(create_url, args.zip_path, args.token)

    # 4. create dataset with blob token, or add a new version if it already exists
    dataset_url = f"https://www.kaggle.com/datasets/{args.username}/{DATASET_SLUG}"
    notes = "Initial upload - CSTD ControlNet bridge dataset (10k samples)"
    dataset_exists = False
    try:
        print(f"Creating dataset {args.username}/{DATASET_SLUG} …")
        resp = _create_dataset_with_blob(
            token=args.token,
            username=args.username,
            title=DATASET_TITLE,
            slug=DATASET_SLUG,
            is_private=args.private,
            blob_token=blob_token,
        )
        print(f"  response: {resp}")
        # Kaggle returns HTTP 200 with status='Error' in the body when the dataset already exists.
        if isinstance(resp, dict) and resp.get("status") == "Error":
            dataset_exists = True
            print(f"  body-level error: {resp.get('error')} — treating as existing dataset")
    except requests.HTTPError as e:
        status = e.response.status_code if e.response is not None else None
        if status in (409, 400):
            dataset_exists = True
        else:
            raise
    if dataset_exists:
        print(f"  dataset exists — adding new version …")
        ver_resp = _add_dataset_version(
            token=args.token,
            username=args.username,
            slug=DATASET_SLUG,
            blob_token=blob_token,
            notes=notes,
        )
        print(f"  version response: {ver_resp}")

    print(f"\nDone! Dataset URL: {dataset_url}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
