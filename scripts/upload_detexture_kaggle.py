#!/usr/bin/env python3
"""Upload the DeTexture ADE20K review dataset to Kaggle using a Bearer token."""
from __future__ import annotations

import argparse
import os
import sys
import time
import zipfile
from pathlib import Path

import requests


KAGGLE_API = "https://www.kaggle.com/api/v1"
DATASET_SLUG = "detexture-ade20k-review"
DATASET_TITLE = "DeTexture ADE20K Review"


def _headers(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _create_dataset_with_blob(token: str, username: str, title: str, slug: str, is_private: bool, blob_token: str) -> dict:
    url = f"{KAGGLE_API}/datasets/create/new"
    payload = {
        "ownerSlug": username,
        "slug": slug,
        "title": title,
        "licenseName": "CC BY-NC 4.0",
        "isPrivate": is_private,
        "files": [{"token": blob_token}],
        "convertToCsv": False,
    }
    r = requests.post(url, json=payload, headers=_headers(token))
    r.raise_for_status()
    return r.json()


def _add_dataset_version(token: str, username: str, slug: str, blob_token: str, notes: str) -> dict:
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


def _blob_upload_start(token: str, filename: str) -> dict:
    url = f"{KAGGLE_API}/blobs/upload"
    payload = {
        "type": "dataset",
        "name": filename,
        "lastModifiedEpochSeconds": int(time.time()),
    }
    r = requests.post(url, json=payload, headers=_headers(token))
    r.raise_for_status()
    return r.json()


def _upload_file_to_blob(create_url: str, file_path: Path) -> None:
    size = file_path.stat().st_size
    print(f"  uploading {file_path.name} ({size / 1e9:.2f} GB) …")
    with file_path.open("rb") as f:
        r = requests.put(create_url, data=f, headers={"Content-Type": "application/octet-stream"})
    r.raise_for_status()
    print("  upload complete.")


def _zip_detexture(dataset_root: Path, out_path: Path) -> None:
    include_files = [
        "README.md",
        "LICENSE",
        "CITATION.cff",
        "dataset-metadata.json",
        "release_manifest.json",
        "gallery_minimal.json",
        "croissant.json",
        "manifest.csv",
        "source_assets.csv",
        "checksums.sha256",
    ]
    include_dirs = ["assets", "samples", "artifacts"]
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
            zf.write(fp, fp.relative_to(dataset_root))
            if i % 500 == 0:
                print(f"  zipped {i}/{total}")
    print(f"Zip complete: {out_path.stat().st_size / 1e9:.2f} GB")


def main() -> int:
    parser = argparse.ArgumentParser(description="Upload the DeTexture ADE20K review dataset to Kaggle via Bearer token.")
    parser.add_argument("--token", default=os.environ.get("KAGGLE_API_TOKEN") or os.environ.get("KAGGLE_KEY", ""), help="KGAT_ API token")
    parser.add_argument("--username", default=os.environ.get("KAGGLE_USERNAME", "architexanonymous"))
    parser.add_argument("--dataset-root", type=Path, default=Path("datasets/detexture"))
    parser.add_argument("--zip-path", type=Path, default=Path("/tmp/detexture_upload.zip"))
    parser.add_argument("--public", action="store_true", help="Publish the dataset publicly instead of privately.")
    parser.add_argument("--skip-zip", action="store_true", help="Reuse existing zip at --zip-path")
    args = parser.parse_args()

    if not args.token:
        print("ERROR: provide --token or set KAGGLE_API_TOKEN (or KAGGLE_KEY)", file=sys.stderr)
        return 1

    if args.skip_zip and args.zip_path.exists():
        print(f"Reusing existing zip: {args.zip_path}")
    else:
        _zip_detexture(args.dataset_root.resolve(), args.zip_path)

    print("Starting blob upload …")
    blob_meta = _blob_upload_start(token=args.token, filename=args.zip_path.name)
    blob_token = blob_meta.get("token", "")
    print(f"  blob token: {blob_token[:40]}…")
    create_url = blob_meta.get("createUrl") or blob_meta.get("create_url")
    if not create_url:
        print(f"  full response: {blob_meta}", file=sys.stderr)
        return 1

    _upload_file_to_blob(create_url, args.zip_path)

    dataset_url = f"https://www.kaggle.com/datasets/{args.username}/{DATASET_SLUG}"
    notes = "Initial upload - DeTexture ADE20K review dataset"
    dataset_exists = False
    try:
        print(f"Creating dataset {args.username}/{DATASET_SLUG} …")
        resp = _create_dataset_with_blob(
            token=args.token,
            username=args.username,
            title=DATASET_TITLE,
            slug=DATASET_SLUG,
            is_private=not args.public,
            blob_token=blob_token,
        )
        print(f"  response: {resp}")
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
        print("  dataset exists — adding new version …")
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
