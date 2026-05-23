#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import zipfile
import shutil
from datetime import datetime
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps
from mlcroissant._src.core import constants
from mlcroissant._src.core.context import Context
from mlcroissant._src.core.context import CroissantVersion
from mlcroissant._src.structure_graph.nodes.field import Field
from mlcroissant._src.structure_graph.nodes.file_object import FileObject
from mlcroissant._src.structure_graph.nodes.file_set import FileSet
from mlcroissant._src.structure_graph.nodes.metadata import Metadata
from mlcroissant._src.structure_graph.nodes.record_set import RecordSet
from mlcroissant._src.structure_graph.nodes.source import Extract
from mlcroissant._src.structure_graph.nodes.source import Source


CODE_INCLUDE_DIRS = ("proposal_space_route", "scripts", "tests")
CODE_INCLUDE_FILES = {
    "pyproject.toml",
    "PACKAGE_NOTE.md",
    "PROPOSAL_ROUTE_MAP.md",
}
CODE_ALLOWED_SUFFIXES = {".py", ".md", ".txt", ".toml", ".cff", ".sh", ".yaml", ".yml"}
CODE_EXCLUDE_DIR_NAMES = {
    ".git",
    ".github",
    ".idea",
    ".pytest_cache",
    "__pycache__",
    ".ipynb_checkpoints",
    "artifacts",
    "cache",
    "data",
    "experiments",
    "outputs",
    "proof_outputs",
    "reports",
    "controlnet_rwtd_checkpoints",
    "dtd_selected",
}

DATASET_ALLOWED_SUFFIXES = {".md", ".txt", ".csv", ".cff", ".json"}
DATASET_INCLUDE_FILES = {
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
}
DATASET_SAMPLE_COUNT = 32
DATASET_PREVIEW_COLUMNS = 4
DATASET_PREVIEW_ROWS = 4
DATASET_KAGGLE_URL = "https://www.kaggle.com/datasets/architexanonymous/cstd-controlnet-bridge-neurips-2026-review"
DATASET_CITATION = (
    "@misc{architexture_cstd_2026, "
    "title={CSTD - ControlNet Synthetic Texture Dataset}, "
    "year={2026}, "
    "note={Anonymous NeurIPS 2026 ED release}}"
)


@dataclass(frozen=True)
class FileRecord:
    rel_path: str
    size: int
    sha256: str


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_clean_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def is_excluded(path: Path, excluded_names: set[str]) -> bool:
    return any(part in excluded_names for part in path.parts)


def copy_text_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")


def copy_allowed_tree(
    *,
    source_root: Path,
    target_root: Path,
    include_dirs: tuple[str, ...],
    include_files: set[str],
    allowed_suffixes: set[str],
    excluded_dir_names: set[str],
) -> list[FileRecord]:
    records: list[FileRecord] = []

    for rel_name in include_files:
        src = source_root / rel_name
        if not src.exists() or not src.is_file():
            continue
        dst = target_root / rel_name
        copy_text_file(src, dst)
        records.append(FileRecord(rel_name, dst.stat().st_size, sha256_file(dst)))

    for include_dir in include_dirs:
        src_dir = source_root / include_dir
        if not src_dir.is_dir():
            continue
        for src in sorted(src_dir.rglob("*")):
            if not src.is_file():
                continue
            if is_excluded(src.relative_to(source_root), excluded_dir_names):
                continue
            if src.suffix.lower() not in allowed_suffixes:
                continue
            rel_path = src.relative_to(source_root).as_posix()
            dst = target_root / rel_path
            copy_text_file(src, dst)
            records.append(FileRecord(rel_path, dst.stat().st_size, sha256_file(dst)))

    records.sort(key=lambda r: r.rel_path)
    return records


def write_checksums(path: Path, records: list[FileRecord]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(f"{record.sha256}  {record.rel_path}\n")


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def build_croissant_metadata(
    *,
    dataset_root: Path,
    sample_rows: list[dict[str, object]],
    width: int,
    height: int,
) -> Metadata:
    """Construct a validated Croissant metadata object for the CSTD release."""

    ctx = Context(conforms_to=CroissantVersion.V_1_1)

    def make_file_object(
        *,
        file_id: str,
        rel_path: str,
        encoding_formats: list[str],
        sha256: str | None = None,
    ) -> FileObject:
        return FileObject(
            ctx=ctx,
            id=file_id,
            name=rel_path,
            content_url=rel_path,
            encoding_formats=encoding_formats,
            sha256=sha256,
        )

    def make_file_set(*, file_id: str, rel_paths: list[str], encoding_formats: list[str]) -> FileSet:
        return FileSet(
            ctx=ctx,
            id=file_id,
            name=file_id,
            includes=rel_paths,
            encoding_formats=encoding_formats,
        )

    distribution = [
        make_file_object(
            file_id="manifest",
            rel_path="manifest.csv",
            encoding_formats=["text/csv"],
            sha256=sha256_file(dataset_root / "manifest.csv"),
        ),
        make_file_object(
            file_id="sample-manifest",
            rel_path="samples/sample_manifest.csv",
            encoding_formats=["text/csv"],
            sha256=sha256_file(dataset_root / "samples" / "sample_manifest.csv"),
        ),
        make_file_object(
            file_id="source-assets",
            rel_path="source_assets.csv",
            encoding_formats=["text/csv"],
            sha256=sha256_file(dataset_root / "source_assets.csv"),
        ),
        make_file_object(
            file_id="readme",
            rel_path="README.md",
            encoding_formats=["text/markdown"],
            sha256=sha256_file(dataset_root / "README.md"),
        ),
        make_file_object(
            file_id="license",
            rel_path="LICENSE",
            encoding_formats=["text/plain"],
            sha256=sha256_file(dataset_root / "LICENSE"),
        ),
        make_file_object(
            file_id="citation",
            rel_path="CITATION.cff",
            encoding_formats=["text/yaml"],
            sha256=sha256_file(dataset_root / "CITATION.cff"),
        ),
        make_file_object(
            file_id="dataset-metadata",
            rel_path="dataset-metadata.json",
            encoding_formats=["application/json"],
            sha256=sha256_file(dataset_root / "dataset-metadata.json"),
        ),
        make_file_object(
            file_id="metadata",
            rel_path="metadata.json",
            encoding_formats=["application/json"],
            sha256=sha256_file(dataset_root / "metadata.json"),
        ),
        make_file_object(
            file_id="preview-grid",
            rel_path="samples/preview_grid.png",
            encoding_formats=["image/png"],
            sha256=sha256_file(dataset_root / "samples" / "preview_grid.png"),
        ),
        make_file_set(
            file_id="images",
            rel_paths=["images/*.png"],
            encoding_formats=["image/png"],
        ),
        make_file_set(
            file_id="regions",
            rel_paths=["regions/*.png"],
            encoding_formats=["image/png"],
        ),
        make_file_set(
            file_id="edges",
            rel_paths=["edges/*.png"],
            encoding_formats=["image/png"],
        ),
        make_file_set(
            file_id="sample-images",
            rel_paths=["samples/images/*.png"],
            encoding_formats=["image/png"],
        ),
        make_file_set(
            file_id="sample-regions",
            rel_paths=["samples/regions/*.png"],
            encoding_formats=["image/png"],
        ),
        make_file_set(
            file_id="sample-edges",
            rel_paths=["samples/edges/*.png"],
            encoding_formats=["image/png"],
        ),
    ]

    fields: list[Field] = []
    for col, dtype in [
        ("sample_id", constants.DataType.TEXT),
        ("split", constants.DataType.TEXT),
        ("dataset_route", constants.DataType.TEXT),
        ("image_path", constants.DataType.TEXT),
        ("region_path", constants.DataType.TEXT),
        ("edge_path", constants.DataType.TEXT),
        ("width", constants.DataType.INTEGER),
        ("height", constants.DataType.INTEGER),
        ("is_synthetic", constants.DataType.BOOL),
        ("sha256_image", constants.DataType.TEXT),
        ("sha256_region", constants.DataType.TEXT),
        ("sha256_edge", constants.DataType.TEXT),
    ]:
        fields.append(
            Field(
                ctx=ctx,
                id=col,
                name=col,
                data_types=[dtype],
                source=Source(
                    ctx=ctx,
                    file_object="manifest",
                    extract=Extract(column=col),
                ),
            )
        )

    record_set = RecordSet(
        ctx=ctx,
        id="manifest-records",
        name="manifest-records",
        key=["sample_id"],
        fields=fields,
        examples=sample_rows,
    )

    metadata = Metadata(
        ctx=ctx,
        id="cstd",
        name="CSTD - ControlNet Synthetic Texture Dataset",
        description=(
            "Synthetic stitched ControlNet texture benchmark with image/region/edge "
            "triples used as the appendix bridge route in ArchiTexture."
        ),
        url=DATASET_KAGGLE_URL,
        license=["https://creativecommons.org/licenses/by/4.0/"],
        version="1.0.0",
        sd_version="1.1.0",
        cite_as=DATASET_CITATION,
        date_created=datetime(2026, 5, 4),
        date_modified=datetime(2026, 5, 4),
        date_published=datetime(2026, 5, 4),
        distribution=distribution,
        record_sets=[record_set],
        data_collection=(
            "Synthetic stitched ControlNet texture dataset retained for the ArchiTexture "
            "bridge route."
        ),
        data_collection_type=["synthetic", "generated"],
        data_collection_missing_data=(
            "No human-collection missing-data process applies; the release is a frozen "
            "synthetic benchmark package."
        ),
        data_collection_raw_data=(
            "Raw source textures are not redistributed in this package; only derived "
            "benchmark outputs, sample pack, and manifests are released."
        ),
        data_imputation_protocol="No imputation was applied.",
        data_preprocessing_protocol=[
            "Canonical path normalization, SHA-256 hashing, sample-pack extraction, and preview-grid generation."
        ],
        data_manipulation_protocol="The release package is a frozen retained benchmark artifact.",
        data_annotation_protocol=[
            "No human annotation; region and edge masks are algorithmically generated by the ControlNet bridge pipeline."
        ],
        data_annotation_platform=["No manual annotation platform; automated generation only."],
        data_annotation_analysis=["Automated consistency checks only."],
        annotations_per_item=(
            "0 human annotations per item; 1 synthetic region mask and 1 synthetic edge mask per image."
        ),
        annotator_demographics=["Not applicable; no human annotators."],
        machine_annotation_tools=[
            "Custom ArchiTexture generator",
            "Pillow preprocessing",
            "Kaggle packaging",
        ],
        data_biases=[
            "Synthetic generation biases inherited from the base model and source texture pool.",
            "Coverage is limited to the retained controlnet bridge route.",
        ],
        data_use_cases=[
            "Reviewer-accessible benchmark evaluation of control-guided texture partitioning routes."
        ],
        data_limitations=[
            "Synthetic benchmark artifacts do not establish real-world safety or deployment claims.",
            "The retained release is frozen and not a complete regeneration log.",
        ],
        data_social_impact=(
            "Useful as a controlled benchmark for evaluating bridge-style texture "
            "partitioning, but not as evidence of deployment robustness."
        ),
        personal_sensitive_information=[
            "No personal or sensitive human information intentionally collected or released."
        ],
        data_release_maintenance_plan=(
            "The release is frozen; only checksum or documentation corrections are expected "
            "before camera-ready mirroring."
        ),
    )
    return metadata


def validate_croissant_json(croissant_path: Path) -> str:
    """Run the official Croissant validator and return the combined log."""

    result = subprocess.run(
        ["mlcroissant", "validate", "--jsonld", str(croissant_path)],
        check=False,
        capture_output=True,
        text=True,
    )
    stdout = (result.stdout or "").strip()
    stderr = (result.stderr or "").strip()
    output_lines = [
        f"$ mlcroissant validate --jsonld {croissant_path}",
        f"exit_code: {result.returncode}",
        "[stdout]",
        stdout or "(empty)",
        "[stderr]",
        stderr or "(empty)",
    ]
    output = "\n".join(output_lines) + "\n"
    if result.returncode != 0:
        raise RuntimeError(
            f"Croissant validation failed for {croissant_path} with exit code {result.returncode}.\n{output}"
        )
    return output


def write_openreview_artifacts(
    *,
    dataset_root: Path,
    artifacts_root: Path,
) -> Path:
    """Create a reviewer upload ZIP with the validated Croissant files."""

    zip_path = dataset_root / "openreview_artifacts.zip"
    include_map = [
        ("croissant.json", dataset_root / "croissant.json"),
        ("croissant_validation.txt", artifacts_root / "croissant_validation.txt"),
        ("artifact_README.md", artifacts_root / "artifact_README.md"),
        ("checksums.sha256", dataset_root / "checksums.sha256"),
        ("sample_manifest.csv", dataset_root / "samples" / "sample_manifest.csv"),
        ("source_assets.csv", dataset_root / "source_assets.csv"),
        ("manifest.csv", dataset_root / "manifest.csv"),
        ("preview_grid.png", dataset_root / "samples" / "preview_grid.png"),
    ]
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
        for arcname, src in include_map:
            if src.is_file():
                zf.write(src, arcname)
    return zip_path


def build_code_release(source_root: Path, out_root: Path) -> None:
    ensure_clean_dir(out_root)

    records = copy_allowed_tree(
        source_root=source_root,
        target_root=out_root,
        include_dirs=CODE_INCLUDE_DIRS,
        include_files=CODE_INCLUDE_FILES,
        allowed_suffixes=CODE_ALLOWED_SUFFIXES,
        excluded_dir_names=CODE_EXCLUDE_DIR_NAMES,
    )

    license_text = """MIT License

Copyright (c) 2026 ArchiTexture Authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""
    (out_root / "LICENSE").write_text(license_text, encoding="utf-8")
    (out_root / "CITATION.cff").write_text(
        "\n".join(
            [
                "cff-version: 1.2.0",
                "title: ArchiTexture",
                "message: If you use this repository, please cite the accompanying paper and software release.",
                "type: software",
                "authors:",
                "  - family-names: Anonymous",
                "    given-names: Authors",
                "repository-code: https://example.com/anonymous-repository",
                "abstract: Proposal-space commitment above a frozen SAM proposal bank for texture partition recovery.",
                "license: MIT",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (out_root / ".gitignore").write_text("__pycache__/\n*.pyc\n.pytest_cache/\n", encoding="utf-8")

    records.extend(
        [
            FileRecord("LICENSE", (out_root / "LICENSE").stat().st_size, sha256_file(out_root / "LICENSE")),
            FileRecord(
                "CITATION.cff", (out_root / "CITATION.cff").stat().st_size, sha256_file(out_root / "CITATION.cff")
            ),
            FileRecord(".gitignore", (out_root / ".gitignore").stat().st_size, sha256_file(out_root / ".gitignore")),
        ]
    )
    records.sort(key=lambda r: r.rel_path)

    readme = f"""# ArchiTexture Proposal-Space Release

This directory is the anonymous code release bundle for the NeurIPS 2026 ED submission.

What is included:

- the proposal-space implementation in `proposal_space_route/`
- the retained scripts in `scripts/`
- the lightweight regression tests in `tests/`
- the release metadata and package manifest files at the repository root

What is intentionally omitted:

- heavyweight checkpoints and model artifacts
- raw benchmark data roots
- experiment outputs and large report trees
- local environment caches and notebook scratch files

Quick start:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
python -m pytest tests -q
```

The dataset-dependent entrypoints expect the external dataset releases documented in the dataset package.
"""
    (out_root / "README.md").write_text(readme, encoding="utf-8")

    release_manifest = {
        "bundle": "architexture-neurips-2026-code",
        "source_root": str(source_root),
        "output_root": str(out_root),
        "included_file_count": len(records),
        "included_byte_count": sum(r.size for r in records),
        "excluded_dir_names": sorted(CODE_EXCLUDE_DIR_NAMES),
        "included_suffixes": sorted(CODE_ALLOWED_SUFFIXES),
        "notes": [
            "The code bundle is a clean subset of the retained proposal-space package.",
            "Large data, checkpoints, and run outputs are deliberately omitted.",
        ],
    }
    write_json(out_root / "release_manifest.json", release_manifest)

    manifest_rows = [
        {"rel_path": record.rel_path, "size": record.size, "sha256": record.sha256}
        for record in records
    ]
    with (out_root / "release_manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["rel_path", "size", "sha256"])
        writer.writeheader()
        writer.writerows(manifest_rows)

    write_checksums(out_root / "checksums.sha256", records)


def load_image(path: Path) -> Image.Image:
    return Image.open(path).convert("RGB")


def load_mask(path: Path) -> Image.Image:
    return Image.open(path).convert("L")


def natural_sort_key(text: str) -> tuple[int, str]:
    try:
        return int(text), text
    except ValueError:
        return (10**9, text)


def discover_cstd_ids(dataset_root: Path) -> list[str]:
    image_dir = dataset_root / "images"
    region_dir = dataset_root / "regions"
    edge_dir = dataset_root / "edges"
    if not image_dir.is_dir() or not region_dir.is_dir() or not edge_dir.is_dir():
        raise FileNotFoundError("Expected images/, regions/, and edges/ under the dataset root.")
    ids = []
    for p in sorted(image_dir.glob("*")):
        if not p.is_file():
            continue
        stem = p.stem
        if (region_dir / f"{stem}.png").is_file() and (edge_dir / f"{stem}.png").is_file():
            ids.append(stem)
    ids.sort(key=natural_sort_key)
    if not ids:
        raise RuntimeError("No matched image/region/edge triples found.")
    return ids


def select_sample_ids(image_ids: list[str], sample_count: int) -> list[str]:
    if sample_count <= 0:
        return []
    if sample_count >= len(image_ids):
        return list(image_ids)
    if sample_count == 1:
        return [image_ids[0]]
    indices = {
        round(i * (len(image_ids) - 1) / (sample_count - 1))
        for i in range(sample_count)
    }
    return [image_ids[i] for i in sorted(indices)]


def infer_image_size(dataset_root: Path, image_ids: list[str]) -> tuple[int, int]:
    sample = dataset_root / "images" / f"{image_ids[0]}.png"
    with Image.open(sample) as im:
        return im.size


def build_preview_grid(sample_root: Path, sample_ids: list[str]) -> None:
    image_paths = [sample_root / "images" / f"{sid}.png" for sid in sample_ids]
    mask_paths = [sample_root / "regions" / f"{sid}.png" for sid in sample_ids]
    edge_paths = [sample_root / "edges" / f"{sid}.png" for sid in sample_ids]

    tile_w, tile_h = 256, 256
    label_h = 22
    cols = DATASET_PREVIEW_COLUMNS
    rows = DATASET_PREVIEW_ROWS
    canvas = Image.new("RGB", (cols * tile_w, rows * (tile_h + label_h)), (248, 249, 251))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
    except Exception:
        font = ImageFont.load_default()

    for idx, sid in enumerate(sample_ids[: cols * rows]):
        row = idx // cols
        col = idx % cols
        x0 = col * tile_w
        y0 = row * (tile_h + label_h)
        image = ImageOps.fit(load_image(image_paths[idx]), (tile_w, tile_h), method=Image.Resampling.LANCZOS)
        mask = ImageOps.fit(load_mask(mask_paths[idx]), (tile_w, tile_h), method=Image.Resampling.NEAREST)
        edge = ImageOps.fit(load_mask(edge_paths[idx]), (tile_w, tile_h), method=Image.Resampling.NEAREST)
        overlay = image.copy()
        overlay_px = overlay.load()
        mask_px = mask.load()
        edge_px = edge.load()
        for y in range(tile_h):
            for x in range(tile_w):
                if mask_px[x, y] > 127:
                    r, g, b = overlay_px[x, y]
                    overlay_px[x, y] = (min(255, int(r * 0.72 + 60)), int(g * 0.72), int(b * 0.72))
                if edge_px[x, y] > 127:
                    overlay_px[x, y] = (255, 80, 40)
        canvas.paste(overlay, (x0, y0))
        draw.rectangle([x0, y0 + tile_h, x0 + tile_w, y0 + tile_h + label_h], fill=(236, 239, 243))
        draw.text((x0 + 8, y0 + tile_h + 4), sid, fill=(35, 41, 46), font=font)

    canvas.save(sample_root / "preview_grid.png")


def build_cstd_release(dataset_root: Path, sample_count: int) -> None:
    image_ids = discover_cstd_ids(dataset_root)
    width, height = infer_image_size(dataset_root, image_ids)
    sample_ids = select_sample_ids(image_ids, min(sample_count, len(image_ids)))
    sample_root = dataset_root / "samples"
    artifacts_root = dataset_root / "artifacts"
    ensure_clean_dir(sample_root)
    artifacts_root.mkdir(parents=True, exist_ok=True)

    full_records: list[dict[str, object]] = []
    sample_rows: list[dict[str, object]] = []

    for image_id in image_ids:
        image_path = dataset_root / "images" / f"{image_id}.png"
        region_path = dataset_root / "regions" / f"{image_id}.png"
        edge_path = dataset_root / "edges" / f"{image_id}.png"
        record = {
            "sample_id": image_id,
            "split": "benchmark",
            "dataset_route": "controlnet_bridge_cstd",
            "image_path": f"images/{image_id}.png",
            "region_path": f"regions/{image_id}.png",
            "edge_path": f"edges/{image_id}.png",
            "width": width,
            "height": height,
            "is_synthetic": True,
            "sha256_image": sha256_file(image_path),
            "sha256_region": sha256_file(region_path),
            "sha256_edge": sha256_file(edge_path),
        }
        full_records.append(record)
        if image_id in sample_ids:
            sample_rows.append(record)
            (sample_root / "images").mkdir(parents=True, exist_ok=True)
            (sample_root / "regions").mkdir(parents=True, exist_ok=True)
            (sample_root / "edges").mkdir(parents=True, exist_ok=True)
            shutil.copy2(image_path, sample_root / "images" / f"{image_id}.png")
            shutil.copy2(region_path, sample_root / "regions" / f"{image_id}.png")
            shutil.copy2(edge_path, sample_root / "edges" / f"{image_id}.png")

    build_preview_grid(sample_root, sample_ids[: DATASET_PREVIEW_COLUMNS * DATASET_PREVIEW_ROWS])

    manifest_path = dataset_root / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "sample_id",
                "split",
                "dataset_route",
                "image_path",
                "region_path",
                "edge_path",
                "width",
                "height",
                "is_synthetic",
                "sha256_image",
                "sha256_region",
                "sha256_edge",
            ],
        )
        writer.writeheader()
        writer.writerows(full_records)

    sample_manifest_path = sample_root / "sample_manifest.csv"
    with sample_manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "sample_id",
                "split",
                "dataset_route",
                "image_path",
                "region_path",
                "edge_path",
                "width",
                "height",
                "is_synthetic",
                "sha256_image",
                "sha256_region",
                "sha256_edge",
            ],
        )
        writer.writeheader()
        writer.writerows(sample_rows)

    source_assets = [
        {
            "asset_name": "CSTD release",
            "kind": "generated dataset",
            "source_url": "kaggle://architexanonymous/cstd-controlnet-bridge-neurips-2026-review",
            "license": "CC BY 4.0",
            "redistribution_allowed": "yes",
            "derived_release_allowed": "yes",
            "notes": "Synthetic stitched ControlNet benchmark released for review and reproducibility.",
        },
        {
            "asset_name": "ControlNet checkpoint",
            "kind": "generator model",
            "source_url": "lllyasviel/sd-controlnet-canny",
            "license": "upstream model card",
            "redistribution_allowed": "unknown",
            "derived_release_allowed": "unknown",
            "notes": "The retained fine-tune checkpoint is documented in the repo; this release ships the generated dataset only.",
        },
        {
            "asset_name": "Base diffusion model",
            "kind": "generator model",
            "source_url": "runwayml/stable-diffusion-v1-5",
            "license": "upstream model card",
            "redistribution_allowed": "unknown",
            "derived_release_allowed": "unknown",
            "notes": "Loaded by model ID during generation.",
        },
        {
            "asset_name": "Texture pool",
            "kind": "generator input subset",
            "source_url": "scripts/standalone_t_sweep_bundle/dtd_selected",
            "license": "upstream dataset card",
            "redistribution_allowed": "unknown",
            "derived_release_allowed": "unknown",
            "notes": "Selected texture pool used during stitched ControlNet generation.",
        },
    ]

    with (dataset_root / "source_assets.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "asset_name",
                "kind",
                "source_url",
                "license",
                "redistribution_allowed",
                "derived_release_allowed",
                "notes",
            ],
        )
        writer.writeheader()
        writer.writerows(source_assets)

    (dataset_root / "README.md").write_text(
        f"""# CSTD - ControlNet Synthetic Texture Dataset

This directory is the local review package for the ControlNet stitched texture dataset used by the ArchiTexture paper.

Dataset summary:

- {len(image_ids)} synthetic images
- {width}x{height} images
- one binary region mask and one edge mask per image
- release license: CC BY 4.0

Directory layout:

- `images/`
- `regions/`
- `edges/`
- `samples/`
- `artifacts/`
- `manifest.csv`
- `source_assets.csv`
- `croissant.json`

Reproducibility:

```python
from scripts.feature_clustering.src.rwtd_sam3.data.cstd_binary import load_cstd_binary_overview
overview = load_cstd_binary_overview("datasets/CSTD")
print(overview.num_examples)
```

Known limitation:

The exact per-image generation seed and t value are not recoverable from the retained source logs, so the release is treated as a retained artifact rather than a regeneration script output.
""",
        encoding="utf-8",
    )

    (dataset_root / "LICENSE").write_text(
        "Creative Commons Attribution 4.0 International Public License\n"
        "SPDX-License-Identifier: CC-BY-4.0\n"
        "See https://creativecommons.org/licenses/by/4.0/legalcode.txt\n",
        encoding="utf-8",
    )

    (dataset_root / "CITATION.cff").write_text(
        "\n".join(
            [
                "cff-version: 1.2.0",
                "title: CSTD - ControlNet Synthetic Texture Dataset",
                "message: If you use this dataset, please cite the ArchiTexture paper and the dataset release.",
                "type: dataset",
                "authors:",
                "  - family-names: Anonymous",
                "    given-names: Authors",
                "repository-code: https://example.com/anonymous-cstd-release",
                "license: CC-BY-4.0",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    dataset_manifest = {
        "bundle": "controlnet-bridge-cstd",
        "dataset_root": str(dataset_root),
        "num_samples": len(image_ids),
        "sample_count": len(sample_rows),
        "image_size": {"width": width, "height": height},
        "sample_ids": sample_ids,
    }
    write_json(dataset_root / "release_manifest.json", dataset_manifest)

    croissant = build_croissant_metadata(
        dataset_root=dataset_root,
        sample_rows=sample_rows,
        width=width,
        height=height,
    )
    write_json(dataset_root / "croissant.json", croissant.to_json())

    validation_log = validate_croissant_json(dataset_root / "croissant.json")
    write_text(artifacts_root / "croissant_validation.txt", validation_log)

    artifact_readme = f"""# CSTD Review Artifacts

Canonical dataset URL:

- {DATASET_KAGGLE_URL}

Code repository:

- https://github.com/architextureanonymous/architexture-neurips-2026-code

Included files:

- `croissant.json`
- `croissant_validation.txt`
- `artifact_README.md`
- `checksums.sha256`
- `sample_manifest.csv`
- `source_assets.csv`

Reviewer smoke test:

```bash
python -m pytest ArchiTexture_NeurIPS_ED_submission_20260502/code_release/tests -q
python scripts/build_neurips_release.py cstd
mlcroissant validate --jsonld datasets/CSTD/croissant.json
```

Expected results:

- `5 passed`
- Croissant validation returns exit code 0
- The Kaggle dataset page is the reviewer entrypoint for the private release
"""
    write_text(artifacts_root / "artifact_README.md", artifact_readme)

    sample_records = [
        FileRecord(
            rel_path="manifest.csv",
            size=manifest_path.stat().st_size,
            sha256=sha256_file(manifest_path),
        ),
        FileRecord(
            rel_path="source_assets.csv",
            size=(dataset_root / "source_assets.csv").stat().st_size,
            sha256=sha256_file(dataset_root / "source_assets.csv"),
        ),
        FileRecord(
            rel_path="croissant.json",
            size=(dataset_root / "croissant.json").stat().st_size,
            sha256=sha256_file(dataset_root / "croissant.json"),
        ),
        FileRecord(
            rel_path="README.md",
            size=(dataset_root / "README.md").stat().st_size,
            sha256=sha256_file(dataset_root / "README.md"),
        ),
        FileRecord(
            rel_path="LICENSE",
            size=(dataset_root / "LICENSE").stat().st_size,
            sha256=sha256_file(dataset_root / "LICENSE"),
        ),
        FileRecord(
            rel_path="CITATION.cff",
            size=(dataset_root / "CITATION.cff").stat().st_size,
            sha256=sha256_file(dataset_root / "CITATION.cff"),
        ),
        FileRecord(
            rel_path="dataset-metadata.json",
            size=(dataset_root / "dataset-metadata.json").stat().st_size,
            sha256=sha256_file(dataset_root / "dataset-metadata.json"),
        ),
        FileRecord(
            rel_path="metadata.json",
            size=(dataset_root / "metadata.json").stat().st_size,
            sha256=sha256_file(dataset_root / "metadata.json"),
        ),
        FileRecord(
            rel_path="artifacts/croissant_validation.txt",
            size=(artifacts_root / "croissant_validation.txt").stat().st_size,
            sha256=sha256_file(artifacts_root / "croissant_validation.txt"),
        ),
        FileRecord(
            rel_path="artifacts/artifact_README.md",
            size=(artifacts_root / "artifact_README.md").stat().st_size,
            sha256=sha256_file(artifacts_root / "artifact_README.md"),
        ),
        FileRecord(
            rel_path="samples/sample_manifest.csv",
            size=sample_manifest_path.stat().st_size,
            sha256=sha256_file(sample_manifest_path),
        ),
        FileRecord(
            rel_path="samples/preview_grid.png",
            size=(sample_root / "preview_grid.png").stat().st_size,
            sha256=sha256_file(sample_root / "preview_grid.png"),
        ),
    ]
    for subdir in ("images", "regions", "edges"):
        for sid in sample_ids:
            sample_records.append(
                FileRecord(
                    rel_path=f"samples/{subdir}/{sid}.png",
                    size=(sample_root / subdir / f"{sid}.png").stat().st_size,
                    sha256=sha256_file(sample_root / subdir / f"{sid}.png"),
                )
            )

    write_checksums(dataset_root / "checksums.sha256", sample_records)

    write_openreview_artifacts(dataset_root=dataset_root, artifacts_root=artifacts_root)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build anonymous NeurIPS release artifacts.")
    sub = p.add_subparsers(dest="cmd", required=True)

    code = sub.add_parser("code", help="Build the anonymous code release bundle.")
    code.add_argument(
        "--source-root",
        type=Path,
        default=Path("ArchiTexture_NeurIPS_ED_submission_20260502") / "proposal-space-route",
    )
    code.add_argument(
        "--output-root",
        type=Path,
        default=Path("ArchiTexture_NeurIPS_ED_submission_20260502") / "code_release",
    )

    data = sub.add_parser("cstd", help="Build the CSTD dataset release package in-place.")
    data.add_argument("--dataset-root", type=Path, default=Path("datasets/CSTD"))
    data.add_argument("--sample-count", type=int, default=DATASET_SAMPLE_COUNT)

    all_cmd = sub.add_parser("all", help="Build both code and dataset release artifacts.")
    all_cmd.add_argument(
        "--source-root",
        type=Path,
        default=Path("ArchiTexture_NeurIPS_ED_submission_20260502") / "proposal-space-route",
    )
    all_cmd.add_argument(
        "--output-root",
        type=Path,
        default=Path("ArchiTexture_NeurIPS_ED_submission_20260502") / "code_release",
    )
    all_cmd.add_argument("--dataset-root", type=Path, default=Path("datasets/CSTD"))
    all_cmd.add_argument("--sample-count", type=int, default=DATASET_SAMPLE_COUNT)

    return p.parse_args()


def main() -> int:
    args = parse_args()
    if args.cmd == "code":
        build_code_release(args.source_root, args.output_root)
        print(f"built code release at {args.output_root}")
        return 0
    if args.cmd == "cstd":
        build_cstd_release(args.dataset_root, args.sample_count)
        print(f"stamped CSTD release artifacts at {args.dataset_root}")
        return 0
    if args.cmd == "all":
        build_code_release(args.source_root, args.output_root)
        build_cstd_release(args.dataset_root, args.sample_count)
        print("built code and dataset release artifacts")
        return 0
    raise AssertionError(f"Unhandled command: {args.cmd}")


if __name__ == "__main__":
    raise SystemExit(main())
