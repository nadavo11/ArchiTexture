#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import zipfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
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


DATASET_SLUG = "detexture-ade20k-review"
DATASET_TITLE = "DeTexture ADE20K Review"
DATASET_KAGGLE_URL = f"https://www.kaggle.com/datasets/architexanonymous/{DATASET_SLUG}"
DATASET_CITATION = (
    "@misc{architexture_detexture_2026, "
    "title={DeTexture ADE20K Review}, "
    "year={2026}, "
    "note={Anonymous NeurIPS 2026 ED release}}"
)
DATASET_SAMPLE_COUNT = 32
PREVIEW_COLUMNS = 4
PREVIEW_ROWS = 4
LICENSE_URL = "https://creativecommons.org/licenses/by-nc/4.0/"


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


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def write_checksums(path: Path, records: list[FileRecord]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(f"{record.sha256}  {record.rel_path}\n")


def read_gallery(dataset_root: Path) -> tuple[dict[str, object], list[dict[str, str]]]:
    gallery_path = dataset_root / "gallery_minimal.json"
    payload = json.loads(gallery_path.read_text(encoding="utf-8"))
    entries = payload.get("entries")
    if not isinstance(entries, list) or not entries:
        raise RuntimeError(f"Could not read gallery entries from {gallery_path}.")
    return payload, entries


def infer_split(crop_name: str) -> str:
    if crop_name.startswith("training_"):
        return "training"
    if crop_name.startswith("validation_"):
        return "validation"
    return "unknown"


def image_size(path: Path) -> tuple[int, int]:
    with Image.open(path) as im:
        return im.size


def select_sample_indices(total: int, sample_count: int) -> list[int]:
    if sample_count <= 0:
        return []
    if sample_count >= total:
        return list(range(total))
    if sample_count == 1:
        return [0]
    indices = {
        round(i * (total - 1) / (sample_count - 1))
        for i in range(sample_count)
    }
    return sorted(indices)


def overlay_mask(base: Image.Image, mask_path: Path, color: tuple[int, int, int], alpha: float) -> Image.Image:
    mask_img = Image.open(mask_path).convert("L").resize(base.size, resample=Image.Resampling.NEAREST)
    mask = np.asarray(mask_img, dtype=np.uint8) > 127
    overlay = np.asarray(base).astype(np.float32)
    color_arr = np.asarray(color, dtype=np.float32)
    overlay[mask] = overlay[mask] * (1.0 - alpha) + color_arr * alpha
    return Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8))


def build_preview_grid(sample_rows: list[dict[str, object]], dataset_root: Path, out_path: Path) -> None:
    tile_w, tile_h = 256, 256
    label_h = 24
    cols = PREVIEW_COLUMNS
    rows = PREVIEW_ROWS
    canvas = Image.new("RGB", (cols * tile_w, rows * (tile_h + label_h)), (246, 248, 250))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
    except Exception:
        font = ImageFont.load_default()

    for idx, row in enumerate(sample_rows[: cols * rows]):
        col = idx % cols
        row_idx = idx // cols
        x0 = col * tile_w
        y0 = row_idx * (tile_h + label_h)
        crop_path = dataset_root / str(row["crop_image"])
        mask_a_path = dataset_root / str(row["mask_a"])
        mask_b_path = dataset_root / str(row["mask_b"])
        base = ImageOps.fit(Image.open(crop_path).convert("RGB"), (tile_w, tile_h), method=Image.Resampling.LANCZOS)
        base = overlay_mask(base, mask_a_path, (220, 72, 72), 0.28)
        base = overlay_mask(base, mask_b_path, (64, 116, 220), 0.22)
        canvas.paste(base, (x0, y0))
        draw.rectangle([x0, y0 + tile_h, x0 + tile_w, y0 + tile_h + label_h], fill=(236, 239, 243))
        draw.text((x0 + 8, y0 + tile_h + 4), str(row["crop_name"]), fill=(33, 37, 41), font=font)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def build_sample_pack(dataset_root: Path, sample_rows: list[dict[str, object]], sample_count: int) -> list[dict[str, object]]:
    sample_root = dataset_root / "samples"
    ensure_clean_dir(sample_root)
    (sample_root / "images").mkdir(parents=True, exist_ok=True)
    (sample_root / "masks").mkdir(parents=True, exist_ok=True)

    selected = sample_rows[:sample_count]
    sample_manifest: list[dict[str, object]] = []
    for row in selected:
        crop_name = str(row["crop_name"])
        src_image = dataset_root / str(row["crop_image"])
        src_mask_a = dataset_root / str(row["mask_a"])
        src_mask_b = dataset_root / str(row["mask_b"])
        dst_image = sample_root / "images" / f"{crop_name}.jpg"
        dst_mask_a = sample_root / "masks" / f"{crop_name}_mask_a.png"
        dst_mask_b = sample_root / "masks" / f"{crop_name}_mask_b.png"
        shutil.copy2(src_image, dst_image)
        shutil.copy2(src_mask_a, dst_mask_a)
        shutil.copy2(src_mask_b, dst_mask_b)
        sample_manifest.append(
            {
                **row,
                "crop_image": f"samples/images/{crop_name}.jpg",
                "mask_a": f"samples/masks/{crop_name}_mask_a.png",
                "mask_b": f"samples/masks/{crop_name}_mask_b.png",
            }
        )

    sample_manifest_path = sample_root / "sample_manifest.csv"
    with sample_manifest_path.open("w", newline="", encoding="utf-8") as f:
        fieldnames = list(sample_manifest[0].keys())
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(sample_manifest)

    build_preview_grid(sample_manifest[: PREVIEW_COLUMNS * PREVIEW_ROWS], dataset_root, sample_root / "preview_grid.png")
    return sample_manifest


def build_manifest(dataset_root: Path, entries: list[dict[str, str]]) -> list[dict[str, object]]:
    manifest_rows: list[dict[str, object]] = []
    for entry in entries:
        crop_name = entry["crop_name"]
        crop_path = dataset_root / str(entry["crop_image"])
        mask_a_path = dataset_root / str(entry["mask_a"])
        mask_b_path = dataset_root / str(entry["mask_b"])
        if not crop_path.is_file():
            raise FileNotFoundError(f"Missing crop image: {crop_path}")
        if not mask_a_path.is_file():
            raise FileNotFoundError(f"Missing mask_a: {mask_a_path}")
        if not mask_b_path.is_file():
            raise FileNotFoundError(f"Missing mask_b: {mask_b_path}")
        crop_w, crop_h = image_size(crop_path)
        mask_a_w, mask_a_h = image_size(mask_a_path)
        mask_b_w, mask_b_h = image_size(mask_b_path)
        if (crop_w, crop_h) != (mask_a_w, mask_a_h) or (crop_w, crop_h) != (mask_b_w, mask_b_h):
            raise ValueError(
                f"Shape mismatch for {crop_name}: image={crop_w}x{crop_h}, "
                f"mask_a={mask_a_w}x{mask_a_h}, mask_b={mask_b_w}x{mask_b_h}"
            )

        manifest_rows.append(
            {
                "sample_id": crop_name,
                "split": infer_split(crop_name),
                "crop_name": crop_name,
                "source_image_id": entry["source_image_id"],
                "source_transition": entry["source_transition"],
                "crop_image": entry["crop_image"],
                "mask_a": entry["mask_a"],
                "mask_b": entry["mask_b"],
                "texture_a": entry["texture_a"],
                "texture_b": entry["texture_b"],
                "width": crop_w,
                "height": crop_h,
                "dataset_route": "detexture_ade20k_binary",
                "source_dataset": "ADE20K",
                "is_synthetic": False,
                "sha256_crop": sha256_file(crop_path),
                "sha256_mask_a": sha256_file(mask_a_path),
                "sha256_mask_b": sha256_file(mask_b_path),
            }
        )

    return manifest_rows


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise RuntimeError(f"Refusing to write empty CSV at {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def build_croissant_metadata(
    *,
    dataset_root: Path,
    sample_rows: list[dict[str, object]],
    width: int,
    height: int,
) -> Metadata:
    ctx = Context(conforms_to=CroissantVersion.V_1_1)

    def make_file_object(*, file_id: str, rel_path: str, encoding_formats: list[str], sha256: str | None = None) -> FileObject:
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
            file_id="gallery-minimal",
            rel_path="gallery_minimal.json",
            encoding_formats=["application/json"],
            sha256=sha256_file(dataset_root / "gallery_minimal.json"),
        ),
        make_file_object(
            file_id="manifest",
            rel_path="manifest.csv",
            encoding_formats=["text/csv"],
            sha256=sha256_file(dataset_root / "manifest.csv"),
        ),
        make_file_object(
            file_id="source-assets",
            rel_path="source_assets.csv",
            encoding_formats=["text/csv"],
            sha256=sha256_file(dataset_root / "source_assets.csv"),
        ),
        make_file_object(
            file_id="sample-manifest",
            rel_path="samples/sample_manifest.csv",
            encoding_formats=["text/csv"],
            sha256=sha256_file(dataset_root / "samples" / "sample_manifest.csv"),
        ),
        make_file_object(
            file_id="preview-grid",
            rel_path="samples/preview_grid.png",
            encoding_formats=["image/png"],
            sha256=sha256_file(dataset_root / "samples" / "preview_grid.png"),
        ),
        make_file_set(file_id="assets-crops", rel_paths=["assets/crops/*.jpg"], encoding_formats=["image/jpeg"]),
        make_file_set(file_id="assets-masks", rel_paths=["assets/masks/*.png"], encoding_formats=["image/png"]),
        make_file_set(file_id="sample-images", rel_paths=["samples/images/*.jpg"], encoding_formats=["image/jpeg"]),
        make_file_set(file_id="sample-masks", rel_paths=["samples/masks/*.png"], encoding_formats=["image/png"]),
    ]

    fields: list[Field] = []
    for col, dtype in [
        ("sample_id", constants.DataType.TEXT),
        ("split", constants.DataType.TEXT),
        ("crop_name", constants.DataType.TEXT),
        ("source_image_id", constants.DataType.TEXT),
        ("source_transition", constants.DataType.TEXT),
        ("crop_image", constants.DataType.TEXT),
        ("mask_a", constants.DataType.TEXT),
        ("mask_b", constants.DataType.TEXT),
        ("texture_a", constants.DataType.TEXT),
        ("texture_b", constants.DataType.TEXT),
        ("width", constants.DataType.INTEGER),
        ("height", constants.DataType.INTEGER),
        ("dataset_route", constants.DataType.TEXT),
        ("source_dataset", constants.DataType.TEXT),
        ("is_synthetic", constants.DataType.BOOL),
        ("sha256_crop", constants.DataType.TEXT),
        ("sha256_mask_a", constants.DataType.TEXT),
        ("sha256_mask_b", constants.DataType.TEXT),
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

    return Metadata(
        ctx=ctx,
        id="detexture-ade20k-review",
        name=DATASET_TITLE,
        description=(
            "Derived review package of ADE20K crop/mask pairs used for DeTexture "
            "binary partition experiments."
        ),
        url=DATASET_KAGGLE_URL,
        license=[LICENSE_URL],
        version="1.0.0",
        sd_version="1.1.0",
        cite_as=DATASET_CITATION,
        date_created=datetime(2026, 5, 5),
        date_modified=datetime(2026, 5, 5),
        date_published=datetime(2026, 5, 5),
        distribution=distribution,
        record_sets=[record_set],
        data_collection=(
            "ADE20K-derived crop/mask pairs curated for texture-transition review and "
            "binary partition evaluation."
        ),
        data_collection_type=["derived", "curated"],
        data_collection_missing_data=(
            "The release is complete relative to the manifest; each crop has a paired "
            "mask_a and mask_b file. Any missing pair would fail the build."
        ),
        data_collection_raw_data=(
            "Source ADE20K images are not redistributed here. The release retains derived "
            "crops, paired binary masks, and textual texture labels."
        ),
        data_imputation_protocol="No imputation was applied.",
        data_preprocessing_protocol=[
            "Canonical path normalization for release metadata.",
            "SHA-256 hashing of crops, masks, and manifest files.",
            "Representative sample-pack extraction and preview-grid rendering.",
        ],
        data_manipulation_protocol=(
            "This private review package preserves the local crop/mask structure and "
            "stores all paths relative to the dataset root."
        ),
        data_annotation_protocol=[
            "Paired binary masks represent the two texture regions in each crop.",
            "Texture descriptions are retained as human-readable labels from the gallery manifest.",
        ],
        data_annotation_platform=["Manual review and curation of ADE20K-derived crops."],
        data_annotation_analysis=[
            "Image/mask dimensional consistency checks.",
            "Manifest-to-file existence checks.",
            "Preview-grid inspection for reviewer convenience.",
        ],
        annotations_per_item=(
            "One crop image, two binary masks, and two texture descriptions per sample."
        ),
        annotator_demographics=["Not collected."],
        machine_annotation_tools=[
            "Pillow",
            "NumPy",
            "Custom detexture packaging script",
        ],
        data_biases=[
            "Biases inherited from ADE20K scene composition and the curated crop selection.",
            "Binary partitions reflect the manual/derived texture-transition schema.",
        ],
        data_use_cases=[
            "Anonymous reviewer access to the DeTexture binary partition benchmark.",
            "Reproduction of the associated segmentation and partition-evaluation results.",
        ],
        data_limitations=[
            "The release is ADE20K-derived and therefore inherits source-dataset constraints.",
            "It should not be treated as a stand-alone public redistribution license grant.",
        ],
        data_social_impact=(
            "Useful for research evaluation of texture partitioning, but not a general "
            "deployment or safety benchmark."
        ),
        personal_sensitive_information=[
            "No personal or sensitive human information is intentionally collected or released."
        ],
        data_release_maintenance_plan=(
            "The release is frozen for review; only documentation or checksum corrections "
            "are expected before camera-ready mirroring."
        ),
    )


def validate_croissant_json(croissant_path: Path) -> str:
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
        raise RuntimeError(f"Croissant validation failed for {croissant_path}.\n{output}")
    return output


def write_openreview_artifacts(dataset_root: Path, artifacts_root: Path) -> Path:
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


def build_release(dataset_root: Path, sample_count: int) -> None:
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"Dataset root does not exist: {dataset_root}")

    gallery_payload, entries = read_gallery(dataset_root)
    if int(gallery_payload.get("stats", {}).get("total_crops", len(entries))) != len(entries):
        raise RuntimeError("Gallery stats total_crops does not match the number of entries.")

    manifest_rows = build_manifest(dataset_root, entries)
    write_csv(dataset_root / "manifest.csv", manifest_rows)

    sample_rows = build_sample_pack(dataset_root, manifest_rows, min(sample_count, len(manifest_rows)))
    write_csv(dataset_root / "samples" / "sample_manifest.csv", sample_rows)

    width, height = int(manifest_rows[0]["width"]), int(manifest_rows[0]["height"])

    (dataset_root / "README.md").write_text(
        f"""# {DATASET_TITLE}

This directory is the anonymous review package for the DeTexture ADE20K crop/mask dataset.

Dataset summary:

- {len(manifest_rows)} crop/mask pairs
- representative crop size: {width}x{height}
- derived from ADE20K scenes and retained as a reviewer-accessible benchmark package

Directory layout:

- `assets/crops/`
- `assets/masks/`
- `samples/images/`
- `samples/masks/`
- `samples/preview_grid.png`
- `manifest.csv`
- `sample_manifest.csv`
- `source_assets.csv`
- `croissant.json`

Reproducibility:

```python
import csv
from pathlib import Path

root = Path("datasets/detexture")
rows = list(csv.DictReader((root / "manifest.csv").open()))
print(len(rows))
```

Source terms:

- ADE20K images are subject to the ADE20K terms of use.
- This private review package preserves only derived crops, paired binary masks,
  and texture labels. It is not a substitute for the source dataset license.

Known limitations:

- The release is ADE20K-derived and should be treated as a review artifact.
- Public redistribution should be checked against the upstream ADE20K terms.
""",
        encoding="utf-8",
    )

    (dataset_root / "LICENSE").write_text(
        "\n".join(
            [
                "DeTexture ADE20K Review Package",
                "SPDX-License-Identifier: LicenseRef-ADE20K-Review",
                "",
                "This private review package contains ADE20K-derived crops and masks.",
                "The underlying ADE20K images and annotations are governed by the ADE20K",
                "terms of use at https://ade20k.csail.mit.edu/terms/.",
                "",
                "No additional public redistribution rights are granted by this file.",
                "Use is limited to the accompanying anonymous review and any rights",
                "explicitly granted by the upstream ADE20K terms.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    (dataset_root / "CITATION.cff").write_text(
        "\n".join(
            [
                "cff-version: 1.2.0",
                f"title: {DATASET_TITLE}",
                "message: If you use this dataset, please cite the ArchiTexture paper and the ADE20K sources.",
                "type: dataset",
                "authors:",
                "  - family-names: Anonymous",
                "    given-names: Authors",
                f"repository-code: https://github.com/architextureanonymous/architexture-neurips-2026-code",
                "license: LicenseRef-ADE20K-Review",
                "references:",
                "  - type: article",
                "    title: Semantic understanding of scenes through the ADE20K dataset",
                "    authors:",
                "      - name: Bolei Zhou",
                "      - name: Hang Zhao",
                "      - name: Xavier Puig",
                "      - name: Tete Xiao",
                "      - name: Sanja Fidler",
                "      - name: Adela Barriuso",
                "      - name: Antonio Torralba",
                "    year: 2019",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    dataset_metadata = {
        "id": f"architexanonymous/{DATASET_SLUG}",
        "licenses": [{"name": "CC BY-NC 4.0"}],
        "title": DATASET_TITLE,
    }
    write_json(dataset_root / "dataset-metadata.json", dataset_metadata)

    release_manifest = {
        "bundle": DATASET_SLUG,
        "dataset_root": "datasets/detexture",
        "kaggle_url": DATASET_KAGGLE_URL,
        "num_samples": len(manifest_rows),
        "sample_count": len(sample_rows),
        "preview_dimensions": {"columns": PREVIEW_COLUMNS, "rows": PREVIEW_ROWS},
        "image_size": {"width": width, "height": height},
    }
    write_json(dataset_root / "release_manifest.json", release_manifest)

    source_assets_rows = [
        {
            "asset_name": "ADE20K images",
            "kind": "source dataset",
            "source_url": "https://ade20k.csail.mit.edu/",
            "license": "non-commercial research and educational use",
            "redistribution_allowed": "restricted",
            "derived_release_allowed": "restricted",
            "notes": "Source images are not redistributed here; the private review package contains derived crops and masks only.",
        },
        {
            "asset_name": "ADE20K software and annotations",
            "kind": "source annotations/software",
            "source_url": "https://ade20k.csail.mit.edu/terms/",
            "license": "BSD-3 for software and annotations",
            "redistribution_allowed": "yes for software; restricted for source images",
            "derived_release_allowed": "yes for derived metadata; review package only for image-derived assets",
            "notes": "The review package stays within the upstream terms and is intended for anonymous review access.",
        },
        {
            "asset_name": "DeTexture ADE20K review package",
            "kind": "derived dataset",
            "source_url": f"kaggle://architexanonymous/{DATASET_SLUG}",
            "license": "CC BY-NC 4.0",
            "redistribution_allowed": "private review only",
            "derived_release_allowed": "yes for review package",
            "notes": "Anonymous release package with relative paths, checksum manifest, and a reviewer sample pack.",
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
        writer.writerows(source_assets_rows)

    croissant = build_croissant_metadata(
        dataset_root=dataset_root,
        sample_rows=sample_rows,
        width=width,
        height=height,
    )
    write_json(dataset_root / "croissant.json", croissant.to_json())

    validation_log = validate_croissant_json(dataset_root / "croissant.json")
    artifacts_root = dataset_root / "artifacts"
    artifacts_root.mkdir(parents=True, exist_ok=True)
    write_text(artifacts_root / "croissant_validation.txt", validation_log)
    write_text(
        artifacts_root / "artifact_README.md",
        f"""# {DATASET_TITLE} Artifacts

Canonical dataset URL:

- {DATASET_KAGGLE_URL}

Included files:

- `croissant.json`
- `croissant_validation.txt`
- `artifact_README.md`
- `checksums.sha256`
- `sample_manifest.csv`
- `source_assets.csv`
- `manifest.csv`
- `preview_grid.png`

Reviewer smoke test:

```bash
python scripts/build_detexture_release.py --dataset-root datasets/detexture
mlcroissant validate --jsonld datasets/detexture/croissant.json
```

Expected results:

- Croissant validation returns exit code 0.
- The dataset manifest contains {len(manifest_rows)} crop/mask pairs.
- The preview grid shows representative crop/mask overlays.
""",
    )

    records: list[FileRecord] = []
    for rel_path in [
        "README.md",
        "LICENSE",
        "CITATION.cff",
        "dataset-metadata.json",
        "release_manifest.json",
        "gallery_minimal.json",
        "manifest.csv",
        "source_assets.csv",
        "croissant.json",
    ]:
        path = dataset_root / rel_path
        records.append(FileRecord(rel_path, path.stat().st_size, sha256_file(path)))
    for rel_path in [
        "artifacts/croissant_validation.txt",
        "artifacts/artifact_README.md",
        "samples/sample_manifest.csv",
        "samples/preview_grid.png",
    ]:
        path = dataset_root / rel_path
        records.append(FileRecord(rel_path, path.stat().st_size, sha256_file(path)))
    for subdir in ("samples/images", "samples/masks"):
        for path in sorted((dataset_root / subdir).glob("*")):
            if path.is_file():
                records.append(FileRecord(path.relative_to(dataset_root).as_posix(), path.stat().st_size, sha256_file(path)))
    for subdir in ("assets/crops", "assets/masks"):
        for path in sorted((dataset_root / subdir).glob("*")):
            if path.is_file():
                records.append(FileRecord(path.relative_to(dataset_root).as_posix(), path.stat().st_size, sha256_file(path)))

    records.sort(key=lambda rec: rec.rel_path)
    write_checksums(dataset_root / "checksums.sha256", records)
    write_openreview_artifacts(dataset_root=dataset_root, artifacts_root=artifacts_root)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build anonymous release artifacts for datasets/detexture.")
    parser.add_argument("--dataset-root", type=Path, default=Path("datasets/detexture"))
    parser.add_argument("--sample-count", type=int, default=DATASET_SAMPLE_COUNT)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    build_release(args.dataset_root.resolve(), args.sample_count)
    print(f"Built release artifacts under {args.dataset_root.resolve()}")
    print(f"Croissant URL: {DATASET_KAGGLE_URL}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
