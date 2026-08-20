# Retained STLD prompt bank

Source path:

`/home/galoren/TextureSAM-v2/experiments/khan_synthetic_gallery_20260312/promptstyle`

The source contains 355 symlinks, all resolving in the primary tree to retained PNGs under `../infer_official_0p3_p24/`. The handoff copies the resolved bytes under the original prompt-style filenames. A second full tree at `/home/galoren/ArchiTexture/TextureSAM-v2` has byte-identical resolved content (355/355 matches); the submission snapshot retains the same link names but not their targets.

Inventory:

- PNGs: 355
- Covered image IDs: 182 of 200
- Masks per covered image: mean 1.950549451, minimum 1, maximum 4
- Distribution: 42 images with 1; 112 with 2; 23 with 3; 5 with 4
- Filename/content manifest digest: `58b356ea8a954b236c36c16d4a14ee3b22b2b9c3d9bf167c1fd120b0e4017e62`

Provenance boundary: the original link map points only to `infer_official_0p3_p24`. The retained `run_gallery.sh` records SAM2 small 0.3 inference with points-per-side 24, prediction-IoU threshold 0.8, stability threshold 0.2, mask threshold 0.0, followed by `build_promptstyle_multibank.py --min-area 16`. This is the exact retained target-path payload, but it is not sourced from the five RWTD runs used by `overnight_multibank_promptstyle_fixed`.

No claim of five-run equivalence is made.
