# Population provenance — the 253 RWTD images

**Manifest:** `rwtd_253_manifest.txt` (253 integer image IDs, one per line, in scoring order)
**Manifest SHA-256:** `0a72c30d6c7f3259356d24a686f8bbfd455b75203a8e5b283c27c722f2b12fa5`
**Regions:** 506 = 253 images × 2 annotated regions per image

## Source

Ground truth: `ArchiTexture_NeurIPS_ED_submission_20260502/TextureSAM_upstream_20260303/Kaust256/labeles/*.png`
Per-image SHA-256 for all 253 label maps: `gt_region_hashes.json`.

Every label map is 256×256 with unique values exactly `{0, 255}` and exactly two classes. The two
regions are disjoint and their union covers every pixel. There is **no ignore or invalid class**,
which is what makes the complement of a binary partition exact. Asserted at scoring time.

## The two ground-truth sources are bit-exact

The project uses two ground-truth representations: the texture masks in `datasets/RWTD` (used
historically by the frozen-feature probe) and the label PNGs in `Kaust256/labeles` (used by the
proposal route). These were compared directly:

> **All 256 images agree bit-exactly** — 256 agree, 0 disagree, 0 missing.

So unifying the evaluator is sound at the data level, not merely at the code level. The official
scorer reads `Kaust256/labeles` exclusively.

## The three excluded images

Excluded IDs: **38, 362, 443**.

The full annotated set contains 256 images. These three are excluded because the public comparator
checkpoint produced no output for them, so no comparison involving that method can be defined on them.
Restricting every experiment to the same 253 keeps a single population across all 23 rows rather than
letting the population vary by method.

Two facts worth recording:

1. The publicly released Hugging Face mirror of this dataset contains **exactly these 253 crops**, so
   the retained population coincides with the public release rather than being a bespoke subset.
2. The population is identical to the one the historical frozen-feature runs used, verified by set
   comparison. No experiment needed re-scoping to join the unified package.

## Naming

In paper-facing material this is simply **"the 253 RWTD images used throughout the paper"**.

The historical internal labels — `common-253`, `fixed-253`, `matched-253`, `canonical-256`,
`full-256` — refer to earlier, method-dependent scoping conventions. They must not appear in
paper-facing text. `rwtd_253_manifest.txt` is the only identifier that matters.
