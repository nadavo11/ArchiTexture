# Five-run provenance

This directory contains the retained generator/evaluator logs and top-level result records for the five contributing runs, plus their original launch commands mechanically extracted from the 2026-02-28/2026-03-01 Codex session.

The deployed fixed bank's output prompt groups map to sources as follows:

- `p00`: `vlm_freeform_rwtd_v5_qwen3_multiscale_attr` — 6,624
- `p01`: `vlm_freeform_rwtd_v4_qwen3` — 554
- `p02`: `vlm_freeform_rwtd_v3_scan` — 505
- `p03`: `vlm_freeform_rwtd_v2` — 524
- `p05`: `ow_calibrated_dtd_run1` — 1,533

The builder command also listed `vlm_freeform_rwtd_v1` as source index 4 and `ow_calibrated_dtd_run1_cov60` as source index 6. They contributed no unique output masks after filtering/deduplication, so no `p04` or `p06` files exist.
