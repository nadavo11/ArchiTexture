This experiment tree is isolated from the earlier Khan/RWTD gate.

Purpose:
- build a held-out Khan/STLD-style synthetic benchmark
- run frozen SAM proposals plus ArchiTexture consolidation on that benchmark
- publish a separate GitHub Pages gallery in the existing RWTD visual style

Primary entrypoint:
- `run_gallery.sh`

Key outputs:
- `benchmark/`: held-out synthetic images and labels
- `promptstyle/`: frozen proposal bank for the benchmark
- `union_masks/`: raw proposal-union baseline masks
- `eval/strict_ptd_learned/`: ArchiTexture masks + per-image metrics
- `comparison_summary.json`: benchmark headline deltas
