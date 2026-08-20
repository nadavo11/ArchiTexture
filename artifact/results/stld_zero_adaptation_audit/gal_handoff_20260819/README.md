# Retained-artifact handoff

This package contains only retained files and mechanically derived hash/provenance records. No proposal generation, model inference, training, tuning, approximation, or bank reconstruction was performed.

## Outcome

- The exact on-disk `khan_synthetic_gallery_20260312/promptstyle` payload survives as 355 resolving symlinks. The PNG bytes have been dereferenced into `stld_prompt_bank/promptstyle/` under the original filenames so the handoff is self-contained.
- Those 355 masks cover 182 of 200 STLD images: 42 images have 1 mask, 112 have 2, 23 have 3, and 5 have 4.
- The retained lineage is `infer_official_0p3_p24`, as recorded by the original symlink targets and `run_gallery.sh`. It is not the five-run RWTD multibank lineage. It must not be presented as a reconstructed or equivalent five-run bank.
- The current `/home/galoren/repo` generator working-tree files are included as-is, together with the five retained run logs/results and their original launch commands.
- The exact command and stdout that created `overnight_multibank_promptstyle_fixed` were recovered verbatim from the retained 2026-03-07 Codex session.

## Integrity anchors

- STLD `filename<TAB>sha256` manifest: `stld_prompt_bank/MANIFEST.filename_sha256.tsv`
- Digest of that manifest's bytes: `58b356ea8a954b236c36c16d4a14ee3b22b2b9c3d9bf167c1fd120b0e4017e62`
- Deployed fixed-bank content-manifest digest independently reproduced: `bbee5007889dd274855a63be33c52a561cbae9152e4e766750458acd0530224c`
- Whole-handoff file hashes: `SHA256SUMS`

See the component README files for provenance limitations.
