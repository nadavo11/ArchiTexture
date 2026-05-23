# ArchiTexture Artifact Landing Page

This page collects the reviewer-facing release links and validation artifacts for the NeurIPS 2026 ED submission.

## Code

- [Anonymous code repo](https://github.com/architextureanonymous/architexture-neurips-2026-code)

## Dataset

- [CSTD ControlNet Bridge NeurIPS 2026 Review](https://www.kaggle.com/datasets/architexanonymous/cstd-controlnet-bridge-neurips-2026-review)
- Reviewer package: `datasets/CSTD/artifacts/artifact_README.md`
- Croissant metadata: `datasets/CSTD/croissant.json`
- Croissant validation log: `datasets/CSTD/artifacts/croissant_validation.txt`
- OpenReview upload bundle: `datasets/CSTD/openreview_artifacts.zip`

## Included Files

- `datasets/CSTD/manifest.csv`
- `datasets/CSTD/source_assets.csv`
- `datasets/CSTD/checksums.sha256`
- `datasets/CSTD/samples/sample_manifest.csv`
- `datasets/CSTD/samples/preview_grid.png`
- `datasets/CSTD/samples/images/`
- `datasets/CSTD/samples/regions/`
- `datasets/CSTD/samples/edges/`

## Reviewer Smoke Test

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=ArchiTexture_NeurIPS_ED_submission_20260502/code_release \
  python -m pytest ArchiTexture_NeurIPS_ED_submission_20260502/code_release/tests -q

python scripts/build_neurips_release.py cstd
mlcroissant validate --jsonld datasets/CSTD/croissant.json
```

## Expected Results

- `5 passed`
- `mlcroissant validate` exits with status 0
- `datasets/CSTD/artifacts/croissant_validation.txt` records the validator output
- The Kaggle dataset page is the private review entrypoint
