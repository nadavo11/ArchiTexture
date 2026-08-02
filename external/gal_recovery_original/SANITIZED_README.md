# GAL_MACHINE_RECOVERY Sanitized Package

This offline package retains project-relevant reproducibility information from the original recovery output while excluding credentials, private infrastructure details, unrelated broad-search artifacts, personal or regulated information, opaque model/data bundles of uncertain redistributability, and raw runtime histories.

Retained content:
- project code snapshots and textual configs that survived redaction;
- sanitized command templates;
- sanitized environment specifications without credentials;
- proposal-count statistics and other project summary tables;
- selected sanitized audit reports and manifests;
- placeholder-based path mapping for conceptual reproducibility.

Removed categories:
- credentials and any file containing confirmed secrets;
- raw machine inventory, command history, search output, repo metadata, notebook, log, W&B, and Slurm provenance files;
- unrelated or over-collected files from broad recovery searches;
- raw image/data/model assets and other files with uncertain redistribution status;
- symlinks and externally pointing references.

Local-only retained outside this package:
- quarantine copies of excluded files;
- private redaction mapping;
- cleanup plan for the original recovery tree;
- full private audit reports.

Placeholder conventions are documented in `PATH_MAP_SANITIZED.csv`.

Student redistribution policy:
- do not redistribute local-only or quarantined material;
- do not treat omitted assets as cleared for sharing;
- this package has not been uploaded, synced, pushed, or transmitted anywhere by this audit.
