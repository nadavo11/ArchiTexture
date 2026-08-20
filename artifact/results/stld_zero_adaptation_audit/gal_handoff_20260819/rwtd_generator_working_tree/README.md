# RWTD generator working tree

`repo/` is a direct copy of the retained code/config/test working tree under `/home/galoren/repo`, excluding data and outputs. Source contents were not edited.

The generator entrypoint is `repo/scripts/run_rwtd.py`; `infer_vlm_freeform` is the progress label for the `vlm_freeform` branch implemented in `repo/src/texow_sam/pipelines/run_rwtd_inference.py`, with backends in `models/openworldsam_wrapper.py` and `models/vlm_helper.py`.

Version limitation: `/home/galoren/repo` is not a git repository and no per-run source snapshots survive. File mtimes show that the retained inference/VLM modules and local configs were updated during the sequence of v2-v5 runs. Therefore these files are supplied exactly as the surviving working tree, but they must not be asserted byte-for-byte as the historical source/config state for every earlier run. The original launch commands, logs, and result JSON/CSV files are retained separately in `rwtd_run_provenance/`.
