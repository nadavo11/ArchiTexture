# ADE20K refined-crop audit

Two retained ADE20K populations do not reconcile without guessing:

- **detexture_ade20k_56 (unified Stage-A)** — n=56, mIoU=0.5193314969490622, ARI=0.26394302294833016 (source: results/unified_stage_a_4datasets/detexture_ade20k_56/)
- **detexture_validation_partition (paper_repro)** — n=56, mIoU=?, ARI=? (source: /home/nada/PycharmProjects/ArchiTexture/ArchiTexture_NeurIPS_ED_submission_20260502/rwtd_miner_github_repo/paper_repro/source_data/external_routes/detexture_ade20k)

The unified Stage-A run reports 56 crops with 4 failures; the paper_repro external route carries a separate validation partition. Crop population, mask-construction rule, and comparator set differ across the two, and neither is cited quantitatively in the current paper draft. Reconciling them requires the original crop-selection manifest (MIQ-10), which is off-disk.
