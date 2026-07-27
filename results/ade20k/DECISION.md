# ADE20K decision

**REMOVE FROM PAPER** (quantitative).

Rationale: the retention rule requires ONE exact experiment chain verifiable from source manifest → predictions → evaluator → configuration. The two retained populations (unified 56-crop vs paper_repro validation partition) cannot be reconciled without the off-disk crop-selection manifest (MIQ-10), and no ADE20K number is currently cited in the paper. Per the no-target-tuning rule, a fresh ADE20K run is NOT launched. The audit record is preserved in AUDIT.md; if a qualitative figure is desired it may move to the supplement, but no quantitative ADE20K result should be reported.
