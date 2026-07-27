# SCIENTIFIC FLAGS — final experiment campaign

> Writer-facing consolidation of these flags (with exact numbers, CIs, artifacts, and safe/unsafe
> claim lists) lives in `FINAL_WRITER_EVIDENCE_PACKET.md`. Open author items: `AUTHOR_INPUT_REQUEST.md`.


One flag per result that contradicts a claim, is statistically uncertain, depends on mismatched
preprocessing, fails reproducibility, should be removed, or requires claim narrowing.

| ID | Type | Statement | Action |
|---|---|---|---|
| SF-01 | Claim narrowing | SAM2.1-small is top under the frozen probe, but Mask2Former (0.822) and DINOv3 (0.866) also recover the partition well above random (ARI 0.0003). The result supports a **diagnostic-accessibility** claim, not **SAM-uniqueness**. | State the claim as accessibility across strong frozen reps, not SAM-only. |
| SF-02 | **Contradictory to prose** | On **mIoU**, the learned repair method is NOT significantly better than the simple medoid-single baseline (Δ+0.028, CI [−0.015,+0.070]) and is point-estimate **worse** than agglomerative bipartition (Δ−0.017, CI crosses 0). Its advantage over no-learning baselines is carried by **ARI** (all ARI diffs significant). | Narrow the method claim to "better region coherence (ARI)"; do not claim mIoU dominance over simple grouping. |
| SF-03 | Blocked / reproducibility | Supervision-scaling (Exp 3) cannot be run: proposal bank empty on disk + encoder ckpt + learned bundle off-disk (MIQ-01/02/06/07). No curve produced; no variance synthesized. | Either obtain deployed bank+encoder+bundle or the exact bank-gen command, or present supervision scaling as an open item / omit the claim. |
| SF-04 | Blocked | Learned-method **seed variance** cannot be reported — no seed-specific reruns on disk. Not synthesized. | Report as a limitation or rerun with retained seeds once the pipeline is unblocked. |
| SF-05 | Blocked | Baselines F1/F2/F3 (per-proposal geometry) and F5/F6 (learned linear/MLP selector) cannot be run — per-proposal masks + bank + encoder off-disk. The "capacity alone" test (F5/F6) is therefore unavailable. | Present only the 5 built no-learning grouping baselines; flag F1–F3/F5–F6 as open. |
| SF-06 | Partial | Proposal-availability **top-k (k∈{1,3,5,10}) ranked curve** is Blocked — ranked per-proposal scores not retained (only a fixed top-k union oracle). | Report single/component/finite-family coverage (done); mark k-curve open. |
| SF-07 | Remove | ADE20K quantitative result: two retained populations (unified 56-crop vs paper_repro validation partition) do not reconcile without the off-disk crop manifest (MIQ-10); not cited in the paper. | **REMOVE from paper** (quantitative). Optional qualitative supplement only. |
| SF-08 | Disclosure gap (not result gap) | STLD verified from 200 on-disk masks (recompute matches reported to <5e-3), but the exact **encoder architecture + scene manifest** are off-disk (MIQ-06). | RETAIN STLD as verified secondary result; disclose encoder-arch as open (MIQ-06). |
| SF-09 | Evaluator hygiene | The operational failure audit and the proposal paired-stats use the permutation-invariant per-image (oracle) scale, which differs from the official no-agg headline numbers. Thresholds are on the diagnostic scale. | Do not mix scales in prose; label the audit/stat numbers as diagnostic-scale. |
