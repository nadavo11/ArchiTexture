# Evaluation / Protocol Card

**Branch:** `rebuttal/algorithm-variant-audit`. One row per dataset. This card exists so that
**heterogeneous rows are never read as one universal ranking.** RWTD is the primary full
proposal-readout evaluation; the feature probe is diagnostic; supporting datasets use different
(Stage-A) variants.

---

| Field | **RWTD** | **STLD** | **ControlNet bridge** | **CAID** | **Feature probe** (RWTD/STLD/CAID) | **DeTexture ADE20K** |
|---|---|---|---|---|---|---|
| Target definition | binary texture partition, label-symmetric | shaped foreground vs background (canonical fg) | binary partition, exact labels | binary partition (shoreline) | binary partition | binary partition |
| Scientific purpose | **primary operational claim** | main synthetic companion | supporting bridge | breadth check | **diagnostic**: latent structure in frozen features | *legacy — not in paper* |
| Primary/supporting | **primary** | primary companion | supporting (appendix) | supporting (appendix) | diagnostic (appendix) | excluded |
| Training supervision | PTD-only synthetic, seed 1337 | PTD-only synthetic (MPEG7) | PTD-only synthetic | PTD-only synthetic | **none** | PTD-only (proposal) / none (probe) |
| Frozen components | SAM bank + SAM features + PTD encoder | SAM bank + PTD encoder | SAM bank + PTD encoder | SAM bank + PTD encoder | SAM backbone features | SAM |
| Learned components | merge + core + **rescue** | merge + core (**Stage-A**) | merge + core (**Stage-A**) | merge + core (**Stage-A**) | **none** (K=2 clustering) | merge + core (Stage-A) |
| Exact method variant | **full stack**, Swin-B | Stage-A, STLD-parallel encoder | Stage-A, PTD encoder | Stage-A, PTD encoder | coarse `fpn_2` K=2, flip-avg | Stage-A / probe |
| Primary metric | mIoU + ARI | mIoU + ARI | mIoU + ARI | mIoU + ARI | mIoU + ARI | mIoU + ARI |
| Evaluation view | **official no-agg, label-invariant** | **direct-foreground** | partition-invariant | partition-invariant | partition-invariant (STLD: direct-fg) | partition-invariant |
| Coverage convention | full-256 / common-253 | all-200 / common-182 | all-1742 / common-1739 | all-3104 / common-3063 | 227 (RWTD) / 200 / 3104 | 56 |
| Valid comparators | SAM2.1-small, TextureSAM (same subset+evaluator); RWTD bank oracles | SAM2.1-small, TextureSAM (direct-fg) | TextureSAM (same evaluator) | TextureSAM (same evaluator) | SAM2 vs SAM3 vs controls (same probe) | — |
| Invalid cross-table comparisons | vs STLD/CN/CAID absolute scale; vs feature probe | vs RWTD absolute; vs invariant routes | vs RWTD/STLD scale | vs RWTD/STLD scale | vs any proposal-space number | vs any paper row |
| Reproducibility status | eval **verified** (masks+JSON); training bundles **absent** (hashes only) | eval **verified**; bundle present per ledger | eval **verified**; artifact reuse | proposal source **absent on disk**; feature parity off-disk | protocol **verified**; aggregate CSVs off-disk | on disk, **not in paper** |
| Headline numbers | full-256 0.4611/0.6966; common-253 0.4645/0.7013 | all-200 0.6705/0.7249; common-182 0.7195/0.7791 | all-1742 inv 0.6803/0.6039 | all-3104 Stage-A 0.6677/0.5745 | e.g. RWTD SAM2 flip-avg 0.8278/0.7013 | probe 0.7435/0.5532 |

---

## Reading rules (must accompany any table)
1. **RWTD is the only full-method evaluation.** Its ARI gain (0.6163 → 0.7013 vs TextureSAM,
   common-253) is the primary result. (verified — `proposal_results.tex`)
2. **The feature probe is diagnostic**, on a different split (RWTD 227 public) and locus; it never
   enters a matched proposal-space comparison. (verified — §03:28, §04)
3. **STLD / ControlNet / CAID are Stage-A** (no rescue) and use their own evaluators; they support the
   recoverability framing but are not the full method and are not cross-comparable in absolute scale.
   (verified — `route_protocol.tex`)
4. **DeTexture ADE20K is not paper evidence.** (verified — absent from `paper/`)
5. Evaluator + subset are fixed **within** each block only; unmatched legacy numbers are never mixed.
   (verified — §06:12)
