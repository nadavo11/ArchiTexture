# STLD FINAL CANONICALIZATION REPORT (post binary handoff)

## Handoff scope check
`GAL_DEPLOYED_BINARY_HANDOFF.zip` is **RWTD-only**: `grep -ri stld` over the entire package returns
**zero** matches. No STLD manifest, STLD bundle, STLD proposal source, TextureSAM STLD outputs, or the
missing-18 predictions were included. This binary handoff therefore **does not change** the STLD
situation in either direction.

## Decision (unchanged, and now final for this campaign)
The prior canonicalization stands (`STLD_CANONICALIZATION_REPORT.md`):
- **Headline STLD table = common-182**: every compared method (learned single-selector + TextureSAM
  comparator) on the identical 182 images, one direct-foreground evaluator. Learned method common-182 =
  **0.7196 mIoU / 0.7731 ARI**.
- **All-200** learned-method result (0.6548 / 0.7036) = **method-only supplement**, not a cross-method headline.
- Exclusion manifest = the 18 STLD ids not in common-182.

Regenerating valid TextureSAM predictions for the remaining 18 images would require running the
TextureSAM STLD inference pipeline, which is **not** part of this RWTD binary handoff and was not in
scope. There is **no main-paper 200-vs-182 mismatch**: the headline is a single common-182 population;
all-200 appears only as a labeled method-only supplement.

## Status: **PAPER-READY (common-182 headline)** — pending only an optional future TextureSAM-STLD run to
promote to all-200, which is not blocked by anything in this handoff.
