# Reviewer-Concern → Edit Map

**Branch:** `rebuttal/algorithm-variant-audit`. Maps the audit's findings and edits to the three
reviewers' concern areas. Each edit references the deliverable + source that supports it.

---

## Luis — task definition, method clarity, metrics, supervision, navigability

| Concern | What the audit provides | Edit / action |
|---|---|---|
| What is the task? | `ALGORITHM_PLAIN_LANGUAGE.md §0,§3–5`: binary texture partition; two loci defined | Cite `route_protocol.tex`; keep §03 framing |
| What is the method, concretely? | `ALGORITHM_PLAIN_LANGUAGE.md §4` + `ALGORITHM_PSEUDOCODE.md §2` (input→mask walkthrough) | Ensure §05 + `algorithm_box.tex` match the 7-step walkthrough (they do) |
| What supervision is used? | PTD-only, seed 1337, no benchmark labels; counts in `TRAINING_COUNT_PROVENANCE.md` | Fix rescue count wording (Edit A3); keep "evaluation only" |
| Metrics clarity | `EVALUATION_PROTOCOL_CARD.md`: per-dataset evaluator/subset | Add a one-line evaluator note per table if not present |
| Navigability | `DATASET_VARIANT_MATRIX.md` summary table (which variant per dataset) | Consider adding a compact variant column to `route_protocol.tex` |
| Frozen vs learned | `ALGORITHM_PLAIN_LANGUAGE.md §1` component table | Reuse as an appendix "what is frozen/learned" box |

## Lance — primary protocol, benchmark card, standardized reuse, same-bank baselines, oracle gap

| Concern | What the audit provides | Edit / action |
|---|---|---|
| Primary protocol is clear and singular | RWTD = only full-method eval (`EVALUATION_PROTOCOL_CARD.md`, `DATASET_VARIANT_MATRIX.md`) | State plainly "RWTD is the primary full-method evaluation; others are Stage-A/diagnostic" |
| Benchmark card | `EVALUATION_PROTOCOL_CARD.md` is a ready-made per-dataset card | Port into appendix as a protocol table |
| Standardized reuse / matched comparisons | proposal_results uses matched subset+evaluator (verified) | No change; keep matched blocks |
| Same-bank baselines | `oracle_recoverability.tex`: medoid single, learned single selector, generic bank baselines on the **same frozen bank** | Emphasize these are same-bank controls (R02/R12) |
| Oracle gap | bank UB 0.5183/0.8580 vs final 0.4645/0.7013 (verified) | Keep oracle decomposition as core evidence |
| Reproducibility honesty | bundles absent (hashes only) — `CLAIM_SAFETY_MATRIX.md §3` | Scope repro claims to retained masks/eval, not bundles |

## Neil — frozen-representation controls, proposal support vs learned recovery, novelty vs TextureSAM

| Concern | What the audit provides | Edit / action |
|---|---|---|
| Frozen-representation controls | `control_feature_probe.py` protocol documented (`ALGORITHM_TECHNICAL_SPEC.md §A`): SAM2.1/DINOv2/CLIP/RGB-Lab-Gabor/random, identical probe | If adding controls, present as diagnostic (Edit B3); do not mix with proposal tables |
| Is the gain just proposal support, or learned recovery? | oracle decomposition + learned-single-selector control (0.4512/0.5601 vs final 0.7013 ARI) shows commitment matters beyond top-1 | Keep `stld_selector_contrast.tex` + oracle table; this directly answers Neil |
| Novelty vs TextureSAM | ArchiTexture keeps SAM frozen (no backbone specialization); Swin-B is a *region* encoder, not a re-trained SAM | Clarify in §02/§05 that the learned parts are a tabular commitment layer above a frozen bank |
| Encoder identity precision | Deployed RWTD encoder = Swin-B (hash-verified); STLD uses a different encoder | Fix `compact_repro.tex` (Edits A1/A2) so encoder claims are exact |

---

## Cross-cutting: the three edits that most reduce review risk
1. **`compact_repro.tex` A1+A2** — removes the only internally contradictory / overclaiming rows
   (encoder count + RWTD/STLD lumping + "repair" on STLD). Addresses Luis (clarity), Lance
   (protocol honesty), Neil (encoder precision).
2. **Rescue-count wording A3** — removes an unverifiable number. Addresses Luis/Lance (supervision).
3. **Keep DeTexture out** — prevents an un-cited legacy route from leaking into claims. Addresses all.
