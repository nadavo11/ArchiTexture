# GAL RECOVERY — FINAL VERDICT

Branch `gal-artifact-verification` (from `1b059691`) · 2026-08-02

## VERDICT: **DEPLOYED PIPELINE PROVENANCE RECOVERED; EXECUTABLE INFERENCE BLOCKED ON MISSING BINARIES**
(with a critical scientific-discrepancy flag — Outcome-4 co-triggered against our own prior SF-10, **not** against the manuscript)

**Provenance recovered:** the full deployed system is now *mapped* — exact chain, per-stage
hyperparameters/thresholds, hash-verified encoder, evaluator families, and the fingerprint of every
binary. **Executable inference is blocked** because the sanitized package ships **no runnable weights,
bank masks, or core masks** (withheld by redistribution sanitization, kept local-only). We therefore
cannot independently replay the pipeline yet. Gal attests byte-identical `smoke448` + `smoke10` reruns
on his machine, but that is attestation, not our reproduction.

The remaining gap is a **binary-handover problem, not an unknown-method problem**: see the definitive
request manifest (`GAL_BINARY_REQUEST_MANIFEST.md` / `.csv`). We already hold the encoder
(hash-matched) and the 256 archived final masks (comparison target); only the descriptor/acute/v4/v6/v8
bundles and the dense bank are genuinely missing.

**Why not "ARCHIVED OUTPUTS ONLY":** far more than outputs was recovered and verified — the exact
runner source (hash-matched), full hyperparameters/thresholds for every bundle, the deployed chain
structure, the per-image `final_source` distribution, the evaluator-family resolution, and SHA-256
fingerprints for every withheld binary. The pipeline is fully specified; only the binaries are absent.

**Why not "CONTRADICTS PAPER DESCRIPTION":** the recovered chain **matches** paper §05 verbatim
(frozen bank; learned pair+component core; RWTD-only `candidate_cls` dense-rescue; 480/256 PTD-only
samples; `oracle_safe_winner`). The contradiction is with our interim **SF-10** conclusion, which is
frozen/retracted as a false negative (see discrepancies report).

## The 20-point return
1. **Integrity:** 55/55 payload files hash-match Gal's manifest; 1 cosmetic self-reference mismatch; 0 missing.
2. **Inventory:** 57 files, docs+metrics+code only; **0 runnable binaries**.
3. **Exact code commit:** none (tree not a git repo); runner sha `2b27ccfd…` recovered instead.
4. **Deployed command:** reconstructed, `STRONGLY SUPPORTED` (`conda run -n openworldsam python … run_texturesam2_acute_learned_rescue.py …`).
5. **Bank identity:** deployed dense multibank, 256 imgs / 9740 masks / 29–51 per img / mean 38.05 / digest `bbee5007…` (masks withheld).
6. **Bundle registry:** Stage-A learned, acute rescue, v4/v6/v8 — hashes + thresholds recovered; weights withheld.
7. **Feature schemas:** captured (`RECOVERED_ASSETS/search/*_feature_lines.txt`, referenced); 1084-D Stage-A descriptor per paper §05.
8. **Dependency graph:** frozen bank → Stage-A core C* → acute `candidate_cls`+gain rescue → final (21/256 rescued) → partition-invariant eval.
9. **Evaluator parity:** family A (partition-invariant, 0.7642 deployed / 0.7458 core) vs family B (official no-agg, 0.4543) — same predictions, non-interchangeable.
10. **One-image stage audit:** not independently run (no binaries); Gal attests `448.png` byte-identical.
11. **Ten-image smoke:** not independently run; Gal attests `smoke10` byte-identical (minor last-bit float drift in a few probability fields).
12. **Full RWTD reproduction:** BLOCKED for us (binaries withheld); Gal `full256_candidate` was in progress in his sandbox.
13. **Training-recipe completeness:** recipe yes; scene/pair manifests `NEVER FOUND`.
14. **Retraining status:** not attempted (blocked on manifests + encoder weight). Classification **T3**.
15. **STLD population:** **no STLD content in package** — STLD canonicalization is unaffected; prior common-182 headline decision stands (`STLD_CANONICALIZATION_REPORT.md`).
16. **Scientific discrepancies:** SF-10 false-negative (D-1), v9 alias (D-2), evaluator-mix hazard (D-3), provenance gaps (D-4). Paper writing on the affected claims is **frozen**.
17. **Checklist implications:** see below.
18. **Files integrated:** `artifact/recovered_deployed_pipeline/{code,configs,bundle_metrics,environments,proposal_counts_by_stage.csv,GAL_SUPPLIED_HASHES.sha256,LOCAL_VERIFIED_HASHES.sha256}` — verified text assets only; no binaries.
19. **Unresolved blockers:** withheld binaries; missing training manifests; literal launch line; git SHA.
20. **Verdict + commit + push:** DEPLOYED PIPELINE PROVENANCE RECOVERED; EXECUTABLE INFERENCE BLOCKED ON MISSING BINARIES; committed on `gal-artifact-verification`; **NOT pushed** (per standing instruction).

## Checklist implications (revised, honest)
| # | item | prior (SF-10 era) | revised on this evidence |
|---|---|---|---|
| 1 | result reproducibility | partial, "learner not reproducible" | **partial → upgradeable.** Deployed method is exactly specified + Gal-attested reproducible; independent replay pending withheld binaries. Do **not** keep the "not reproducible" framing. |
| 2 | open access | packageable Yes | **still Yes once binaries released** with checksums (hashes already in-hand for verification). |
| 3 | experimental settings | partial | **Yes for the deployed method** — full hyperparameters/thresholds/architecture now recovered and paper-consistent. |
| 4 | compute reporting | Yes | Yes (unchanged). |
Do not flip #1 to unqualified Yes until Gate A passes with the shipped binaries.

## Request list to Gal (converts PARTIAL → EXACT)
Ship these exact files (we will `sha256`-verify against the values already in this package):
1. `ptd_encoder_swinb_pre_ring.pt`
2. `ptd_learned_swinb_pre_ring.pkl` (Stage-A core)
3. `ptd_acute_rescue_repairmix_s256_safe_logreg_candidate.pkl`  → `24855a18…`
4. `ptd_v4_set_bundle_sanitized.pkl` → `ae7b6cf5…`, `ptd_v6_coverage_bundle_sanitized.pkl` → `5eae5a3b…`, `ptd_v8_partition_bundle_sanitized_cuda.pkl` → `ae8bfebf…`
5. The deployed dense multibank masks (content digest `bbee5007…`).
6. **Q1–Q5** in `external/gal_recovery_working/QUESTIONS_FOR_GAL.md` (launch argv/env, `margin_0p0` alias origin, launch log, **training scene/pair manifests + seed**, prior git clone).

On receipt: hash-verify → run recovered acute runner on ≥10 predeclared RWTD ids → Gate A PASS → then reconsider checklist #1 for unqualified Yes.
