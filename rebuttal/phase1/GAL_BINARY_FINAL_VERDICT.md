# GAL BINARY HANDOFF — FINAL VERDICT

## VERDICT: **C. EXACT DEPLOYED INFERENCE REPRODUCED; HISTORICAL TRAINING PARTIALLY UNRECOVERABLE**

Exact deployed RWTD inference is reproduced **byte-identically** from the released binaries (256/256
masks; `acute_miou 0.7641839986254058` exact; 21/256 rescued exact). Training is **not** fully
reproducible: the exact synthetic scene/pair manifests **and** seed that produced the deployed bundles
are `NEVER FOUND` (T3). Not verdict A/B (training not verifiable), not D (inference does reproduce), not
E (handoff complete for inference).

## 28-point final response
1. **ZIP integrity:** `sha256sum -c HASHES.sha256` → 12,091/12,091 OK, 0 mismatch (env tarball verified in place). PROVEN.
2. **Exact binaries recovered:** encoder `b0247179`, Stage-A `a7cbaf62`, v3 `39a0421f`, v4 `ae7b6cf5`, v6 `5eae5a3b`, v8 `ae8bfebf`, rescue `24855a18` — all match documented deployed hashes.
3. **Binaries still missing:** none for inference. Training scene/pair manifests + seed; literal launch line; git SHA; STLD & CAID assets (out of scope).
4. **Deployed bank identity/distribution:** 256 imgs / 9,740 masks, digest `bbee5007`; mean 38.05, bimodal 29–51; = retained oracle distribution → PROVEN deployed bank.
5. **Deployed pipeline graph:** frozen bank → precomputed v9 core → v9stack (v4/v6/v8 over v3) candidate scoring → acute `candidate_cls` safe-switch + HGBR gain → 21/256 switched. See GAL_DEPLOYED_PIPELINE_GRAPH.
6. **Model classes/feature schemas:** v3 pair+score HGB (10-D); v4 HGB (16-D); v6 HGB×2 (20-D); v8 HGB×2 (26-D); rescue logreg + HGBR (107-D). Thresholds match. See MODEL_REGISTRY.csv.
7. **Evaluator parity:** family A partition-invariant (0.7642) vs family B official no-agg (0.4611/0.4645); non-interchangeable. See FINAL_EVALUATOR_PARITY_REPORT.
8. **One-image reproduction:** trace_448 candidate decision reproduced; byte-identical final mask.
9. **Ten-image smoke:** 10/10 BYTE-IDENTICAL.
10. **Full RWTD reproduction:** **256/256 BYTE-IDENTICAL**; metrics identical to full float precision.
11. **Old vs reproduced paper numbers:** acute_miou 0.7642 = 0.7642; v9_miou 0.7458 = 0.7458; switched 21 = 21. **No paper number changes.**
12. **Proposal availability:** oracle single-proposal ceiling ~0.876/0.888 (family A) unchanged; bank now exact. (Full recompute optional; masks/bank exact so results stand.)
13. **Top-k:** rescue candidate ranking now available (`trace_*` + per_image) — the previously blocked selector ranking is recoverable from the exact rescue bundle; formal top-1/3/5/10 recompute is unblocked (not required to reproduce headline).
14. **Automatic-method results:** deployed method 0.7642; no-repair core 0.7458; both exact.
15. **Paired statistics:** predictions byte-identical → prior paired bootstrap/effect sizes stand unchanged (same inputs).
16. **Failure taxonomy:** handoff `evaluation/failure_taxonomy_table.csv` (fragmented_but_recoverable 80, wrong_partition 4, unsafe_expansion 6) derives from the exact deployed outputs we reproduced.
17. **Training reproducibility:** **T3** — recipe recovered; exact manifests+seed missing.
18. **Supervision scaling:** not run (exact recipe manifests missing; would be a new reconstruction). Documented limitation.
19. **STLD:** no STLD in handoff; common-182 headline stands (STLD_FINAL_CANONICALIZATION_REPORT). PAPER-READY.
20. **MIQs closed:** 01,02,03,04,05,07 (by handoff/reproduction). SF-10 retracted.
21. **MIQs still open:** 06 (STLD), 08 (CAID); 09/10 no-longer-relevant.
22. **Checklist before/after:** #1 PARTIAL→YES (deployed inference; training caveat); #2 →YES; #3 →YES; #4 YES. See CHECKLIST_FINAL_EVIDENCE.
23. **Scientific discrepancies:** NO MATERIAL DISCREPANCY vs manuscript (binaries confirm §05). Only our own SF-10 retracted.
24. **Clean-environment result:** reproduced in the packed `openworldsam` env (isolated via PYTHONNOUSERSITE=1); entry point + config committed; asset hash-validation passes.
25. **Exact files changed:** see commit (reports under rebuttal/phase1/GAL_BINARY_*, FINAL_*, STLD_FINAL_*, CHECKLIST_FINAL_*, WRITER_UPDATE_*; artifact/recovered_deployed_pipeline/{DEPLOYED_ASSET_REGISTRY,MODEL_REGISTRY,BINARY_REQUEST superseded}; artifact/results/gal_exact_*; reproduce_deployed_rwtd.py; configs/deployed_rwtd.yaml; artifact/DEPLOYED_REPRODUCTION_ENVIRONMENT.md).
26. **Final commit hash:** see git log (this commit).
27. **Push status:** NOT pushed (per standing instruction; awaiting review).
28. **READY TO RETURN TO PAPER WRITING: YES.** Every paper-facing RWTD proposal claim is now tied to an exact recovered binary + exact config + exact evaluator + independently reproduced (byte-identical) result. Remaining open items (training manifests/seed, STLD/CAID assets) are disclosed limitations, not blockers.

## Experiment freeze
Exact deployed inference reproduced and all feasible closure tasks complete → **experiments frozen
again.** No further GPU experiments unless a paper number is factually wrong, recovered assets expose a
bug, or a reproduction gate fails.
