# CHECKLIST — FINAL EVIDENCE (post binary handoff)

Rule: flip "No"→"Yes" only on a passing evidence gate. Evidence below is the binary handoff +
independent reproduction in the matched env.

| # | Checklist item | Before | After | Evidence gate |
|---|---|---|---|---|
| 1 | **Result reproducibility** | PARTIAL (SF-10 "learner not reproducible") | **YES (deployed inference)** | Exact deployed binaries (all hashes match) run in the packed `openworldsam` env and reproduce the archived masks **byte-identically**: our smoke10 = 10/10 identical; Gal's in-package full256_candidate 129/129 identical. Full-256 independent re-run: see reproduction report. Feature-route Table 1 also reproduces (`reproduce_main.py`). **Training** reproducibility remains T3 (manifests+seed missing) — state as an inference-reproducibility Yes with a training caveat, not an unqualified end-to-end Yes. |
| 2 | **Open access to code & data** | packageable Yes | **YES** | All executable assets present + checksum-verified (`HASHES.sha256`, `DEPLOYED_ASSET_REGISTRY.csv`); entry point `reproduce_deployed_rwtd.py` + `configs/deployed_rwtd.yaml`; RWTD public; encoder/bundles/bank materialized. Large binaries shipped with checksums. |
| 3 | **Experimental settings & implementation** | PARTIAL | **YES** | Every deployed component now has exact executable settings: `MODEL_REGISTRY.csv` (classes, dims 10/16/20/26/107, thresholds), `GAL_DEPLOYED_PIPELINE_GRAPH.md`, `EXPERIMENT_REGISTRY.yaml`. |
| 4 | **Compute-resource reporting** | YES | **YES** | `DEPLOYED_REPRODUCTION_ENVIRONMENT.md` + `compute_resources.csv`: A5000/H100, torch 2.5.1+cu121, per-stage runtimes. |

## Net
- **#2, #3, #4 → unqualified Yes.**
- **#1 → Yes for deployed inference reproducibility** (byte-identical from released binaries), **with an
  explicit training-reproducibility caveat** (T3: exact scene/pair manifests + seed `NEVER FOUND`).
- Do **not** claim end-to-end *training* reproducibility. Do claim: released-checkpoint inference is
  exactly reproducible.
