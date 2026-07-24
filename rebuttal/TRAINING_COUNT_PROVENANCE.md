# Training-Count Provenance Map

**Branch:** `rebuttal/algorithm-variant-audit`. Every count family in play, mapped to its exact
meaning, unit, and whether the retained RWTD prediction used it. Confidence tags as elsewhere.
**Do not force these incompatible numbers into one story** — they belong to different components and
different experiment generations.

---

## Master table

| # | Count | Component | Generation / line | Unit | Train/Val | Source artifact | Used by retained RWTD prediction? | Safe to publish? | Note |
|---|---|---|---|---|---|---|---|---|---|
| 1 | **480** | Stage-A pair+component (`ptd_learned`) | RWTD deployed Stage-A (Swin-B) | synthetic scenes | train (num_samples_generated) | `artifacts/ptd_learned_swinb_pre_ring_metrics.json` | **YES (verified)** | **yes** | Matches paper §05 "480 PTD-only samples". *verified* |
| 2 | **1600** | Stage-A pair+component (`ptd_learned_split`) | STLD deployed Stage-A | synthetic scenes | train | `khan_synthetic_gallery/models/ptd_learned_split_metrics.json` | no (STLD only) | **yes** | Matches paper §05 "1600 MPEG7-shape". *verified* |
| 3 | **256** | RWTD rescue samples (paper claim) | RWTD rescue | synthetic scenes (claimed) | train | `paper/sections/05:38` | unknown | **NO — reconcile first** | Likely a conflation with the **`s256` image-size tag** in the bundle name; the rescue `--synthetic-samples` **default is 960**. *uncertain* |
| 4 | **960** | RWTD rescue samples (code default) | RWTD rescue | synthetic scenes | train | `run_texturesam2_acute_learned_rescue.py:419` (`--synthetic-samples 960`) | unknown (default; deployed value not recorded) | **NO — reconcile first** | The deployed rescue bundle is absent; the actual count is not in any retained metrics file. *uncertain* |
| 5 | **900** | Merge/graph (`ptd_v3`) | strict partition line (v9stack) | synthetic scenes | train | `artifacts/ptd_v3_graph_metrics.json` | as v9stack surrogate only (strongly supported) | caution | **Not the paper's Stage-A**; HistGB line. Reconstructed on `canonical-method-rerun`. *verified count* |
| 6 | **270** | Set scorer (`ptd_v4_set`) | strict line (v9stack) | synthetic scenes | train | `artifacts/ptd_v4_set_metrics.json` | as v9stack surrogate (strongly supported) | caution | HistGB. *verified count* |
| 7 | **1800** | Coverage scorer (`ptd_v6_coverage`) | strict line (v9stack) | synthetic scenes | train | `artifacts/ptd_v6_coverage_metrics.json` | as v9stack surrogate (strongly supported) | caution | HistGB. *verified count* |
| 8 | **160** | Partition selector (`ptd_v8_partition`) | strict line (v9stack) | synthetic scenes (`val_groups=40` ⇒ val_fraction 0.25) | train | `artifacts/ptd_v8_partition_metrics.json` | as v9stack surrogate (strongly supported) | caution | HistGB. *verified count*; see `canonical-method-rerun` for its calibration divergence. |
| 9 | **~2200** | `synthetic-samples-v3` runner default | strict runner | synthetic scenes | train | `scripts/run_strict_ptd_v8_partition.py:63` | **no** (deployed v3 used 900, not 2200) | **NO** | Code default only; not the retained count. *verified default* |
| 10 | **~520** | `synthetic-samples-v8` runner default | strict runner | synthetic scenes | train | `scripts/run_strict_ptd_v8_partition.py:64` | **no** (deployed v8 used 160) | **NO** | Code default only; also appears as v8 `iter=520` in supplement — two different 520s, do not conflate. *verified* |
| 11 | **30 000 / 6 000** | **Swin-B encoder** train/val | RWTD deployed encoder | PTD texture images | train/val | `ptd_encoder_swinb_pre_ring.pt` metadata (`train_size/val_size`) | **YES (verified)** | **yes** | 56-class, 224px, 512-D. *verified*; = the "30K/6K" family. |
| 12 | **80 000 / 20 000** | **ConvNeXt-tiny encoder** train/val | entry-point default / descriptor ablation | PTD texture images | train/val | `ptd_convnext_tiny.pt` metadata | no (not the deployed RWTD encoder) | **yes (as ablation)** | 56-class, 192px, 384-D. *verified*; = the "80K/20K" family. |

---

## Reconciliations the writing agent needs

1. **480 vs {900,270,1800,160}.** The paper's RWTD **Stage-A = 480** (`ptd_learned`, RandomForest).
   The {900,270,1800,160} counts are the **strict HistGB partition line** (`ptd_v3/v4/v6/v8`), which
   the deployed acute run uses only as an internal **`v9stack` core surrogate**. These are *not* the
   same component and should not be summed or presented as one "training set". *(verified)*
2. **256 vs 960 (rescue).** The paper's "256 rescue samples" is **not corroborated** by any retained
   metrics file, and the code default is **960**. The bundle name `..._s256_...` encodes
   `--synthetic-image-size 256`, i.e. an **image size, not a sample count**. Recommend the paper say
   "PTD-only `repair_mix` samples" without a specific count, or verify against the (absent) rescue
   metrics before quoting a number. *(uncertain → publish-blocking until reconciled)*
3. **Two "520"s.** `synthetic-samples-v8` default = 520 (scenes); `ptd_v8` classifier `max_iter` = 520
   (`SUPPLEMENT_CONFIG_TABLE.md:58`). Unrelated. *(verified)*
4. **Encoder families.** "30K/6K" = Swin-B (deployed). "80K/20K" = ConvNeXt-tiny (ablation/default).
   Both verified from checkpoint metadata; the older "80K/20K" is the ConvNeXt generation, not a
   missing mystery. *(verified)*

## Safe-to-publish verdict
- **Publish as-is:** 480 (RWTD Stage-A), 1600 (STLD Stage-A), 30K/6K (Swin-B), 80K/20K (ConvNeXt, as
  ablation encoder).
- **Reconcile before publishing:** the rescue sample count (256 vs 960).
- **Do not publish as "the ArchiTexture training set":** 900/270/1800/160 (strict line) and the 2200/520
  runner defaults — they are a distinct component line / code defaults, not the deployed Stage-A.
