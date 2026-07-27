# Answers — fixed-253 reruns (Q005, Q009, Q010, Q022 closed)

**Branch:** `rebuttal/algorithm-variant-audit` · **Date:** 2026-07-26 · **GPU:** RTX A5000
**Scope:** the four items my provenance pass (`AUTHOR_RESPONSE_Q001-Q026.md`) marked
"fixable now by rerun — no missing provenance." All four are now closed with rooted
artifacts. No paper edits.

---

## What "fixed-253" required (and why it wasn't a subset of the 227 table)

The feature-probe Table 1 was originally run on the **227-image RWTD public test split**
(HF `aviadcohz/RWTD`, `split=test`). The reviewer's **common-253** is a subset of the
**official RWTD-256** population (256 ∩ TextureSAM coverage), which is a *different, larger*
image set — so 253 ⊄ 227 and no subset of the 227 table yields it. The fix was to run the
**identical probe protocol** on the official-256 population and restrict to the 253 IDs.

- **Population:** local raw root `datasets/RWTD` (`split=all` → 256), restricted to the 253
  IDs read from the proposal-route `official_export_common253/` mask filenames. All 253 IDs
  verified present in `datasets/RWTD` (0 missing).
- **GT:** `edge/*.mat` `groundTruth.Segmentation` (labels {1,2}) — the same construction the
  probe's own dataset adapter uses (`rwtd_sam3/data/rwtd.py:498-508`).
- **Protocol (unchanged from `control_feature_probe.py`):** frozen source → 64×64 bilinear →
  channel L2-norm → deterministic cosine k=2 (max_iter 25, tol 1e-4) → nearest upsample →
  permutation-invariant mIoU-then-ARI, seed 0. Label access is evaluation-only.
- **Runner:** `scripts/feature_clustering/run_fixed253_feature_controls.py` (reuses the exact
  `FrozenSource`, `cluster_embedding_map_kmeans`, `evaluate_probe_partition` components).

**Validity check:** sam2.1-small on fixed-253 = 0.8901/0.8100 vs the 227 table's
0.8860/0.8037 — the small deltas are the expected effect of the different population and
local `.jpg` decode, and the *ranking is identical*. This confirms the rerun reproduces the
original protocol rather than changing it.

---

## Q005 / Q009 / Q010 — feature-controls Table 1, fixed-253 — **CLOSED**

Evaluator: **feature-probe permutation-invariant** mIoU/ARI (NOT the official no-agg
evaluator — the two are not interchangeable). Artifact:
`outputs/rebuttal/feature_probe_controls_rwtd_fixed253/{summary.json, per_sample_metrics.csv, config.json}`.

| Source | Model ID | fixed-253 mIoU | fixed-253 ARI | (227 reference) | Q |
|---|---|---:|---:|---|---|
| SAM2.1-small | `facebook/sam2.1-hiera-small` | **0.8901** | **0.8100** | 0.8860 / 0.8037 | Q005 |
| DINOv2-small | `facebook/dinov2-small` | **0.7487** | **0.5525** | 0.7465 / 0.5500 | Q009 |
| CLIP ViT-B/32 | `openai/clip-vit-base-patch32` | **0.7068** | **0.4836** | 0.7134 / 0.4945 | Q009 |
| RGB/Lab/Gabor | fixed 15-ch low-level | **0.6547** | **0.4037** | 0.6519 / 0.3993 | Q010 |
| Random | fixed 32-ch Gaussian (seed 0) | **0.3300** | **0.0003** | 0.3292 / 0.0003 | Q010 |

- **Q005** (SAM2.1-small fixed-253): predictions + per-image CSV + aggregate JSON + config +
  manifest now exist on the 253 set. **Done.**
- **Q009** (DINOv2 + CLIP fixed-253): produced under the identical procedure. **Done.**
- **Q010** (RGB/Lab/Gabor + random fixed-set): produced; grid 64×64, random seed 0 already
  exact in code. **Done.** Random collapses to ARI ≈ 0 — the negative control holds on 253.

**Interpretation unchanged:** frozen visual representations recover strong texture structure;
random fails. SAM2.1 > DINOv2 > CLIP > low-level ≫ random, stable across 227 and 253.

---

## Q022 — matched default-SAM (raw SAM2.1-small) fixed-253 — **CLOSED**

The raw-SAM AMG prediction masks were already retained (9751 masks over 256 images);
the only gap was a 253-restricted evaluator output under the **official no-aggregation
evaluator** (`TextureSAM_upstream_20260303/eval_no_agg_masks.py`), so it stays comparable to
the proposal-route numbers. Artifact: `outputs/rebuttal/default_sam_fixed253/eval.json`.

**Self-validating procedure:** built GT (`<id>.png` label maps {1,2}) from `datasets/RWTD`,
first reproduced the retained full-256 number, then restricted GT to the 253 IDs.

| Set | mIoU | ARI | note |
|---|---:|---:|---|
| full-256 (reproduced) | 0.16146 | 0.21832 | **exact** match to retained `sam2_original_rwtd_eval.json` (0.161459 / 0.218320) → GT build verified |
| **fixed-253** | **0.16297** | **0.22063** | Q022 answer |

The exact full-256 reproduction certifies the GT construction, so the 253 number is trusted.
Still outstanding for Q022 (not provenance, just assets): a retained qualitative source panel
/ visualization for the figure — the numeric comparator is now complete.

---

## Add-a-model rows (Q006, Q007) — update 2026-07-26

These were never provenance gaps: the models simply had to be added and run. Same
fixed-253 population, same probe protocol, same evaluator as the table above. Runner
extended in `run_fixed253_feature_controls.py` (`ExtendedSource`: SAM pyramid path for
SAM2.1-large; register-token-aware patch extraction for DINOv3).

### Q006 — SAM2.1-large fixed-253 — **RESOLVED**
Artifact: `outputs/rebuttal/feature_probe_controls_rwtd_fixed253_addamodel/`.

| Source | Model ID | fixed-253 mIoU | fixed-253 ARI |
|---|---|---:|---:|
| SAM2.1-**large** | `facebook/sam2.1-hiera-large` | **0.8353** | **0.7255** |

Note the larger backbone is **below** SAM2.1-small (0.8901/0.8100) under the identical
two-cluster probe — i.e. bigger SAM ≠ better unsupervised texture partition; the small
hiera coarse features separate the two textures more cleanly. This is a genuine result,
not a defect.

### Q007 — DINOv3 fixed-253 — **RESOLVED** (Meta access granted 2026-07-26)
Model `facebook/dinov3-vits16-pretrain-lvd1689m` (fair small-class control vs DINOv2-small),
via `transformers 5.7.0` `DINOv3ViTModel`. Extraction strips CLS + register tokens
(`prefix = 1 + config.num_register_tokens`) before the square patch grid.
Artifact: `outputs/rebuttal/feature_probe_controls_rwtd_fixed253_dinov3/`.

| Source | Model ID | fixed-253 mIoU | fixed-253 ARI |
|---|---|---:|---:|
| DINOv3-vits16 | `facebook/dinov3-vits16-pretrain-lvd1689m` | **0.8660** | **0.7632** |

Large generational jump over DINOv2-small (0.7487/0.5525) — DINOv3 features carry
markedly more recoverable texture-partition structure — and now second only to
SAM2.1-small (0.8901/0.8100), above SAM2.1-large. Reinforces, not weakens, the diagnostic
framing: strong frozen representations recover the partition; random collapses.

### Consolidated fixed-253 feature-controls table (all sources, one protocol)

| Rank | Source | mIoU | ARI |
|---:|---|---:|---:|
| 1 | SAM2.1-small | 0.8901 | 0.8100 |
| 2 | DINOv3-vits16 | 0.8660 | 0.7632 |
| 3 | SAM2.1-large | 0.8353 | 0.7255 |
| 4 | Mask2Former-swin-small | 0.8223 | 0.7109 |
| 5 | DINOv2-small | 0.7487 | 0.5525 |
| 6 | CLIP ViT-B/32 | 0.7068 | 0.4836 |
| 7 | RGB/Lab/Gabor | 0.6547 | 0.4037 |
| 8 | Random | 0.3300 | 0.0003 |

### Q008 — named segmentation-focused representation — **RESOLVED**
Named model: **Mask2Former** (`facebook/mask2former-swin-small-coco-instance`), a
universal-segmentation specialist. Representation = its **pixel-decoder dense feature map**
(`pixel_decoder_last_hidden_state`, `[256, 96, 96]`) — the per-pixel mask-embedding space the
segmentation head decodes masks from, and the structural analogue of SAM's `fpn_2 [256,64,64]`.
Resized to 64×64, channel L2-normalized, then the identical probe protocol.
Artifact: `outputs/rebuttal/feature_probe_controls_rwtd_fixed253_mask2former/`.

| Source | Model ID | fixed-253 mIoU | fixed-253 ARI |
|---|---|---:|---:|
| Mask2Former-swin-small | `facebook/mask2former-swin-small-coco-instance` | **0.8223** | **0.7109** |

A dedicated segmentation specialist recovers the texture partition strongly (comparable to
SAM2.1-large, above DINOv2/CLIP) — segmentation-trained dense features transfer to
class-agnostic texture partitioning, yet still sit below SAM2.1-small under this probe.

## Status delta vs `AUTHOR_RESPONSE_Q001-Q026.md`

| Q | Was | Now |
|---|---|---|
| Q005 | BLOCKED (rerun) | **RESOLVED** — 0.8901/0.8100 |
| Q009 | PARTIAL (227 only) | **RESOLVED** — DINOv2 0.7487/0.5525, CLIP 0.7068/0.4836 |
| Q010 | PARTIAL (227 only) | **RESOLVED** — Gabor 0.6547/0.4037, random 0.3300/0.0003 |
| Q022 | PARTIAL (aggregate only) | **RESOLVED (numeric)** — fixed-253 0.16297/0.22063; viz panel still to export |
| Q006 | BLOCKED (no artifact) | **RESOLVED** — SAM2.1-large 0.8353/0.7255 |
| Q007 | BLOCKED (no code) | **RESOLVED** — DINOv3-vits16 0.8660/0.7632 |
| Q008 | BLOCKED (planned row) | **RESOLVED** — Mask2Former-swin-small 0.8223/0.7109 |

**Unchanged (genuinely unrecoverable from this snapshot):** Q011, Q013, Q019, and the
deployed hashes behind Q014/Q016/Q020/Q021 — these need the authors' off-disk bundles/bank,
not a rerun. **All feature-route Table-1 rows (Q005–Q010) are now complete.**

## New artifacts / files
- `scripts/feature_clustering/run_fixed253_feature_controls.py` — fixed-253 probe runner
  (extended with SAM2.1-large + DINOv3 sources)
- `outputs/rebuttal/feature_probe_controls_rwtd_fixed253/` — Q005/Q009/Q010 outputs
- `outputs/rebuttal/feature_probe_controls_rwtd_fixed253_addamodel/` — Q006 SAM2.1-large output
- `outputs/rebuttal/feature_probe_controls_rwtd_fixed253_dinov3/` — Q007 DINOv3 output
- `outputs/rebuttal/feature_probe_controls_rwtd_fixed253_mask2former/` — Q008 Mask2Former output
- `outputs/rebuttal/default_sam_fixed253/eval.json` — Q022 output (+ full-256 validation)
