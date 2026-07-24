# Writer-Safe Facts

**Branch:** `rebuttal/algorithm-variant-audit`. **Only** statements that can be copied into the paper
**without qualification**. Each is verified or, where noted, strongly supported by a co-located
release record whose numbers match the retained result. Anything not on this list belongs in
`WRITER_BLOCKED_FACTS.md`.

---

## Framing
- The paper studies texture segmentation as a **recoverability** problem over a **frozen** SAM-style
  segmenter: no backbone retraining and no proposal-generator retraining. *(verified — §03)*
- There are **two loci**: a **feature-space diagnostic** and a **proposal-space readout**; the
  proposal-space readout is the operational contribution and the feature probe is auxiliary
  diagnostic evidence. *(verified — §01, §04, `route_protocol.tex`)*
- **No benchmark labels** (RWTD/STLD/ControlNet/CAID) are used for training or hyperparameter search;
  all learning is on **PTD synthetic data, seed 1337**. *(verified — deployment `summary.json:protocol`)*

## What is frozen / what is learned (architecture-neutral)
- Frozen: SAM backbone features, the SAM proposal/prompt bank, and the pre-trained PTD region encoder.
  *(verified)*
- Learned above the frozen bank: a **compatibility (merge) model**, a **core-ranking model**, and,
  **on RWTD only**, a **rescue switch** (a logistic classifier) plus a gain model. *(verified for the
  logistic switch — `summary.json:cls_model="logreg_balanced"`; merge/core described architecture-neutral)*
- **Only RWTD runs the rescue layer.** STLD, ControlNet, and CAID stop at the conservative core
  (Stage-A). *(verified — `route_protocol.tex`, `algorithm_box.tex`, each route `summary.json`)*

## Descriptor
- Each proposal is encoded as a **1084-D hybrid descriptor** = **60-D handcrafted** (mean/std/Q1/Q3 of
  a 15-channel texture map: LAB, Sobel x/y/‖∇‖, Laplacian, 8-filter Gabor) + **1024-D PTD** (512-D
  masked-region embedding + 512-D ring-context term). *(verified — §05:17; `features.py`; encoder metadata)*

## Encoders (identity + counts)
- The retained RWTD release records a **Swin-Base region encoder**, checkpoint SHA-256
  `b0247179a34c57c5dfb4cdd7536bc582965eb344955bb2efefc5e85c4dfdde3c`, trained on **30,000 / 6,000**
  PTD images (56 classes, 224px, 512-D). *(identity verified; use strongly supported via the release
  manifest that also reproduces the retained masks' official eval)*
- A separate **ConvNeXt-tiny** encoder (192px, 384-D) trained on **80,000 / 20,000** PTD images is
  used as the descriptor-ablation "PTD-only" encoder. *(verified — checkpoint metadata)*
- **STLD uses a different, STLD-parallel PTD encoder** (not the Swin-Base RWTD encoder). *(verified —
  ledger R10; STLD run config)*

## Evaluators and headline numbers (verified from on-disk metrics JSONs)
- **RWTD** (official no-aggregation, label-invariant): full-256 **0.4611 mIoU / 0.6966 ARI**;
  common-253 **0.4645 / 0.7013**. *(verified — `official_eval_full256.json`, `official_eval_common253.json`)*
- **RWTD comparators:** SAM2.1-small full-256 **0.1615 / 0.2183**; TextureSAM common-253
  **0.4684 / 0.6163**. *(verified — `proposal_results.tex`; reused artifacts)*
- **RWTD bank upper-bound oracle** (common-253): **0.5183 / 0.8580**, well above the deployed system.
  *(verified — `oracle_recoverability.tex`)*
- **STLD** (direct-foreground): all-200 **0.6705 / 0.7249**; common-182 **0.7195 / 0.7791**; TextureSAM
  common-182 **0.5140 / 0.7526**. *(verified — `direct_foreground_summary.json`, `stld_texturesam0p3_maskbank_summary.json`)*
- **ControlNet** (partition-invariant, Stage-A, all-1742): **0.6803 / 0.6039**. *(verified — `comparison_summary.json`)*

## Dataset roles (paper membership)
- **RWTD = primary full-method evaluation** (the only full stack). **STLD = primary synthetic
  companion, Stage-A.** **ControlNet and CAID = appendix, Stage-A.** The feature probe is diagnostic.
  *(verified — `route_protocol.tex`, §06)*
- Evaluator + subset are fixed **within** each comparison block; feature-probe and proposal-space
  numbers are never mixed. *(verified — §03:28, §06:12)*
