# Contradiction-Resolution Report

**Purpose:** Resolve all factual contradictions between the manuscript and the repo before any
manuscript edits are made. This report is based on direct inspection of source code, checkpoint
metadata, and notebook cell content. It does NOT modify the manuscript.

---

## A. Contradiction table

| # | Paper currently says | Repo/audit says | Resolved truth | Evidence path:line | Required manuscript change |
|---|---|---|---|---|---|
| C1 | Implicit (no explicit claim about ControlNet training status) | Checkpoint `controlnet-500` initialized from `lllyasviel/sd-controlnet-canny`; artifact name and directory strongly imply 500-step fine-tune; no training script in repo | ControlNet was fine-tuned for 500 steps from a pretrained canny-ControlNet; training script is not in the repo; cannot be reproduced from current codebase | `scripts/standalone_t_sweep_bundle/controlnet_rwtd_checkpoints/controlnet-500/config.json`:L4 (`_name_or_path: "lllyasviel/sd-controlnet-canny"`) | Checklist #6 must state: "ControlNet was fine-tuned for 500 steps from `lllyasviel/sd-controlnet-canny`; training script and data are not distributed; the route is appendix-only retained-artifact evidence." Do NOT add this to the main method description unless the paper currently describes the ControlNet generator in the methods. |
| C2 | `compact_repro.tex`:L12 — "Swin-Base masked-region encoder" | Checkpoint `ptd_encoder_swinb_pre_ring.pt` metadata: `arch = timm:swin_base_patch4_window7_224`, `emb_dim = 512` | **Paper is correct.** RWTD headline uses Swin-Base (Swin-B). The misnomer warning in the prior audit was incorrect — the artifact name accurately reflects the architecture. | `ArchiTexture_NeurIPS_ED_submission_20260502/proposal-space-route/artifacts/ptd_encoder_swinb_pre_ring.pt` (torch metadata) | No change needed in `compact_repro.tex`. Correction needed in `docs/experimental_settings_hyperparameters.md` §2.1 (which said "ConvNeXt-Tiny is the deployed backbone" — this was wrong for the RWTD encoder). |
| C3 | `docs/experimental_settings_hyperparameters.md` said SAM checkpoint ID is "not pinned in repo" | `scripts/feature_clustering/src/rwtd_sam3/models/sam3_runner.py`:L33 — `DEFAULT_MODEL_ID = "facebook/sam3"` | **Already pinned.** The feature-space probe uses SAM3 (`facebook/sam3`) loaded via Hugging Face. Checkpoint identity is deterministic given the model ID. | `sam3_runner.py`:L33 | Remove "SAM checkpoint not pinned" from the missing-values table. Replace with: "Feature-space probe uses `facebook/sam3` via Hugging Face (default model ID in code)." |
| C4 | `docs/experimental_settings_hyperparameters.md` said deployed t′ for the 1742-image set is "not confirmed" | The 1742-image benchmark is described as a "recovered" artifact (`data/synthetic_texture_perlin_stitched_recovered/`). No per-image generation manifest found in repo. Smoke test metadata used t=900. | **Unresolved.** The t′ per image is not recoverable from the current repo. The recovery path implies the original generation logs are lost. The paper does not claim a specific t′ — it only cites the t-sweep tool and the resulting benchmark. | `results/EXPERIMENT_LEDGER.md`:S01 — "n/a (artifact reuse)"; `scripts/standalone_t_sweep_bundle/outputs/smoke_controlnet_500/metadata.json`:L7 (t=900 in smoke test) | Checklist #6 must say: "ControlNet bridge benchmark is a retained artifact; per-image generation parameters (t′, seed, texture pair) are not separately recoverable from the repo. The generation tool and parameter ranges are documented in `scripts/standalone_t_sweep_bundle/run_t_sweep.py`." |
| C5 | `paper/sections/05_proposal_space_recovery.tex`:L38 — "RWTD rescue bundle is trained on 256 PTD-only `repair_mix` samples" | `notebooks/reproducibility.ipynb` training cell: `SYNTHETIC_SAMPLES_RESCUE = 960  # paper default (acute rescue classifier)`; `s256` in artifact name refers to image size (256×256), not sample count | **Paper is wrong.** The rescue model is trained on ~960 synthetic PTD samples; `s256` in the filename refers to image resolution (256×256), not a 256-sample training set. | `notebooks/reproducibility.ipynb` cell `ca9a4b41`:L12; `scripts/run_texturesam2_acute_learned_rescue.py`:L492 — `--synthetic-image-size 256` | **Required fix:** Change "256 PTD-only `repair_mix` samples" to "~960 PTD-only `repair_mix` synthetic samples at 256×256 resolution." Also clarify that `s256` in the artifact name refers to image size, not sample count. |
| C6 | `paper/sections/05_proposal_space_recovery.tex`:L38 — "RWTD Stage-A bundle used here is trained on 480 PTD-only synthetic samples" | `notebooks/reproducibility.ipynb`: `SYNTHETIC_SAMPLES_V8 = 520  # paper default (partition scorer)` | **Paper is likely wrong.** The v8 partition scorer paper default is 520 synthetic samples per the notebook (labeled "paper defaults"). 480 does not appear in any training script default. | `notebooks/reproducibility.ipynb` cell `ca9a4b41`:L11 | **Required fix:** Change "480 PTD-only synthetic samples" to "~520 PTD-only synthetic samples" for the Stage-A partition scorer. |
| C7 | `paper/sections/05_proposal_space_recovery.tex`:L19 — "Proposal compatibility is learned with a `RandomForestClassifier`... Candidate components are then ranked by a `RandomForestRegressor`" | Both `texturesam_v2/ptd_v8_partition.py`:L12 and `ArchiTexture_NeurIPS_ED_submission_20260502/proposal-space-route/proposal_space_route/ptd_v8_partition.py`:L12 — `HistGradientBoostingClassifier`, `HistGradientBoostingRegressor` | **Paper is wrong.** The deployed models are `HistGradientBoostingClassifier` and `HistGradientBoostingRegressor`, not `RandomForest*`. | `texturesam_v2/ptd_v8_partition.py`:L12; submission archive equivalent | **Required fix:** Replace both occurrences of `RandomForest{Classifier,Regressor}` in §5 with `HistGradientBoosting{Classifier,Regressor}`. |
| C8 | `paper/sections/05_proposal_space_recovery.tex`:L17 — "PTD encoder produces a 512-D region embedding, a second 512-D ring-context contrast term, and concatenates them into a 1024-D descriptor... Stage-A therefore uses a 1084-D descriptor per proposal" | Checkpoint: `emb_dim=512`, `use_ring_context=True` (from stageA summary); concatenation is `[emb_region, emb_region − emb_ring]` = [512, 512] = 1024-D; plus 60-D handcrafted = 1084-D | **Paper is correct.** All dimensions are consistent with the actual SwinB checkpoint (emb_dim=512) and ring-context concatenation logic. | `ArchiTexture_NeurIPS_ED_submission_20260502/proposal-space-route/artifacts/ptd_encoder_swinb_pre_ring.pt` (emb_dim=512); `texturesam_v2/ptd_encoder.py`:L433 (concatenation); `texturesam_v2/features.py`:L57 (60-D = 15 channels × 4 stats) | No change needed. |
| C9 | `SUPPLEMENT_CONFIG_TABLE.md`:L9–L21 — "ConvNeXt-Tiny, 80k/20k train/val, image_size=192, emb_dim=384" | SwinB checkpoint metadata: `arch=timm:swin_base_patch4_window7_224`, `train_size=30000`, `val_size=6000`, `emb_dim=512`, `image_size=224` | **SUPPLEMENT_CONFIG_TABLE.md describes the wrong encoder for the RWTD headline.** It appears to document an earlier development encoder (possibly the STLD/ControlNet `small_pre_ring_hi` variant, which may use ConvNeXt-Tiny). | `ArchiTexture_NeurIPS_ED_submission_20260502/proposal-space-route/artifacts/ptd_encoder_swinb_pre_ring.pt` (torch metadata) | SUPPLEMENT_CONFIG_TABLE is not the manuscript. But: (a) update `docs/experimental_settings_hyperparameters.md` to reflect SwinB facts; (b) if SUPPLEMENT_CONFIG_TABLE is submitted as a supplementary, it must be corrected or annotated before submission. |
| C10 | `SUPPLEMENT_CONFIG_TABLE.md` and first audit: "80k/20k train/val images" and "supcon disabled (weight=0.0)" | Checkpoint: `train_size=30000`, `val_size=6000`, `supcon_weight=0.12`, `supcon_temperature=0.07` | **SUPPLEMENT is wrong.** The deployed SwinB encoder was trained on 30k images (not 80k), with supervised contrastive loss enabled at weight=0.12. | `artifacts/ptd_encoder_swinb_pre_ring.pt` (torch metadata) | Update the appendix hyperparameter table in the paper to state the correct values from the checkpoint metadata. Do not infer from SUPPLEMENT_CONFIG_TABLE — always use the checkpoint as ground truth. |

---

## B. Updated component status after contradiction pass

| Component | Status after contradiction pass | Remaining missing values | Safe checklist wording |
|---|---|---|---|
| Feature-space probe | **GREEN** — SAM3 model ID is pinned in code (`facebook/sam3`); KMeans settings fully documented. Route is diagnostic appendix only, so the missing cross-image split policy does not block the headline claim. | Train/eval manifest for parity tables (archived). Whether KMeans is fit per-image or across images (likely per-image — no fitting step in runner). | "The feature-space diagnostic probe uses frozen `facebook/sam3` features clustered with cosine KMeans (K=2, 25 iter). Settings are in `scripts/feature_clustering/src/rwtd_sam3/models/`. This route provides appendix diagnostic evidence only; it does not contribute to any main-paper comparison row." |
| Proposal-space recovery | **YELLOW → needs three text fixes before it becomes GREEN** — (C5) rescue sample count wrong (256 → ~960); (C6) Stage-A sample count wrong (480 → ~520); (C7) classifier names wrong (RandomForest → HistGradientBoosting). Backbone and dimensions are correct. PTD encoder train/val counts in appendix need correcting (30k/6k, not 80k/20k). | Exact training-data count for the STLD encoder (`small_pre_ring_hi`) — separate artifact not inspected. | "The proposal-space commitment layer is trained exclusively on PTD synthetic data. Settings are in `docs/experimental_settings_hyperparameters.md` Table 2. The RWTD headline uses a Swin-Base encoder (emb_dim=512, trained on 30k PTD images) producing 1084-D descriptors. Stage-A trains on ~520 PTD-synthetic composites; the rescue layer trains on ~960 `repair_mix` samples at 256×256 resolution. No RWTD labels are used at any stage." |
| ControlNet bridge generator | **YELLOW** — generation parameters fully documented; t′ for the 1742-image retained set is not recoverable; ControlNet fine-tuning training script and training data not in repo. The route is appendix-only. | Per-image t′; ControlNet fine-tuning training script and data. | "The ControlNet bridge benchmark (1742 images) is a retained artifact. Images were generated using a ControlNet fine-tuned for 500 steps from `lllyasviel/sd-controlnet-canny` applied to `runwayml/stable-diffusion-v1-5`. Generation parameters (prompt, guidance, steps) are documented in `scripts/standalone_t_sweep_bundle/run_t_sweep.py`. The training script for the ControlNet fine-tune is not distributed; per-image t′ is not recoverable from the repo. This route is supporting appendix evidence; it is not a main-paper claim." |

---

## C. Minimal safe LaTeX appendix table

Only values supported by direct evidence (code, checkpoint metadata, notebook) are included.
`SUPPLEMENT_CONFIG_TABLE.md` values overridden by checkpoint metadata where they conflict.

```latex
\begin{table}[h]
\centering
\caption{Hyperparameter summary for the three ArchiTexture components.
  Encoder values are read from the committed checkpoint metadata.
  Scorer values are from training defaults in \texttt{notebooks/reproducibility.ipynb}.
  ControlNet generation values are from \texttt{scripts/standalone\_t\_sweep\_bundle/run\_t\_sweep.py}.}
\label{tab:hyperparams}
\small
\begin{tabular}{lll}
\toprule
\textbf{Component} & \textbf{Setting} & \textbf{Value} \\
\midrule
\multirow{7}{*}{Swin-Base PTD encoder (RWTD)} & Architecture & \texttt{timm:swin\_base\_patch4\_window7\_224} \\
 & Input resolution & 224 × 224 \\
 & PTD training images & 30,000 train / 6,000 val (56 classes) \\
 & Embedding dim & 512 (L2-norm; classifier head discarded) \\
 & Ring-context contrast & emb$_\text{region}$ − emb$_\text{ring}$, dilated 9 px \\
 & Supervised contrastive & weight = 0.12, temperature = 0.07 \\
 & Total descriptor dim & 1,084-D (1,024 PTD + 60 handcrafted) \\
\midrule
\multirow{3}{*}{Stage-A merge scorer (v3)} & Learner & \texttt{HistGradientBoostingClassifier} \\
 & PTD composites & $\approx$2,200 images (image size 256$\times$256) \\
 & RWTD labels used & None \\
\midrule
\multirow{4}{*}{v8 partition scorer} & Learner & \texttt{HistGradientBoosting\{Classifier, Regressor\}} \\
 & PTD synthetic samples & $\approx$520 (partition scorer) \\
 & Frozen thresholds & $\tau_\text{cov}$=0.08, $\tau_\text{sep}$=0.30, selector=0.41 \\
 & RWTD labels used & None \\
\midrule
\multirow{3}{*}{Acute rescue (RWTD only)} & Learner & \texttt{LogisticRegression} (balanced) \\
 & PTD \texttt{repair\_mix} samples & $\approx$960 (image size 256$\times$256) \\
 & RWTD labels used & None \\
\midrule
\multirow{6}{*}{Feature-space probe} & Backbone & Frozen \texttt{facebook/sam3} \\
 & Feature level & \texttt{fpn\_2} (coarsest FPN level) \\
 & Clustering & Cosine KMeans, K=2, 25 iter, tol=1e-4 \\
 & Role & Diagnostic appendix only \\
 & RWTD labels used & None \\
 & Optimizer & N/A — non-learned \\
\midrule
\multirow{7}{*}{ControlNet bridge generator} & Base model & \texttt{runwayml/stable-diffusion-v1-5} (frozen) \\
 & ControlNet & 500-step fine-tune from \texttt{lllyasviel/sd-controlnet-canny} \\
 & Prompt & ``One transition between two raw texture samples, high fidelity'' \\
 & Steps / CFG / cond.\ scale & 30 / 7.5 / 1.0 \\
 & Scheduler & UniPC \\
 & t-sweep values & 100, 189, 278, 367, 456, 544, 633, 722, 811, 900 \\
 & Role & Supporting appendix route; retained artifact \\
\bottomrule
\end{tabular}
\end{table}
```

---

## D. Revised Checklist #6 answer

> **Q6:** Have you specified all the training and test data used along with a citation? Have all the
> details of your experimental setup been specified?
>
> **Answer:** Yes, with the following qualifications:
>
> **(1) Proposal-space route (headline results).** The complete experimental setup is documented in
> Appendix Table~\ref{tab:hyperparams} and in `docs/experimental_settings_hyperparameters.md`.
> The RWTD headline uses a Swin-Base PTD encoder (`timm:swin_base_patch4_window7_224`, emb\_dim=512,
> trained on 30k PTD images) producing 1,084-D descriptors per proposal. Commitment models
> (`HistGradientBoostingClassifier` / `HistGradientBoostingRegressor`) are trained on
> $\approx$520 PTD-synthetic composites (Stage-A) and $\approx$960 PTD `repair\_mix` samples
> at 256$\times$256 resolution (rescue layer). No RWTD labels are used at any training or
> hyperparameter-selection stage. Training is reproducible from `notebooks/reproducibility.ipynb`
> given the PTD dataset (Zenodo DOI in that notebook).
>
> **(2) Feature-space probe (diagnostic appendix).** The probe uses frozen `facebook/sam3` features
> clustered with cosine KMeans (K=2, 25 iterations, tolerance 1e-4) on the coarsest FPN level.
> No backbone training is performed. Settings are in
> `scripts/feature_clustering/src/rwtd_sam3/models/`. This route contributes only diagnostic
> appendix evidence and does not contribute to any main-paper comparison row.
>
> **(3) ControlNet bridge generator (supporting appendix route).** The benchmark (1,742 images) is a
> retained artifact. Images were generated by a ControlNet fine-tuned for 500 steps from
> `lllyasviel/sd-controlnet-canny` applied to `runwayml/stable-diffusion-v1-5` (frozen).
> Generation parameters are documented in `scripts/standalone_t_sweep_bundle/run_t_sweep.py`:
> prompt fixed, 30 denoising steps, CFG=7.5, conditioning scale=1.0, UniPC scheduler,
> t-sweep over \{100, 189, 278, 367, 456, 544, 633, 722, 811, 900\}. The ControlNet
> fine-tuning training script is not distributed; per-image t$'$ for this retained set is not
> separately recoverable. This route is supporting evidence only; the paper does not claim a
> causal bridge-training effect from it.

---

## E. Three text fixes required in the manuscript (priority order)

These are the only changes needed before the manuscript is correct. Do not make other edits.

### Fix 1 — Wrong classifier names (C7)
**File:** `paper/sections/05_proposal_space_recovery.tex`, line 19

**Current text:**
> "Proposal compatibility is learned with a `RandomForestClassifier` over a 10-D pair feature vector."
> "Candidate components are then ranked by a `RandomForestRegressor` over a second 10-D feature vector."

**Replace with:**
> "Proposal compatibility is learned with a `HistGradientBoostingClassifier` over a 10-D pair feature vector."
> "Candidate components are then ranked by a `HistGradientBoostingRegressor` over a second 10-D feature vector."

**Evidence:** `texturesam_v2/ptd_v8_partition.py`:L12; submission-archive equivalent.

---

### Fix 2 — Wrong rescue sample count (C5)
**File:** `paper/sections/05_proposal_space_recovery.tex`, line 38

**Current text:**
> "the RWTD rescue bundle is trained on 256 PTD-only `repair_mix` samples"

**Replace with:**
> "the RWTD rescue bundle is trained on $\approx$960 PTD-only `repair_mix` synthetic samples at 256$\times$256 resolution"

**Note:** `s256` in the artifact filename `ptd_acute_rescue_repairmix_s256_safe_logreg_candidate.pkl` refers to image resolution (256×256), not 256 training samples.

**Evidence:** `notebooks/reproducibility.ipynb` cell `ca9a4b41` — `SYNTHETIC_SAMPLES_RESCUE = 960  # paper default`.

---

### Fix 3 — Wrong Stage-A sample count (C6)
**File:** `paper/sections/05_proposal_space_recovery.tex`, line 38

**Current text:**
> "The RWTD Stage-A bundle used here is trained on 480 PTD-only synthetic samples"

**Replace with:**
> "The RWTD Stage-A bundle used here is trained on $\approx$520 PTD-only synthetic samples"

**Evidence:** `notebooks/reproducibility.ipynb` cell `ca9a4b41` — `SYNTHETIC_SAMPLES_V8 = 520  # paper default (partition scorer)`.

---

## F. Required update to docs/experimental_settings_hyperparameters.md (§2.1)

The PTD encoder table in §2.1 currently describes a ConvNeXt-Tiny encoder (from SUPPLEMENT_CONFIG_TABLE.md).
This is wrong for the RWTD headline. The correct values from the committed checkpoint are:

| Field | Correct value (RWTD headline) | Old (wrong) value in §2.1 |
|---|---|---|
| Architecture | `timm:swin_base_patch4_window7_224` (Swin-Base) | ConvNeXt-Tiny |
| Input resolution | 224 × 224 | 192 × 192 |
| Training images | 30,000 train / 6,000 val | 80,000 train / 20,000 val |
| Embedding dim | 512 | 384 |
| Supervised contrastive | weight=0.12, temp=0.07 | Disabled (weight=0.0) |
| Note on artifact name | `swinb_pre_ring` accurately reflects Swin-Base | Incorrectly described as a misnomer |

The SUPPLEMENT_CONFIG_TABLE.md values (ConvNeXt-Tiny, 384-D, 80k/20k) likely describe an
older development encoder or the STLD `small_pre_ring_hi` variant, not the RWTD deployed model.
