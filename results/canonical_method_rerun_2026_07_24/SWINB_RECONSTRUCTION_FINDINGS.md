# Swin-B encoder ablation — findings (BLOCKED at load)

**Branch:** `rebuttal/canonical-method-rerun` · **Date:** 2026-07-24
**Goal:** strict one-factor swap ConvNeXt-tiny → retained Swin-B `pre_ring` encoder,
everything else frozen (PTD + repaired manifest, seed 1337, recovered counts
v3=900/v4=270/v6=1800/v8=160, split, generator, patches, model classes, thresholds, env).

## Verdict: the Swin-B ablation could not run. Loud failure at encoder load.

The retained Swin-B checkpoint **will not load** into the historical encoder class
under the current environment, and the instructions forbid an adapter or reshape.

### Recorded Swin-B provenance (from the checkpoint dict)
| field | value |
|---|---|
| path | `.../artifacts/ptd_encoder_swinb_pre_ring.pt` |
| sha256 | `b0247179a34c57c5dfb4cdd7536bc582965eb344955bb2efefc5e85c4dfdde3c` |
| arch | `timm:swin_base_patch4_window7_224` |
| emb_dim | **512** (ConvNeXt: 384) |
| in_dim (embedding.weight) | 1024 → 512 |
| image_size | **224** (ConvNeXt synthetic path: 256) |
| num_classes | 56 |
| training | supcon (weight 0.12, temp 0.07), train_size 30000, val_size 6000, best_val_acc 0.238 |

### The load failure (strict=True, as the historical code does)
```
RuntimeError: Error(s) in loading state_dict for PTDBackboneEncoder:
  Missing key(s):    backbone.layers.3.downsample.{norm,reduction}...
  Unexpected key(s): backbone.layers.0.downsample.{norm,reduction}..., *.attn.relative_position_index, *.attn_mask
  size mismatch:     backbone.layers.{1,2}.downsample.* (2x shape differences)
```
**Root cause:** timm-version drift. The checkpoint was written by an **older timm**
whose Swin places `PatchMerging` (downsample) at the *start* of each stage and stores
`relative_position_index` / `attn_mask` as persistent buffers. The installed **timm 1.0.22**
builds Swin with downsample at the *end* of stages and non-persistent buffers. So
`timm.create_model("swin_base_patch4_window7_224")` produces an architecture the historical
weights do not fit. (The repo pins only `timm>=1.0.0`, so the exact historical timm is not recorded.)

ConvNeXt-tiny loads cleanly under timm 1.0.22 — which is why the earlier reconstruction used it.

### Why I did not force it
- `strict=False` + key remapping = an adapter that silently reshapes/reindexes weights → **forbidden** by the instructions.
- Installing an older timm = an **environment change**, which the instructions list under "keep fixed."
Both cross a line the task drew, so I stopped and am reporting instead.

## Answers to the five central questions
All five require a trained Swin-B bundle, which does not exist because the encoder
will not load. **Unanswerable as specified** in this environment:
1. Does Swin-B move v8 toward 0.840/0.127? — **cannot test** (encoder won't load).
2. Reproduce v8 selector 0.41? — cannot test.
3. Improve v6 threshold toward 0.35? — cannot test.
4. Preserve v3/v4? — cannot test.
5. One encoder consistently more faithful? — cannot test.

Applying **interpretation rule 3** conservatively: with Swin-B unavailable, the v8/v6
divergence in the ConvNeXt reconstruction **cannot be attributed to the encoder yet**;
missing pre-refactor generator/split/preprocessing/timm provenance remains a live
candidate. **No canonical-encoder claim should enter the paper/rebuttal.**

## Three-way comparison
See `encoder_ablation_faithfulness.csv`. The Swin-B column is `BLOCKED` (not fabricated).
Original vs ConvNeXt-matched columns are carried over from the completed reconstruction.

## Historical timm identified: **0.6.13** (empirically confirmed)
Method: architectural fingerprint (downsample at stages [0,1,2]; persistent
`relative_position_index` + `attn_mask` = classic pre-0.8.0 timm Swin) → then validated
by building the model under candidate timm and matching keys.

**Result:** `timm 0.6.13` builds `swin_base_patch4_window7_224` with **exactly** the
checkpoint's 362 backbone keys/shapes (0 missing, 0 extra, 0 shape mismatch), and it
**imports/builds under the current torch 2.7.0** — so **no torch downgrade is required**.
The environment deviation reduces to a single isolated library (timm 0.6.13) used for the
encoder only; the scorers use sklearn and are unaffected. See
`artifacts/encoder_provenance.json` → `timm_identification`.

## To unblock (decision required)
Run the matched Swin-B reconstruction with **timm 0.6.13 isolated on the encoder's path**
(current torch retained). This is a minimal, well-scoped deviation from "environment
fixed" — but it is still a named constraint, and the timm version necessarily co-varies
with the encoder (ConvNeXt run used timm 1.0.22). Owner authorization requested before running.
