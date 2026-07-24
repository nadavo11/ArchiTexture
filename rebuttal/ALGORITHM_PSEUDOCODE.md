# ArchiTexture — Appendix Pseudocode

**Branch:** `rebuttal/algorithm-variant-audit`. Pseudocode reflects source (`texturesam_v2/`,
`scripts/`) and the paper's Algorithm 1 (`paper/tables/algorithm_box.tex`). Symbols that a bundle
would supply but that are **absent on disk** are marked `# from bundle (absent → value not in checkout)`.

---

## 1. Feature-space diagnostic (per image)

```python
def feature_probe(image, source, K=2, grid=(24, 24), flip_avg=True):
    # source ∈ {sam2.1-small, sam3, dinov2-small, clip-vit-b32, rgb-lab-gabor, random}
    def feats(img):
        if source == "sam2.1-small":
            fmap = source_model.extract_sam_pyramid(img)["fpn_2"]      # coarsest, ~72x72
        elif source in {"dinov2-small", "clip-vit-b32"}:
            tok  = source_model(img).last_hidden_state[:, 1:]          # drop CLS
            side = round(tok.shape[1] ** 0.5)
            fmap = tok.transpose(1, 2).reshape(1, -1, side, side)
        elif source == "rgb-lab-gabor":
            fmap = compute_texture_feature_map(img)                    # 15-ch, z-scored
        elif source == "random":
            fmap = seeded_gaussian(32, *grid)
        fmap = F.interpolate(fmap, size=grid, mode="bilinear")         # -> 24x24
        return F.normalize(fmap, dim=1)                                # per-location L2

    F1 = feats(image)
    Fmap = 0.5 * (F1 + flip_horizontal(feats(flip(image)))) if flip_avg else F1

    X = Fmap.reshape(C, -1).T                                          # (24*24, C)
    labels = deterministic_kmeans(X, num_clusters=K, metric="cosine",  # farthest-point init
                                  max_iterations=25, tolerance=1e-4)    # NO GT used here
    partition = upsample(labels.reshape(grid), image.size)
    return partition                                                   # scored later, invariant/direct-fg

# Ground truth enters ONLY at evaluation: architexture_binary_v1, best_partition_assignment
# (STLD: direct_foreground / best_foreground_cluster_iou). label_access = "evaluation_only".
```

---

## 2. Proposal-space readout (per image) — deployed decision layer

```python
def architexture_infer(image, route):
    # ---- frozen evidence ----
    P = load_frozen_prompt_bank(image)          # SAM masks; FROZEN (never regenerated)
    tex_map = compute_texture_feature_map(image)                       # 15-ch handcrafted map

    # ---- Step 1: hybrid descriptor per proposal (1084-D) ----
    D = {}
    for m in P:
        h = quartile_stats(tex_map, m)                                 # 60-D  (mean/std/Q1/Q3 x15)
        e = [ ptd_encoder.region_embed(image, m),                      # 512-D (frozen encoder)
              ptd_encoder.ring_context(image, m, dilation=9, min_px=24) ]  # 512-D
        D[m] = concat(h, e)                                            # 1084-D

    # ---- Step 2-3: learned pair compatibility -> candidate merged regions ----
    G = empty_graph(P)
    for (i, j) in adjacent_pairs(P, dilation=3):
        s = pair_model.predict_proba(pair_features(D[i], D[j], i, j))  # RandomForestClassifier
        if s > TAU_PAIR:                                               # from bundle (absent)
            G.add_edge(i, j)
    C_candidates = connected_components(G)                            # candidate merged regions

    # ---- Step 4: learned core selection ----
    q = { C: score_model.predict(component_features(C, tex_map, P))    # RandomForestRegressor (pred IoU)
          for C in C_candidates }
    C_star = argmax(q)                                                 # conservative core

    if route != "RWTD":
        return keep_largest_component(C_star)                          # STLD/ControlNet/CAID/DeTexture STOP here

    # ---- Step 5-7: RWTD-only learned dense rescue ----
    Rplus = load_dense_rescue_bank(image)                              # denser auxiliary bank (frozen)
    positives = []
    for Rk in Rplus:
        u = rescue_features(C_star, Rk)          # score gaps, area/overlap, coverage, contrast, frag deltas
        if safe_cls.predict_proba(u) > TAU_SAFE:                      # LogisticRegression (logreg_balanced)
            positives.append((Rk, gain_reg.predict(u)))               # HistGradientBoostingRegressor
    if positives:
        return argmax_gain(positives)          # candidate_cls rule; gain_positive_margin=0.03
    return C_star                              # otherwise keep the conservative core

# Deployed RWTD acute run also loads precomputed v9 core masks (--v9-masks-root) and a
# v9stack surrogate (ptd_v4_set + ptd_v6_coverage + ptd_v8_partition, HistGB) to SCORE
# candidates during the rescue decision. Paper narrates the core as the RF ptd_learned Stage-A.
```

---

## 3. Training (PTD-only, seed 1337) — reference

```python
# Stage-A (pair + component), per route:
train_ptd_learned(ptd_encoder, num_samples, seed=1337)
#   RWTD : encoder=Swin-B (30k/6k),  num_samples=480    -> ptd_learned_swinb_pre_ring.pkl  (verified count)
#   STLD : encoder=STLD-parallel PTD, num_samples=1600  -> ptd_learned_split.pkl           (verified count)
#   pair label  = same synthetic texture region w/ purity ; component target = candidate IoU

# RWTD rescue:
train_acute_rescue(core_mode="repair_mix", label_mode="oracle_safe_winner",
                   synthetic_samples=SAMPLES_RESCUE, image_size=256, seed=1337)
#   SAMPLES_RESCUE: paper says 256; entry-point default 960 -> UNCERTAIN (see TRAINING_COUNT_PROVENANCE.md)

# Strict partition line (NOT the paper's Stage-A; used as v9stack surrogate):
train_ptd_v3(num_samples=900); train_ptd_v4_set(270); train_ptd_v6_coverage(1800); train_ptd_v8_partition(160)
#   all HistGradientBoosting; counts recovered from surviving metrics JSONs (rebuttal/canonical-method-rerun)
```

**Absent-symbol note:** `TAU_PAIR`, `TAU_SAFE`, and the fitted trees live inside the Stage-A and
rescue bundles, which are **absent on disk** (only sha256 survive in `release_manifest.json`). The
pseudocode structure is verified from source; the numeric thresholds are *unrecoverable from this
checkout*.
