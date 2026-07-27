# PATH DECISION & PRE-EXECUTION REPORT

Branch `reproducibility-closure` (from `07d63a3e`). Prepared BEFORE any expensive GPU work, per
the H100-campaign instruction (§8: "Do not begin expensive training until this report identifies
the chosen path and confirms sufficient compute").

## Decision: **PATH B — build a new canonical reproducible proposal pipeline**
The original deployed proposal bank and learned bundles are **not recoverable** on either the
local checkout or the H100. Historical proposal-route numbers therefore cannot be reproduced
exactly; the clean solution is one new, fully reproducible canonical rerun that becomes the sole
paper-facing proposal experiment, with old values preserved only in an internal comparison.

---

## 1. H100 environment inventory
| item | value |
|---|---|
| host | `hpc-node13` (nadavo@132.66.150.69) |
| GPU | 1× **NVIDIA H100 NVL, 96 GB** |
| CPU / RAM | 256 cores / ~1007 GB (994 GB free) |
| driver / CUDA | driver 535.230.02; usable torch build = **2.5.1+cu121** (cuda=True verified) |
| storage | single 1.8 TB root `/dev/md127`, **660 GB free** (no PVC/NFS/scratch mounts) |
| repro workdir | `~/architexture_repro` (uv venv py3.11 + SAM2 + torch cu121 built & verified) |
| datasets present | `~/DiffusionEdge/RWTD/{image,edge}/{test,train,val}` — **val = 256 RWTD imgs** (`<id>.jpg`); `~/synthetic_texture_dataset` (ControlNet, 9,900 imgs, images/edges/regions/metadata) |
| start commit | `07d63a3e` |

## 2. Storage locations searched (H100)
`/` and `/home/nadavo` (only mounts). Searched for: dir names `*multibank*`, `*promptstyle*`,
`strict_ptd*`, `*proposal*bank*`; any `masks/` dir with >100 `mask_*_*.png`; `*.pkl` bundles
matching pair/merge/selector/gain/rescue/graph/coverage/partition/bundle/ptd_v; `wandb/` dirs;
`.tar/.zip` archives matching bank/prop/rwtd/archi/ptd/texture; architexture code trees
(`texturesam_v2`, `feature_clustering`) and `.git` repos.

## 3. Original deployed assets FOUND
| asset | where | status |
|---|---|---|
| PTD encoder `ptd_encoder_swinb_pre_ring.pt` | **local checkout** `…/proposal-space-route/artifacts/` | **VERIFIED**, full sha256 `b0247179a34c57c5dfb4cdd7536bc582965eb344955bb2efefc5e85c4dfdde3c` (matches recorded) |
| `dtd_small_cnn.pt`, `ptd_convnext_tiny.pt` | local checkout | present |
| Reconstructed learned bundles v3/v4/v6/v8 (`*_swinb_matched.pkl`) | local `results/canonical_method_rerun_2026_07_24/` | present (v3/v4 faithful, v6/v8 divergent — NOT deployed identity) |
| Surviving SAM2-original RWTD bank (9,751 masks) | local submission tree | present (reproduces aggregate AMG yield, not deployed per-image dist) |
| SAM2.1 weights | HF cache (local + downloadable on H100) | usable |

## 4. Original deployed assets STILL MISSING (both machines)
Deployed RWTD **proposal bank** (`overnight_multibank_promptstyle_fixed`, empty/absent) · exact
**proposal-generation / AMG config** · proposal ordering+filtering params · deployed **pair/merge
bundle** · **single-selector** bundle · **group-ranker** bundle · **repair dense generator** ·
**safe-switch** + **gain** models · **STLD encoder arch + scene manifest** · supervision-training
manifests. (= MIQ-01,02,03,04,05,06(arch),07 + STLD.) **None found on the H100.**

## 5. Path A or Path B → **PATH B (required)**
Path A (rerun deployed pipeline exactly) is impossible — deployed bank + bundles unrecoverable.

## 6. Estimated compute & storage for Path B (H100)
| stage | rough GPU time | storage |
|---|---|---|
| RWTD bank regen (SAM2 AMG, 256 imgs × ~3–4 candidate configs) | ~0.3–0.5 h | ~1–3 GB |
| Generated-scene proposal bank (PTD/ControlNet, ~1000–9900 scenes × AMG) | **~4–12 h** (dominant) | ~20–60 GB |
| Encoder feature extraction over all proposals | ~2–4 h | ~5–15 GB |
| Learner training (HistGB pair/selector/ranker/repair) × 3 seeds | ~1–2 h | <1 GB |
| Supervision scaling (7 fractions × 3 seeds, cached features) | ~1–3 h | <1 GB |
| RWTD reruns + baselines + diagnostics + STLD + stats | ~1–2 h | ~5 GB |
| **Total** | **~10–25 H100-hours** | **~40–90 GB** (fits in 660 GB free) |
Prerequisite setup (not GPU): transfer architexture code + encoder ckpt + generated dataset to H100.

## 7. Canonical STLD population plan
Target: **one headline population = all 200**, every method on the same 200 images + one evaluator.
- Learned method already covers all 200; sam2-original covers 199.
- If TextureSAM all-200 predictions can be regenerated (SAM2 AMG + official TextureSAM eval) → single
  all-200 table; keep matched-182 only as an appendix compatibility check.
- If TextureSAM cannot validly cover all 200 → evaluate **all methods on the identical 182**, remove
  all-200 from the main paper, list excluded image ids + reason, keep all-200 as method-only supplement.
- Exactly one headline STLD population either way.

## 8. Updated MIQ status
- **MIQ-06 (encoder portion): CLOSED** — `ptd_encoder_swinb_pre_ring.pt` present + hash-verified.
  STLD encoder **architecture description + scene manifest** remain **open**.
- MIQ-01/02/03/04/05/07: **remain open**, and confirmed **not on H100** → under Path B they become
  *superseded* (the new canonical pipeline replaces the deployed artifacts they refer to) rather than
  items to recover. MIQ-08 (CAID), MIQ-09 (viz), MIQ-10 (ADE20K remove) unchanged.

## 9. Will paper numbers need replacement? → **YES**
Under Path B, **every proposal-route number is replaced** by the canonical reproducible rerun:
Table 2 (proposal availability / oracle), Table 3 (automatic methods: learned grouping ±repair,
selector, no-learning baselines, TextureSAM/default-SAM comparators), the proposal paired-statistics,
supervision scaling, top-k, and the operational failure audit. **Feature-route Table 1 is unaffected**
(no proposal bank; reproducible from raw + cached weights). STLD headline may change per §7. Old
archived values are preserved ONLY in an internal comparison report; paper tables use the new values.

---

### Gate to proceed
Awaiting confirmation to begin Path B expensive stages (bank regen → generated-scene bank → feature
extraction → training → scaling → reruns). Setup (code/asset transfer to H100) and the cheap RWTD
bank sweep can proceed immediately; the multi-hour generated-scene extraction should start only on
confirmation, given ~10–25 H100-hours.
