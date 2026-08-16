# Dataset and checkpoint license audit

Publication hygiene only. Every status is read from metadata present on this machine. Where nothing is
present, the status is `NOT FOUND` — **no license is inferred from the absence of a restriction**, and
this machine has no network access to consult upstream pages.

## Status of every asset appearing in the manuscript

| Asset | Source | Version / revision | License / terms | Redistribution permitted? | Status | Appendix wording correct? |
| --- | --- | --- | --- | --- | --- | --- |
| **RWTD** (evaluation set) | TextureSAM upstream release, `Kaust256/` — the 256-image label set the paper evaluates on | Snapshot `TextureSAM_upstream_20260303` (dated in the directory name) | No license file in the snapshot | Unknown | **NOT FOUND** | n/a — appendix says nothing |
| **RWTD** (Hub mirror) | `aviadcohz/RWTD` on Hugging Face | Snapshot `94c314230cb96dcaa4a42339a347005570c1ec8b` | **`cc-by-4.0`**, declared in the dataset card front-matter | Yes, with attribution | **CONFIRMED** | n/a |
| **STLD** | Khan et al. synthetic texture benchmark; local export `datasets/STLD/` | No version recorded | No license file; `benchmark_summary.json` records only Brodatz-style source tiles (`1.1.07.tiff` etc.) | Unknown | **NOT FOUND** | n/a |
| **PTD** (procedural training scenes) | Generated in-project by the released generator code | No manifest retained (see reproducibility audit) | Project-internal; no separate license declared | Not applicable — not released | **NOT FOUND** | n/a |
| **TextureSAM checkpoint** | Public TextureSAM release, used to produce the comparator masks | Threshold-0.3 export, `repro_upstream_eval/official_0p3_masks` | No license file in the local snapshot | Unknown | **NOT FOUND** | n/a |
| **DTD** | Cited once in the manuscript (`cimpoi2014dtd`); used as source textures for the generated bridge set | Referenced via `scripts/standalone_t_sweep_bundle/dtd_selected/` | Not declared locally | Unknown | **NOT FOUND** | n/a |
| **ControlNet-generated set (CSTD)** | Generated in-project from Stable Diffusion v1.5 + a project-trained ControlNet | Base `stable-diffusion-v1-5@451f4fe16113bff5a5d2269ed5ad43b0592e9a14`; ControlNet checkpoint SHA-256 `458ea1c1571dd71dac0c3e1b640e573cbfb53f2b71b6a290793204e30256d9e6` | **CC BY 4.0** for the release, declared in three places: `datasets/CSTD/README.md`, `datasets/CSTD/dataset-metadata.json`, and `datasets/CSTD/croissant.json` (`https://creativecommons.org/licenses/by/4.0/`) | Yes, per that declaration | **CONFIRMED** for the release; **AMBIGUOUS** for the upstream chain | n/a |
| **CAID** | Appendix breadth check | Not recorded | Not declared locally | Unknown | **NOT FOUND** | n/a — and see below |
| **SAM 2.1 / DINOv2 / DINOv3 / CLIP / Mask2Former** | Hugging Face Hub | Only SAM2.1-small has a pinned revision | No model card or LICENSE cached for any of the six | Not redistributed — used as frozen extractors | **NOT FOUND** (all six) | n/a |

## Two things the writer needs to know

**1. There is no license or terms section in the current manuscript at all.** I searched
`paper/appendix.tex`, every file in `paper/sections/`, and `paper/abstract.tex` for `licen`, `terms`,
and `redistribut` — zero hits. The earlier review note about "appendix entries with unconfirmed
licenses" refers to a draft that no longer exists. So there is nothing incorrect to fix; there is a
section **missing**. Whether WACV requires one is an editorial call, but a submission that ships a
released dataset should state its terms.

**2. The generated set has a clean, confirmed license and should be the one asset you do state.**
CC BY 4.0 is declared consistently across README, Kaggle metadata, and Croissant metadata. That is the
strongest license evidence in the package.

**The upstream chain for that set is a separate question.** The images are derived from Stable
Diffusion v1.5 outputs conditioned on DTD source textures. Declaring CC BY 4.0 on the release does not
by itself resolve the terms attached to the base model or the source textures. Mark that
**AMBIGUOUS** and confirm before making a redistribution claim.

## Safe wording, if a section is added

> The generated bridge dataset is released under CC BY 4.0. The evaluation benchmarks are used under
> their original providers' terms and are not redistributed with this artifact; frozen backbone
> checkpoints are obtained from their original public repositories and likewise not redistributed.

Do **not** write that any asset other than the generated set is CC BY 4.0, permissively licensed, or
redistributable. Nothing on this machine supports that.

## Priority

Low relative to the citation gap (`representation_asset_attribution.md`) and the paired-statistics
result. This is hygiene: no claim in the paper currently depends on any of it, because the paper makes
no license claim at all.
