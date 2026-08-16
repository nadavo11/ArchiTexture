# Representation control attribution

## The finding the writer must act on

**The paper's headline table names six frozen representations and cites none of them.**
`paper/tables/feature_parity.tex` and `paper/sections/04_feature_space_recovery.tex` contain **zero**
`\cite` commands, and `paper/refs.bib` has **no entry at all** for DINOv2, DINOv3, CLIP, or
Mask2Former (verified by key and author-name search: `dinov2`, `dinov3`, `oquab`, `simeoni`,
`darcet`, `clip`, `radford`, `mask2former`, `cheng2022` — all zero hits).

SAM 2.1 is cited as `ravi2024sam2`, but only in the introduction and related work, never where the
model is used as a control.

This is a straightforward reviewer-facing defect and the highest-value fix in this file.

## Exact assets in use

Model identifiers read from the run records
(`outputs/rebuttal/feature_probe_controls_rwtd_fixed253*/per_sample_metrics.csv`, column `model_id`),
not from prose:

| Row in the table | Exact checkpoint | Source | Local metadata |
| --- | --- | --- | --- |
| SAM2.1-small | `facebook/sam2.1-hiera-small` | Hugging Face Hub | cached, weights + config only |
| SAM2.1-large | `facebook/sam2.1-hiera-large` | Hugging Face Hub | cached |
| DINOv3-ViT-S/16 | `facebook/dinov3-vits16-pretrain-lvd1689m` | Hugging Face Hub | cached |
| DINOv2-small | `facebook/dinov2-small` | Hugging Face Hub | cached |
| CLIP ViT-B/32 | `openai/clip-vit-base-patch32` | Hugging Face Hub | cached |
| Mask2Former-Swin-S | `facebook/mask2former-swin-small-coco-instance` | Hugging Face Hub | cached |
| RGB/Lab/Gabor | — | in-repo handcrafted control, no external asset | n/a |
| Random | — | seeded Gaussian features, no external asset | n/a |

The pinned SAM2.1-small snapshot is `ee5bba1d82bb8749febdf90f45e84b687142ba03`, checkpoint SHA-256
`6d1aa6f30de5c92224f8172114de081d104bbd23dd9dc5c58996f0cad5dc4d38`
(`artifact/results/fpn_ablation/FPN_ABLATION_MANIFEST.json`). The other five have no pinned revision
recorded anywhere in the repository — worth fixing in the artifact, and worth **not** claiming
revision-level pinning in the paper.

## Citations to add

Add these to `refs.bib` and cite them at first mention in
`sections/04_feature_space_recovery.tex` or in the `feature_parity` caption.

```bibtex
@article{oquab2024dinov2,
  title   = {{DINOv2}: Learning Robust Visual Features without Supervision},
  author  = {Oquab, Maxime and Darcet, Timoth{\'e}e and Moutakanni, Th{\'e}o and Vo, Huy V. and
             Szafraniec, Marc and Khalidov, Vasil and Fernandez, Pierre and Haziza, Daniel and
             Massa, Francisco and El-Nouby, Alaaeldin and others},
  journal = {Transactions on Machine Learning Research},
  year    = {2024}
}

@article{simeoni2025dinov3,
  title   = {{DINOv3}},
  author  = {Sim{\'e}oni, Oriane and Vo, Huy V. and Seitzer, Maximilian and Baldassarre, Federico and
             Oquab, Maxime and others},
  journal = {arXiv preprint arXiv:2508.10104},
  year    = {2025}
}

@inproceedings{radford2021clip,
  title     = {Learning Transferable Visual Models From Natural Language Supervision},
  author    = {Radford, Alec and Kim, Jong Wook and Hallacy, Chris and Ramesh, Aditya and
               Goh, Gabriel and Agarwal, Sandhini and Sastry, Girish and Askell, Amanda and
               Mishkin, Pamela and Clark, Jack and Krueger, Gretchen and Sutskever, Ilya},
  booktitle = {International Conference on Machine Learning (ICML)},
  year      = {2021}
}

@inproceedings{cheng2022mask2former,
  title     = {Masked-attention Mask Transformer for Universal Image Segmentation},
  author    = {Cheng, Bowen and Misra, Ishan and Schwing, Alexander G. and Kirillov, Alexander and
               Girdhar, Rohit},
  booktitle = {IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2022}
}
```

`ravi2024sam2` already exists and should additionally be cited at the SAM2.1 rows.
`liu2021` (Swin) already exists in `refs.bib` and is the right companion citation for the
Mask2Former-Swin-S backbone and for the PTD texture encoder.

**Verify these entries against the publication records before submission.** They are written from
knowledge of the literature, not extracted from local asset metadata, and this machine has no network
access. Venue and author-list details in particular should be confirmed.

## Licenses — what local metadata actually shows

The Hugging Face cache for all six checkpoints contains **only** `config.json`, `model.safetensors`,
and preprocessor configs. **No model card, no `LICENSE` file, and no license field is present in any
local asset metadata.**

| Asset | License from local metadata |
| --- | --- |
| `facebook/sam2.1-hiera-small` | **NOT FOUND** |
| `facebook/sam2.1-hiera-large` | **NOT FOUND** |
| `facebook/dinov3-vits16-pretrain-lvd1689m` | **NOT FOUND** |
| `facebook/dinov2-small` | **NOT FOUND** |
| `openai/clip-vit-base-patch32` | **NOT FOUND** |
| `facebook/mask2former-swin-small-coco-instance` | **NOT FOUND** |

Per instruction I am **not** inferring a license from the absence of a restriction. Each must be read
off the model card on the Hub before any license statement is made in the paper. Note that these
licenses are not uniform across the six — at least one is known to carry a bespoke non-standard
license rather than a permissive one — so a blanket sentence covering all six would be unsafe.

All six are used as **frozen inference-time feature extractors** and none is redistributed in the
artifact, which is the least license-sensitive mode of use.
