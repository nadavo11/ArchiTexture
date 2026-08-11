# RWTD DEPLOYED PROPOSAL-BANK REPORT

Source: `proposal_bank/payload/` (9,740 PNG masks) + `proposal_bank/PROPOSAL_BANK_MANIFEST.tsv`.

## Identity — **PROVEN this is the deployed bank**
- Content-manifest digest (sorted `filename<TAB>sha256`) = **`bbee5007889dd274…224c`** — recomputed
  here and matches the digest recorded for the deployed bank in `SOURCE_ASSETS.csv`, `README.md`, and
  the earlier `DEPLOYED_PIPELINE_REPORT`.
- Original path: `/home/galoren/TextureSAM-v2/reports/strict_ptd_v11_multibank/overnight_multibank_promptstyle_fixed`
  (a symlink farm; materialized to portable PNGs for the handoff).
- Used as `--dense-prompt-masks-root` by the deployed acute runner; confirmed by our smoke run
  producing byte-identical masks.

## Distribution (computed over 9,740 masks / 256 images)
| stat | value |
|---|---|
| images | 256 |
| total masks | 9,740 |
| min | 29 |
| p25 | 35 |
| median | 36 |
| p75 | 37 |
| max | 51 |
| mean | 38.05 |
| std | 5.27 |
| duplicates | none detected (unique filenames) |
| missing image IDs | none (all 256 covered) |

Per-image histogram (count → #images): 29:1, 30:1, 33:2, 34:5, 35:58, 36:114, 37:33, 48:1, 49:15,
50:19, 51:7. **Bimodal** (dense mode ~35–37; secondary ~48–51).

## Comparison to prior candidates
| bank | mean/img | dist | verdict |
|---|---|---|---|
| **Gal deployed (this)** | 38.05 | bimodal 29–51 | **the deployed bank (digest bbee5007)** |
| retained oracle `proposal_count` | 38.05 | bimodal 29–51 | **identical** → this IS the bank behind the retained oracle analysis (closes MIQ-02) |
| rebuilt B_mid (Path B) | ~42 | wide 6–53 | reconstruction; aggregate-close but not per-image identical |
| surviving sam2_original 9,751 | 38.09 | wide 6–53 | same AMG yield, different per-image shape |

## Why the distribution is tighter (mechanism, recovered — not tuned)
Per the earlier deployed report, the bank is a **merged multibank** with per-image normalization,
composed of: `vlm_freeform_rwtd_v5_qwen3_multiscale_attr` (6624), `ow_calibrated_dtd_run1` (1533),
`vlm_freeform_rwtd_v4_qwen3` (554), `vlm_freeform_rwtd_v2` (524), `vlm_freeform_rwtd_v3_scan` (505).
The tight ~35–37 mode is the product of that merge+dedupe+cap, not a single AMG sweep. This is now moot
for reproduction: **the exact bank is in hand and hash-verified**, so no reconstruction is needed.
