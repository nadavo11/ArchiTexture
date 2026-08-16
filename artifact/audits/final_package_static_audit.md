# Final package static audit

**Status: PASS WITH BLOCKERS.** Nothing scientifically wrong was found. Four packaging defects need a
decision before freeze; two are anonymity-relevant.

## Unsupported result values — CLEAN

The five withdrawn values must not survive as current claims. Searched `paper/`, `README.md`,
`REPRODUCIBILITY.md`, and the shipped audit reports:

| Value | Occurrences as a claim |
| --- | --- |
| `0.8045` | **0** |
| `0.7003` | **0** |
| `0.0854` | **0** |
| `0.9197` | **0** |
| `0.8416` | **0** |

The only hits anywhere are 10-decimal per-region cells inside
`artifact/audits/texturesam_paired_per_region.csv` (e.g. a region whose IoU happens to be
0.9197…). Those are measurements, not claims, and are correctly not rounded to four decimals.
Remaining mentions in the audit reports are explicit statements that these values are withdrawn.

## Unresolved markers — CLEAN

`TODO`, `FIXME`, `XXX`, `CODING-AUDIT`, and literal `??` across `paper/`, `README.md`, and
`REPRODUCIBILITY.md`: **zero hits**.

## Author-identifying content — CLEAN in the manuscript

`galoren`, `/home/nada`, `nadavo11`, and personal email strings across `paper/*.tex`,
`paper/sections/`, `paper/tables/`, `paper/appendix.tex`, `README.md`, and `REPRODUCIBILITY.md`:
**zero hits**. The manuscript itself is clean.

## BLOCKERS

### B1 — Author-identifying absolute paths throughout the retained artifacts (anonymity)

`/home/galoren/...` appears in many retained artifact files that ship with the package — e.g.
`artifacts/paper_repro/source_data/main_results/*.json` records
`"pred_folder": "/home/galoren/TextureSAM-v2/reports/..."`, and
`external/gal_binary_handoff_working/.../SOURCE_ASSETS.csv` records original paths in the same form.

Some directories are already sanitised to `<HOME>` / `<REDACTED_PATH>`, so redaction was clearly
intended but is **incomplete and inconsistent**. Several directory names also carry a personal
identifier (`GAL_MACHINE_RECOVERY_SANITIZED`, `external/gal_recovery_original`,
`gal_deployed_binary_handoff`, branch `gal-artifact-verification`).

Decide before freeze whether the artifact is anonymous. If it is, this needs a redaction pass; the
paths are provenance metadata, so redaction must preserve the hashes.

### B2 — Two of my own audit files contain local absolute paths

`PHASE2_WRITING_EVIDENCE_PACK.md` (lines 21, 22, 440) and `FINAL_CODING_CLOSURE_FOR_WRITER.md`
(line 136) reference `/home/nada/...` and `/home/galoren/...`. These are internal writer handoffs
rather than reviewer-facing deliverables, but if the whole tree ships they should be trimmed. Flagged
rather than silently edited, since the paths carry meaning in context.

### B3 — `data_docs/README.md` is stale and contradicts the rest of the package

It opens *"reviewer-facing release links and validation artifacts for the **NeurIPS 2026 ED
submission**"* and links a *"CSTD ControlNet Bridge **NeurIPS 2026 Review**"* Kaggle dataset, while
`README.md`, `REPRODUCIBILITY.md`, and `paper/README.md` all correctly say **WACV**. It also
advertises an OpenReview upload bundle, which is a NeurIPS artefact.

All four file paths it lists do resolve, and its smoke-test command paths exist, so it is not broken —
just addressed to the wrong venue. Either update the venue or drop the file.

### B4 — `REPRODUCIBILITY.md` advertises a deployed-inference command that cannot run

Line 40 gives:

```bash
python reproduce_deployed_rwtd.py --config configs/deployed_rwtd.yaml
```

Verified in the previous pass: without `--repath` this exits 1 with
`FileNotFoundError: .../ptd_v3_graph_bundle_sanitized.pkl`, because the released bundles embed the
original author's absolute paths. The working form is:

```bash
python reproduce_deployed_rwtd.py --config configs/deployed_rwtd.yaml --repath --compare
```

Related and still open: `--repath` rewrites those bundles in place, changing their checksums, so the
integrity gate fails on any second run. The command therefore succeeds **once** per freshly unpacked
copy of the assets. Reset by re-extracting `bundles/` from the handoff archive.

## Other checks

| Check | Result |
| --- | --- |
| Commands in `REPRODUCIBILITY.md` point to existing scripts | **PASS** — all 4 resolve (`reproduce_main.py`, `reproduce_deployed_rwtd.py`, `scripts/feature_clustering/repro_table_1.py`, `scripts/standalone_t_sweep_bundle/run_t_sweep.py`) |
| Config paths resolve | **PASS** — `configs/wacv_main.yaml`, `configs/deployed_rwtd.yaml` both present |
| Dataset roots in documented commands resolve | **PASS** |
| Broken relative paths in `data_docs/README.md` | **PASS** — all four listed files exist |
| Manuscript assets (`\input`, `\includegraphics`) | **PASS** — 0 missing, checked previously across all 27 reachable `.tex` files |
| Stale / legacy PDFs | **1 found** — `NEURIPS_ED_FINAL_SUBMISSION_DO_NOT_TOUCH/main.pdf`. Its directory name marks it as a deliberate frozen archive, so this is informational, not a defect. `paper/main.pdf` is the current build |
| Untracked required assets | **FAIL (known)** — the ~4 GB deployed-inference asset archive and its unpacked working copy are both outside version control (`external/.gitignore`), so a clean checkout cannot run the inference reproduction. Already recorded in the closure report |
| Orphaned manuscript files | **3** — `tables/proposal_ablation.tex`, `tables/route_protocol.tex`, `figures/fig_recoverability_loci.tex` are edited but unreachable from `main.tex` |

## Reproducibility-scope wording — no overreach found

Searched the manuscript, `README.md`, and `REPRODUCIBILITY.md` for *reproduce all*, *exact
reproduction*, *fully reproducible*, *all experiments*, *every result*, *completely reproducible*.

Two hits, **both accurate**:

- `REPRODUCIBILITY.md:37` — "The full run reproduces all 256 retained predictions byte-identically."
- `README.md:35` — "reproduce all 256 retained masks byte-identically."

Both are verified true (256/256 confirmed by execution). **No replacement needed.**

The one sentence that *does* overreach is narrower than the search terms and was identified in the
previous pass: `paper/sections/09_broader_impact_or_repro.tex` promises the analysis command
regenerates "the paper tables", which sweeps in the aerial-imagery appendix table whose source files
are not packaged. The scoped replacement is in `FINAL_CODING_CLOSURE_FOR_WRITER.md` §E.
