# G1 front-end clarity rewrite report

Date: 2026-08-12

Scope: surgical front-end framing only. No experiment, table, numerical result, artifact,
secondary experiment, reproducibility claim, or feature/proposal hierarchy was changed.
No push was performed.

Integration commit: **PENDING AT REPORT GENERATION**

## Abstract before/after structure

Before, the abstract opened with a missed texture-defined partition and immediately asked
the reader to infer the task and three possible failure locations. After the rewrite it
proceeds in the requested order:

1. plain-language texture-segmentation definition;
2. scoped SAM-family default failure;
3. representation-versus-output/readout ambiguity;
4. two complementary diagnostic levels;
5. primary RWTD frozen-feature result and controls;
6. compact proposal availability-to-use result;
7. explicit supervision boundaries;
8. scoped conclusion and artifact statement.

The abstract retains exactly three scientific numbers: 0.8901 mIoU, 0.8100 ARI, and
0.8899 mIoU. No E1 top-k sequence was added.

## Introduction before/after structure

Before, the Introduction began from an RWTD example and framed the study as three
experiments. It now first defines texture segmentation, explains why object-centric SAM
behavior makes RWTD useful, and asks whether failure is a representation problem or an
output/readout problem. The second paragraph introduces two complementary levels:

- Level 1: primary representation accessibility from frozen features with deterministic
  K=2 clustering and no learned segmentation decoder.
- Level 2: secondary proposal support and use, separating GT-aided availability from
  automatic selection and assembly.

A third short paragraph makes all RWTD ground-truth and supervision boundaries explicit
before Contributions. Contributions 1 and 2 now mirror this hierarchy; Contribution 3 is
substantially unchanged.

## Exact Figure 1 label changes

- Top heading: `Level 1 — Primary diagnostic: Is the texture partition accessible in frozen features?`
- Bottom heading: `Level 2 — Proposal analysis: Is the required mask available, and is it used automatically?`
- Bottom-left subgroup: `Availability — GT used only after proposal generation`
- Bottom-right subgroup: `Automatic use — no RWTD GT at prediction`
- Top annotation: `No training; GT only for label matching/scoring`
- Bottom-left annotation: `GT selects among already-generated frozen proposals`
- Bottom-right annotation: `Learned from generated partitions; no RWTD GT at inference`

The underlying five feature panels and five proposal panels are unchanged. Color-coded
subgroup bands provide the requested visual division without adding a new schematic.

## Supervision-boundary additions

The abstract, Introduction, Figure 1, Figure 1 caption, and Section 3 now consistently
state:

- frozen-feature diagnostic: no RWTD training; GT only resolves cluster label assignment
  and scores the result;
- proposal availability: GT selects only among already-generated frozen proposals;
- automatic proposal use: no RWTD GT at prediction; learned components use generated
  partitions.

Section 3 moves this boundary before evaluator-family details.

## Evaluation-overview changes

The box is now a conceptual map: RWTD primary, Level 1 representation accessibility,
Level 2 proposal availability versus automatic use, secondary/supplementary routes, and the
explicit statement that this is a complementary diagnostic decomposition rather than one
unchanged segmentation system.

## Related Work deduplication

The repeated task definition was replaced by literature positioning: texture segmentation
has modeled region identity through local appearance, frequency, and orderless statistics.

## Conclusion consistency edit

The conclusion now mirrors the front end: the primary frozen-feature diagnostic establishes
representation accessibility; the secondary proposal analysis separates support from use;
therefore a default failure is not automatically evidence of texture blindness under the
evaluated protocols.

## Five-minute self-audit

All six questions are answerable from only the title, abstract, first two Introduction
paragraphs, Figure 1/caption, and overview box:

1. **Task distinction:** texture segmentation groups by material/repeated appearance rather
   than semantic identity or silhouette; both sides may be textured and a texture may be
   disconnected.
2. **Motivating failure:** general-purpose SAM-family models can perform poorly by default
   on visually apparent texture-defined partitions.
3. **Ambiguity:** texture organization may be absent from frozen features, absent from
   proposal support, or present but selected/assembled incorrectly.
4. **Two levels:** primary frozen-feature representation diagnostic; secondary proposal
   analysis separating availability from automatic use.
5. **Supervision:** feature GT only for label matching/scoring; availability GT only after
   proposal generation; automatic use has no RWTD GT at prediction and learns from generated
   partitions.
6. **Primary:** RWTD is the primary benchmark, frozen-feature clustering is the primary
   diagnostic, and mIoU is the primary metric.

Self-audit result: **PASS, 6/6**.

## Page count and build status

- Main manuscript: **8 pages**.
- References begin: **page 9**.
- Full PDF including references and supplement: **15 pages**.
- Five clean final Tectonic builds: **PASS**.
- Undefined citations/references: **none**.
- Multiply defined labels: **none**.
- `git diff --check`: **PASS**.
- Visual inspection of pages 1–2: **PASS**.
- Figure 1 labels at normal page zoom: **readable**.

## Numerical and table diff status

- Scientific numerical changes: **none**.
- Table source changes: **none**; SHA-256 hashes for every `paper/tables/*.tex` file match
  the pre-edit snapshot.
- Table 1, Table 2, Table 3, E1/E2 values, failure taxonomy, paired intervals, STLD,
  reproducibility, and historical-retraining limitation remain unchanged.

## Files changed

- `paper/abstract.tex`
- `paper/sections/01_intro.tex`
- `paper/sections/02_related_work.tex`
- `paper/sections/03_problem_formulation.tex`
- `paper/sections/06_datasets_and_protocol.tex`
- `paper/sections/08_discussion_limitations.tex`
- `paper/figures/fig_rwtd74_walkthrough.png`
- `paper/main.pdf`
- `rebuttal/phase1/G1_FRONTEND_CLARITY_REWRITE_REPORT.md`

## PDF

Path: `paper/main.pdf`

SHA-256: `34cc9e372b65530f95d49f38e91e632e1b7f403a0242779311d097f62255eb64`

## Commit hash

The requested clarity commit is recorded after this report is first committed.

**READY FOR REAL G1 READERS: YES**
