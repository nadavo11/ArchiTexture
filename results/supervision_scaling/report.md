# Experiment 3 — Proposal supervision scaling — **BLOCKED**

Status: **Blocked (inputs off-disk). No runs performed. No variance synthesized.**

## What the experiment requires
Retrain the learned proposal grouping (+ optional repair) pipeline on nested subsets
{0, 1, 5, 10, 25, 50, 100}% of the verified generated training scenes, 3 seeds per nonzero
fraction, generated-validation model selection, then evaluate on the fixed RWTD images.

## Why it cannot be run from this snapshot
The training entry point (`scripts/build_learned_single_selector.py`, and the grouping/repair
trainers it wraps) requires three inputs, all of which are **off-disk**:

| Required input | On-disk state | Blocking artifact |
|---|---|---|
| `--prompt-masks-root` (deployed proposal bank over generated scenes) | **empty dir** `strict_ptd_v11_multibank/overnight_multibank_promptstyle_fixed/` | MIQ-02 |
| `--ptd-encoder-ckpt` (PTD encoder) | REDACTED path in deployment summaries | MIQ-06 |
| `--ptd-learned-bundle` (descriptor/score bundle) | REDACTED / absent | MIQ-01 / MIQ-07 |
| per-scene grouping supervision targets | not retained | MIQ-02/03 |

The generated **images** exist (`datasets/ptd/extracted/ptd`, 4219 files), but the **proposal
bank + grouping supervision + encoder** built from them do not. Regenerating the bank would
require re-running the exact AMG/prompt-grid extraction whose configuration is itself off-disk
(MIQ-02); any substitute bank would be a different, non-comparable pipeline.

## Integrity decision
Per the campaign rules ("do not create fake random model weights and call that meaningful
supervision scaling"; "if seed-specific outputs do not exist, state that exactly; do not
synthesize variance"), **no scaling curve is produced**. The 0%/no-learning anchor point IS
available from the built generic baselines (Exp 5), but the learned fractions are not.

## What CAN be stated instead (from retained diagnostics, not a substitute for the curve)
- The **no-learning** grouping anchor (medoid-single 0.467 mIoU / spectral 0.594 ARI on 253)
  is already competitive on mIoU with the deployed learned method (final 0.464 mIoU), and the
  learned method's edge is on ARI (Exp 2). This is *consistent with* — but does not prove — a
  "not strongly data-hungry" reading. The proper scaling test remains Blocked.

## To unblock (author action)
Provide the deployed proposal bank + checksum (MIQ-02), the PTD encoder ckpt (MIQ-06), and the
learned bundle (MIQ-01/07), OR the exact bank-generation command so the bank can be rebuilt
deterministically. Then: `python scripts/build_learned_single_selector.py ...` per fraction/seed.

→ Scientific flag **SF-03**.
