# `overnight_multibank_promptstyle_fixed` build provenance

The exact builder invocation and stdout are retained in `FIXED_BANK_BUILD_COMMAND.txt`, `FIXED_BANK_BUILD_RESULT.txt`, and the two original JSONL records in `ORIGINAL_SESSION_RECORDS.jsonl`.

Requested parameters:

- `--min-area`: omitted on the command line, therefore the retained builder default of 16 applied.
- `--max-per-image`: 120.
- The stdout reports `pruned_by_cap: 0`; the cap did not remove any proposal.
- Output: 9,740 masks over 256 images; mean 38.046875, median 36, minimum 29, maximum 51.

The included deployed-bank content manifest reproduces digest `bbee5007889dd274855a63be33c52a561cbae9152e4e766750458acd0530224c`.
