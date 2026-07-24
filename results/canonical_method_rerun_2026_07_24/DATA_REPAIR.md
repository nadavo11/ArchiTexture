# PTD data-integrity repair (2026-07-24)

During the full bundle retrain, v4 crashed reading a corrupt PTD image.

- File: `datasets/ptd/extracted/ptd/images/ribbed/a2s0e7c4t55d1_2.png`
- State: 0 bytes (truncated extraction). Not present in `ptd.zip` (zip contains
  0 readable png entries), so unrecoverable.
- Scan: exactly 1 of 4218 images is zero-byte; all others read cleanly.
- Referenced by manifest `metafile.txt` line 2546.

Repair: removed that single dangling manifest line (backup saved as
`metafile.txt.bak`) and deleted the 0-byte file. Training now samples from the
4217 valid PTD textures.

Caveat: removing one manifest entry shifts RNG-based texture sampling slightly,
so the reconstruction is not bit-identical to a run over the intact 4218-image
set. The original image is unrecoverable; this is the least-invasive faithful fix.
