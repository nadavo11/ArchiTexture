# Resolution control: what the two-block design establishes

The single-level ablation is run twice — once on each level's **native** grid, once with
every level **bilinearly aligned to 64×64** (`F.interpolate`, `align_corners=False`, the
canonical matched-control convention). The point of the second block is to separate two
things the first block confounds: the level's semantic content, and the density of its
spatial grid.

## Orderings

| Block | Ordering | Values (mIoU) |
| --- | --- | --- |
| Native grid | `fpn_2` > `fpn_1` > `fpn_0` | 0.890140 > 0.564130 > 0.477553 |
| Matched 64×64 | `fpn_2` > `fpn_1` > `fpn_0` | 0.890140 > 0.677250 > 0.571917 |

**The ordering is identical under both conventions.**

## Effect of matching resolution

Downsampling the finer levels to 64×64 *helps* them:

- `fpn_0`: 0.477553 → 0.571917, a gain of **+0.094364** mIoU
- `fpn_1`: 0.564130 → 0.677250, a gain of **+0.113120** mIoU

Neither approaches `fpn_2` at 0.890140. After matching, `fpn_0` still trails by 0.318 and
`fpn_1` by 0.213 mIoU, and both paired bootstrap CIs exclude zero by a wide margin
(`fpn_0` matched − `fpn_2`: −0.318223 [−0.345530, −0.291158]; `fpn_1` matched − `fpn_2`:
−0.212890 [−0.237504, −0.187244]).

## `fpn_2` native and matched are the same computation

`fpn_2` is natively 64×64, so the matched-grid resample is a no-op. Measured over all 253
images:

```
max|A2 - B2| = 0.0   (exact)
```

The A2 and B2 rows are therefore not two independent measurements of `fpn_2`, and should
not be read as mutual corroboration. The two-block design does its work on `fpn_0` and
`fpn_1`, which are the levels that actually move.

## Supported conclusion

> The advantage of `fpn_2` cannot be explained by spatial grid density alone.

Controlling for resolution **narrows** the gap without reversing or closing it, and the
level ordering survives the control. What differs between the arms after matching is the
feature content itself, not the number of spatial vectors.

## Not supported — do not claim

> ~~Coarse resolution causes the advantage.~~

The data points the other way. Coarseness is what the *finer* levels gain from when they
are downsampled — and they still lose by 0.21–0.32 mIoU. Coarsening is a benefit those
levels receive, not the mechanism behind `fpn_2`'s lead. `fpn_2` is also the widest level
(256 channels vs 64 and 32) and is the post-neck embedding the SAM-2 mask decoder
consumes; those are the salient differences, and this ablation does not isolate which of
them is responsible.

Recommended phrasing for the paper: *"the selected frozen pyramid level (256-channel,
64×64, stride 16)"* — an exact statement of scale, rather than "coarsest" used as an
explanation.
