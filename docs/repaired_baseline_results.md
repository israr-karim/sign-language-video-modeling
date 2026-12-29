# Results of the repaired baseline

Run on Kaggle at commit `941245f`, finished on 30 December 2026. The [plan](repair_plan.md) fixed the settings and the rules for judging the result before any test clip was scored.

## Answer

Fixing the faults lowered the word error rate on held-out clips from 0.886 to 0.814. Both rules in the plan were met. The model is still weak: it gets about one gloss in five right and leaves out about six in ten.

Almost all of the gain came with reading the whole clip instead of its last 32 frames. Fixing the token order and keeping more picture detail made little or no difference.

## Scores

Test split, 642 clips, 4,264 glosses. Word error rate, where 0 is perfect. Each version is the average of three seeds, with a 95% bootstrap interval over clips.

| Version | Error | 95% interval | Seed 0 | Seed 1 | Seed 2 |
|---|---:|---:|---:|---:|---:|
| Predict nothing | 1.000 | | | | |
| One fixed sentence | 0.943 | | | | |
| `original` | 0.886 | 0.875 to 0.896 | 0.887 | 0.886 | 0.884 |
| `whole_clip` | 0.813 | 0.800 to 0.823 | 0.816 | 0.810 | 0.812 |
| `tokens_fixed` | 0.808 | 0.794 to 0.819 | 0.808 | 0.805 | 0.809 |
| `repaired` | 0.814 | 0.802 to 0.825 | 0.820 | 0.810 | 0.812 |

`repaired` minus `original`: −0.072 (95% interval −0.081 to −0.063).

## The rules set before the run

| Rule | Result |
|---|---|
| `repaired` is useful only if its whole interval is below the best simple baseline (0.943) | Met: 0.802 to 0.825. Here "useful" means only better than guessing. |
| The fixes helped only if the interval for `repaired` minus `original` is entirely below 0 | Met: −0.081 to −0.063 |

## What each fix did

| Step | Change in error |
|---|---:|
| Read the whole clip | −0.073 |
| Then fix the token order | −0.005 |
| Then keep a 2 × 2 picture grid | +0.006 |

The plan did not include intervals for these single steps. The last two are about the size of the differences between seeds, so this run does not show that either one matters. `repaired` was named as the main version in advance, so it stays the main result even though `tokens_fixed` scored slightly lower.

## Kinds of error

Share of the 4,264 test glosses, averaged over seeds.

| Version | Right | Wrong gloss | Left out | Extra glosses |
|---|---:|---:|---:|---:|
| `original` | 12.5% | 16.5% | 71.0% | 1.1% |
| `whole_clip` | 19.6% | 19.6% | 60.8% | 0.9% |
| `tokens_fixed` | 20.2% | 19.7% | 60.1% | 1.0% |
| `repaired` | 19.4% | 19.1% | 61.6% | 0.8% |

## Limits

- `original` copies two faults from the thesis notebooks. It is not the thesis model, which had a different decoder, so 0.886 is not a corrected thesis score.
- The other fixes, to pixel scaling, the skeleton overlay and split handling, apply to all four versions. This run cannot say how much they matter.
- The video encoder was frozen and had been trained on general actions, not sign language. That may be why so many glosses are left out, but it was not tested.
- The intervals cover the choice of test clips, not every source of variation. There are only three seeds.
- Every signer in the test split also appears in training, so this says nothing about new signers.
- The glosses were scored without the official cleaning script. Do not compare these numbers directly with published results.
- The video came from a compressed copy of the dataset.

## Changes and earlier runs

The first run stopped at the memorising check, before any development or test clip was scored. The check had been too short and was lengthened; its limit and the training settings stayed the same. A second run was cancelled because it still had the short check. Details are in the plan's change log.

Counts for every run are in [results/repaired_baseline.json](../results/repaired_baseline.json). They hold no video, features or annotations.
