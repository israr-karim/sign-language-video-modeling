# Plan for the repaired baseline

Written on 29 December 2026, before any repaired model was trained. Changes after this commit go in the log at the end.

## Question

The [2026 review](experiment_review.md) found faults that make the thesis notebooks' high score unusable. What does a simple model score on held-out clips once those faults are fixed, and how much did the faults cost?

This is one simple baseline for gloss recognition. It does not reproduce the thesis model and does not aim for a leaderboard score.

## Faults and fixes

| Fault in the original notebooks | Fix |
|---|---|
| Only 32 neighbouring frames near the end of a clip were read | Overlapping 32-frame windows cover the whole clip |
| ViViT's 3,136 patch tokens were read as 32 groups of 98, with the class token kept and one patch dropped | Drop the class token, then read 16 time steps of 14 × 14 patches |
| Evaluation could run on training examples | The three official splits come from separate files, and the run stops if they share a clip |
| Failed clips and batches were skipped, so a failed run could look finished | Any unreadable clip stops the run |
| **New:** pixels were scaled to 0–1, but the checkpoint's own processor uses a different range | Use the checkpoint's own scaling, checked against its processor at the start of every run |
| **New:** a pose skeleton was drawn over each frame before the model saw it | Use the original frames |

## Data

PHOENIX-2014T with its official splits: 7,096 training, 519 development and 642 test clips. The run uses a compressed MP4 copy on Kaggle, whose page lists no licence. No video, frame, feature or annotation file will be published. Credit belongs to Camgoz et al., CVPR 2018.

The run checks the split sizes, looks for clip names and identical files shared between splits, and counts test glosses that never appear in training.

## Model

- **Features:** `google/vivit-b-16x2-kinetics400`, frozen. Windows of 32 frames, every 16 frames. Overlapping steps are averaged.
- **Recogniser:** a linear layer, a two-layer bidirectional LSTM (256 units each way) and CTC loss over the training glosses.
- **Training:** AdamW, learning rate 0.001, weight decay 0.0001, dropout 0.3, batch size 32, 40 epochs, cosine schedule, gradients clipped at 1.0 before each step.
- **Decoding:** greedy CTC, with no language model.
- **Seeds:** 0, 1 and 2.

These settings are fixed. They will not be tuned on the test split.

## Four versions

All use the same recogniser, the same frames and the same scaling.

| Name | Frames read | Token reading | Picture detail |
|---|---|---|---|
| `original` | Last 32 frames | Original, 32 × 98 | Average |
| `whole_clip` | Whole clip | Original, 32 × 98 | Average |
| `tokens_fixed` | Whole clip | Fixed, 16 × 196 | Average |
| `repaired` | Whole clip | Fixed, 16 × 196 | 2 × 2 grid |

`original` copies the first two faults only. It is not the thesis model, which had a different decoder.

## Measures

- **Main result:** word error rate of `repaired` on the test split, averaged over three seeds. 0 is perfect. It can go above 1.
- **Main comparison:** `repaired` minus `original` on the same test clips, with a 95% paired bootstrap interval over clips (2,000 resamples).
- **Simple baselines:** predicting nothing, which scores exactly 1.0, and the one fixed training sentence that scores best on the development split.
- For each run, the epoch with the lowest development error is used. The test split is scored once per run, after training.

The glosses are scored as written in the annotation files, without the official cleaning script. The numbers should not be compared directly with published results.

## What I will conclude

- `repaired` is useful only if its whole 95% interval is below the best simple baseline.
- The fixes helped only if the interval for `repaired` minus `original` is entirely below 0.
- All four versions and all seeds are reported, including poor results.

## Checks before the full run

1. The unit tests pass.
2. The recogniser can memorise 32 training clips (error below 0.10). If it can't, the run stops.
3. A timing check on 64 clips gives the expected length of the full run.

## Change log

| Date | Change | Reason |
|---|---|---|
| 2026-12-29 | Correction to the fault table: the skeleton was drawn only in the gloss notebook. The wrong pixel range is in both ViViT notebooks. | Checked each notebook. No result existed yet. |
| 2026-12-29 | The memorising check (check 2) may now use up to 4,000 updates, not 400, and also runs before the feature step. Its limit of 0.10 is unchanged. | The first full run stopped at this check with an error of 0.746. The same 32 training clips, model and seed reached 0.099 after 669 updates, so the check had been too short. Made-up data with clear signs also failed at 400 updates (0.702). The full training makes about 8,900 updates and its settings are unchanged. No development or test clip had been scored. |
