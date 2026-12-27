# How much overlap does FIVES inference need?

**25% overlap offers the best balance in this run.** Relative to disjoint tiles, it improved Dice on 792 of 800 paired model–image comparisons. Moving to 50% gave a further improvement on 597 of 800, but the average gain was about one eleventh as large. RGB FCN at 50% achieved the highest mean Dice (0.8798). Choose that setting if maximizing mean Dice takes priority over inference time.

[Run notebook](../../notebooks/fives_stride.ipynb) · [Per-image scores](per_image.csv) · [Summary](summary.csv) · [Paired Dice](paired_dice.csv) · [All paired intervals](paired.csv) · [Environment](environment.json)

## The first nine extra tiles delivered most of the gain

Each row averages the four model means equally. Every model used the same 200 test entries. Times are seconds per image for one model, averaged over models.

| Overlap | Stride | Tiles | Dice | Precision | Recall | AP | clDice | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0% | 512 | 16 | 0.86235 | 0.87504 | 0.85669 | 0.92526 | 0.86624 | 0.582 |
| 25% | 384 | 25 | 0.87449 | 0.88591 | **0.87013** | 0.93423 | 0.87896 | 0.890 |
| 50% | 256 | 49 | **0.87560** | **0.89034** | 0.86868 | **0.93524** | **0.88043** | 1.752 |

Going from 0% to 25% improved both precision and recall in all four models. The 1.213 percentage point mean Dice gain accounted for 91.6% of the total gain from 0% to 50%. The next 24 tiles added 0.111 points. At 50%, each model made fewer false detections relative to its predicted vessel area, but missed a slightly larger proportion of annotated vessels. Mean precision rose 0.443 points and recall fell 0.145 points relative to 25%.

The 50% setting required 96% more tiles and took about 1.97 times as long as 25%. Timings include tile inference and probability averaging, exclude scoring and include startup effects. Two T4 workers ran concurrently with different schedules. Tile counts are exact, while the timings describe this run.

## Paired Dice differences

Subtract the 25% score for the same model and test filename. Changes and 95% intervals are in percentage points. Wins count entries where the alternative scored higher.

| Model | 0% minus 25% [95% interval] | Wins | 50% minus 25% [95% interval] | Wins |
|---|---:|---:|---:|---:|
| Green FCN | −1.250 [−1.408, −1.112] | 4/200 | +0.069 [−0.009, +0.138] | 144/200 |
| Green U-Net | −1.233 [−1.346, −1.129] | 0/200 | +0.147 [+0.091, +0.203] | 156/200 |
| RGB FCN | −1.202 [−1.317, −1.097] | 1/200 | +0.145 [+0.067, +0.216] | 158/200 |
| RGB U-Net | −1.168 [−1.300, −1.050] | 3/200 | +0.084 [+0.026, +0.141] | 139/200 |

![Paired mean Dice changes with 95% intervals on separate horizontal scales](dice.png)

The panels use different horizontal scales. Green FCN is the only model whose interval for 50% includes zero. Its median gain was 0.114 points, larger than its mean gain of 0.069 points. Bigger losses on some entries offset many small wins.

The paired bootstrap resamples 199 photographs 10,000 times with seed 42, keeping the two annotations of the same photograph (32_A and 48_A) together. The 800 comparisons share images across models. Intervals are per comparison, without a multiple-comparison adjustment. They describe image sampling uncertainty for one set of trained weights. The original validation thresholds and checkpoints were selected at 25% overlap. This experiment measures changing stride at deployment with those choices frozen. It cannot establish the best stride after retuning or retraining.

## Where did overlap reduce mistakes?

A tile boundary limits the context available to a convolutional network. Overlap lets a second tile supply a prediction from farther inside the patch. To explore this explanation, we counted errors within 16 pixels on each side of the original disjoint grid lines at 512, 1024 and 1536. The same bands and retinal fields apply to every stride. Intersections count once.

| Region | 0% error | 25% error | 50% error |
|---|---:|---:|---:|
| Near disjoint tile boundaries | 3.28% | 2.08% | 2.09% |
| Remaining field | 2.11% | 1.97% | 1.88% |

Error is the pooled fraction of in-field pixels classified incorrectly. The bands covered 10.7% of the field but accounted for 51.0% of the net reduction in errors from 0% to 25%. Increasing overlap to 50% produced little additional change in those bands. This exploratory check covers only the four saved examples across four models. The band width was chosen for inspection and the pattern may differ on the full test set.

The central crop crosses the disjoint grid at its center. White marks correctly detected vessels, orange marks false positives and blue marks missed vessels. Each row uses the same model and field across all three strides.

![Matched central crops for 100_D](100_D.png)

[10_A](10_A.png) · [101_G](101_G.png) · [151_N](151_N.png) · [All 48 prediction masks](predictions/) · [Regional counts](seams.csv)

## Verification and reproduction

The Kaggle export contained 2,400 complete rows. All four checkpoint hashes matched the published weights. The 25% rerun reproduced all 4,000 archived per-image metric values exactly. Every saved mask reproduced its reported Dice within numerical precision.

From the repository root with the project dependencies and pandas installed, run `python results/analyze_stride.py` to validate the scores and regenerate the intervals and plot. Add `--spatial` with the original FIVES dataset under `data/` to verify the prediction masks and rebuild the crops and regional counts.
