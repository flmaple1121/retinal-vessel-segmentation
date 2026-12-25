# How much did RGB help on FIVES?

**The clearest improvement came from FCN.** With RGB, FCN detected more vessel pixels on 192 of the 200 test entries. Its average precision also rose on 174 entries, so the improvement extended beyond the selected threshold. U-Net made a different tradeoff. Its precision increased on 188 entries, but its recall fell on 174.

[Executed notebook](../../notebooks/fives-rgb-results.ipynb) · [Six-panel gallery](../../README.md#rgb-gallery) · [Green baseline](../README.md) · [RGB scores](per_image.csv) · [Per-image changes](per_image_delta.csv) · [Summary](rgb_vs_green.csv)

## Paired changes on the same test images

Subtract each green score from the RGB score for the same model and test filename. The table gives mean changes in percentage points, 95% paired bootstrap intervals and the number of entries where RGB scored higher. All 2,000 RGB metric values were defined.

| Metric | FCN change | FCN interval | FCN wins | U-Net change | U-Net interval | U-Net wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dice | +0.95 | +0.72 to +1.19 | 154 | +0.26 | +0.005 to +0.546 | 115 |
| Precision | −1.49 | −1.82 to −1.16 | 33 | +2.15 | +1.87 to +2.46 | 188 |
| Recall | +3.14 | +2.84 to +3.46 | 192 | −1.63 | −2.04 to −1.20 | 26 |
| AP | +0.71 | +0.52 to +0.93 | 174 | +0.17 | −0.05 to +0.43 | 78 |
| clDice | +1.14 | +0.92 to +1.37 | 164 | +0.03 | −0.24 to +0.32 | 82 |

![Mean changes and paired bootstrap intervals across five metrics](comparison.png)

FCN's median Dice gain was 0.63 points, compared with 0.14 for U-Net. The **difference in mean gains** was 0.68 points in favor of FCN (95% interval +0.45 to +0.93). This comparison subtracts U-Net's gain from FCN's on each entry before averaging. FCN gained more on 131 entries.

U-Net's Dice interval starts just above zero. Its AP and clDice intervals include zero, and both median changes were negative. A few large gains can raise the mean even when most entries show little improvement or a decline.

### Which RGB model performed better?

Each value is the mean ± sample standard deviation across 200 entries.

| RGB model | Dice | Precision | Recall | AP | clDice |
| --- | ---: | ---: | ---: | ---: | ---: |
| FCN | 0.8784 ± 0.0995 | 0.8777 ± 0.0736 | 0.8852 ± 0.1205 | 0.9382 ± 0.1029 | 0.8860 ± 0.1062 |
| U-Net | 0.8766 ± 0.1020 | 0.8975 ± 0.0736 | 0.8626 ± 0.1216 | 0.9347 ± 0.1027 | 0.8778 ± 0.1061 |

FCN led U-Net on Dice by 0.176 points (95% interval +0.002 to +0.359), with 104 wins and 96 losses. Their error patterns differed more than their Dice scores. FCN gained 2.26 recall points and gave up 1.98 precision points relative to U-Net. The two sets of predictions were scored independently.

[Paired comparisons](paired.csv) use 10,000 bootstrap samples with seed 42. We resampled 199 distinct photographs and kept both annotations of the same photograph (32_A and 48_A) together. The reported means include both official entries. These intervals describe variation across photographs for the fitted models. There was one run per configuration, patient IDs were unavailable and the intervals are unadjusted for multiple comparisons.

## Where did RGB help?

Each FIVES quality flag indicates an illumination or color problem, blur or low contrast. We counted zeros in the workbook's IC, Blur and LC fields. Quality labels were used only for analysis. The changes below are in Dice percentage points.

| Flags | Entries | FCN green | FCN RGB | Change | U-Net green | U-Net RGB | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| None | 133 | 0.9046 | 0.9097 | +0.51 | 0.9097 | 0.9113 | +0.17 |
| One | 41 | 0.8643 | 0.8753 | +1.09 | 0.8727 | 0.8681 | −0.46 |
| Two | 11 | 0.8069 | 0.8209 | +1.40 | 0.8095 | 0.7984 | −1.11 |
| Three | 15 | 0.6105 | 0.6515 | +4.10 | 0.6088 | 0.6493 | +4.05 |

**U-Net's overall gain depended on the 15 entries with three flags.** RGB improved Dice on 12 of these for U-Net and 13 for FCN. Across the other 185, mean Dice changed by −0.05 points for U-Net and +0.69 for FCN. This exploratory check keeps the primary analysis of all 200 entries intact.

Both models gained most on `136_G.png`, a three-flag entry. FCN rose from 0.4268 to 0.5570 and U-Net from 0.4409 to 0.5941. Even with RGB, eight FCN and nine U-Net scores fell below 0.70. Both models remained below 0.17 on `122_G.png` and `123_G.png`.

| Diagnosis | Entries | FCN green | FCN RGB | U-Net green | U-Net RGB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Age-related macular degeneration | 50 | 0.9041 | 0.9057 | 0.9075 | 0.9093 |
| Diabetic retinopathy | 50 | 0.8703 | 0.8799 | 0.8769 | 0.8762 |
| Glaucoma | 50 | 0.8142 | 0.8345 | 0.8206 | 0.8325 |
| Normal | 50 | 0.8872 | 0.8933 | 0.8911 | 0.8885 |

The largest mean gains for both models occurred in the glaucoma group. Fourteen of the 15 entries with three flags were in this group. These data cannot separate diagnosis from image quality.

[All metrics by diagnosis](diagnosis.csv) · [Quality and unflagged diagnosis groups](quality.csv)

## Training and model selection

The two runs used the same filenames, seed, crop and flip schedule, objective, optimizer, 30-epoch limit and validation procedure. RGB used the original three channels, standardized separately using [statistics](rgb_stats.json) from training retinal fields. Expanding the first 3 × 3 convolution from one to three input channels added 576 weights to each model. Changing the layer shape also changes random initialization even with the same seed.

| Model | Input | Parameters | Epochs run | Selected epoch | Threshold | Validation Dice | Test Dice |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [FCN](../fcn/history.json) | Green | 6,979,105 | 30 | 27 | 0.40 | 0.8903 | 0.8689 |
| [FCN](fcn/history.json) | RGB | 6,979,681 | 30 | 29 | 0.48 | 0.8984 | 0.8784 |
| [U-Net](../unet/history.json) | Green | 7,762,465 | 30 | 29 | 0.49 | 0.8969 | 0.8740 |
| [U-Net](unet/history.json) | RGB | 7,763,041 | 30 | 30 | 0.47 | 0.9000 | 0.8766 |

Each checkpoint and threshold maximized mean Dice on 119 validation entries. RGB U-Net led on validation by 0.15 points, while RGB FCN led on test by 0.18 points. This reversal and the small margins warrant caution when ranking architectures.

![RGB training loss, validation Dice and validation threshold curves](curves.png)

Precision and recall depend on each selected threshold. The plot averages image-level coordinates at common thresholds. AP uses all distinct probability values within each image.

![RGB precision and recall at common thresholds](precision_recall.png)

## Reproduce the comparison

Run the first command from the repository root to verify both score tables, the split, configuration, selected epochs, thresholds and summary statistics. It regenerates the per-image changes, paired intervals, diagnosis table and comparison chart. The second command also rebuilds the quality groups with the original workbook and requires `openpyxl`.

```bash
python results/analyze_rgb.py
python results/analyze_rgb.py "data/FIVES A Fundus Image Dataset for AI-based Vessel Segmentation/Quality Assessment.xlsx"
```

[Analysis code](../analyze_rgb.py) · [Configuration](run.json) · [Environment](environment.json) · [FCN log](fcn.log) · [U-Net log](unet.log) · [Verification](../../VERIFICATION.md)
