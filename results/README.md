# What changed across the three models?

This report covers the green-channel experiment. See the [RGB comparison](rgb/README.md) for the paired input study.

**The largest gain came from switching from handcrafted features to a convolutional model.** The FCN gained 18.06 Dice points over the MLP. Adding skip connections in U-Net brought a further 0.51 points on average. The main difference between the two CNNs was which errors they made.

[Executed notebook](../notebooks/fives-results.ipynb) · [Per-image scores](per_image.csv) · [Summary](summary.csv) · [Paired comparisons](paired.csv) · [Run configuration](run.json)

## Test performance

Each cell gives the mean ± sample standard deviation over 200 test entries. All 3,000 metric values were defined. The scores use the same retinal field for each method. Each model had its own threshold chosen on 119 validation images.

| Method | Dice | Precision | Recall | AP | clDice |
| --- | ---: | ---: | ---: | ---: | ---: |
| MLP | 0.6883 ± 0.1656 | 0.6764 ± 0.1898 | 0.7647 ± 0.2022 | 0.7927 ± 0.1726 | 0.6294 ± 0.1669 |
| FCN | 0.8689 ± 0.1099 | **0.8926 ± 0.0826** | 0.8538 ± 0.1279 | 0.9311 ± 0.1113 | 0.8746 ± 0.1139 |
| U-Net | **0.8740 ± 0.1112** | 0.8759 ± 0.0826 | **0.8789 ± 0.1325** | **0.9329 ± 0.1127** | **0.8775 ± 0.1158** |

Both CNNs beat the MLP on Dice, AP and clDice on all 200 entries. The MLP's high recall on normal images (0.8937) came with low precision (0.5462). On those images, many pixels it marked as vessels fell outside the annotation.

![Dice distributions and paired differences with 95% bootstrap intervals](comparison.png)

## How much did U-Net change the result?

The table shows paired differences in **percentage points**. For each test entry, subtract the FCN score from the U-Net score, then average the 200 differences.

| Metric | Mean change | 95% bootstrap interval | Entries favoring U-Net |
| --- | ---: | ---: | ---: |
| Dice | +0.51 | +0.36 to +0.67 | 148 |
| Precision | −1.66 | −1.96 to −1.37 | 18 |
| Recall | +2.51 | +2.25 to +2.76 | 183 |
| AP | +0.19 | +0.06 to +0.30 | 156 |
| clDice | +0.29 | +0.14 to +0.45 | 122 |

U-Net is the stronger choice here for overlap and sensitivity. The FCN is worth considering when false vessel detections are more costly. This tradeoff holds at the selected thresholds. The smaller AP difference suggests similar ranking quality across thresholds. A higher clDice indicates better centerline coverage, but the experiment did not measure performance separately by vessel width.

The paired intervals use 10,000 bootstrap samples with seed 42. We resampled 199 distinct photograph files and kept the two annotations of the same photograph (32_A and 48_A) together. The reported means retain both official entries. The intervals reflect sampling variation for this training run. They cannot account for unidentified photographs from the same patient or changes across training seeds.

## Where did performance fall?

The [FIVES quality assessment](https://pmc.ncbi.nlm.nih.gov/articles/PMC9352679/) records illumination or color problems, blur and low contrast. We counted a flag for each zero in the IC, Blur and LC columns. The models did not use these labels for training or threshold selection.

| Quality flags | Entries | MLP Dice | FCN Dice | U-Net Dice |
| --- | ---: | ---: | ---: | ---: |
| None | 133 | 0.7503 | 0.9046 | 0.9097 |
| One | 41 | 0.6512 | 0.8643 | 0.8727 |
| Two | 11 | 0.4952 | 0.8069 | 0.8095 |
| Three | 15 | 0.3820 | 0.6105 | 0.6088 |

U-Net recall fell from 0.9233 on unflagged images to 0.5567 on images with three flags. Precision also fell, from 0.8972 to 0.7229. Missed vessels were a major contributor to the loss of overlap. Both CNNs scored below 0.70 Dice on ten entries each, compared with 81 for the MLP.

| Diagnosis | Entries | MLP Dice | FCN Dice | U-Net Dice | U-Net Dice without flags (n) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Age-related macular degeneration | 50 | 0.7488 | 0.9041 | 0.9075 | 0.9169 (42) |
| Diabetic retinopathy | 50 | 0.7041 | 0.8703 | 0.8769 | 0.8994 (36) |
| Glaucoma | 50 | 0.6412 | 0.8142 | 0.8206 | 0.9245 (22) |
| Normal | 50 | 0.6591 | 0.8872 | 0.8911 | 0.9018 (33) |

**Diagnosis and image quality overlap.** The glaucoma group had the lowest overall Dice for each method and accounted for 14 of the 15 entries with three flags. Among the 22 unflagged glaucoma images, U-Net had its highest subgroup mean. These exploratory groups differ in size and composition. The data do not establish that glaucoma itself causes a loss in performance.

Two difficult examples deserve review. All methods scored below 0.11 Dice on 122_G and 123_G. Both images have three quality flags. They remain in the primary evaluation. As a sensitivity check, excluding only those two entries raises mean Dice to 0.6949, 0.8768 and 0.8821 for MLP, FCN and U-Net respectively. The ordering is unchanged.

[All metrics by diagnosis](diagnosis.csv) · [Quality and unflagged diagnosis groups](quality.csv)

## Training and model selection

| Method | Parameters | Epochs run | Selected epoch | Threshold | Validation Dice | Test Dice |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [MLP](mlp/history.json) | 249 | 12 | 7 | 0.29 | 0.7528 | 0.6883 |
| [FCN](fcn/history.json) | 6,979,105 | 30 | 27 | 0.40 | 0.8903 | 0.8689 |
| [U-Net](unet/history.json) | 7,762,465 | 30 | 29 | 0.49 | 0.8969 | 0.8740 |

The MLP reached its best validation score early and lost 6.44 Dice points between validation and test. Both CNNs peaked near the end of the 30-epoch budget and lost about 2.2 points. The CNNs shared patch schedules, augmentations and losses. U-Net had 11.2% more parameters because its decoder receives concatenated features. The comparison cannot isolate the effect of skip connections from the additional capacity. The MLP also used a different loss and sampling scheme.

![Training losses, validation Dice and validation threshold curves](curves.png)

Compare loss trends within each model because the objectives differ. The precision-recall plot uses mean coordinates at common thresholds. The reported AP uses all distinct probability values separately for each test entry.

![Precision and recall across common thresholds](precision_recall.png)

## Reproduce the analysis

From the repository root, run `python results/analyze.py` to validate all 600 rows, recompute the summary checks, paired intervals and diagnosis groups, and regenerate the comparison plot. To reproduce the quality breakdown as well, install `openpyxl` and supply the original FIVES workbook.

```bash
python results/analyze.py "data/FIVES A Fundus Image Dataset for AI-based Vessel Segmentation/Quality Assessment.xlsx"
```

[Environment](environment.json) · [Verification notes](../VERIFICATION.md) · [Training notebook](../notebooks/fives.ipynb)
