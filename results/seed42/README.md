# Fine skips and retinal vessel recovery

**Adding fine skips did not consistently recover more thin vessels.** On native FIVES images, fine skips reduced mean thin-vessel centerline recall by 1.64 percentage points at the validation-Dice thresholds. At a shared validation precision target, the overall change was close to zero. Whether coarse skips were present mattered more than the overall average suggests.

[Skip analysis](../../notebooks/skip-ablation-results.ipynb) · [Resolution control](../../notebooks/resolution-sensitivity.ipynb) · [External evaluation](../../notebooks/external-generalization.ipynb) · [Per-image scores](per_image.csv) · [Paired comparisons](contrasts.csv)

## How to read the four architectures

Follow the gray arrows from E1 down to the bottleneck and back up to D1. Each encoder stage halves the grid through pooling. The decoder upsamples back to the original tile size. A **skip connection** sends features from just before pooling directly to the decoder at the same resolution.

![FCN has no skips, fine only uses S1 and S2, coarse only uses S3 and S4, and U-Net uses all four](architectures.png)

For example, **S2** takes 64 channels from E2 at 256 × 256 pixels. The decoder upsamples to that grid and concatenates its 64 channels with the 64 from E2. D2 processes the resulting 128 channels and outputs 64. Without S2, D2 receives only the 64 upsampled channels.

The **fine skips** carry higher-resolution features that may help locate narrow vessels. The **coarse skips** carry features computed over larger regions of the image. Comparing fine only with FCN and U-Net with coarse only tests whether the benefit of fine detail depends on that broader context.

[Model implementation](../../vessels/models.py) · [Figure source](diagram.py) · Regenerate with `python -m results.seed42.diagram` from the repository root.

## Paired results

![Paired effects of fine skips on FIVES and image scale on DRIVE and HRF](paired.png)

Points show paired changes in percentage points (pp). Bars show 95% bootstrap intervals over photographs. “Dice” uses each model’s threshold that maximized validation Dice. “Matched” uses thresholds selected for a common validation precision.

## The contribution of fine skips depends on the other skips

For every FIVES test image, compare the fine-only model with FCN, then compare U-Net with the coarse-only model. The first pair adds fine skips to a decoder without coarse skips. The second adds them to a decoder that already receives coarse features. The primary estimate weights both pairs and both inputs equally.

| Change in thin centerline recall | Validation Dice threshold | Matched validation precision |
|---|---:|---:|
| Fine only − FCN | −3.19 [−3.56, −2.80] | −1.75 [−2.12, −1.35] |
| U-Net − coarse only | −0.08 [−0.42, +0.28] | +1.65 [+1.28, +2.04] |
| **Mean fine-skip effect** | **−1.64 [−1.93, −1.32]** | **−0.05 [−0.37, +0.29]** |

The near-zero matched average combines opposite effects. Fine skips helped alongside coarse skips at this operating point and hurt when added alone. The target was 90.73% mean validation precision. Each model reached it within 0.10 pp on validation, but test precision still varied from 87.80% to 89.22%. Threshold choice changes the conclusion. Matching validation precision cannot fully remove test precision differences.

At the primary thresholds the average coarse-skip contribution was +0.60 pp for Dice and +0.19 pp for clDice. These are exploratory findings. Skip concatenation also changes the decoder parameter count.

## Native FIVES results

Each value is the mean across 200 held-out entries at the primary threshold. Thin recall counts the fraction of the thinnest annotated centerline pixels covered by the prediction.

| Input | Model | Dice | Precision | Recall | clDice | Thin recall |
|---|---|---:|---:|---:|---:|---:|
| Green | FCN | 0.8722 | 0.8761 | 0.8758 | 0.8816 | 0.7053 |
| Green | Fine only | 0.8682 | 0.8796 | 0.8623 | 0.8711 | 0.6651 |
| Green | Coarse only | 0.8744 | 0.8924 | 0.8644 | 0.8769 | 0.6866 |
| Green | U-Net | 0.8769 | 0.8935 | 0.8665 | 0.8792 | 0.6818 |
| RGB | FCN | 0.8748 | 0.8913 | 0.8673 | 0.8828 | 0.6956 |
| RGB | Fine only | 0.8732 | 0.8901 | 0.8644 | 0.8779 | 0.6720 |
| RGB | Coarse only | 0.8802 | 0.8897 | 0.8783 | **0.8834** | 0.7123 |
| RGB | U-Net | **0.8809** | **0.9017** | 0.8674 | 0.8816 | **0.7155** |

RGB U-Net led RGB coarse-only by just **0.07 Dice points** (95% interval −0.11 to +0.23 pp). The two models are close enough that this run gives little reason to favor one for Dice alone.

The [earlier comparison](../rgb/README.md) found a U-Net pixel-recall advantage with green and a disadvantage with RGB. Here U-Net minus FCN was −0.93 pp with green and +0.01 pp with RGB. That earlier pattern did not recur. For the narrower outcome of thin centerline recall, U-Net minus FCN was −2.35 pp with green and +1.99 pp with RGB. This comparison changes both skip groups at once.

## Resolution loss and transfer

### Three inference strategies on DRIVE and HRF

| Strategy | How we produce a vessel probability at each original pixel |
|---|---|
| **Native** | Run the model on overlapping 512 × 512 tiles of the original photograph. Average predictions where tiles overlap. |
| **Normalized** | Resize the photograph to match the typical retinal field diameter in FIVES. Run the same tiled prediction, then resize the probability map back to the original grid using bilinear interpolation. |
| **Fusion** | Give the two maps equal weight at each pixel. For example, native 0.8 and normalized 0.4 give a fused probability of 0.6. |

We approximate the visible retinal field by a circle of the same area. For a field mask containing *A* pixels, its diameter is *D* = 2√(*A*/π). We multiply both image dimensions by **2,012.76 / D**, using the median diameter from 479 FIVES training photographs. This enlarges DRIVE and shrinks HRF. Matching apparent diameter cannot recover missing detail or correct for camera geometry.

Each strategy uses the same checkpoint. We apply the model’s frozen FIVES threshold **after** producing the final probability map and score against the original annotations inside the field of view.

### Scale results and the FIVES control

The separate **FIVES control** downsamples each image to 1024 × 1024 or 512 × 512 and restores the original size **before** prediction. This tests how much losing detail matters while keeping the apparent retinal scale fixed. All values below average the same eight models within each dataset.

| Dataset | Strategy | Dice | Precision | Pixel recall | Thin recall |
|---|---|---:|---:|---:|---:|
| FIVES | Native | 0.8751 | 0.8893 | 0.8683 | 0.6918 |
| FIVES | 1024 then restored | 0.8745 | 0.8828 | 0.8729 | 0.6982 |
| FIVES | 512 then restored | 0.8677 | 0.8623 | 0.8791 | 0.6983 |
| DRIVE | Native | 0.5909 | 0.6802 | 0.5308 | 0.0544 |
| DRIVE | Normalized | **0.7849** | 0.8419 | 0.7391 | 0.4979 |
| DRIVE | Fusion | 0.7540 | 0.7800 | 0.7356 | 0.3842 |
| HRF | Native | **0.7789** | 0.6977 | 0.8912 | 0.7729 |
| HRF | Normalized | 0.7493 | 0.6697 | 0.8598 | 0.6569 |
| HRF | Fusion | 0.7709 | 0.6885 | 0.8850 | 0.7370 |

- **FIVES.** The 512 condition lowered Dice by 0.74 pp. Precision fell 2.70 pp while pixel recall rose 1.08 pp. The slight rise in thin recall therefore comes with more false positives.
- **DRIVE.** Matching the apparent field diameter to FIVES improved Dice by 19.40 pp [17.94, 20.87]. Mean Dice across models improved on all 20 labeled images.
- **HRF.** Normalization reduced Dice by 2.96 pp [−3.22, −2.70]. Mean Dice fell on all 45 images. Fusion was intermediate on both datasets.

This pattern is consistent with the models benefiting from enlargement on DRIVE and losing useful detail when HRF is reduced. Camera geometry and annotations also differ. The frozen FIVES width cutoffs classify different proportions of each dataset as thin, so compare strategies within each dataset. The external results describe preselected strategies. Choosing the winner on each dataset would require new data to validate that selection.

## How much can one seed establish?

One seed is sufficient for a descriptive mini project comparing these eight checkpoints. It cannot measure run-to-run variability or establish a reproducible architecture ranking. The most useful conclusion is that skip effects depend on the comparison and threshold, while scale adaptation behaves differently on the two external datasets. A claim that one architecture consistently wins would warrant repeating the paired design with seeds 43 and 44.

The 10,000 paired bootstrap draws resample photographs after averaging paired differences within each image. FIVES entries 32 and 48 share one photograph and are resampled together. The 200 entries represent 199 distinct photographs. Patient identifiers are unavailable. These intervals describe image sampling conditional on the trained models. Secondary comparisons are descriptive and have no multiplicity correction.

## Run and verification

[Modal run](https://modal.com/apps/flmaple1121/main/ap-3V7BE35dGMygefY6xVholQ) used seed 42, Adam at 0.001, batch size 2 and a maximum of 30 epochs. Green FCN and green fine-only resumed at epoch 5, and RGB FCN resumed at epoch 4. These three began before the pipeline optimization. Five runs started fresh. The models shared the pinned split, loss and sampling rules. Execution differed from the archived baseline and numerical trajectories can differ.

The 479 usable FIVES training images supplied [width thresholds](reference.json). The 119 validation images determined checkpoints and operating points. Neither external dataset supplied training or calibration labels. DRIVE uses its 20 publicly labeled training cases solely for evaluation. HRF uses the 45 segmentation cases. See [the protocol](../../MODAL.md) for dataset links and inference details.

All eight training records, eight evaluation records, eight score files, eight example archives and the reference file matched Modal byte for byte. The published [run table](runs.csv) combines run metadata. Its training durations cover the latest invocation only. The [summary](summary.csv), [primary intervals](primary.csv), [coverage](coverage.csv) and [per-image effects](effects.csv) cover 6,360 prediction maps scored at two thresholds, yielding 12,720 rows. Only derived crops, metrics and validation curves are included.

Run `python results/seed42/analyze.py` from the repository root with the [analysis dependencies](../../requirements-modal.txt) installed. It checks score completeness, frozen thresholds, paired image coverage and summary agreement, then recreates the contrasts and plot. The notebooks use the published snapshot when no local run is available.
