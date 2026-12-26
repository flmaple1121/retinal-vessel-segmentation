# How our models compare with recent FIVES studies

Our **RGB FCN without skips** scored 0.8784 Dice and 0.8860 clDice. Its Dice was close to the supervised U-Net++ baseline in the FPG-Seg study (0.88, rounded to two decimals). TopoThinNet reported 0.9070 Dice, but its evaluation used much smaller masks. The papers below provide context for our results. They do not establish a ranking under a common protocol.

## Our five models on the official test set

These are means recomputed from the [green](per_image.csv) and [RGB](rgb/per_image.csv) test records on main at commit 0f213d4. We averaged each metric over 200 entries representing 199 distinct photographs. We used 479 training and 119 validation entries after excluding two blank masks. Validation determined each checkpoint and threshold. We evaluated inside the retinal field at 2048 × 2048. The CNNs used overlapping 512 × 512 tiles with a stride of 384.

| Model | Dice | Precision | Recall | AP | clDice |
|---|---:|---:|---:|---:|---:|
| MLP, green-derived features | 0.6883 | 0.6764 | 0.7647 | 0.7927 | 0.6294 |
| FCN, green | 0.8689 | 0.8926 | 0.8538 | 0.9311 | 0.8746 |
| U-Net, green | 0.8740 | 0.8759 | 0.8789 | 0.9329 | 0.8775 |
| FCN, RGB | **0.8784** | 0.8777 | **0.8852** | **0.9382** | **0.8860** |
| U-Net, RGB | 0.8766 | **0.8975** | 0.8626 | 0.9347 | 0.8778 |

The clearest comparison comes from our own matched inputs. On green, adding skips raised Dice by 0.51 percentage points. On RGB, the FCN led by 0.18 points and won on 104 of 200 entries. Its larger differences were in recall (+2.26 points) and precision (−1.98 points) relative to RGB U-Net. The FCN recovered more annotated vessel pixels while a larger fraction of its detections were false positives. Each model was trained once. The [paired bootstrap intervals](rgb/paired.csv) capture variation across photographs for these fitted models only.

## Architecture and performance compared with both RGB models

All six studies in this review are from 2026. Links lead to the source tables. A dash means the cited result does not provide a matching value. We use vessel F1 as Dice and sensitivity as recall. Parameter counts are in millions (M), rounded as shown. Our counts come from the [RGB run records](rgb/per_image.csv). The FPG-Seg paper gives no parameter count for either U-Net++ configuration.

Dice, precision, recall and clDice are percentages. The last two columns subtract our RGB FCN or RGB U-Net Dice from the row's Dice, in percentage points. Positive values mean higher reported Dice. Differences use displayed values, so the two-decimal scores in the FPG-Seg paper support only an approximate comparison. UGCP adds uncertainty-guided conservative propagation to each backbone.

| Model | Basic architecture | Split | Parameters (M) | Dice | Precision | Recall | clDice | Δ Dice vs FCN | Δ Dice vs U-Net |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| [**Our RGB FCN**](../vessels/models.py) | Four pooling stages, double convolutions and transposed convolutions, no skips | Official | 6.980 | 87.84 | 87.77 | 88.52 | 88.60 | 0.00 | +0.18 |
| [**Our RGB U-Net**](../vessels/models.py) | Same FCN with four concatenated encoder skips | Official | 7.763 | 87.66 | 89.75 | 86.26 | 87.78 | −0.18 | 0.00 |
| [TopoThinNet](https://www.researchgate.net/publication/403343584_TopoThinNet_A_Thin_Vessel_Aware_Topology_Preserving_CNN-Transformer_for_Retinal_Vessel_Segmentation) | CNN–Transformer with local and global attention and thin-vessel refinement | Official | 20.40 | 90.70 | 92.83 | 89.36 | — | +2.86 | +3.04 |
| [Supervised U-Net++](https://arxiv.org/pdf/2610.22259#page=3) | Nested U-Net skips, trained on human annotations | Official | — | 88.00 | — | — | 91.00 | +0.16 | +0.34 |
| [FPG-Seg](https://arxiv.org/pdf/2610.22259#page=3) | U-Net++ trained on graph-derived pseudo-masks | Official | — | 76.00 | — | — | 78.00 | −11.84 | −11.66 |
| [LightVesselNet](https://arxiv.org/pdf/2606.05354#page=8) | Depthwise separable CNN with multiscale bottleneck and edge bypass | Official | 0.075 | 86.49 | 93.52 | 86.34 | — | −1.35 | −1.17 |
| [LFU-Net](https://pmc.ncbi.nlm.nih.gov/articles/PMC13323734/) | Wavelet U-Net with low-rank adaptation and recursive attention | 600/200 | 16.4 | 85.00 | 92.30 | 81.90 | — | −2.84 | −2.66 |
| [DA-VesselNet](https://www.mdpi.com/2076-3417/16/15/7830) | Pretrained ResNet-50 encoder and attention-gated U-Net decoder | Official | 41.44 | 74.47 | — | 76.47 | — | −13.37 | −13.19 |
| [U-Net](https://arxiv.org/pdf/2605.20543#page=18) | CNN with encoder skips | 5-fold | 1.625 | 87.80 | — | — | 87.77 | −0.04 | +0.14 |
| [U-Net + UGCP](https://arxiv.org/pdf/2605.20543#page=18) | CNN with encoder skips + uncertainty-guided refinement | 5-fold | 1.625 | 88.31 | — | — | 88.33 | +0.47 | +0.65 |
| [FR-UNet](https://arxiv.org/pdf/2605.20543#page=18) | Full-resolution multiscale CNN | 5-fold | 7.375 | 87.76 | — | — | 88.41 | −0.08 | +0.10 |
| [FR-UNet + UGCP](https://arxiv.org/pdf/2605.20543#page=18) | Full-resolution multiscale CNN + uncertainty-guided refinement | 5-fold | 7.375 | 87.93 | — | — | 88.95 | +0.09 | +0.27 |
| [SwinUNETR](https://arxiv.org/pdf/2605.20543#page=18) | Swin Transformer encoder and CNN decoder | 5-fold | 6.302 | 86.68 | — | — | 86.14 | −1.16 | −0.98 |
| [SwinUNETR + UGCP](https://arxiv.org/pdf/2605.20543#page=18) | Swin Transformer encoder and CNN decoder + uncertainty-guided refinement | 5-fold | 6.302 | 87.11 | — | — | 86.54 | −0.73 | −0.55 |

Our RGB FCN uses 783,360 fewer parameters than our RGB U-Net (10.1% fewer) and scored 0.18 percentage points higher on Dice in this run. The [UGCP study, Table 6](https://arxiv.org/pdf/2605.20543#page=28) reports the same 2D parameter counts before and after refinement to three decimal places, although computation increases.

### Evaluation details

- [TopoThinNet, Tables 1–3](https://www.researchgate.net/publication/403343584_TopoThinNet_A_Thin_Vessel_Aware_Topology_Preserving_CNN-Transformer_for_Retinal_Vessel_Segmentation) · SSRN preprint — Official test set, 480/120/200 split, per-image means. Whole RGB photographs and masks resized to 512 × 512.
- [FPG-Seg study, supervised U-Net++ baseline, Table 1](https://arxiv.org/pdf/2610.22259#page=3) · preprint — Recommended split, images resized to 1024 × 1024. Ground-truth supervision with BCE, Dice and clDice losses.
- [FPG-Seg, Table 1](https://arxiv.org/pdf/2610.22259#page=3) · same preprint — Same split and size, trained with automatically generated masks.
- [LightVesselNet, Tables IV and XI](https://arxiv.org/pdf/2606.05354#page=8) · preprint — Official 600/200 partition, resized inputs, approximately 75,000 parameters.
- [LFU-Net, Table 8](https://pmc.ncbi.nlm.nih.gov/articles/PMC13323734/) · journal article — 600 training and 200 independent test images. The network uses 480 × 480 inputs.
- [Adapted DA-VesselNet, Tables 3 and 6](https://www.mdpi.com/2076-3417/16/15/7830) · journal article — 200 FIVES test images, mixed-source training and RFMiD adaptation, 384 × 384 inputs and threshold 0.40.

**Closest split and averaging method.** TopoThinNet reported Dice 2.86 percentage points above RGB FCN and 3.04 above RGB U-Net. Compared with RGB FCN, the larger gap was precision (+5.06 points), followed by recall (+0.84). Its 512 × 512 image covers the entire retina, whereas our 512 × 512 crop covers one sixteenth of the original image area. Resizing changes the width and visibility of thin vessels in the reference mask. A matched comparison would require the same masks, scoring resolution, field of view and averaging procedure.

**Precision and model size.** LightVesselNet reported 5.75 points higher precision and 2.18 points lower recall than RGB FCN. Our RGB FCN had 6.98 million parameters, about 93 times as many. LightVesselNet is a useful reference when model size matters. Parameter counts alone do not measure inference speed.

## Five-fold cross-validation

The [UGCP preprint, Table 2](https://arxiv.org/pdf/2605.20543#page=18) used single-channel 512 × 512 crops from native-resolution images and 50% sliding-window overlap. The authors combined the official partitions and evaluated five folds.

Our RGB FCN's clDice of 0.8860 falls between the reported U-Net and FR-UNet results with UGCP. The two studies evaluated different test samples, so these small numerical differences cannot establish which model better preserves vessel centerlines. In our own [paired comparison](rgb/paired.csv), RGB FCN exceeded RGB U-Net on clDice for 159 of 200 entries, with a mean advantage of 0.82 points.
