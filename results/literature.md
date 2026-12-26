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

## Studies using the FIVES test partition

All six studies in this review are from 2026. Links lead to the source tables. A dash means the cited result does not provide a matching value. We use vessel F1 as Dice and sensitivity as recall. None of the selected tables supplied a verified match for our [per-image average precision](../README.md#average-precision-ap). ROC AUC, precision at one threshold and centerline recall measure different quantities.

| Study and model | Dice | Precision | Recall | clDice | Evaluation details |
|---|---:|---:|---:|---:|---|
| [TopoThinNet, Tables 1 and 3](https://www.researchgate.net/publication/403343584_TopoThinNet_A_Thin_Vessel_Aware_Topology_Preserving_CNN-Transformer_for_Retinal_Vessel_Segmentation) · SSRN preprint | 0.9070 | 0.9283 | 0.8936 | — | Official test set, 480/120/200 split, per-image means. Whole RGB photographs and masks resized to 512 × 512. |
| [FPG-Seg study, supervised U-Net++ baseline, Table 1](https://arxiv.org/pdf/2610.22259#page=3) · preprint | 0.88 | — | — | 0.91 | Recommended split, images resized to 1024 × 1024. Ground-truth supervision with BCE, Dice and clDice losses. |
| [FPG-Seg, Table 1](https://arxiv.org/pdf/2610.22259#page=3) · same preprint | 0.76 | — | — | 0.78 | Same split and size, trained with automatically generated masks. |
| [LightVesselNet, Table IV](https://arxiv.org/pdf/2606.05354#page=8) · preprint | 0.8649 | 0.9352 | 0.8634 | — | Official 600/200 partition, resized inputs, approximately 75,000 parameters. |
| [LFU-Net, Table 8](https://pmc.ncbi.nlm.nih.gov/articles/PMC13323734/) · journal article | 0.850 | 0.923 | 0.819 | — | 600 training and 200 independent test images. The network uses 480 × 480 inputs. |
| [Adapted DA-VesselNet, Table 6](https://www.mdpi.com/2076-3417/16/15/7830) · journal article | 0.7447 | — | 0.7647 | — | 200 FIVES test images, mixed-source training and RFMiD adaptation, 384 × 384 inputs and threshold 0.40. |

**Closest split and averaging method.** TopoThinNet reported Dice 2.86 percentage points above RGB FCN and 3.04 above RGB U-Net. Compared with RGB FCN, the larger gap was precision (+5.06 points), followed by recall (+0.84). Its 512 × 512 image covers the entire retina, whereas our 512 × 512 crop covers one sixteenth of the original image area. Resizing changes the width and visibility of thin vessels in the reference mask. A matched comparison would require the same masks, scoring resolution, field of view and averaging procedure.

**Precision and model size.** LightVesselNet reported 5.75 points higher precision and 2.18 points lower recall than RGB FCN. Our RGB FCN had 6.98 million parameters, about 93 times as many. LightVesselNet is a useful reference when model size matters. Parameter counts alone do not measure inference speed.

## Five-fold cross-validation

The [UGCP preprint, Table 2](https://arxiv.org/pdf/2605.20543#page=18) used single-channel 512 × 512 crops from native-resolution images and 50% sliding-window overlap. The authors combined the official partitions and evaluated five folds. The following comparisons are paired within their study.

| Backbone | Dice before → after UGCP | clDice before → after UGCP |
|---|---:|---:|
| U-Net | 0.8780 → 0.8831 | 0.8777 → 0.8833 |
| FR-UNet | 0.8776 → 0.8793 | 0.8841 → 0.8895 |
| SwinUNETR | 0.8668 → 0.8711 | 0.8614 → 0.8654 |

Our RGB FCN's clDice of 0.8860 falls between the reported U-Net and FR-UNet results with UGCP. The two studies evaluated different test samples, so these small numerical differences cannot establish which model better preserves vessel centerlines. In our own [paired comparison](rgb/paired.csv), RGB FCN exceeded RGB U-Net on clDice for 159 of 200 entries, with a mean advantage of 0.82 points.
