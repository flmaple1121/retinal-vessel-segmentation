# Retinal vessel segmentation on FIVES

## Inference stride ablation

**Keep 25% overlap as the default.** Across four frozen CNNs, it captured 91.6% of the mean Dice improvement from 0% to 50% overlap. Increasing overlap from 25% to 50% raised mean Dice by 0.111 percentage points while increasing the tile count from 25 to 49. RGB FCN with 50% overlap had the highest mean Dice (0.8798).

| Model | 0% · stride 512 | 25% · stride 384 | 50% · stride 256 |
|---|---:|---:|---:|
| Green FCN | 0.8564 | 0.8689 | 0.8696 |
| Green U-Net | 0.8617 | 0.8740 | 0.8755 |
| RGB FCN | 0.8664 | 0.8784 | **0.8798** |
| RGB U-Net | 0.8649 | 0.8766 | 0.8775 |

[Paired analysis and tile boundary examples](results/stride/README.md) · [All metrics and timings](results/stride/summary.csv) · [Per-image scores](results/stride/per_image.csv)

The 25% rerun reproduced all five archived metrics exactly for every model and test entry. The original experiments below use 25% overlap throughout.

### Reproduce the stride experiment

Import [fives_stride.ipynb](https://raw.githubusercontent.com/flmaple1121/retinal-vessel-segmentation/experiments/stride-ablation/notebooks/fives_stride.ipynb) into Kaggle. Enable **Internet**, select **GPU T4 x2** and **Run All**. The notebook fetches the [four checkpoints](weights/) from a pinned GitHub commit, verifies their SHA-256 hashes and run manifests, and downloads FIVES. Set `ATTACHED` only if you already have the original RAR or extracted FIVES dataset. Set `SMOKE_ONLY = True` for one validation entry.

The experiment changes only the inference stride. Each green and RGB FCN and U-Net retains its original weights, normalization and validation-selected threshold. The two workers average tile probabilities over each 2048 × 2048 field before thresholding. Training crops and checkpoint selection remain unchanged. The pixel MLP is excluded.

| Worker | Stride | Overlap along each axis | 512 × 512 tiles per image |
|---|---:|---:|---:|
| GPU 0 | 512 | 0% | 16 |
| GPU 0 | 384 | 25% reference | 25 |
| GPU 1 | 256 | 50% | 49 |

This assigns 41 and 49 tiles per model per image to the two GPUs. Rerunning the reference also lets us check reproducibility against the archived scores below. Positive paired Dice differences indicate improvement over the rerun at stride 384.

Download **`/kaggle/working/fives-stride/full/report.zip`** after completion. It contains 2,400 per-image measurements, 800 paired Dice comparisons, summary means, environment details and matched prediction masks for one entry per diagnosis. Inference times include probability blending and exclude scoring. The concurrent workload limits timing comparisons.

## Original experiments

Two experiments compare vessel segmentation on the same **200 held-out FIVES entries**. The first compares a pixel classifier using ten handcrafted green-channel features with two convolutional networks trained on the green channel. The second trains the same FCN and U-Net architectures on RGB photographs.

**RGB FCN achieved the highest mean Dice (0.8784)** and recovered the largest fraction of annotated vessel pixels. **RGB U-Net achieved the highest precision (0.8975)**. The Dice gap between them was only 0.18 percentage points.

[Results](#test-results) · [Comparison with six FIVES studies](results/literature.md) · [Visual comparisons](#visual-comparisons) · [Reproduce the experiments](#reproduce-the-experiments) · [Methods](#methods) · [Training losses](#training-losses) · [Verification](VERIFICATION.md)

| Experiment | Training notebook | Completed run | Analysis | Scores |
| --- | --- | --- | --- | --- |
| Green channel · MLP, FCN and U-Net | [Run](notebooks/fives.ipynb) | [Executed notebook](notebooks/fives-results.ipynb) | [Model comparison](results/README.md) | [Per image](results/per_image.csv) · [Summary](results/summary.csv) |
| RGB · FCN and U-Net | [Run](notebooks/fives_rgb.ipynb) | [Executed notebook](notebooks/fives-rgb-results.ipynb) | [RGB versus green](results/rgb/README.md) | [Per image](results/rgb/per_image.csv) · [Summary](results/rgb/summary.csv) |

## Test results

Each score is the mean of 200 image-level measurements. Each model used its own checkpoint and threshold selected on 119 validation entries. Bold values mark the highest mean in each column. See the [metric formulas](#metric-formulas) for how each score is calculated.

| Model | Input | Dice | Precision | Recall | AP | clDice |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| MLP | Green-derived features | 0.6883 | 0.6764 | 0.7647 | 0.7927 | 0.6294 |
| FCN | Green | 0.8689 | 0.8926 | 0.8538 | 0.9311 | 0.8746 |
| FCN | RGB | **0.8784** | 0.8777 | **0.8852** | **0.9382** | **0.8860** |
| U-Net | Green | 0.8740 | 0.8759 | 0.8789 | 0.9329 | 0.8775 |
| U-Net | RGB | 0.8766 | **0.8975** | 0.8626 | 0.9347 | 0.8778 |

### Model choice on the green channel

Both convolutional networks scored higher than the MLP on Dice for every test entry. FCN gained 18.06 Dice points over the MLP. U-Net gained a further 0.51 points over FCN, winning on 148 of 200 entries. Its recall rose by 2.51 points while precision fell by 1.66 points.

![Green-channel Dice distributions and paired U-Net minus FCN differences](results/comparison.png)

### What changed with RGB?

For each model, we subtracted the green score from the RGB score on each test entry. The table shows mean changes in percentage points. The MLP used handcrafted features only in the first experiment.

| Model | Dice | Precision | Recall | AP | clDice | Higher Dice with RGB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FCN | +0.95 | −1.49 | +3.14 | +0.71 | +1.14 | 154 / 200 |
| U-Net | +0.26 | +2.15 | −1.63 | +0.17 | +0.03 | 115 / 200 |

**FCN gained more from RGB.** It recovered more vessel pixels on 192 entries. U-Net made a different tradeoff, improving precision on 188 entries while losing recall on 174. With RGB, FCN scored higher Dice than U-Net on 104 of 200 entries. Each configuration was trained once, so the small lead could change with another seed.

![RGB minus green changes for both models with 95% paired bootstrap intervals](results/rgb/comparison.png)

**RGB gains varied with image quality.** On the 15 entries with all three FIVES quality flags, RGB improved mean Dice by 4.10 points for FCN and 4.05 for U-Net. On the other 185, FCN gained 0.69 points and U-Net lost 0.05. All 200 entries remain in the primary analysis.

The intervals reflect variation across photographs for these fitted models. We resampled 199 distinct photographs 10,000 times, keeping both annotations of one photograph together. See the [paired intervals](results/rgb/paired.csv), [per-image changes](results/rgb/per_image_delta.csv), [mean changes](results/rgb/rgb_vs_green.csv) and [quality breakdown](results/rgb/quality.csv).

<a name="rgb-gallery"></a>

## Visual comparisons

The evaluator selected the first test filename in each diagnosis before scoring. Each row shows the **photograph**, **manual annotation**, **FCN with green and RGB**, then **U-Net with green and RGB**. White pixels mark vessels. Select a figure to enlarge it or expand the green-channel comparison to see the MLP on the same image.

### Age-related macular degeneration · `10_A.png`

[![Photograph and annotation, FCN green and RGB, then U-Net green and RGB for 10_A](results/rgb/examples/10_A.png)](results/rgb/examples/10_A.png)

<details>
<summary>Green-channel predictions from MLP, FCN and U-Net</summary>

[![Age-related macular degeneration. Original, ground truth, MLP (Dice 0.764), FCN (0.874) and U-Net (0.868).](results/examples/10_A.png)](results/examples/10_A.png)

</details>

### Diabetic retinopathy · `100_D.png`

[![Photograph and annotation, FCN green and RGB, then U-Net green and RGB for 100_D](results/rgb/examples/100_D.png)](results/rgb/examples/100_D.png)

<details>
<summary>Green-channel predictions from MLP, FCN and U-Net</summary>

[![Diabetic retinopathy. Original, ground truth, MLP (Dice 0.838), FCN (0.929) and U-Net (0.924).](results/examples/100_D.png)](results/examples/100_D.png)

</details>

### Glaucoma · `101_G.png`

[![Photograph and annotation, FCN green and RGB, then U-Net green and RGB for 101_G](results/rgb/examples/101_G.png)](results/rgb/examples/101_G.png)

<details>
<summary>Green-channel predictions from MLP, FCN and U-Net</summary>

[![Glaucoma. Original, ground truth, MLP (Dice 0.508), FCN (0.838) and U-Net (0.829).](results/examples/101_G.png)](results/examples/101_G.png)

</details>

### Normal retina · `151_N.png`

[![Photograph and annotation, FCN green and RGB, then U-Net green and RGB for 151_N](results/rgb/examples/151_N.png)](results/rgb/examples/151_N.png)

<details>
<summary>Green-channel predictions from MLP, FCN and U-Net</summary>

[![Normal retina. Original, ground truth, MLP (Dice 0.614), FCN (0.897) and U-Net (0.893).](results/examples/151_N.png)](results/examples/151_N.png)

</details>

The photographs and annotations come from [FIVES, Jin et al. (2022)](https://doi.org/10.1038/s41597-022-01564-3). The panels preserve each report's display resolution. The individual Dice scores use the original 2048 × 2048 retinal fields.

## Reproduce the experiments

### Review the saved results

From the repository root, install the [dependencies](requirements.txt) and run either analysis without downloading FIVES or training a model. The green analysis checks the original scores. The RGB analysis checks both runs and regenerates the paired comparison.

```bash
python -m pip install -r requirements.txt
python results/analyze.py
python results/analyze_rgb.py
```

To regenerate the quality breakdowns, install `openpyxl` and pass the path to the original `Quality Assessment.xlsx` as the final argument to each script.

### Train on Kaggle

Import a notebook using its raw link below. Enable Internet for the pinned code checkout and dataset download. Keep the notebook and any outputs containing source photographs private.

| Setting | Green channel | RGB |
| --- | --- | --- |
| Kaggle import | [Raw green notebook](https://raw.githubusercontent.com/flmaple1121/retinal-vessel-segmentation/main/notebooks/fives.ipynb) | [Raw RGB notebook](https://raw.githubusercontent.com/flmaple1121/retinal-vessel-segmentation/main/notebooks/fives_rgb.ipynb) |
| Full training | One GPU, MLP → FCN → U-Net | Two T4 GPUs, FCN on GPU 0 and U-Net on GPU 1 |
| Short check only | `SMOKE = True` (default) | `SMOKE_ONLY = True` |
| Full experiment | `SMOKE = False` | `SMOKE_ONLY = False` (default, includes the short check) |
| Save or restore | `/kaggle/working/fives-runs` | `/kaggle/working/fives-rgb` |

1. **Prepare the data.** Leave `ATTACHED = None` to download the 1.76 GB archive from Figshare, verify its MD5 and extract it. Alternatively, point `ATTACHED` at the original RAR or an extracted FIVES directory.
2. **Choose the run and run all cells.** The short check uses two training images and one validation image. The full runs use the same [split manifest](splits/fives.csv) and [training settings](configs/fives.yaml). The RGB notebook compares its results with the committed green scores, so either experiment can run first.
3. **Save the entire output folder.** The report ZIP contains tables and figures. Keep the model folders for `best.pt` and `latest.pt`. To resume in a fresh session, attach the saved output and set `RESTORE` to the corresponding folder above in the attached copy. Each model resumes independently.

The [green notebook also runs on Colab](https://colab.research.google.com/github/flmaple1121/retinal-vessel-segmentation/blob/main/notebooks/fives.ipynb). Set `USE_DRIVE = True` to persist checkpoints in MyDrive/FIVES/runs. You can restrict `METHODS` to train one model at a time. Green evaluation requires all three completed checkpoints. Allow several GB for MLP samples and checkpoints. The MLP also caches validation features when more than 22 GiB of temporary space is available.

### Local setup

Use Python 3.12 with a compatible PyTorch build. The original archive requires bsdtar or unrar. Windows provided bsdtar as `tar.exe` on the tested system. After installing the dependencies above, run the tests without downloading FIVES. For a local notebook run, download the dataset and open either training notebook.

```bash
python -m unittest discover -s tests -v
python -m pip install jupyterlab pandas
python -m vessels.download
jupyter lab notebooks
```

[Local package versions](requirements-tested.txt) document the CPU environment. The full green and RGB runs used CUDA. See the [green environment](results/environment.json) and [RGB environment](results/rgb/environment.json).

## Data audit

The original archive has 800 image-mask pairs and 794 distinct photograph file hashes. The manifest retains the official 200 test entries. Split the other 600 by diagnosis with seed 42, then swap within diagnosis to prevent exact duplicates crossing partitions. Each diagnosis contributes 120/30/50 entries before exclusions.

| Partition | Manifest | Used | Reason |
| --- | ---: | ---: | --- |
| Training | 480 | 479 | 447_G.png has a blank mask |
| Validation | 120 | 119 | 448_G.png has a blank mask |
| Test | 200 | 200 | Official entries retained |

Five pairs of training-source photographs are byte-identical with different mask files (AMD IDs 118/34, 121/61, 132/39, 53/97 and 55/134). Test IDs 32/48 also share a photograph. Both official annotations count towards the per-image test mean. No exact photograph file crosses the final splits. Patient independence remains unverified because filenames lack patient IDs.

The field is the filled external contour of the largest region where any color channel exceeds 10/255. Identical fields constrain sampling, losses and scoring. This rule excluded 31,092 annotated pixels across training entries, 14,508 across validation and 10,723 across test. The annotation never defines the field.

## Methods

| Model | Input | Learning objective |
| --- | --- | --- |
| MLP | Ten features per pixel, 10 → 16 → 4 → 1, tanh hidden layers | Binary cross-entropy |
| FCN | Green or RGB patches, encoder and decoder without skips | Binary cross-entropy + soft Dice loss |
| U-Net | Same stages with concatenated encoder features | Same as FCN |

Both experiments predict a vessel probability at every pixel without morphological cleanup. Each CNN input channel is standardized using only pixels inside training retinal fields. RGB adds 576 weights to the first convolution of each network. The CNNs share the same crop schedule, augmentation, optimizer and model selection procedure.

The MLP uses inverted green, four Morlet magnitudes, two line responses, Hessian vesselness, a Gaussian matched filter and a sum of directional top-hat responses. Top-hat is an input feature. We sample 5% of in-field training pixels without replacement and standardize from training statistics. The pipeline uses nearest-field padding, generated line masks, floating-point responses and Adam.

**Filter pilot.** We compared the original spatial sizes with a 3.4× scale on central 512-pixel training crops from 101_A, 152_D, 302_G and 451_N. Their equivalent field diameters were about 2012 pixels, compared with an approximate 600-pixel reference. The larger Gaussian matched filter improved single-feature AP on all four crops, while individual Morlet scales varied. This small check informed the full-run scale. It does not establish an optimal setting or a trained-model advantage.

Both CNNs use four pooling stages, 32 to 512 channels, group normalization, ReLU and transposed convolutions. Each epoch uses four seeded 512 × 512 crops per training image with matching flips. At inference, 25 overlapping tiles with stride 384 reconstruct each image by averaging probabilities. Skip connections change decoder parameter counts. Differences between the MLP and CNNs reflect the entire pipeline.

### Training losses

The [training code](vessels/train.py) minimizes a loss for each mini-batch. Let $B$ contain the valid pixels in that batch. For the MLP, these are sampled pixels inside the retinal field. For FCN and U-Net, they are all in-field pixels across the batch of training patches. Pixels outside the field contribute to neither loss.

For pixel $i$, the label $y_i$ is 1 for vessel and 0 for background. The model outputs a logit $z_i$, which corresponds to the vessel probability $p_i = \sigma(z_i)$.

#### MLP · Binary cross-entropy

$$
\mathcal{L}_{\mathrm{MLP}} = \mathcal{L}_{\mathrm{BCE}}
= -\frac{1}{|B|}\sum_{i \in B}
\left[y_i \cdot \log(p_i) + (1-y_i) \cdot \log(1-p_i)\right]
$$

Binary cross-entropy (BCE) penalizes each pixel according to the probability assigned to its correct class. A vessel pixel contributes $-\log(p_i)$ and a background pixel contributes $-\log(1-p_i)$. A confident mistake costs more than an uncertain prediction. The implementation computes BCE directly from logits for numerical stability.

#### FCN and U-Net · Binary cross-entropy plus soft Dice loss

Both networks use the same objective for green and RGB inputs. They add the two terms with equal weight.

$$
\mathcal{L}_{\mathrm{FCN}} = \mathcal{L}_{\mathrm{U\text{-}Net}}
= \mathcal{L}_{\mathrm{BCE}} + \mathcal{L}_{\mathrm{softDice}}
$$

$$
\mathcal{L}_{\mathrm{softDice}}
= 1 - \frac{2 \sum_{i \in B} p_i \cdot y_i + 1}
{\sum_{i \in B}(p_i+y_i) + 1}
$$

The product $p_i \cdot y_i$ counts predicted probability on annotated vessels toward the overlap. Predicted probability on background increases only the denominator. This gives the networks a direct incentive to recover the vessel structure even when background pixels dominate the batch. The implementation adds 1 to both numerator and denominator to keep the fraction defined even when both sums are zero.

#### Soft Dice loss and evaluation Dice

| Property | Soft Dice loss during training | Dice score during evaluation |
| --- | --- | --- |
| Input | Continuous probabilities, so gradients can guide learning | Binary predictions at the validation-selected threshold |
| Aggregation | One ratio across all valid pixels in a mini-batch | One score per full image, then the mean across images |
| Smoothing | Adds 1 to the numerator and denominator | No smoothing |
| Direction | Lower is better, with 0 for perfect overlap | Higher is better, with 1 for perfect nonempty overlap |

For example, consider one vessel pixel and one background pixel with predicted probabilities of 0.6 and 0.4 respectively. At a threshold of 0.5, both classifications are correct, so **evaluation Dice is 1**. The **soft Dice loss is about 0.267** because the probabilities still leave room for improvement. This is why subtracting the training loss from 1 does not recover the reported [Dice score](#metric-formulas).

## Evaluation

Select the epoch and threshold for each method by maximizing mean validation Dice over thresholds 0.01 to 0.99 in steps of 0.01. Ties prefer the threshold nearest 0.5, then the smaller threshold. Keep the earliest equally good epoch. Stop after five checks without improvement or 30 epochs. Freeze each checkpoint and threshold before test scoring.

### Metric formulas

| Metric | Interpretation |
| --- | --- |
| Dice (F1) | Twice the overlap divided by the combined predicted and annotated vessel areas. It balances precision and recall. |
| Precision | Fraction of predicted vessel pixels that are correct. Low precision indicates many false detections among the predictions. |
| Recall (sensitivity) | Fraction of annotated vessel pixels detected. Low recall indicates many missed vessels or vessel segments. |
| Average precision (AP) | Precision weighted by the increase in recall at each threshold. High AP means vessel pixels generally rank ahead of background pixels. |
| Centerline Dice (clDice) | Harmonic mean of predicted and annotated centerline coverage. It measures how well each mask covers the other mask's vessel centerlines. |

#### Pixel confusion matrix

The [scoring code](vessels/metrics.py) evaluates each image inside its retinal field. Let $G$ be the set of annotated vessel pixels and $P$ the set of pixels whose predicted vessel probability is **at least** the selected threshold. Both sets exclude pixels outside the field. The notation $|A|$ counts the pixels in a set.

| Prediction | Annotated vessel | Annotated background |
| --- | --- | --- |
| Vessel | **TP** (true positive) · correctly detected vessel pixel | **FP** (false positive) · background labeled as vessel |
| Background | **FN** (false negative) · missed vessel pixel | **TN** (true negative) · correctly identified background pixel |

Correctly classified background pixels (TN) contribute to the total pixel count. They do not enter the five scores directly. Adding more correctly classified background alone would leave vessel overlap unchanged.

#### Dice, precision and recall

Precision divides true positives by all predicted vessel pixels. Recall divides them by all annotated vessel pixels.

$$
\mathrm{Precision} = \frac{\mathrm{TP}}{\mathrm{TP}+\mathrm{FP}}
\qquad
\mathrm{Recall} = \frac{\mathrm{TP}}{\mathrm{TP}+\mathrm{FN}}
$$

**Binary Dice equals the vessel-class F1 score.** The overlap counts true positives. The sum of both mask sizes counts each true positive twice and each false positive or false negative once.

$$
\mathrm{Dice} = \frac{2 |P \cap G|}{|P|+|G|}
= \frac{2 \mathrm{TP}}{2 \mathrm{TP}+\mathrm{FP}+\mathrm{FN}}
= F_1
$$

Equivalently, where the harmonic mean is defined,

$$
F_1 = \frac{2 \mathrm{Precision} \cdot \mathrm{Recall}}{\mathrm{Precision}+\mathrm{Recall}}
$$

This identity holds for binary masks in any dimension, including these 2D images. It applies to the thresholded evaluation masks. The soft Dice loss used during training operates on probabilities. For a nonempty annotation, an empty prediction gives zero Dice and recall, while precision is undefined.

#### Average precision (AP)

AP measures how well the model ranks vessel pixels across thresholds. Sort the $K$ distinct predicted probabilities from highest to lowest, adding all pixels with the same probability together. Let $p_k$ and $r_k$ be precision and recall after adding group $k$, with $r_0=0$.

$$
p_k = \frac{\mathrm{TP}_k}{\mathrm{TP}_k+\mathrm{FP}_k}
\qquad
r_k = \frac{\mathrm{TP}_k}{\mathrm{TP}_k+\mathrm{FN}_k}
$$

$$
\mathrm{AP} = \sum_{k=1}^{K} (r_k-r_{k-1}) \cdot p_k
$$

Each increase in recall is weighted by the precision at that step. AP uses every distinct score in the image. The plotted precision–recall curve averages coordinates across images on a common threshold grid. AP is undefined if the annotation contains no vessel pixels.

#### Centerline Dice (clDice)

Let $S(A)$ be the one-pixel-wide skeleton of mask $A$. Centerline precision $T_p$ measures how much of the predicted skeleton lies inside the annotation. Centerline sensitivity $T_s$ measures how much of the annotated skeleton lies inside the prediction. The ordinary confusion matrix alone cannot recover these fractions because it does not record where the errors occur.

$$
T_p = \frac{|S(P) \cap G|}{\max(1,|S(P)|)}
\qquad
T_s = \frac{|S(G) \cap P|}{\max(1,|S(G)|)}
$$

**clDice** combines these two coverage fractions using their harmonic mean.

$$
\mathrm{clDice} = \frac{2 T_p \cdot T_s}{T_p+T_s}
$$

When both coverage fractions are zero, clDice is zero unless both masks are empty. In that case, both Dice and clDice are undefined. Only clDice uses skeletonization.

#### Averaging across images

For each metric, the [report](vessels/report.py) gives equal weight to each image with a defined score $m_i$. It reports the mean, sample standard deviation and number of undefined scores.

$$
\bar{m} = \frac{1}{n}\sum_{i=1}^{n} m_i
\qquad
s = \sqrt{\frac{1}{n-1}\sum_{i=1}^{n}(m_i-\bar{m})^2}
$$

All five metrics were defined on all $n=200$ test entries for every model. The reported mean Dice is the average of the per-image F1 scores. Taking the harmonic mean of the reported mean precision and mean recall generally gives a different value. The RGB comparison reports the mean of the per-image differences in percentage points.

$$
\Delta m = \frac{100}{n}\sum_{i=1}^{n}\left(m_{i,\mathrm{RGB}}-m_{i,\mathrm{green}}\right)
$$

## Sources and attribution

- Jin et al., [FIVES dataset paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC9352679/) and [original Figshare release](https://doi.org/10.6084/m9.figshare.19688169.v1). The gallery shows four FIVES entries in downsampled comparisons. The dataset archive and standalone photographs and masks are excluded from Git.
- The feature extractor draws on the Morlet wavelet features of João V. B. Soares and collaborators and Frangi vesselness. The Python filters are independently implemented with OpenCV, SciPy and NumPy.
- [U-Net](https://arxiv.org/abs/1505.04597) and [clDice](https://arxiv.org/abs/2003.07311) describe the architectural and topological ideas used here.
