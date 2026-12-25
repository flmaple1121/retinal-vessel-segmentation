# Retinal vessel segmentation on FIVES

## RGB versus green on 200 held-out FIVES entries

**FCN benefited more from RGB.** Its mean Dice rose by 0.95 percentage points and improved on 154 of 200 test entries. U-Net gained 0.26 points and improved on 115 entries. With RGB, FCN had the highest mean Dice, recall, average precision (AP) and clDice. U-Net had the highest precision.

[Executed RGB notebook](notebooks/fives-rgb-results.ipynb) · [Paired analysis](results/rgb/README.md) · [RGB gallery](#rgb-gallery) · [Run on Kaggle](#rgb-experiment-on-kaggle) · [Verification](VERIFICATION.md)

| Model | Input | Dice | Precision | Recall | AP | clDice |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| FCN | Green | 0.8689 | 0.8926 | 0.8538 | 0.9311 | 0.8746 |
| FCN | RGB | **0.8784** | 0.8777 | **0.8852** | **0.9382** | **0.8860** |
| U-Net | Green | 0.8740 | 0.8759 | 0.8789 | 0.9329 | 0.8775 |
| U-Net | RGB | 0.8766 | **0.8975** | 0.8626 | 0.9347 | 0.8778 |

The ranking changed with the input. Green U-Net led green FCN by 0.51 Dice points. RGB FCN led RGB U-Net by just 0.18 points, winning on 104 of 200 entries. Each model used its own validation-selected threshold. These are single training runs, so a small lead could change with another seed.

![Paired RGB minus green changes in all five metrics for FCN and U-Net](results/rgb/comparison.png)

**Image quality helps explain the difference.** On the 15 entries with all three FIVES quality flags, both models gained about four Dice points with RGB. On the other 185, FCN gained 0.69 points and U-Net lost 0.05. The full comparison retains every test entry.

[RGB scores](results/rgb/per_image.csv) · [Green scores](results/per_image.csv) · [Per-image changes](results/rgb/per_image_delta.csv) · [Mean changes](results/rgb/rgb_vs_green.csv) · [Paired intervals](results/rgb/paired.csv)

## RGB gallery

The same four test entries appear in the [original gallery](#visual-comparisons). The evaluator selected the first filename in each diagnosis before scoring. Each pair of predictions shows green first and RGB second. Click a row to inspect the full figure.

### Age-related macular degeneration · `10_A.png`

[![Photograph and annotation, FCN green and RGB, then U-Net green and RGB for 10_A](results/rgb/examples/10_A.png)](results/rgb/examples/10_A.png)

### Diabetic retinopathy · `100_D.png`

[![Photograph and annotation, FCN green and RGB, then U-Net green and RGB for 100_D](results/rgb/examples/100_D.png)](results/rgb/examples/100_D.png)

### Glaucoma · `101_G.png`

[![Photograph and annotation, FCN green and RGB, then U-Net green and RGB for 101_G](results/rgb/examples/101_G.png)](results/rgb/examples/101_G.png)

### Normal retina · `151_N.png`

[![Photograph and annotation, FCN green and RGB, then U-Net green and RGB for 151_N](results/rgb/examples/151_N.png)](results/rgb/examples/151_N.png)

Photographs and annotations come from [FIVES, Jin et al. (2022)](https://doi.org/10.1038/s41597-022-01564-3). The panels preserve the resolution of each exported report. All scores use the original 2048 × 2048 fields.

## RGB experiment on Kaggle

Import [fives_rgb.ipynb](notebooks/fives_rgb.ipynb), enable Internet, select **GPU T4 x2** and choose **Run All**. The notebook downloads FIVES or accepts an attached archive or directory. It checks both models on validation data before full training. Set `SMOKE_ONLY = True` to stop after the short check and its validation report.

FCN trains on GPU 0 and U-Net on GPU 1. Both use three RGB channels standardized from training fields, with the original split, crops, optimization and validation protocol. The full report includes `rgb_vs_green.csv` with the change in each metric relative to the archived results below.

Save `/kaggle/working/fives-rgb` to keep checkpoints and logs. To resume, attach that output to a new session and set `RESTORE` to the attached `fives-rgb` folder. Each model resumes independently. The report ZIP excludes weights. Keep outputs containing dataset images private.

## Archived green-channel experiment

[Open in Colab](https://colab.research.google.com/github/flmaple1121/retinal-vessel-segmentation/blob/main/notebooks/fives.ipynb) · [Visual comparisons](#visual-comparisons) · [Notebook](notebooks/fives.ipynb) · [Configuration](configs/fives.yaml) · [Split manifest](splits/fives.csv)

How well does a ten-feature pixel classifier compare with two convolutional models, and what changes when the decoder receives skip connections? Each pipeline predicts a vessel probability for every retinal pixel at 2048 × 2048. There is no morphological cleanup of predictions.

### Green-channel results on 200 held-out test entries

**Among the green-channel models, U-Net achieved the highest mean Dice (0.8740)** and recovered more vessel pixels than the FCN. The FCN had the highest precision (0.8926). Both convolutional models scored higher than the MLP on Dice for every test entry.

| Method | Dice | Precision | Recall | AP | clDice |
| --- | ---: | ---: | ---: | ---: | ---: |
| Features + MLP | 0.6883 | 0.6764 | 0.7647 | 0.7927 | 0.6294 |
| FCN | 0.8689 | **0.8926** | 0.8538 | 0.9311 | 0.8746 |
| U-Net | **0.8740** | 0.8759 | **0.8789** | **0.9329** | **0.8775** |

U-Net improved Dice on **148 of 200** entries relative to the FCN. Its 2.51 percentage point gain in recall came with a 1.66 point drop in precision. The mean Dice gain was 0.51 points. Image quality mattered more in this sample. U-Net averaged 0.9097 Dice on images with no quality flags and 0.6088 on those with all three flags.

![Distribution of Dice scores and paired differences between U-Net and FCN](results/comparison.png)

[Full analysis and uncertainty](results/README.md) · [Executed notebook](notebooks/fives-results.ipynb) · [Per-image scores](results/per_image.csv) · [Verification](VERIFICATION.md)

## Visual comparisons

In the green-channel experiment, each row shows the **original photograph**, **ground truth**, and predictions from the **MLP**, **FCN** and **U-Net**. White pixels mark vessels. The Dice scores apply to the individual image. Select any row to inspect fine branches at full figure size.

The evaluation script selected the first test filename in each category before scoring. The FCN narrowly leads on these four examples, while U-Net achieved higher Dice on 148 of the 200 test entries.

### Age-related macular degeneration · `10_A.png`

[![Age-related macular degeneration. Original, ground truth, MLP (Dice 0.764), FCN (0.874) and U-Net (0.868).](results/examples/10_A.png)](results/examples/10_A.png)

### Diabetic retinopathy · `100_D.png`

[![Diabetic retinopathy. Original, ground truth, MLP (Dice 0.838), FCN (0.929) and U-Net (0.924).](results/examples/100_D.png)](results/examples/100_D.png)

### Glaucoma · `101_G.png`

[![Glaucoma. Original, ground truth, MLP (Dice 0.508), FCN (0.838) and U-Net (0.829).](results/examples/101_G.png)](results/examples/101_G.png)

### Normal retina · `151_N.png`

[![Normal retina. Original, ground truth, MLP (Dice 0.614), FCN (0.897) and U-Net (0.893).](results/examples/151_N.png)](results/examples/151_N.png)

The photographs and manual annotations come from [FIVES, Jin et al. (2022)](https://doi.org/10.1038/s41597-022-01564-3). The predictions and [image-level scores](results/per_image.csv) come from the completed GPU run.

## Run the green-channel experiment

1. Open the notebook above or import [the raw notebook](https://raw.githubusercontent.com/flmaple1121/retinal-vessel-segmentation/main/notebooks/fives.ipynb) into a [Kaggle notebook](https://www.kaggle.com/code). Choose a GPU accelerator for the full run and enable internet for the first clone and download. The notebook pins the implementation commit. On Kaggle choose File → Import Notebook → Link. Keep the notebook private to avoid redistributing the photographs.
2. Run all cells with `SMOKE = True`. The first run downloads a 1.76 GB RAR from Figshare, checks the published MD5, extracts it and verifies the manifest. Set `ATTACHED` to an existing extracted dataset directory or the original archive to reuse a copy.
3. Set `SMOKE = False` for the experiment. Keep the audit on for the first full run. Change `METHODS` to train one method at a time. The evaluation cell requires all three completed checkpoints. Smoke mode only evaluates the validation example.
4. Save the output directory before a hosted session expires. On Colab set `USE_DRIVE = True` to write to MyDrive/FIVES/runs. On Kaggle save a version with outputs, attach it to the next session and set `RESTORE` to its fives-runs directory in a fresh runtime. Resume from the last completed epoch or sampled training shard. Preserve the same split and configuration.
5. Review `summary.csv`, `per_image.csv`, the validation and precision-recall curves, and the error maps in `report.zip`. The completed run produced 600 image-method rows. Output folders also contain checkpoints, per-epoch histories, model sizes and environment details. Keep reports containing patient images private.

Full mode requires CUDA by default. All three models and the ten feature responses use the GPU. Archive I/O, field detection, boundary padding, kernel setup, sampling, scoring and plots use the CPU. The first GPU run checks feature agreement on a training crop. Budget several GB for sampled rows and checkpoints. Full MLP training caches validation fields in temporary storage when more than 22 GiB is free. This cache can be regenerated. Sessions may require multiple runs. Avoid saving the extracted dataset as a public notebook output.

### Local setup

Use Python 3.12 with a compatible PyTorch build. Windows needs bsdtar (included on the tested system as tar.exe). Linux needs unrar or bsdtar from libarchive-tools. Start in the repository root.

```bash
python -m pip install -r requirements.txt jupyterlab
python -m unittest discover -s tests -v
python -m vessels.download
jupyter lab notebooks/fives.ipynb
```

[Local package versions](requirements-tested.txt) document the CPU environment. Hosted runtimes retain their supplied CUDA-enabled PyTorch. The notebook records the active runtime. Run the tests without downloading FIVES.

## Data audit

The original archive has 800 image-mask pairs and 794 distinct photograph file hashes. The manifest retains the official 200 test entries. Split the other 600 by diagnosis with seed 42, then swap within diagnosis to prevent exact duplicates crossing partitions. Each diagnosis contributes 120/30/50 entries before exclusions.

| Partition | Manifest | Used | Reason |
| --- | ---: | ---: | --- |
| Training | 480 | 479 | 447_G.png has a blank mask |
| Validation | 120 | 119 | 448_G.png has a blank mask |
| Test | 200 | 200 | Official entries retained |

Five pairs of training-source photographs are byte-identical with different mask files (AMD IDs 118/34, 121/61, 132/39, 53/97 and 55/134). Test IDs 32/48 also share a photograph. Both official annotations count towards the per-image test mean. No exact photograph file crosses the final splits. Patient independence remains unverified because filenames lack patient IDs.

The field is the filled external contour of the largest region where any color channel exceeds 10/255. Identical fields constrain sampling, losses and scoring. This rule excluded 31,092 annotated pixels across training entries, 14,508 across validation and 10,723 across test. The annotation never defines the field.

## Methods for both runs

| Model | Input | Learning objective |
| --- | --- | --- |
| MLP | Ten features per pixel, 10 → 16 → 4 → 1, tanh hidden layers | Binary cross-entropy |
| FCN | Green or RGB patches, encoder and decoder without skips | Binary cross-entropy + soft Dice loss |
| U-Net | Same stages with concatenated encoder features | Same as FCN |

The MLP uses inverted green, four Morlet magnitudes, two line responses, Hessian vesselness, a Gaussian matched filter and a sum of directional top-hat responses. Top-hat is an input feature. We sample 5% of in-field training pixels without replacement and standardize from training statistics. The pipeline uses nearest-field padding, generated line masks, floating-point responses and Adam.

**Filter pilot.** We compared the original spatial sizes with a 3.4× scale on central 512-pixel training crops from 101_A, 152_D, 302_G and 451_N. Their equivalent field diameters were about 2012 pixels, compared with an approximate 600-pixel reference. The larger Gaussian matched filter improved single-feature AP on all four crops, while individual Morlet scales varied. This small check informed the full-run scale. It does not establish an optimal setting or a trained-model advantage.

Both CNNs use four pooling stages, 32 to 512 channels, group normalization, ReLU and transposed convolutions. Each epoch uses four seeded 512 × 512 crops per training image with matching flips. At inference, 25 overlapping tiles with stride 384 reconstruct each image by averaging probabilities. Skip connections change decoder parameter counts. Differences between the MLP and CNNs reflect the entire pipeline.

## Evaluation

Select the epoch and threshold for each method by maximizing mean validation Dice over thresholds 0.01 to 0.99 in steps of 0.01. Ties prefer the threshold nearest 0.5, then the smaller threshold. Keep the earliest equally good epoch. Stop after five checks without improvement or 30 epochs. Freeze each checkpoint and threshold before test scoring.

| Score | Interpretation |
| --- | --- |
| Dice | Twice the overlap divided by the combined predicted and reference vessel areas |
| Precision | Fraction of predicted vessel pixels that are correct |
| Recall | Fraction of annotated vessel pixels detected |
| Average precision | Precision weighted by recall increments, grouping equal scores |
| clDice | Harmonic mean of predicted and reference centerline coverage |

Compute each metric per image, then report the mean, sample standard deviation and undefined count. An empty prediction gives undefined precision and zero recall for a nonempty reference. AP uses unthresholded probabilities. Skeletonization is confined to clDice. The plotted precision-recall curve averages per-image coordinates on a common threshold grid. The AP calculation uses all distinct scores.

## Sources and attribution

- Jin et al., [FIVES dataset paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC9352679/) and [original Figshare release](https://doi.org/10.6084/m9.figshare.19688169.v1). Both galleries show the same four FIVES entries in downsampled comparisons. The dataset archive and standalone photographs and masks are excluded from Git.
- The feature extractor draws on the Morlet wavelet features of João V. B. Soares and collaborators and Frangi vesselness. The Python filters are independently implemented with OpenCV, SciPy and NumPy.
- [U-Net](https://arxiv.org/abs/1505.04597) and [clDice](https://arxiv.org/abs/2003.07311) describe the architectural and topological ideas used here.
