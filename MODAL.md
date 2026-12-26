# Retinal skip experiments on Modal

The main comparison asks whether fine skip connections improve thin-vessel centerline recall. The four models share the encoder, decoder stages and training loop. Concatenation increases parameter counts, so the comparison also reflects that change in capacity.

| Model | Full resolution | Half | Quarter | Eighth |
|---|---|---|---|---|
| fcn | | | | |
| fine | yes | yes | | |
| coarse | | | yes | yes |
| unet | yes | yes | yes | yes |

Use green and RGB with training seeds 42, 43 and 44 for each model. The checked-in FIVES split always uses seed 42. The wrapper calls the original training and scoring functions. The original Kaggle notebooks still work independently.

## PowerShell setup

From the repository root on Windows with Python 3.12, run the following once. An authenticated environment can skip the setup command.

```powershell
$env:PYTHONUTF8 = "1"
py -3.12 -m venv .venv-modal
.\.venv-modal\Scripts\Activate.ps1
python -m pip install -r requirements-modal.txt
modal setup
modal profile list
python -m pytest -q
```

## Prepare the datasets once

Use [DRIVE](https://drive.grand-challenge.org/) with its labeled training folder under `data/DRIVE/training`, including images, 1st_manual and mask. The wrapper only archives these 20 labeled cases. The official DRIVE test labels are unavailable. A cached `data/external/drive.zip` with that layout also works.

```powershell
modal run modal_experiments.py --prepare-data --drive-dir data/DRIVE
```

The client caches the official [HRF](https://www5.cs.fau.de/research/data/fundus-images/) segmentation archive and checks its SHA-256 digest. The CPU function downloads and verifies FIVES from Figshare, checks the split, verifies all external image and mask pairs, and fits the width reference using 479 training images. The persistent Volume `retinal-skip-study-v1` holds archives and the reference. Once prepared, this command works without local archives.

```powershell
modal run modal_experiments.py --prepare-data
modal run modal_experiments.py --smoke-test
modal run modal_experiments.py --smoke-test
```

The first smoke job trains the green fine-skip model at width four for one epoch on two training images and validates on one. It reloads the best checkpoint, evaluates one image per dataset and writes nine maps as 18 score rows. The second invocation should skip both completed stages. Smoke results in `outputs/smoke` check the pipeline only.

## Resource estimate

Check current workspace rates and available credits before starting.

```powershell
modal billing rates
modal billing summary
```

At the rates observed during setup, one L4 costs $0.74 per hour and an A10 costs $0.99 per hour. Eight continuously active workers cost $5.92–$7.92 per hour for GPUs alone. CPU, memory, storage, retries and transfer are additional. A smoke run uses a much smaller network and cannot predict full training duration.

## Full run requires separate confirmation

After reviewing the smoke results, GPU availability and cost, obtain confirmation before running the following command. The default cap is eight workers. To limit a new launch to four, set `$env:RETINAL_MAX_CONTAINERS = "4"` in PowerShell before launch. Restore the default with `Remove-Item Env:RETINAL_MAX_CONTAINERS`. Check for active apps first with `modal app list`.

```powershell
modal run --detach modal_experiments.py --full
```

A remote CPU coordinator submits one job per model and seed using starmap. Each worker requests a single GPU, preferring L4 with A10 as the fallback. No region, cloud, CPU or memory reservation constrains GPU placement. The worker timeout is 24 hours with one retry and a two-second scale-down window. Workers log their GPU, use TF32 and native BF16 where supported, and otherwise use FP16 with the existing training scaler. Each container extracts required archives into local temporary storage once.

Training and evaluation are separate stages. The coordinator computes one validation precision target after all training jobs finish. The Volume path is `experiments/{smoke|full}/{green|rgb}/{model}/{seed}/`. The trainer saves best and latest checkpoints. An interrupted training job resumes from the latest persisted epoch. Each stage atomically writes its own JSON completion marker last and commits the Volume. Restart the same command after an interruption. Do not start overlapping coordinators for the same study. Use a fresh Volume name for changed data, training settings or protocol.

If the client disconnects after the coordinator starts, the detached remote work can continue. To collect finished results without scheduling GPU jobs, run

```powershell
modal run modal_experiments.py --summary-only
python -m jupyter lab notebooks
```

## Analysis

The local entrypoint validates the complete design before writing `outputs/full`. Expect 24 jobs, 19,080 probability maps and 38,160 score rows. Only compact example crops, per-image scores and summaries are downloaded. Checkpoints remain on the Volume. The three notebooks read these local outputs.

1. [Skip ablation](notebooks/skip-ablation-results.ipynb) starts with archived baseline CSVs. It estimates the paired effect of adding fine skips with and without coarse skips. Average both differences over the same images, inputs and seeds. The 95% interval resamples photographs 10,000 times, grouping FIVES 32 and 48 while retaining both annotations. Report seed variability separately. Patient independence is unknown.
2. [Resolution sensitivity](notebooks/resolution-sensitivity.ipynb) downsamples FIVES to 1024 and 512 independently, then restores the original grid. Width groups and manual annotations stay fixed.
3. [External generalization](notebooks/external-generalization.ipynb) compares native tiles, normalized retinal scale and an equal average of both probability maps. Map probabilities back before thresholding. Analyze DRIVE and HRF separately. Differences in camera angle, cropping and annotations remain possible.

Width is twice the Euclidean distance from a manual centerline pixel to background divided by the equivalent field diameter. The 33rd and 67th training percentiles define fixed groups with ties assigned to the narrower group. Undefined groups are excluded and their coverage reported. Curves use shared bins up to the training 99.9th percentile plus an overflow bin.

The primary threshold maximizes validation Dice. For the sensitivity check use the median validation precision at those thresholds, constrained to the common range of thresholds with defined precision on every validation image. Pick the nearest precision for each model and break ties by validation Dice. Inspect the achieved precision and deviations in runs.csv. No external label selects a threshold. The secondary comparisons are descriptive.

Primary output files include `primary.csv`, `effects.csv`, `per_image.csv`, `runs.csv`, `coverage.csv`, `by_seed.csv` and `summary.csv`. The earlier four archived models are excluded from the new three-seed estimates.
