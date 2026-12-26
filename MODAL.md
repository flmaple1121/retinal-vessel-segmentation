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

## Profile two epochs independently

```powershell
modal run modal_experiments.py --benchmark
```

To repeat the two-epoch comparison at batch size 8, run the following separately. The override applies only to the benchmark and leaves the configured learning rate and full-run batch size unchanged.

```powershell
modal run modal_experiments.py --benchmark --benchmark-batch 8
```

Each command uses one A10, four CPU cores and 16 GiB of host RAM. It trains RGB U-Net on the pinned training and validation splits. No test images are scored. A new ID keeps the benchmark under `benchmarks/<id>` on the Volume and `outputs/benchmarks/<id>/metrics.json` locally. The benchmark writes its timed checkpoints locally before copying them to the Volume. Full training writes directly to the isolated Volume checkpoint directories for recovery.

Each container unpacks FIVES once under `/tmp`. For each training job, four decoder threads load only the training and validation images and masks into host memory. Green runs retain a single image channel. Training statistics come from the training field pixels only. Two persistent DataLoader workers share the read-only cache, with pinned batches and two prefetched batches per worker. The original seed determines the same crops and flips. Scaling, normalization and aligned flips run on CUDA.

Validation retains every full image and the existing 99-threshold Dice sweep. It batches five tiles per forward pass, blends the probabilities in the original order and counts threshold bins on the GPU. AP and clDice remain in the final evaluation. The validation tile batch is independent of the optimizer batch. Different CUDA kernels and floating-point rounding can change individual predictions.

The reported loader wait includes crop planning and time waiting for prefetched batches. Step wall time covers transfers, augmentation, forward and backward passes and optimizer work, excluding that wait. Timings are wall-clock partitions, so asynchronous work may overlap. The first epoch includes worker startup and cuDNN algorithm selection. NVML samples GPU utilization every half second. Peak allocated and reserved memory come from PyTorch and exclude driver overhead.

### Measured RGB U-Net benchmark

[Raw timing data](results/modal-a10-benchmark.json) from a single A10 with batch size 2, learning rate 0.001 and seed 42. Each epoch included 958 optimizer steps and 119 validation photographs. Cache construction took 22.63 seconds and used 11.68 GiB of host memory.

| Epoch | Loader wait | Training steps | Validation | Checkpoint | Total | GPU utilization | Peak allocated VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.77 s | 86.74 s | 53.22 s | 0.12 s | 140.86 s | 86.4% | 1.77 GiB |
| 2 | 0.38 s | 89.72 s | 48.22 s | 0.09 s | 138.41 s | 88.1% | 1.66 GiB |

At the measured A10 rates, the requested resources cost $1.3072 per worker-hour ($0.99 GPU, $0.1892 CPU and $0.128 memory). Applying the 306.29-second benchmark plus 28 more epochs at 138.41 seconds to all 24 jobs gives **27.88 worker-hours and $36.44**. Eight continuously occupied workers would take about 3.48 hours. This is a training and validation estimate from one configuration, before calibration, final testing, storage, transfers, retries, extra Volume latency and coordinator overhead. Other models, L4 assignments, previously saved progress and early stopping will change actual costs.

### Batch size comparison

The [batch 8 run](results/modal-a10-batch8.json) used the same A10 resource request, RGB U-Net, seed 42, data split, 1,916 patches per epoch and learning rate 0.001 as [batch 2](results/modal-a10-benchmark.json). The only configuration difference was the optimizer batch size.

| Measurement | Batch 2 | Batch 8 |
|---|---:|---:|
| Updates per epoch | 958 | 240 |
| Epoch 1 / epoch 2 (s) | 140.86 / 138.41 | 151.25 / 125.08 |
| Mean seconds per epoch | 139.63 | 138.17 |
| Time-weighted GPU utilization across epochs | 87.2% | 80.2% |
| Epoch 2 GPU utilization | 88.1% | 88.4% |
| Peak allocated / reserved VRAM (GiB) | 1.77 / 2.37 | 6.95 / 7.02 |
| Validation Dice after epoch 1 | 0.6378 | 0.4983 |
| Validation Dice after epoch 2 | 0.7007 | 0.6623 |
| Projected worker-hours for 24 × 30 epochs | 27.88 | 25.37 |
| Projected cost at $1.3072 per worker-hour | $36.44 | $33.16 |

Batch 8 took 9.6% less time in epoch 2. Its training steps took 76.77 seconds versus 89.72 seconds, while validation took about 48 seconds in both runs. The projection uses each measured two-epoch total including setup plus 28 repeats of its second epoch. With one seed and only one warm epoch, the projected $3.28 saving is uncertain. Batch 8 finished 3.84 Dice percentage points behind after two epochs and made fewer optimizer updates. These measurements do not establish which batch size will give higher final Dice. The full-run default remains 2.

## Resource estimate

Check current workspace rates and available credits before starting.

```powershell
modal billing rates
modal billing summary
```

At the rates observed during setup, one L4 costs $0.74 per hour and an A10 costs $0.99 per hour. Eight continuously active workers cost $5.92–$7.92 per hour for GPUs alone. CPU, memory, storage, retries and transfer are additional. A smoke run uses a much smaller network and cannot predict full training duration.

## Run only the first seed

The original green and RGB studies both used seed 42. To run only that seed across both inputs and all four architectures, use the following command after checking for an existing coordinator.

```powershell
modal app list
modal run --detach modal_experiments.py --full --first-seed-only
```

This selection resumes matching checkpoints and starts any missing configurations. It never schedules seeds 43 or 44. Training checkpoints and completed training records stay in their original directories. The common precision target is fitted on these eight validation curves. Their evaluation artifacts live in a separate `seed42-evaluation` subdirectory so a later three-seed comparison can recalibrate across all 24 curves.

The entrypoint collects 6,360 probability-map summaries and 12,720 score rows under `outputs/seed42`. If the local client disconnects, retrieve the completed results without scheduling GPU jobs.

```powershell
modal run modal_experiments.py --summary-only --first-seed-only
```

The analysis notebooks display the included seeds. They use seed 42 when the full three-seed results are unavailable. A single seed cannot establish variation across training seeds.

## Three-seed run requires separate confirmation

After reviewing the smoke results, GPU availability and cost, obtain confirmation before running the following command. The default cap is eight workers. To limit a new launch to four, set `$env:RETINAL_MAX_CONTAINERS = "4"` in PowerShell before launch. Restore the default with `Remove-Item Env:RETINAL_MAX_CONTAINERS`. Check for active apps first with `modal app list`.

```powershell
modal run --detach modal_experiments.py --full
```

A remote CPU coordinator submits one job per model and seed using starmap. Each worker requests a single GPU, preferring L4 with A10 as the fallback, four CPU cores and 16 GiB of RAM. No region or cloud is pinned. The worker timeout is 24 hours with one retry and a two-second scale-down window. Workers log their GPU, enable cuDNN benchmarking, use TF32 and native BF16 where supported, and otherwise use FP16 with the existing training scaler.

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
