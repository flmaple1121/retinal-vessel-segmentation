# Verification notes

## RGB experiment on two Tesla T4 GPUs

The [executed RGB notebook](notebooks/fives-rgb-results.ipynb) ran for 12,771.6 seconds (3 h 32 min 52 s) including setup, training and evaluation. The parallel training cell took 11,750.5 seconds, including training statistics. The [runtime](results/rgb/environment.json) recorded Python 3.13.16, PyTorch 2.11.0+cu130, CUDA 13.0 and two Tesla T4 devices. The notebook assigned FCN to GPU 0 and U-Net to GPU 1. Both logs recorded CUDA and matched the interleaved notebook output. The archived green run also trained an MLP, so the two total runtimes do not measure parallel speedup.

- All seven executed code cells matched the [training notebook](notebooks/fives_rgb.ipynb) and finished without errors. Both displayed score tables matched the CSVs at the printed precision. All six final plots matched their exported PNGs byte for byte. All 17 ZIP members passed integrity checks and matched the extracted files.
- The [run manifest](results/rgb/run.json) matched the green split and configuration apart from the RGB flag. We confirmed the split against the local dataset and recomputed per-channel means and standard deviations inside the 479 training fields to within 1e-8.
- Both best and both latest checkpoints loaded into the RGB architectures on CPU. Their manifest keys, parameter counts, normalization, thresholds and epochs agreed with the saved run. All 30 validation curves for each model reproduced their logged selection. The best FCN checkpoint came from epoch 29 and U-Net from epoch 30.
- The [paired analysis](results/analyze_rgb.py) matched all 400 RGB scores to the corresponding green CNN rows by model and filename. Recomputed means, sample standard deviations and RGB minus green changes matched the exported tables within 1e-12. These checks use the saved predictions' scores. We did not repeat GPU training or full test inference.
- The public notebook retains the code, logs, numeric outputs and two aggregate plots. The [RGB gallery](README.md#rgb-gallery) uses the same four entries as the baseline. All 24 panels match the corresponding full-field pixels in the green gallery or the exported RGB reports. The reports rendered green and RGB panels at slightly different sizes. Raw notebooks, full archives, original image files and weights stay local.

## Green-channel experiment

The full notebook ran on a Tesla T4 with Python 3.13.16, PyTorch 2.11.0+cu130 and CUDA 13.0. All three models used CUDA. The archived notebook recorded 24,234 seconds of total runtime, including setup, training and evaluation. The maximum absolute CPU–GPU feature difference on the 256 × 256 training crop was 0.00001359.

- The report archive passed its integrity check. All 13 entries matched the corresponding extracted files byte for byte.
- The recorded configuration and split matched the pinned experiment after excluding the two blank masks. All three selected checkpoints loaded into their corresponding model architectures. Their epochs, thresholds and parameter counts matched the evaluation records.
- The 600 scores in [per_image.csv](results/per_image.csv) cover the same 200 test entries for each method. Recomputing each mean and sample standard deviation matched all 15 [summary rows](results/summary.csv) to within 1e-12. The printed notebook scores agree at their displayed precision.
- The [public results notebook](notebooks/fives-results.ipynb) preserves the executed code and numeric outputs. The two retained charts match the exported plots. The [README gallery](README.md#visual-comparisons) uses the full-field row of each exported comparison. All 20 panels match the report pixels exactly. The new headers show Dice rounded to three decimal places. Standalone photographs, masks, weights and sample caches remain outside version control.

## Scale check

For each of four training photographs, the following AP values use only the Gaussian matched-filter response and the 512 × 512 central crop. They informed the full-scale configuration before fitting the models. The 3.4× factor approximates the ratio of field diameters. It applies to spatial parameters across feature families.

| Training image | Original | 3.4× |
| --- | ---: | ---: |
| 101_A | 0.168 | 0.182 |
| 152_D | 0.359 | 0.825 |
| 302_G | 0.067 | 0.433 |
| 451_N | 0.530 | 0.767 |

## Reproducibility checks

- A clean clone loaded the committed 800-row manifest, returned the usable 479/119/200 split and passed nine tests.
- The local CPU notebook ran end to end and resumed from checkpoints. The report ZIP passed an integrity check. An interrupted two-epoch unit test restored the second epoch and rejected an incompatible configuration.
- Colab (Python 3.13.18, PyTorch 2.14.1 CPU) cloned the pinned implementation, downloaded FIVES, ran all three models, generated the report and reloaded the best checkpoints.
- Kaggle (Python 3.13.18, PyTorch 2.11.0 CPU) also completed the smoke run and exported the report.

Smoke mode has just one validation image. The sample standard deviation is undefined. After one update the CNNs can classify almost the entire field as vessel. This is expected to yield poor segmentation and must not be interpreted as the experimental comparison.
