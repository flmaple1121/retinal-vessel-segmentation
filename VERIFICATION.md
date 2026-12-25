# Verification notes

## Completed experiment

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
