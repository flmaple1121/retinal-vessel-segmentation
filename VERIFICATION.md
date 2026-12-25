# Verification notes

These checks test the code path. They do not measure performance on the held-out test set.

## MATLAB reference comparison

We ran the original MATLAB R2024a Main_stare feature functions on the center 256 × 256 green-channel crop of training image 101_A.png. Both implementations used an all-true field on this crop, the original filter sizes and the same pixel coordinates. We removed a 45-pixel border on all sides and calculated Pearson correlation over the remaining 166 × 166 pixels.

| Feature | Correlation |
| --- | ---: |
| Inverted green | 1.000000 |
| Morlet 2 | 0.999999 |
| Morlet 3 | 0.999999 |
| Morlet 4 | 1.000000 |
| Morlet 5 | 1.000000 |
| Line | 1.000000 |
| Line with crossbar | 0.999822 |
| Hessian | 0.959610 |
| Matched filter | 0.966142 |
| Top-hat | 0.991928 |

Correlation checks spatial agreement and is insensitive to uniform shifts and positive rescaling. This comparison cannot establish equality of feature values, behavior near the field edge or performance at the adapted scale.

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

Smoke mode has just one validation image. The sample standard deviation is undefined. After one update the CNNs can classify almost the entire field as vessel. This is expected to yield poor segmentation and must not be interpreted as the experimental comparison.
