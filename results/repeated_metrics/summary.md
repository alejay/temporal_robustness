# Repeated-Thinning Predictive Metrics

Held-out cohort: 599 patients (physionet2012 / mortality, dense regime, test split). Thinning seeds: 42 + repeat, repeats 0–9 (retention 1.0 has no thinning and is computed once). Prediction torch seed: 42. ECE uses 10 equal-width bins; SD uses ddof=1 across repeats.

## AUC and ECE across repeats

| Model | Retention | Repeats | AUC mean | AUC SD | AUC min | AUC max | ECE mean | ECE SD | ECE min | ECE max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| landmarking | 1.0 | 1 | 0.7961 | — | 0.7961 | 0.7961 | 0.2057 | — | 0.2057 | 0.2057 |
| landmarking | 0.75 | 10 | 0.7912 | 0.0070 | 0.7770 | 0.8002 | 0.2416 | 0.0024 | 0.2373 | 0.2442 |
| landmarking | 0.5 | 10 | 0.7736 | 0.0111 | 0.7588 | 0.7864 | 0.2878 | 0.0051 | 0.2788 | 0.2952 |
| landmarking | 0.25 | 10 | 0.7180 | 0.0160 | 0.6940 | 0.7443 | 0.3576 | 0.0061 | 0.3498 | 0.3690 |
| landmarking | 0.1 | 10 | 0.6489 | 0.0134 | 0.6322 | 0.6721 | 0.4030 | 0.0081 | 0.3879 | 0.4168 |
| transformer | 1.0 | 1 | 0.6944 | — | 0.6944 | 0.6944 | 0.0695 | — | 0.0695 | 0.0695 |
| transformer | 0.75 | 10 | 0.6835 | 0.0109 | 0.6579 | 0.6956 | 0.0707 | 0.0054 | 0.0625 | 0.0793 |
| transformer | 0.5 | 10 | 0.6794 | 0.0147 | 0.6517 | 0.7016 | 0.0623 | 0.0084 | 0.0518 | 0.0800 |
| transformer | 0.25 | 10 | 0.6745 | 0.0152 | 0.6517 | 0.6989 | 0.0542 | 0.0098 | 0.0347 | 0.0638 |
| transformer | 0.1 | 10 | 0.6655 | 0.0134 | 0.6397 | 0.6895 | 0.0590 | 0.0058 | 0.0461 | 0.0664 |
| grud | 1.0 | 1 | 0.7743 | — | 0.7743 | 0.7743 | 0.2068 | — | 0.2068 | 0.2068 |
| grud | 0.75 | 10 | 0.7629 | 0.0114 | 0.7377 | 0.7797 | 0.2287 | 0.0034 | 0.2248 | 0.2342 |
| grud | 0.5 | 10 | 0.7406 | 0.0095 | 0.7192 | 0.7518 | 0.2440 | 0.0036 | 0.2393 | 0.2491 |
| grud | 0.25 | 10 | 0.7057 | 0.0134 | 0.6893 | 0.7214 | 0.2449 | 0.0045 | 0.2357 | 0.2507 |
| grud | 0.1 | 10 | 0.6724 | 0.0102 | 0.6559 | 0.6864 | 0.2344 | 0.0026 | 0.2296 | 0.2377 |
| latent_ode | 1.0 | 1 | 0.7759 | — | 0.7759 | 0.7759 | 0.0547 | — | 0.0547 | 0.0547 |
| latent_ode | 0.75 | 10 | 0.7737 | 0.0067 | 0.7604 | 0.7838 | 0.0466 | 0.0054 | 0.0366 | 0.0529 |
| latent_ode | 0.5 | 10 | 0.7602 | 0.0054 | 0.7517 | 0.7705 | 0.0536 | 0.0067 | 0.0462 | 0.0677 |
| latent_ode | 0.25 | 10 | 0.7277 | 0.0122 | 0.7128 | 0.7511 | 0.0887 | 0.0024 | 0.0848 | 0.0926 |
| latent_ode | 0.1 | 10 | 0.6713 | 0.0218 | 0.6327 | 0.6970 | 0.1376 | 0.0065 | 0.1312 | 0.1486 |
| state_space | 1.0 | 1 | 0.6739 | — | 0.6739 | 0.6739 | 0.0584 | — | 0.0584 | 0.0584 |
| state_space | 0.75 | 10 | 0.6714 | 0.0017 | 0.6690 | 0.6738 | 0.0541 | 0.0046 | 0.0451 | 0.0599 |
| state_space | 0.5 | 10 | 0.6700 | 0.0025 | 0.6654 | 0.6741 | 0.0517 | 0.0021 | 0.0480 | 0.0545 |
| state_space | 0.25 | 10 | 0.6698 | 0.0037 | 0.6601 | 0.6730 | 0.0507 | 0.0032 | 0.0469 | 0.0562 |
| state_space | 0.1 | 10 | 0.6650 | 0.0029 | 0.6605 | 0.6690 | 0.0502 | 0.0057 | 0.0445 | 0.0616 |

## Mean predicted vs observed mortality

| Model | Retention | Mean predicted (mean) | Mean predicted (min–max) | Observed mortality |
|---|---:|---:|---:|---:|
| landmarking | 1.0 | 0.3443 | 0.3443–0.3443 | 0.1386 |
| landmarking | 0.75 | 0.3802 | 0.3759–0.3828 | 0.1386 |
| landmarking | 0.5 | 0.4263 | 0.4174–0.4338 | 0.1386 |
| landmarking | 0.25 | 0.4962 | 0.4883–0.5075 | 0.1386 |
| landmarking | 0.1 | 0.5415 | 0.5265–0.5553 | 0.1386 |
| transformer | 1.0 | 0.1980 | 0.1980–0.1980 | 0.1386 |
| transformer | 0.75 | 0.1939 | 0.1900–0.1985 | 0.1386 |
| transformer | 0.5 | 0.1830 | 0.1783–0.1865 | 0.1386 |
| transformer | 0.25 | 0.1550 | 0.1528–0.1576 | 0.1386 |
| transformer | 0.1 | 0.1153 | 0.1116–0.1201 | 0.1386 |
| grud | 1.0 | 0.3454 | 0.3454–0.3454 | 0.1386 |
| grud | 0.75 | 0.3673 | 0.3634–0.3728 | 0.1386 |
| grud | 0.5 | 0.3825 | 0.3774–0.3877 | 0.1386 |
| grud | 0.25 | 0.3833 | 0.3740–0.3892 | 0.1386 |
| grud | 0.1 | 0.3730 | 0.3679–0.3763 | 0.1386 |
| latent_ode | 1.0 | 0.1696 | 0.1696–0.1696 | 0.1386 |
| latent_ode | 0.75 | 0.1739 | 0.1725–0.1774 | 0.1386 |
| latent_ode | 0.5 | 0.1871 | 0.1836–0.1936 | 0.1386 |
| latent_ode | 0.25 | 0.2266 | 0.2229–0.2292 | 0.1386 |
| latent_ode | 0.1 | 0.2688 | 0.2615–0.2788 | 0.1386 |
| state_space | 1.0 | 0.1668 | 0.1668–0.1668 | 0.1386 |
| state_space | 0.75 | 0.1680 | 0.1673–0.1686 | 0.1386 |
| state_space | 0.5 | 0.1686 | 0.1681–0.1692 | 0.1386 |
| state_space | 0.25 | 0.1666 | 0.1661–0.1675 | 0.1386 |
| state_space | 0.1 | 0.1603 | 0.1591–0.1615 | 0.1386 |

## ECE check: last bin including p = 1.0

The original ECE uses `[lo, hi)` for every bin, so predictions equal to 1.0 are dropped from the numerator but still count in the denominator. The variant closes the last bin as `[0.9, 1.0]`. Reported as a check only; the original ECE is the reported metric.

| Model | Retention | ECE mean | ECE incl. p=1 mean | Max abs diff | Max n(p = 1.0) per repeat |
|---|---:|---:|---:|---:|---:|
| landmarking | 1.0 | 0.2057 | 0.2057 | 0.0000 | 0 |
| landmarking | 0.75 | 0.2416 | 0.2416 | 0.0000 | 0 |
| landmarking | 0.5 | 0.2878 | 0.2878 | 0.0000 | 0 |
| landmarking | 0.25 | 0.3576 | 0.3576 | 0.0000 | 0 |
| landmarking | 0.1 | 0.4030 | 0.4030 | 0.0000 | 0 |
| transformer | 1.0 | 0.0695 | 0.0695 | 0.0000 | 0 |
| transformer | 0.75 | 0.0707 | 0.0707 | 0.0000 | 0 |
| transformer | 0.5 | 0.0623 | 0.0623 | 0.0000 | 0 |
| transformer | 0.25 | 0.0542 | 0.0542 | 0.0000 | 0 |
| transformer | 0.1 | 0.0590 | 0.0590 | 0.0000 | 0 |
| grud | 1.0 | 0.2068 | 0.2068 | 0.0000 | 0 |
| grud | 0.75 | 0.2287 | 0.2287 | 0.0000 | 0 |
| grud | 0.5 | 0.2440 | 0.2440 | 0.0000 | 0 |
| grud | 0.25 | 0.2449 | 0.2449 | 0.0000 | 0 |
| grud | 0.1 | 0.2344 | 0.2344 | 0.0000 | 0 |
| latent_ode | 1.0 | 0.0547 | 0.0547 | 0.0000 | 0 |
| latent_ode | 0.75 | 0.0466 | 0.0466 | 0.0000 | 0 |
| latent_ode | 0.5 | 0.0536 | 0.0536 | 0.0000 | 0 |
| latent_ode | 0.25 | 0.0887 | 0.0887 | 0.0000 | 0 |
| latent_ode | 0.1 | 0.1376 | 0.1376 | 0.0000 | 0 |
| state_space | 1.0 | 0.0584 | 0.0584 | 0.0000 | 0 |
| state_space | 0.75 | 0.0541 | 0.0541 | 0.0000 | 0 |
| state_space | 0.5 | 0.0517 | 0.0517 | 0.0000 | 0 |
| state_space | 0.25 | 0.0507 | 0.0507 | 0.0000 | 0 |
| state_space | 0.1 | 0.0502 | 0.0502 | 0.0000 | 0 |

## ECE change at 10% kept vs spread across repeats

Increase = mean ECE at the lowest retention − ECE at retention 1.0. Spread = max − min across repeats at the lowest retention. "All repeats above" means the minimum repeat ECE exceeds the unthinned ECE.

| Model | ECE at 1.0 | ECE mean at low | Increase | Spread (min–max) | SD | Increase / SD | All repeats above |
|---|---:|---:|---:|---:|---:|---:|---|
| landmarking | 0.2057 | 0.4030 | 0.1973 | 0.0288 (0.3879–0.4168) | 0.0081 | 24.4 | yes |
| transformer | 0.0695 | 0.0590 | -0.0106 | 0.0203 (0.0461–0.0664) | 0.0058 | -1.8 | no |
| grud | 0.2068 | 0.2344 | 0.0276 | 0.0081 (0.2296–0.2377) | 0.0026 | 10.5 | yes |
| latent_ode | 0.0547 | 0.1376 | 0.0829 | 0.0174 (0.1312–0.1486) | 0.0065 | 12.7 | yes |
| state_space | 0.0584 | 0.0502 | -0.0082 | 0.0171 (0.0445–0.0616) | 0.0057 | -1.4 | no |

## Reproduction check (repeat 0 vs results/perturbation_test)

Passed: yes (max |diff| = 1.12e-10, tolerance 5e-05, 50 AUC/ECE values compared).
