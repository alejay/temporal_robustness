# Prefix Volatility per Step

Held-out cohort: 599 patients (physionet2012 / mortality, dense regime, test split). Prediction torch seed: 42. Device: cpu. Git commit: 010b715dfdb64be6be69f4ab134a6ad98b0e4a1b (dirty).

**Definitions.** Every patient's record is cut into prefixes of length L = 2..T observation time points (as in the existing prefix-volatility test) and each prefix is scored. A step at L is |Δp| = |p(L) − p(L−1)|, so the first step of a patient is at L = 3 and the 2–5 bin holds L = 3, 4, 5. Elapsed hours is the time of the prefix's last time point (hours since ICU admission, 0.5 h resolution); hour bins are [lo, hi) with the last bin closed. A step is only formed between consecutive scored prefixes.

Q1/Q3 are the 25th/75th percentiles of the step-level |Δp| in the bin. The patient-averaged mean first averages each patient's steps in the bin, then averages across patients. Long-L bins only contain patients with long records, so they are not the same patients as the short-L bins. Because |Δp| is right-skewed, the mean can lie above Q3.

Landmarking predicts from the latest fitted landmark at or before the prefix's last time point, so it has no score before the first landmark, and its prediction only changes when a prefix crosses a landmark. Most of its steps are therefore exactly 0, and its median and IQR are 0.

## Reproduction check

Per-patient total variation recomputed from steps.csv vs `perturbation_test/perturbation_test_results.json`: **PASSED** (tolerance 5e-05).

| Model | N patients (ref) | N patients (new) | Mean TV (ref) | Mean TV (new) |
|---|---:|---:|---:|---:|
| landmarking | 598 | 598 | 0.6433 | 0.6433 |
| transformer | 598 | 598 | 0.2193 | 0.2193 |
| grud | 598 | 598 | 2.4634 | 2.4634 |
| latent_ode | 598 | 598 | 1.7588 | 1.7588 |
| state_space | 598 | 598 | 4.4719 | 4.4719 |

## Mean |Δp| by prefix length (time points)

| Model | Prefix length | N patients | N steps | Mean \|Δp\| | Median | Q1 | Q3 | Patient-averaged mean |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| landmarking | 2–5 | 25 | 55 | 0.0671 | 0.0000 | 0.0000 | 0.1101 | 0.0626 |
| landmarking | 6–10 | 385 | 979 | 0.0040 | 0.0000 | 0.0000 | 0.0000 | 0.0032 |
| landmarking | 11–20 | 589 | 5675 | 0.0142 | 0.0000 | 0.0000 | 0.0000 | 0.0140 |
| landmarking | 21–40 | 585 | 11577 | 0.0142 | 0.0000 | 0.0000 | 0.0000 | 0.0143 |
| landmarking | 41+ | 569 | 10556 | 0.0125 | 0.0000 | 0.0000 | 0.0000 | 0.0134 |
| transformer | 2–5 | 598 | 1791 | 0.0397 | 0.0094 | 0.0024 | 0.0372 | 0.0396 |
| transformer | 6–10 | 595 | 2960 | 0.0096 | 0.0030 | 0.0009 | 0.0085 | 0.0095 |
| transformer | 11–20 | 589 | 5871 | 0.0025 | 0.0012 | 0.0004 | 0.0030 | 0.0025 |
| transformer | 21–40 | 585 | 11577 | 0.0010 | 0.0006 | 0.0002 | 0.0013 | 0.0010 |
| transformer | 41+ | 569 | 10556 | 0.0005 | 0.0003 | 0.0001 | 0.0007 | 0.0005 |
| grud | 2–5 | 598 | 1791 | 0.0669 | 0.0457 | 0.0188 | 0.0928 | 0.0669 |
| grud | 6–10 | 595 | 2960 | 0.0553 | 0.0370 | 0.0158 | 0.0733 | 0.0558 |
| grud | 11–20 | 589 | 5871 | 0.0481 | 0.0334 | 0.0152 | 0.0632 | 0.0481 |
| grud | 21–40 | 585 | 11577 | 0.0432 | 0.0289 | 0.0130 | 0.0569 | 0.0432 |
| grud | 41+ | 569 | 10556 | 0.0386 | 0.0258 | 0.0113 | 0.0504 | 0.0375 |
| latent_ode | 2–5 | 598 | 1791 | 0.0481 | 0.0370 | 0.0177 | 0.0648 | 0.0482 |
| latent_ode | 6–10 | 595 | 2960 | 0.0381 | 0.0305 | 0.0141 | 0.0528 | 0.0381 |
| latent_ode | 11–20 | 589 | 5871 | 0.0367 | 0.0295 | 0.0134 | 0.0510 | 0.0367 |
| latent_ode | 21–40 | 585 | 11577 | 0.0320 | 0.0235 | 0.0104 | 0.0448 | 0.0319 |
| latent_ode | 41+ | 569 | 10556 | 0.0253 | 0.0158 | 0.0066 | 0.0344 | 0.0230 |
| state_space | 2–5 | 598 | 1791 | 0.0993 | 0.0587 | 0.0245 | 0.1259 | 0.0993 |
| state_space | 6–10 | 595 | 2960 | 0.0930 | 0.0579 | 0.0229 | 0.1203 | 0.0932 |
| state_space | 11–20 | 589 | 5871 | 0.0797 | 0.0509 | 0.0212 | 0.0998 | 0.0795 |
| state_space | 21–40 | 585 | 11577 | 0.0777 | 0.0481 | 0.0201 | 0.0969 | 0.0774 |
| state_space | 41+ | 569 | 10556 | 0.0809 | 0.0509 | 0.0212 | 0.1005 | 0.0737 |

## Mean |Δp| by elapsed hours

| Model | Elapsed hours | N patients | N steps | Mean \|Δp\| | Median | Q1 | Q3 | Patient-averaged mean |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| landmarking | 0–6 | 0 | 0 | — | — | — | — | — |
| landmarking | 6–12 | 589 | 4044 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| landmarking | 12–24 | 595 | 8581 | 0.0166 | 0.0000 | 0.0000 | 0.0000 | 0.0184 |
| landmarking | 24–36 | 598 | 8196 | 0.0145 | 0.0000 | 0.0000 | 0.0000 | 0.0172 |
| landmarking | 36–48 | 594 | 8021 | 0.0154 | 0.0000 | 0.0000 | 0.0000 | 0.0173 |
| transformer | 0–6 | 579 | 3329 | 0.0273 | 0.0058 | 0.0015 | 0.0212 | 0.0273 |
| transformer | 6–12 | 589 | 4628 | 0.0039 | 0.0017 | 0.0005 | 0.0046 | 0.0043 |
| transformer | 12–24 | 595 | 8581 | 0.0014 | 0.0008 | 0.0003 | 0.0019 | 0.0014 |
| transformer | 24–36 | 598 | 8196 | 0.0007 | 0.0004 | 0.0002 | 0.0010 | 0.0008 |
| transformer | 36–48 | 594 | 8021 | 0.0005 | 0.0003 | 0.0001 | 0.0007 | 0.0006 |
| grud | 0–6 | 579 | 3329 | 0.0620 | 0.0424 | 0.0179 | 0.0844 | 0.0611 |
| grud | 6–12 | 589 | 4628 | 0.0507 | 0.0350 | 0.0155 | 0.0659 | 0.0513 |
| grud | 12–24 | 595 | 8581 | 0.0456 | 0.0308 | 0.0141 | 0.0601 | 0.0464 |
| grud | 24–36 | 598 | 8196 | 0.0410 | 0.0273 | 0.0120 | 0.0536 | 0.0415 |
| grud | 36–48 | 594 | 8021 | 0.0380 | 0.0251 | 0.0110 | 0.0495 | 0.0393 |
| latent_ode | 0–6 | 579 | 3329 | 0.0423 | 0.0329 | 0.0153 | 0.0577 | 0.0435 |
| latent_ode | 6–12 | 589 | 4628 | 0.0378 | 0.0302 | 0.0140 | 0.0529 | 0.0382 |
| latent_ode | 12–24 | 595 | 8581 | 0.0355 | 0.0279 | 0.0127 | 0.0497 | 0.0363 |
| latent_ode | 24–36 | 598 | 8196 | 0.0306 | 0.0214 | 0.0094 | 0.0425 | 0.0306 |
| latent_ode | 36–48 | 594 | 8021 | 0.0225 | 0.0136 | 0.0057 | 0.0302 | 0.0220 |
| state_space | 0–6 | 579 | 3329 | 0.1032 | 0.0627 | 0.0258 | 0.1326 | 0.0971 |
| state_space | 6–12 | 589 | 4628 | 0.0865 | 0.0553 | 0.0222 | 0.1098 | 0.0826 |
| state_space | 12–24 | 595 | 8581 | 0.0810 | 0.0511 | 0.0214 | 0.1011 | 0.0776 |
| state_space | 24–36 | 598 | 8196 | 0.0779 | 0.0486 | 0.0204 | 0.0974 | 0.0748 |
| state_space | 36–48 | 594 | 8021 | 0.0744 | 0.0468 | 0.0191 | 0.0929 | 0.0723 |

## Per-patient normalised |Δp| (TV / n_steps)

Each patient contributes one value, TV_i / n_steps_i, regardless of record length. The pooled step mean weights every step equally, so long records count more.

| Model | N patients | N steps | Median steps/patient | Pooled step mean | Patient mean | Patient median | Patient Q1 | Patient Q3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| landmarking | 598 | 28842 | 49.0 | 0.0133 | 0.0156 | 0.0128 | 0.0082 | 0.0178 |
| transformer | 598 | 32755 | 55.0 | 0.0040 | 0.0040 | 0.0030 | 0.0007 | 0.0057 |
| grud | 598 | 32755 | 55.0 | 0.0450 | 0.0456 | 0.0443 | 0.0357 | 0.0535 |
| latent_ode | 598 | 32755 | 55.0 | 0.0321 | 0.0326 | 0.0320 | 0.0248 | 0.0382 |
| state_space | 598 | 32755 | 55.0 | 0.0816 | 0.0788 | 0.0690 | 0.0509 | 0.0962 |

Per-step data: `steps.csv` (one row per scored prefix; `abs_delta` is empty for a patient's first scored prefix). Figure: `delta_vs_prefix.png`.
