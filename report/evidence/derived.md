## A. 5-fold CV of fnn (results/bench_cv.csv; mean ± sample std over the 5 folds)

| dataset | config | test acc % | macro-F1 | epochs (mean) | train s (mean) | predict ms (mean) | peak RSS MB (mean) |
|---|---|---|---|---|---|---|---|
| mushroom | sanity | 100.00 ± 0.00 | 1.0000 ± 0.0000 | 50.0 | 0.15 | 0.5 | 9.6 |
| mushroom | tuned | 100.00 ± 0.00 | 1.0000 ± 0.0000 | 50.0 | 0.15 | 0.5 | 9.6 |
| chess | sanity | 98.97 ± 0.42 | 0.9897 ± 0.0042 | 45.6 | 0.04 | 0.2 | 6.7 |
| chess | tuned | 98.18 ± 1.08 | 0.9818 ± 0.0108 | 12.0 | 0.24 | 0.7 | 9.9 |
| connect4 | sanity | 83.48 ± 0.51 | 0.6543 ± 0.0117 | 28.0 | 1.18 | 3.1 | 50.7 |
| connect4 | tuned | 83.97 ± 0.89 | 0.6785 ± 0.0325 | 33.0 | 22.36 | 41.9 | 52.0 |
| adult | sanity | 85.72 ± 0.42 | 0.7922 ± 0.0053 | 14.4 | 0.26 | 1.9 | 31.3 |
| adult | tuned | 85.81 ± 0.29 | 0.7925 ± 0.0067 | 100.0 | 5.68 | 6.3 | 31.3 |
| covertype_50k | sanity | 77.64 ± 0.62 | 0.6260 ± 0.0312 | 28.8 | 0.46 | 2.0 | 28.1 |
| covertype_50k | tuned | 86.15 ± 0.83 | 0.7719 ± 0.0181 | 52.6 | 8.73 | 19.6 | 28.1 |
| covertype_200k | sanity | 80.82 ± 0.47 | 0.6810 ± 0.0159 | 28.0 | 1.87 | 7.7 | 97.8 |
| covertype_200k | tuned | 92.08 ± 0.55 | 0.8614 ± 0.0112 | 44.2 | 37.51 | 79.7 | 97.9 |
| covertype | sanity | 81.87 ± 0.36 | 0.7199 ± 0.0077 | 23.4 | 4.64 | 22.8 | 273.4 |
| covertype | tuned | 95.07 ± 0.08 | 0.9134 ± 0.0028 | 54.2 | 132.50 | 233.5 | 273.4 |

## B. Scaling (results/scaling.csv; median of the 3 reps)

| kind | data | rows | hidden | params | ms/epoch | µs per row per epoch | peak RSS MB |
|---|---|---|---|---|---|---|---|
| rows | covertype_10k | 10,000 | 64 | 3,975 | 4.2 | 0.42 | 14.7 |
| rows | covertype_25k | 25,000 | 64 | 3,975 | 10.5 | 0.42 | 28.9 |
| rows | covertype_50k | 50,000 | 64 | 3,975 | 21.2 | 0.42 | 52.2 |
| rows | covertype_100k | 100,000 | 64 | 3,975 | 43.0 | 0.43 | 100.3 |
| rows | covertype_200k | 200,000 | 64 | 3,975 | 88.0 | 0.44 | 205.0 |
| rows | covertype_400k | 400,000 | 64 | 3,975 | 176.5 | 0.44 | 377.2 |
| rows | covertype_581k | 581,012 | 64 | 3,975 | 258.0 | 0.44 | 560.5 |
| params | covertype_200k | 140,000 | 16 | 999 | 20.2 | 0.14 | 98.5 |
| params | covertype_200k | 140,000 | 32 | 1,991 | 34.4 | 0.25 | 98.6 |
| params | covertype_200k | 140,000 | 64 | 3,975 | 60.8 | 0.43 | 98.7 |
| params | covertype_200k | 140,000 | 128 | 7,943 | 114.7 | 0.82 | 98.7 |
| params | covertype_200k | 140,000 | 256 | 15,879 | 233.1 | 1.67 | 98.5 |
| params | covertype_200k | 140,000 | 512 | 31,751 | 464.5 | 3.32 | 98.5 |
| params | covertype_200k | 140,000 | 1024 | 63,495 | 930.7 | 6.65 | 98.6 |

## C. Learning curves (results/curves.csv; seed 1, early stopping off)

| dataset | epoch of min val loss | min val loss | val loss @100 | train loss @100 | train acc @100 | val acc @100 |
|---|---|---|---|---|---|---|
| chess | 50 | 0.040925 | 0.048806 | 0.005246 | 0.9995 | 0.9821 |
| connect4 | 46 | 0.390372 | 0.408577 | 0.297376 | 0.8818 | 0.8461 |
| adult | 9 | 0.302962 | 0.338709 | 0.255442 | 0.8803 | 0.8532 |
| covertype_200k | 83 | 0.422126 | 0.447177 | 0.421814 | 0.8223 | 0.8131 |

## D. Hidden layer vs none, and memory ratios (results/comparison_table.csv)

| dataset | fnn tuned acc % | LogisticRegression acc % | difference (points) | sk MLP peak MB / fnn tuned peak MB |
|---|---|---|---|---|
| mushroom | 100.00 | 100.00 | +0.00 | 18.4 |
| chess | 98.18 | 96.46 | +1.72 | 16.4 |
| connect4 | 83.97 | 75.71 | +8.26 | 6.8 |
| adult | 85.81 | 85.23 | +0.58 | 8.5 |
| covertype_50k | 86.15 | 72.47 | +13.68 | 9.1 |
| covertype_200k | 92.08 | 72.33 | +19.74 | 5.5 |
| covertype | 95.07 | 72.47 | +22.60 | 3.7 |

Ranking by mean test accuracy per dataset (all classifiers in the table):

- mushroom: fnn_sanity 100.00±0.00, fnn_tuned 100.00±0.00, dtree_best 100.00±0.00, dtree_tuned 100.00±0.00, logreg 100.00±0.00, knn 100.00±0.00, rf 100.00±0.00, dt_gini 100.00±0.00, sk_mlp 99.86±0.15, nb 95.27±0.74
- chess: dt_gini 99.59±0.32, dtree_best 99.56±0.36, dtree_tuned 99.44±0.48, rf 99.22±0.29, fnn_sanity 98.97±0.42, sk_mlp 98.59±0.81, fnn_tuned 98.18±1.08, logreg 96.46±0.42, knn 93.34±1.73, nb 87.70±0.61
- connect4: sk_mlp 84.17±0.83, fnn_tuned 83.97±0.89, fnn_sanity 83.48±0.51, rf 83.00±0.28, dtree_best 78.16±0.96, dtree_tuned 78.03±0.78, dt_gini 76.25±0.22, logreg 75.71±0.24, knn 72.94±0.25, nb 72.15±0.59
- adult: dtree_tuned 85.98±0.24, fnn_tuned 85.81±0.29, fnn_sanity 85.72±0.42, sk_mlp 85.69±0.47, rf 85.40±0.35, logreg 85.23±0.38, knn 83.48±0.25, nb 82.71±0.51, dtree_best 81.68±0.48, dt_gini 81.43±0.34
- covertype_50k: rf 87.59±0.19, sk_mlp 86.85±1.01, fnn_tuned 86.15±0.83, knn 83.17±0.30, dtree_best 82.60±0.50, dtree_tuned 82.14±0.71, dt_gini 82.11±0.43, fnn_sanity 77.64±0.62, logreg 72.47±0.45, nb 65.72±0.64
- covertype_200k: rf 92.77±0.15, sk_mlp 92.71±0.29, fnn_tuned 92.08±0.55, dtree_best 90.36±0.17, dtree_tuned 90.35±0.18, dt_gini 89.84±0.16, knn 89.24±0.16, fnn_sanity 80.82±0.47, logreg 72.33±0.16, nb 65.44±0.25
- covertype: rf 95.53±0.06, sk_mlp 95.25±0.10, fnn_tuned 95.07±0.08, dtree_best 94.36±0.09, dtree_tuned 94.35±0.09, dt_gini 93.87±0.09, knn 92.89±0.03, fnn_sanity 81.87±0.36, logreg 72.47±0.09, nb 65.44±0.21

fnn tuned fit time / dtree (best) fit time:

- mushroom: fnn tuned 153.3 ms, dtree best 0.3 ms, ratio 488.2
- chess: fnn tuned 237.9 ms, dtree best 0.8 ms, ratio 305.3
- connect4: fnn tuned 22,360.8 ms, dtree best 59.0 ms, ratio 378.8
- adult: fnn tuned 5,681.0 ms, dtree best 75.3 ms, ratio 75.4
- covertype_50k: fnn tuned 8,729.4 ms, dtree best 226.6 ms, ratio 38.5
- covertype_200k: fnn tuned 37,510.0 ms, dtree best 992.5 ms, ratio 37.8
- covertype: fnn tuned 132,498.9 ms, dtree best 2,147.2 ms, ratio 61.7

## E. GPU end-to-end, BLACK-OUT: RTX 4070 vs i7-14700K, 1 core (gpu_BLACK-OUT.csv; run=full; median of reps)

| dataset | epochs | reps | CPU train ms | GPU train ms | GPU init ms | GPU h2d ms | GPU train+init+h2d ms | speedup train | speedup incl. | GPU exact train ms | exact/fast | test acc CPU % | GPU fast % | GPU exact % | GPU peak MB | CPU peak RSS MB | GPU peak RSS MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mushroom | 10 | 3 | 24 | 163 | 155 | 1.1 | 320 | 0.15 | 0.07 | 174 | 1.066 | 100.00 | 100.00 | 100.00 | 10.0 | 10.8 | 110.7 |
| chess | 10 | 3 | 163 | 387 | 147 | 0.5 | 534 | 0.42 | 0.31 | 402 | 1.038 | 97.91 | 98.33 | 97.91 | 8.0 | 9.2 | 108.5 |
| connect4 | 10 | 3 | 5,869 | 1,154 | 150 | 9.3 | 1,313 | 5.08 | 4.47 | 1,237 | 1.072 | 79.03 | 78.86 | 79.03 | 48.0 | 63.9 | 152.6 |
| adult | 10 | 3 | 525 | 320 | 141 | 6.2 | 468 | 1.64 | 1.12 | 340 | 1.060 | 85.69 | 85.69 | 85.69 | 28.0 | 41.8 | 133.5 |
| covertype_50k | 10 | 3 | 1,704 | 644 | 151 | 4.1 | 799 | 2.65 | 2.13 | 675 | 1.049 | 77.19 | 77.19 | 77.19 | 20.0 | 28.3 | 130.4 |
| covertype_200k | 10 | 3 | 5,294 | 2,559 | 147 | 7.2 | 2,714 | 2.07 | 1.95 | 2,711 | 1.059 | 85.23 | 85.23 | 85.23 | 52.0 | 98.0 | 199.4 |
| covertype | 10 | 3 | 19,825 | 7,339 | 152 | 18.4 | 7,509 | 2.70 | 2.64 | 7,939 | 1.082 | 90.82 | 90.81 | 90.82 | 132.0 | 274.6 | 376.7 |

GPU init_ms over all 42 GPU runs: min 130.5, median 148.4, max 201.2

## E. GPU end-to-end, ubuntu: Jetson Orin Nano Super vs Jetson ARM CPU, 1 core (gpu_ubuntu.csv; run=full; median of reps)

| dataset | epochs | reps | CPU train ms | GPU train ms | GPU init ms | GPU h2d ms | GPU train+init+h2d ms | speedup train | speedup incl. | GPU exact train ms | exact/fast | test acc CPU % | GPU fast % | GPU exact % | GPU peak MB | CPU peak RSS MB | GPU peak RSS MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mushroom | 10 | 3 | 176 | 224 | 57 | 1.8 | 283 | 0.79 | 0.62 | 240 | 1.071 | 100.00 | 100.00 | 100.00 | 4.9 | 9.4 | 92.4 |
| chess | 10 | 3 | 364 | 570 | 57 | 0.5 | 627 | 0.64 | 0.58 | 596 | 1.046 | 97.91 | 98.33 | 97.91 | 1.6 | 8.2 | 91.0 |
| connect4 | 10 | 3 | 42,655 | 2,696 | 60 | 8.7 | 2,764 | 15.82 | 15.43 | 3,244 | 1.203 | 79.03 | 78.86 | 79.03 | 41.1 | 62.6 | 144.7 |
| adult | 10 | 3 | 3,643 | 623 | 57 | 6.7 | 687 | 5.85 | 5.30 | 676 | 1.085 | 85.69 | 85.69 | 85.69 | 25.5 | 40.1 | 122.6 |
| covertype_50k | 10 | 3 | 8,189 | 1,244 | 60 | 3.2 | 1,307 | 6.58 | 6.26 | 1,619 | 1.302 | 77.19 | 77.19 | 77.19 | 20.1 | 27.3 | 118.0 |
| covertype_200k | 10 | 3 | 32,845 | 4,965 | 60 | 9.9 | 5,035 | 6.61 | 6.52 | 6,474 | 1.304 | 85.23 | 85.23 | 85.23 | 68.8 | 96.9 | 179.0 |
| covertype | 10 | 3 | 95,286 | 14,420 | 59 | 28.3 | 14,507 | 6.61 | 6.57 | 18,818 | 1.305 | 90.82 | 90.81 | 90.82 | 144.6 | 273.8 | 356.2 |

GPU init_ms over all 42 GPU runs: min 55.9, median 59.0, max 61.9

## F. Batch x width sweep, BLACK-OUT: RTX 4070 vs i7-14700K, 1 core (gpu_sweep_BLACK-OUT.csv; covertype_200k; run=full; median of reps): CPU ms/epoch / GPU ms/epoch (CPU/GPU)

| hidden | batch 8 | batch 32 | batch 128 | batch 512 | batch 2048 |
|---|---|---|---|---|---|
| 16 | 22 / 1,648 (0.01×) | 20 / 441 (0.04×) | 19 / 125 (0.15×) | 18 / 60 (0.31×) | 19 / 45 (0.41×) |
| 64 | 69 / 1,739 (0.04×) | 58 / 455 (0.13×) | 56 / 132 (0.43×) | 59 / 62 (0.96×) | 59 / 46 (1.30×) |
| 256 | 260 / 1,832 (0.14×) | 226 / 483 (0.47×) | 229 / 156 (1.47×) | 232 / 67 (3.48×) | 267 / 50 (5.31×) |
| 1024 | 1,149 / 3,058 (0.38×) | 939 / 800 (1.17×) | 991 / 248 (4.00×) | 1,069 / 95 (11.21×) | 1,571 / 64 (24.63×) |

## F. Batch x width sweep, ubuntu: Jetson Orin Nano Super vs Jetson ARM CPU, 1 core (gpu_sweep_ubuntu.csv; covertype_200k; run=full; median of reps): CPU ms/epoch / GPU ms/epoch (CPU/GPU)

| hidden | batch 8 | batch 32 | batch 128 | batch 512 | batch 2048 |
|---|---|---|---|---|---|
| 16 | 116 / 1,761 (0.07×) | 100 / 507 (0.20×) | 96 / 197 (0.49×) | 97 / 115 (0.85×) | 99 / 96 (1.03×) |
| 64 | 347 / 1,980 (0.18×) | 298 / 557 (0.53×) | 286 / 212 (1.35×) | 301 / 119 (2.52×) | 308 / 114 (2.70×) |
| 256 | 1,306 / 2,745 (0.48×) | 1,109 / 757 (1.46×) | 1,092 / 271 (4.02×) | 1,073 / 146 (7.35×) | 1,117 / 210 (5.31×) |
| 1024 | 5,105 / 5,752 (0.89×) | 4,628 / 1,559 (2.97×) | 4,446 / 541 (8.22×) | 4,350 / 401 (10.84×) | 5,517 / 333 (16.59×) |

## G. Kernel breakdown, BLACK-OUT: RTX 4070 vs i7-14700K, 1 core (gpu_kernels_BLACK-OUT.csv; run=full; one epoch of the tuned covertype_200k config)

| op | CPU ms | GPU fast ms | GPU exact ms | GPU fast GFLOP/s | % of peak |
|---|---|---|---|---|---|
| activation_bwd | 3.8 | 10.2 | 11.0 | 10.53 | 0.03 |
| activation_fwd | 116.1 | 10.4 | 19.2 | 5.16 | 0.02 |
| bias_add | 2.7 | 14.4 | 15.4 | 3.8 | 0.01 |
| column_sum | 2.8 | 28.7 | 28.7 | 1.91 | 0.01 |
| gather | 4.6 | 8.1 | 8.4 | 0.0 | 0.0 |
| matmul | 118.8 | 65.6 | 65.8 | 173.15 | 0.56 |
| matmul_a_bt | 336.9 | 43.2 | 35.8 | 218.17 | 0.71 |
| matmul_at_b | 128.1 | 77.8 | 77.8 | 146.07 | 0.48 |
| output_error | 0.1 | 3.5 | 3.4 | 0.55 | 0.0 |
| sgd_update | 5.8 | 29.1 | 29.9 | 4.62 | 0.02 |
| softmax | 2.1 | 4.6 | 6.4 | 0.64 | 0.0 |
| targets | 0.2 | 3.6 | 3.6 | 0.0 | 0.0 |

TOTAL_untimed_epoch cpu: 723.6 ms (train_ms of the same epoch without per-op timing; sum of op times = 722.0 ms)

TOTAL_untimed_epoch gpu_fast: 288.6 ms (train_ms of the same epoch without per-op timing; sum of op times = 299.3 ms)

TOTAL_untimed_epoch gpu_exact: 296.2 ms (train_ms of the same epoch without per-op timing; sum of op times = 305.6 ms)

GPU fast: the three GEMM ops take 186.6 ms of 299.3 ms summed op time (62.3%)
CPU: matmul_a_bt 336.9 ms of 722.0 ms summed op time (46.7%)

GEMM micro-benchmark:

| shape | impl | ms | GFLOP/s | % of peak | note |
|---|---|---|---|---|---|
| fwd_in_54x128_b128 | fnn_tiled | 0.00944 | 187.5 | 0.6 | max \|fnn - cublas\| = 8.34e-07 |
| fwd_in_54x128_b128 | cublas | 0.01101 | 160.7 | 0.5 | max \|fnn - cublas\| = 8.34e-07 |
| fwd_hid_128x128_b128 | fnn_tiled | 0.01593 | 263.2 | 0.9 | max \|fnn - cublas\| = 1.91e-06 |
| fwd_hid_128x128_b128 | cublas | 0.00696 | 602.9 | 2.0 | max \|fnn - cublas\| = 1.91e-06 |
| fwd_out_128x7_b128 | fnn_tiled | 0.01586 | 14.5 | 0.0 | max \|fnn - cublas\| = 1.13e-06 |
| fwd_out_128x7_b128 | cublas | 0.01093 | 21.0 | 0.1 | max \|fnn - cublas\| = 1.13e-06 |
| grad_54x128_b128 | fnn_tiled | 0.01560 | 113.4 | 0.4 | max \|fnn - cublas\| = 1.19e-06 |
| grad_54x128_b128 | cublas | 0.01093 | 161.9 | 0.5 | max \|fnn - cublas\| = 1.19e-06 |
| grad_128x128_b128 | fnn_tiled | 0.01586 | 264.5 | 0.9 | max \|fnn - cublas\| = 1.91e-06 |
| grad_128x128_b128 | cublas | 0.00627 | 669.3 | 2.2 | max \|fnn - cublas\| = 1.91e-06 |
| backprop_128x128_b128 | fnn_tiled | 0.01588 | 264.2 | 0.9 | max \|fnn - cublas\| = 1.91e-06 |
| backprop_128x128_b128 | cublas | 0.00642 | 653.2 | 2.1 | max \|fnn - cublas\| = 1.91e-06 |
| square_512 | fnn_tiled | 0.07037 | 3814.6 | 12.4 | max \|fnn - cublas\| = 8.11e-06 |
| square_512 | cublas | 0.02596 | 10339.6 | 33.6 | max \|fnn - cublas\| = 8.11e-06 |
| square_1024 | fnn_tiled | 0.35009 | 6134.1 | 20.0 | max \|fnn - cublas\| = 1.53e-05 |
| square_1024 | cublas | 0.13355 | 16080.5 | 52.3 | max \|fnn - cublas\| = 1.53e-05 |
| square_2048 | fnn_tiled | 2.48054 | 6925.8 | 22.5 | max \|fnn - cublas\| = 4.20e-05 |
| square_2048 | cublas | 0.87699 | 19589.5 | 63.7 | max \|fnn - cublas\| = 4.20e-05 |
| square_4096 | fnn_tiled | 19.72967 | 6966.1 | 22.7 | max \|fnn - cublas\| = 1.07e-04 |
| square_4096 | cublas | 6.02598 | 22807.7 | 74.2 | max \|fnn - cublas\| = 1.07e-04 |

## G. Kernel breakdown, ubuntu: Jetson Orin Nano Super vs Jetson ARM CPU, 1 core (gpu_kernels_ubuntu.csv; run=full; one epoch of the tuned covertype_200k config)

| op | CPU ms | GPU fast ms | GPU exact ms | GPU fast GFLOP/s | % of peak |
|---|---|---|---|---|---|
| activation_bwd | 20.3 | 28.9 | 28.7 | 3.72 | 0.18 |
| activation_fwd | 434.8 | 29.4 | 130.2 | 1.83 | 0.09 |
| bias_add | 13.8 | 42.2 | 41.5 | 1.3 | 0.06 |
| column_sum | 11.4 | 61.9 | 61.8 | 0.88 | 0.04 |
| gather | 22.8 | 21.2 | 21.5 | 0.0 | 0.0 |
| matmul | 1032.3 | 145.2 | 144.7 | 78.25 | 3.75 |
| matmul_a_bt | 932.9 | 94.8 | 113.0 | 99.44 | 4.76 |
| matmul_at_b | 982.8 | 169.4 | 169.8 | 67.07 | 3.21 |
| output_error | 0.5 | 8.9 | 8.9 | 0.22 | 0.01 |
| sgd_update | 27.0 | 74.3 | 73.8 | 1.81 | 0.09 |
| softmax | 8.0 | 10.6 | 16.6 | 0.28 | 0.01 |
| targets | 0.4 | 9.0 | 9.1 | 0.0 | 0.0 |

TOTAL_untimed_epoch cpu: 3476.0 ms (train_ms of the same epoch without per-op timing; sum of op times = 3487.0 ms)

TOTAL_untimed_epoch gpu_fast: 546.4 ms (train_ms of the same epoch without per-op timing; sum of op times = 695.9 ms)

TOTAL_untimed_epoch gpu_exact: 670.7 ms (train_ms of the same epoch without per-op timing; sum of op times = 819.5 ms)

GPU fast: the three GEMM ops take 409.4 ms of 695.9 ms summed op time (58.8%)
CPU: matmul_a_bt 932.9 ms of 3487.0 ms summed op time (26.8%)

GEMM micro-benchmark:

| shape | impl | ms | GFLOP/s | % of peak | note |
|---|---|---|---|---|---|
| fwd_in_54x128_b128 | fnn_tiled | 0.01741 | 101.6 | 4.9 | max \|fnn - cublas\| = 0.00e+00 |
| fwd_in_54x128_b128 | cublas | 0.01038 | 170.5 | 8.2 | max \|fnn - cublas\| = 0.00e+00 |
| fwd_hid_128x128_b128 | fnn_tiled | 0.03315 | 126.5 | 6.1 | max \|fnn - cublas\| = 1.91e-06 |
| fwd_hid_128x128_b128 | cublas | 0.01256 | 334.0 | 16.0 | max \|fnn - cublas\| = 1.91e-06 |
| fwd_out_128x7_b128 | fnn_tiled | 0.03276 | 7.0 | 0.3 | max \|fnn - cublas\| = 1.07e-06 |
| fwd_out_128x7_b128 | cublas | 0.01065 | 21.5 | 1.0 | max \|fnn - cublas\| = 1.07e-06 |
| grad_54x128_b128 | fnn_tiled | 0.03270 | 54.1 | 2.6 | max \|fnn - cublas\| = 1.01e-06 |
| grad_54x128_b128 | cublas | 0.01391 | 127.2 | 6.1 | max \|fnn - cublas\| = 1.01e-06 |
| grad_128x128_b128 | fnn_tiled | 0.03315 | 126.5 | 6.1 | max \|fnn - cublas\| = 1.91e-06 |
| grad_128x128_b128 | cublas | 0.01345 | 311.9 | 14.9 | max \|fnn - cublas\| = 1.91e-06 |
| backprop_128x128_b128 | fnn_tiled | 0.03317 | 126.5 | 6.1 | max \|fnn - cublas\| = 1.91e-06 |
| backprop_128x128_b128 | cublas | 0.01256 | 334.0 | 16.0 | max \|fnn - cublas\| = 1.91e-06 |
| square_512 | fnn_tiled | 0.45323 | 592.3 | 28.4 | max \|fnn - cublas\| = 8.11e-06 |
| square_512 | cublas | 0.23671 | 1134.0 | 54.3 | max \|fnn - cublas\| = 8.11e-06 |
| square_1024 | fnn_tiled | 3.44272 | 623.8 | 29.9 | max \|fnn - cublas\| = 0.00e+00 |
| square_1024 | cublas | 1.64662 | 1304.2 | 62.4 | max \|fnn - cublas\| = 0.00e+00 |
| square_2048 | fnn_tiled | 27.91302 | 615.5 | 29.5 | max \|fnn - cublas\| = 3.53e-05 |
| square_2048 | cublas | 12.87767 | 1334.1 | 63.9 | max \|fnn - cublas\| = 3.53e-05 |
| square_4096 | fnn_tiled | 212.79271 | 645.9 | 30.9 | max \|fnn - cublas\| = 1.07e-04 |
| square_4096 | cublas | 106.28589 | 1293.1 | 61.9 | max \|fnn - cublas\| = 1.07e-04 |

## H. Sanity runs, time per epoch (results/sanity.csv, results/sanity_sklearn.csv)

| dataset | fnn epochs | fnn train ms | fnn ms/epoch | sklearn epochs | sklearn fit ms | sklearn ms/epoch | sklearn/fnn per epoch |
|---|---|---|---|---|---|---|---|
| mushroom | 50 | 134.1 | 2.7 | 9 | 149.2 | 16.6 | 6.2 |
| chess | 35 | 29.9 | 0.9 | 16 | 98.6 | 6.2 | 7.2 |
| connect4 | 30 | 960.2 | 32.0 | 24 | 3304.3 | 137.7 | 4.3 |
| adult | 14 | 215.1 | 15.4 | 8 | 760.5 | 95.1 | 6.2 |
| covertype_50k | 41 | 572.7 | 14.0 | 29 | 2615.4 | 90.2 | 6.5 |
| covertype_200k | 29 | 1661.4 | 57.3 | 28 | 10218.2 | 364.9 | 6.4 |
| covertype | 15 | 2518.1 | 167.9 | 18 | 19581.9 | 1087.9 | 6.5 |

## I. Peak memory MB per classifier (results/comparison_table.csv, peak_rss_kb_mean / 1024)

| dataset | fnn_sanity | fnn_tuned | dtree_best | sk_mlp | logreg | nb | knn | rf | dt_gini |
|---|---|---|---|---|---|---|---|---|---|
| mushroom | 9.6 | 9.6 | 5.1 | 175.9 | 176.0 | 168.5 | 179.5 | 179.5 | 179.6 |
| chess | 6.7 | 9.9 | 4.8 | 163.3 | 163.6 | 166.8 | 169.9 | 171.7 | 170.0 |
| connect4 | 50.7 | 52.0 | 23.8 | 354.2 | 354.0 | 273.3 | 355.7 | 586.9 | 356.0 |
| adult | 31.3 | 31.3 | 14.4 | 264.9 | 264.7 | 201.1 | 254.2 | 353.6 | 254.3 |
| covertype_50k | 28.1 | 28.1 | 37.8 | 254.9 | 254.7 | 350.3 | 270.4 | 428.8 | 264.0 |
| covertype_200k | 97.8 | 97.9 | 129.7 | 535.6 | 536.2 | 909.6 | 587.3 | 1,147.2 | 561.7 |
| covertype | 273.4 | 273.4 | 361.3 | 1,024.3 | 1,018.7 | 2,091.7 | 1,097.9 | 2,286.1 | 1,083.3 |

## J. Both GPU hosts side by side (gpu_BLACK-OUT.csv, gpu_ubuntu.csv; run=full; train ms, median of 3; GPU = fast mode)

BLACK-OUT = RTX 4070 + i7-14700K, 1 core; ubuntu = Jetson Orin Nano Super + Jetson ARM CPU, 1 core. Speedup = CPU / GPU on the same host. 'Jetson/desktop' = Jetson time / desktop time (how much slower the Jetson's part is). Jetson speedup / desktop speedup = (CPU ratio) / (GPU ratio).

| dataset | i7 CPU ms | RTX 4070 ms | speedup | Jetson CPU ms | Orin GPU ms | speedup | CPU Jetson/desktop | GPU Jetson/desktop | Jetson speedup / desktop speedup |
|---|---|---|---|---|---|---|---|---|---|
| mushroom | 24 | 163 | 0.15 | 176 | 224 | 0.79 | 7.36 | 1.37 | 5.37 |
| chess | 163 | 387 | 0.42 | 364 | 570 | 0.64 | 2.23 | 1.47 | 1.51 |
| connect4 | 5,869 | 1,154 | 5.08 | 42,655 | 2,696 | 15.82 | 7.27 | 2.34 | 3.11 |
| adult | 525 | 320 | 1.64 | 3,643 | 623 | 5.85 | 6.94 | 1.95 | 3.57 |
| covertype_50k | 1,704 | 644 | 2.65 | 8,189 | 1,244 | 6.58 | 4.80 | 1.93 | 2.49 |
| covertype_200k | 5,294 | 2,559 | 2.07 | 32,845 | 4,965 | 6.61 | 6.20 | 1.94 | 3.20 |
| covertype | 19,825 | 7,339 | 2.70 | 95,286 | 14,420 | 6.61 | 4.81 | 1.96 | 2.45 |

Batch x width (covertype_200k): smallest batch at which the GPU is faster than the same host's CPU (speedup > 1), per width:

| hidden | RTX 4070 | Jetson Orin Nano Super |
|---|---|---|
| 16 | never | batch 2048 (1.03×) |
| 64 | batch 2048 (1.30×) | batch 128 (1.35×) |
| 256 | batch 128 (1.47×) | batch 32 (1.46×) |
| 1024 | batch 32 (1.17×) | batch 32 (2.97×) |

Sweep, Jetson/desktop time ratio per cell (CPU ratio ; GPU ratio):

| hidden | batch 8 | batch 32 | batch 128 | batch 512 | batch 2048 |
|---|---|---|---|---|---|
| 16 | 5.19 ; 1.07 | 5.08 ; 1.15 | 5.07 ; 1.58 | 5.33 ; 1.93 | 5.36 ; 2.13 |
| 64 | 5.07 ; 1.14 | 5.13 ; 1.22 | 5.11 ; 1.61 | 5.11 ; 1.94 | 5.21 ; 2.50 |
| 256 | 5.02 ; 1.50 | 4.91 ; 1.57 | 4.77 ; 1.75 | 4.62 ; 2.19 | 4.18 ; 4.17 |
| 1024 | 4.44 ; 1.88 | 4.93 ; 1.95 | 4.49 ; 2.18 | 4.07 ; 4.21 | 3.51 ; 5.22 |

GPU ms per training step at batch 8 (ms/epoch / ceil(140,000 / 8) steps; covertype_200k train rows from results/dataset_stats.csv):

- hidden 16: RTX 4070 94.2 µs, Jetson Orin Nano Super 100.6 µs per step (17,500 steps)
- hidden 64: RTX 4070 99.4 µs, Jetson Orin Nano Super 113.2 µs per step (17,500 steps)
- hidden 256: RTX 4070 104.7 µs, Jetson Orin Nano Super 156.9 µs per step (17,500 steps)
- hidden 1024: RTX 4070 174.8 µs, Jetson Orin Nano Super 328.7 µs per step (17,500 steps)

Kernel breakdown, Jetson/desktop time ratios (gpu_kernels_*.csv, run=full):

| op | CPU Jetson/desktop | GPU fast Jetson/desktop | exact - fast ms, desktop | exact - fast ms, Jetson | exact/fast, desktop | exact/fast, Jetson |
|---|---|---|---|---|---|---|
| TOTAL_untimed_epoch | 4.80 | 1.89 | +7.6 | +124.3 | 1.03 | 1.23 |
| activation_bwd | 5.29 | 2.83 | +0.8 | -0.3 | 1.08 | 0.99 |
| activation_fwd | 3.75 | 2.82 | +8.8 | +100.7 | 1.85 | 4.42 |
| bias_add | 5.09 | 2.93 | +1.0 | -0.6 | 1.07 | 0.98 |
| column_sum | 4.04 | 2.16 | +0.0 | -0.1 | 1.00 | 1.00 |
| gather | 4.99 | 2.61 | +0.3 | +0.3 | 1.04 | 1.01 |
| matmul | 8.69 | 2.21 | +0.2 | -0.5 | 1.00 | 1.00 |
| matmul_a_bt | 2.77 | 2.19 | -7.4 | +18.2 | 0.83 | 1.19 |
| matmul_at_b | 7.67 | 2.18 | +0.0 | +0.4 | 1.00 | 1.00 |
| output_error | 3.69 | 2.52 | -0.1 | -0.0 | 0.97 | 1.00 |
| sgd_update | 4.64 | 2.55 | +0.8 | -0.5 | 1.03 | 0.99 |
| softmax | 3.85 | 2.32 | +1.8 | +6.0 | 1.39 | 1.56 |
| targets | 2.54 | 2.50 | -0.0 | +0.0 | 0.99 | 1.00 |

FP32 peak (from the GPU line, peak_gflops column): RTX 4070 30,735, Jetson Orin Nano Super 2,089 GFLOP/s; ratio 14.7

GEMM micro-benchmark, both hosts (GFLOP/s and % of own peak; cuBLAS/fnn = cuBLAS GFLOP/s / fnn GFLOP/s):

| shape | RTX 4070 fnn | RTX 4070 cuBLAS | cuBLAS/fnn | Jetson Orin Nano Super fnn | Jetson Orin Nano Super cuBLAS | cuBLAS/fnn |
|---|---|---|---|---|---|---|
| fwd_in_54x128_b128 | 187.5 (0.6%) | 160.7 (0.5%) | 0.86 | 101.6 (4.9%) | 170.5 (8.2%) | 1.68 |
| fwd_hid_128x128_b128 | 263.2 (0.9%) | 602.9 (2.0%) | 2.29 | 126.5 (6.1%) | 334.0 (16.0%) | 2.64 |
| fwd_out_128x7_b128 | 14.5 (0.0%) | 21.0 (0.1%) | 1.45 | 7.0 (0.3%) | 21.5 (1.0%) | 3.07 |
| grad_54x128_b128 | 113.4 (0.4%) | 161.9 (0.5%) | 1.43 | 54.1 (2.6%) | 127.2 (6.1%) | 2.35 |
| grad_128x128_b128 | 264.5 (0.9%) | 669.3 (2.2%) | 2.53 | 126.5 (6.1%) | 311.9 (14.9%) | 2.47 |
| backprop_128x128_b128 | 264.2 (0.9%) | 653.2 (2.1%) | 2.47 | 126.5 (6.1%) | 334.0 (16.0%) | 2.64 |
| square_512 | 3,814.6 (12.4%) | 10,339.6 (33.6%) | 2.71 | 592.3 (28.4%) | 1,134.0 (54.3%) | 1.91 |
| square_1024 | 6,134.1 (20.0%) | 16,080.5 (52.3%) | 2.62 | 623.8 (29.9%) | 1,304.2 (62.4%) | 2.09 |
| square_2048 | 6,925.8 (22.5%) | 19,589.5 (63.7%) | 2.83 | 615.5 (29.5%) | 1,334.1 (63.9%) | 2.17 |
| square_4096 | 6,966.1 (22.7%) | 22,807.7 (74.2%) | 3.27 | 645.9 (30.9%) | 1,293.1 (61.9%) | 2.00 |

## K. tegrastats during the Jetson session (results/tegrastats_ubuntu.log, 1 s interval)

Fields used: `RAM used/totalMB` (RAM in use, MB), `SWAP used/totalMB`, `GR3D_FREQ n%` (GPU busy share reported by tegrastats), `VDD_IN cur mW/avg mW` (board input power; the first, instantaneous value), and the `@MHz` of each core in `CPU [...]`.

Log: 2835 samples, 2026-12-03 14:40:05 to 2026-12-03 15:27:34. Full benchmark window: 15:01:56 to 15:26:21 (start from the log's date line, length 0h24m25s from its last line).

- first sample, before any test (1 samples): RAM used min 4,085 / median 4,085 / max 4,085 of 7,607 MB (max at 14:40:05); swap max 2 MB; GR3D_FREQ min 0% / median 0% / max 0%, 0% of samples >= 90%, 100% at 0%; VDD_IN min 7.4 / median 7.4 / max 7.4 W (max at 14:40:05); CPU clocks seen: 1728 MHz
- whole log (2835 samples): RAM used min 3,918 / median 4,387 / max 4,805 of 7,607 MB (max at 15:26:21); swap max 2 MB; GR3D_FREQ min 0% / median 0% / max 99%, 12% of samples >= 90%, 81% at 0%; VDD_IN min 7.3 / median 8.4 / max 16.1 W (max at 15:26:19); CPU clocks seen: 1728 MHz
- full benchmark (1458 samples): RAM used min 4,323 / median 4,489 / max 4,805 of 7,607 MB (max at 15:26:21); swap max 2 MB; GR3D_FREQ min 0% / median 0% / max 99%, 21% of samples >= 90%, 74% at 0%; VDD_IN min 8.2 / median 8.4 / max 16.1 W (max at 15:26:19); CPU clocks seen: 1728 MHz

GR3D_FREQ during individual GPU runs of the full benchmark (samples inside the run):

- e2e covertype, gpu_fast and gpu_exact, 3 reps each: 108 samples, GR3D_FREQ min 0% / median 95% / max 98%; VDD_IN median 9.5 W
- sweep, batch 8, GPU, all widths and reps (launch-bound regime): 97 samples, GR3D_FREQ min 0% / median 93% / max 96%; VDD_IN median 8.7 W
- sweep, hidden 1024, batch 32, GPU, 3 reps: 12 samples, GR3D_FREQ min 96% / median 96% / max 96%; VDD_IN median 9.6 W
- e2e covertype, CPU, 3 reps: 309 samples, GR3D_FREQ max 19%; VDD_IN median 8.4 W
