# Test-set replicates: mean +- 95 % CI over n replicates (MEASURED)

rep0 = data/testset (seeds 100-113); rep1/rep2 = seeds 1000*rep+100+i with jittered band/crack geometry.
T10 rows use the re-rendered T10 (generator edge fix, 2026-12-16) for all three replicates.
Displacement RMSE in px, runtime in ms per frame (CPU, contended when several jobs ran).

| case | method | n | RMSE all | RMSE smooth | RMSE band | ms/frame | subsets |
|---|---|---|---|---|---|---|---|
| T01_uniform | ai_dic_scan | 1 | 0.0310 | 0.0310 | 0.0307 | 267 | 0.00 |
| T01_uniform | dis_flow_scan | 3 | 0.0356 +- 0.0036 | 0.0356 +- 0.0037 | 0.0377 +- 0.0036 | 17 +- 3 | 0.00 +- 0.00 |
| T01_uniform | full_dic_warm_scan | 3 | 0.0093 +- 0.0022 | 0.0093 +- 0.0022 | 0.0091 +- 0.0021 | 1401 +- 53 | 1.00 +- 0.00 |
| T01_uniform | gp_dic_flowprior_scan | 3 | 0.0088 +- 0.0018 | 0.0089 +- 0.0018 | 0.0088 +- 0.0017 | 411 +- 12 | 0.17 +- 0.00 |
| T01_uniform | gp_dic_flowprior_raw_scan | 3 | 0.0088 +- 0.0018 | 0.0089 +- 0.0018 | 0.0088 +- 0.0017 | 373 +- 29 | 0.17 +- 0.00 |
| T01_uniform | mixed_flow_scan | 1 | 0.0111 | 0.0113 | 0.0104 | 440 | 0.07 |
| T02_band | ai_dic_scan | 1 | 0.0374 | 0.0310 | 0.0608 | 219 | 0.00 |
| T02_band | dis_flow_scan | 3 | 0.0490 +- 0.0037 | 0.0351 +- 0.0032 | 0.1000 +- 0.0064 | 18 +- 8 | 0.00 +- 0.00 |
| T02_band | full_dic_warm_scan | 3 | 0.0478 +- 0.0027 | 0.0097 +- 0.0017 | 0.1407 +- 0.0108 | 1456 +- 44 | 1.00 +- 0.00 |
| T02_band | gp_dic_flowprior_scan | 3 | 0.0368 +- 0.0011 | 0.0133 +- 0.0011 | 0.1038 +- 0.0042 | 562 +- 19 | 0.30 +- 0.01 |
| T02_band | gp_dic_flowprior_raw_scan | 3 | 0.0357 +- 0.0008 | 0.0132 +- 0.0011 | 0.1002 +- 0.0029 | 593 +- 20 | 0.30 +- 0.00 |
| T02_band | mixed_flow_scan | 1 | 0.0254 | 0.0114 | 0.0654 | 421 | 0.16 |
| T03_crack | ai_dic_scan | 1 | 0.0324 | 0.0325 | 0.0315 | 218 | 0.00 |
| T03_crack | dis_flow_scan | 3 | 0.0353 +- 0.0012 | 0.0351 +- 0.0006 | 0.0381 +- 0.0062 | 16 +- 10 | 0.00 +- 0.00 |
| T03_crack | full_dic_warm_scan | 3 | 0.0099 +- 0.0002 | 0.0099 +- 0.0002 | 0.0100 +- 0.0006 | 1402 +- 81 | 1.00 +- 0.00 |
| T03_crack | gp_dic_flowprior_scan | 3 | 0.0109 +- 0.0011 | 0.0111 +- 0.0013 | 0.0107 +- 0.0007 | 406 +- 56 | 0.20 +- 0.00 |
| T03_crack | gp_dic_flowprior_raw_scan | 3 | 0.0109 +- 0.0006 | 0.0111 +- 0.0007 | 0.0106 +- 0.0005 | 422 +- 35 | 0.20 +- 0.00 |
| T03_crack | mixed_flow_scan | 1 | 0.0121 | 0.0123 | 0.0119 | 435 | 0.08 |
| T04_combined | ai_dic_scan | 1 | 0.0385 | 0.0321 | 0.0622 | 284 | 0.00 |
| T04_combined | dis_flow_scan | 3 | 0.0496 +- 0.0029 | 0.0355 +- 0.0028 | 0.0994 +- 0.0100 | 20 +- 7 | 0.00 +- 0.00 |
| T04_combined | full_dic_warm_scan | 3 | 0.0481 +- 0.0048 | 0.0105 +- 0.0023 | 0.1368 +- 0.0132 | 1535 +- 318 | 1.00 +- 0.00 |
| T04_combined | gp_dic_flowprior_scan | 3 | 0.0377 +- 0.0004 | 0.0141 +- 0.0012 | 0.1031 +- 0.0030 | 600 +- 19 | 0.32 +- 0.01 |
| T04_combined | gp_dic_flowprior_raw_scan | 3 | 0.0365 +- 0.0003 | 0.0139 +- 0.0011 | 0.0996 +- 0.0025 | 668 +- 21 | 0.32 +- 0.01 |
| T04_combined | mixed_flow_scan | 1 | 0.0278 | 0.0158 | 0.0659 | 480 | 0.18 |
| T05_noise_high | ai_dic_scan | 1 | 0.0528 | 0.0469 | 0.0755 | 305 | 0.00 |
| T05_noise_high | dis_flow_scan | 3 | 0.0578 +- 0.0029 | 0.0436 +- 0.0026 | 0.1093 +- 0.0044 | 18 +- 7 | 0.00 +- 0.00 |
| T05_noise_high | full_dic_warm_scan | 3 | 0.0592 +- 0.0006 | 0.0276 +- 0.0021 | 0.1453 +- 0.0042 | 2054 +- 192 | 1.00 +- 0.00 |
| T05_noise_high | gp_dic_flowprior_scan | 3 | 0.0481 +- 0.0036 | 0.0287 +- 0.0028 | 0.1100 +- 0.0056 | 832 +- 27 | 0.36 +- 0.02 |
| T05_noise_high | gp_dic_flowprior_raw_scan | 3 | 0.0470 +- 0.0040 | 0.0287 +- 0.0029 | 0.1064 +- 0.0069 | 873 +- 43 | 0.36 +- 0.02 |
| T05_noise_high | mixed_flow_scan | 1 | 0.0470 | 0.0326 | 0.0953 | 1062 | 0.57 |
| T06_blur_focus | ai_dic_scan | 1 | 0.0438 | 0.0362 | 0.0747 | 245 | 0.00 |
| T06_blur_focus | dis_flow_scan | 3 | 0.0538 +- 0.0027 | 0.0335 +- 0.0009 | 0.1212 +- 0.0070 | 17 +- 8 | 0.00 +- 0.00 |
| T06_blur_focus | full_dic_warm_scan | 3 | 0.0503 +- 0.0025 | 0.0208 +- 0.0019 | 0.1392 +- 0.0030 | 1749 +- 158 | 1.00 +- 0.00 |
| T06_blur_focus | gp_dic_flowprior_scan | 3 | 0.0422 +- 0.0026 | 0.0200 +- 0.0011 | 0.1148 +- 0.0093 | 781 +- 131 | 0.34 +- 0.01 |
| T06_blur_focus | gp_dic_flowprior_raw_scan | 3 | 0.0411 +- 0.0026 | 0.0199 +- 0.0014 | 0.1111 +- 0.0090 | 800 +- 12 | 0.34 +- 0.01 |
| T06_blur_focus | mixed_flow_scan | 1 | 0.0472 | 0.0322 | 0.1101 | 621 | 0.22 |
| T07_brightness | ai_dic_scan | 1 | 0.0401 | 0.0326 | 0.0686 | 277 | 0.00 |
| T07_brightness | dis_flow_scan | 3 | 0.0727 +- 0.0034 | 0.0579 +- 0.0042 | 0.1361 +- 0.0067 | 18 +- 5 | 0.00 +- 0.00 |
| T07_brightness | full_dic_warm_scan | 3 | 0.0491 +- 0.0002 | 0.0149 +- 0.0053 | 0.1389 +- 0.0056 | 1548 +- 193 | 1.00 +- 0.00 |
| T07_brightness | gp_dic_flowprior_scan | 3 | 0.0465 +- 0.0048 | 0.0176 +- 0.0029 | 0.1295 +- 0.0119 | 674 +- 130 | 0.33 +- 0.01 |
| T07_brightness | gp_dic_flowprior_raw_scan | 3 | 0.0450 +- 0.0042 | 0.0174 +- 0.0026 | 0.1247 +- 0.0103 | 709 +- 59 | 0.33 +- 0.01 |
| T07_brightness | mixed_flow_scan | 1 | 0.0347 | 0.0174 | 0.0880 | 591 | 0.18 |
| T08_sem_drift_scan | ai_dic_scan | 1 | 0.0865 | 0.0824 | 0.1008 | 304 | 0.00 |
| T08_sem_drift_scan | dis_flow_scan | 3 | 0.0883 +- 0.0148 | 0.0783 +- 0.0144 | 0.1285 +- 0.0088 | 18 +- 9 | 0.00 +- 0.00 |
| T08_sem_drift_scan | full_dic_warm_scan | 3 | 0.0919 +- 0.0145 | 0.0676 +- 0.0133 | 0.1665 +- 0.0097 | 1783 +- 228 | 1.00 +- 0.00 |
| T08_sem_drift_scan | gp_dic_flowprior_scan | 3 | 0.0832 +- 0.0130 | 0.0700 +- 0.0121 | 0.1320 +- 0.0067 | 716 +- 129 | 0.35 +- 0.11 |
| T08_sem_drift_scan | gp_dic_flowprior_raw_scan | 3 | 0.0826 +- 0.0131 | 0.0701 +- 0.0122 | 0.1296 +- 0.0065 | 746 +- 128 | 0.35 +- 0.11 |
| T08_sem_drift_scan | mixed_flow_scan | 1 | 0.0810 | 0.0740 | 0.1056 | 611 | 0.35 |
| T09_pattern_loss | ai_dic_scan | 1 | 0.0479 | 0.0459 | 0.0624 | 271 | 0.00 |
| T09_pattern_loss | dis_flow_scan | 3 | 0.0610 +- 0.0311 | 0.0525 +- 0.0384 | 0.1001 +- 0.0061 | 20 +- 16 | 0.00 +- 0.00 |
| T09_pattern_loss | full_dic_warm_scan | 3 | 0.0741 +- 0.0193 | 0.0517 +- 0.0263 | 0.1393 +- 0.0087 | 1577 +- 132 | 1.00 +- 0.00 |
| T09_pattern_loss | gp_dic_flowprior_scan | 3 | 0.0484 +- 0.0090 | 0.0369 +- 0.0150 | 0.1030 +- 0.0027 | 629 +- 104 | 0.33 +- 0.01 |
| T09_pattern_loss | gp_dic_flowprior_raw_scan | 3 | 0.0479 +- 0.0095 | 0.0369 +- 0.0154 | 0.1002 +- 0.0031 | 640 +- 18 | 0.33 +- 0.00 |
| T09_pattern_loss | mixed_flow_scan | 1 | 0.0479 | 0.0428 | 0.0668 | 563 | 0.19 |
| T10_large_deformation | ai_dic_scan | 3 | 0.3628 +- 0.0286 | 0.3744 +- 0.0337 | 0.4253 +- 0.1399 | 786 +- 435 | 0.00 +- 0.00 |
| T10_large_deformation | dis_flow_scan | 3 | 0.2149 +- 0.0620 | 0.2085 +- 0.0790 | 0.3113 +- 0.0200 | 16 +- 4 | 0.00 +- 0.00 |
| T10_large_deformation | full_dic_warm_scan | 3 | 20.2241 +- 17.9940 | 22.5711 +- 20.1543 | 0.4844 +- 0.0870 | 2212 +- 445 | 1.00 +- 0.00 |
| T10_large_deformation | gp_dic_flowprior_scan | 3 | 0.2059 +- 0.0692 | 0.1924 +- 0.0921 | 0.3374 +- 0.0381 | 1506 +- 493 | 0.92 +- 0.00 |
| T10_large_deformation | gp_dic_flowprior_raw_scan | 3 | 0.1692 +- 0.0621 | 0.1643 +- 0.0750 | 0.2229 +- 0.0177 | 1542 +- 87 | 0.92 +- 0.00 |
| T10_large_deformation | mixed_flow_scan | 3 | 0.7226 +- 0.3328 | 0.7908 +- 0.3732 | 0.3852 +- 0.0565 | 865 +- 253 | 0.35 +- 0.01 |
| T11_fine_speckle | ai_dic_scan | 1 | 0.0287 | 0.0246 | 0.0444 | 283 | 0.00 |
| T11_fine_speckle | dis_flow_scan | 3 | 0.0679 +- 0.0090 | 0.0568 +- 0.0089 | 0.1090 +- 0.0073 | 20 +- 9 | 0.00 +- 0.00 |
| T11_fine_speckle | full_dic_warm_scan | 3 | 0.0445 +- 0.0016 | 0.0061 +- 0.0017 | 0.1319 +- 0.0081 | 1485 +- 269 | 1.00 +- 0.00 |
| T11_fine_speckle | gp_dic_flowprior_scan | 3 | 0.0294 +- 0.0019 | 0.0127 +- 0.0005 | 0.0795 +- 0.0041 | 593 +- 87 | 0.31 +- 0.00 |
| T11_fine_speckle | gp_dic_flowprior_raw_scan | 3 | 0.0292 +- 0.0020 | 0.0126 +- 0.0004 | 0.0791 +- 0.0044 | 623 +- 2 | 0.31 +- 0.01 |
| T11_fine_speckle | mixed_flow_scan | 1 | 0.0371 | 0.0205 | 0.0834 | 460 | 0.17 |
| T12_coarse_speckle | ai_dic_scan | 1 | 0.0474 | 0.0360 | 0.0868 | 234 | 0.00 |
| T12_coarse_speckle | dis_flow_scan | 3 | 0.0551 +- 0.0045 | 0.0378 +- 0.0028 | 0.1160 +- 0.0137 | 20 +- 22 | 0.00 +- 0.00 |
| T12_coarse_speckle | full_dic_warm_scan | 3 | 0.0526 +- 0.0008 | 0.0157 +- 0.0013 | 0.1427 +- 0.0047 | 1878 +- 117 | 1.00 +- 0.00 |
| T12_coarse_speckle | gp_dic_flowprior_scan | 3 | 0.0472 +- 0.0037 | 0.0172 +- 0.0010 | 0.1272 +- 0.0116 | 862 +- 96 | 0.39 +- 0.03 |
| T12_coarse_speckle | gp_dic_flowprior_raw_scan | 3 | 0.0460 +- 0.0029 | 0.0173 +- 0.0011 | 0.1235 +- 0.0086 | 875 +- 64 | 0.39 +- 0.03 |
| T12_coarse_speckle | mixed_flow_scan | 1 | 0.0366 | 0.0214 | 0.0857 | 680 | 0.22 |
| T13_precursor_crack | ai_dic_scan | 1 | 0.0313 | 0.0313 | 0.0313 | 264 | 0.00 |
| T13_precursor_crack | dis_flow_scan | 3 | 0.0349 +- 0.0020 | 0.0349 +- 0.0025 | 0.0367 +- 0.0009 | 20 +- 7 | 0.00 +- 0.00 |
| T13_precursor_crack | full_dic_warm_scan | 3 | 0.0102 +- 0.0001 | 0.0102 +- 0.0002 | 0.0102 +- 0.0004 | 1501 +- 118 | 1.00 +- 0.00 |
| T13_precursor_crack | gp_dic_flowprior_scan | 3 | 0.0115 +- 0.0003 | 0.0117 +- 0.0004 | 0.0112 +- 0.0007 | 416 +- 33 | 0.20 +- 0.00 |
| T13_precursor_crack | gp_dic_flowprior_raw_scan | 3 | 0.0114 +- 0.0004 | 0.0117 +- 0.0004 | 0.0109 +- 0.0008 | 445 +- 31 | 0.20 +- 0.00 |
| T13_precursor_crack | mixed_flow_scan | 1 | 0.0122 | 0.0124 | 0.0117 | 439 | 0.08 |
| T14_weak_spots | ai_dic_scan | 1 | 0.0324 | 0.0322 | 0.0330 | 222 | 0.00 |
| T14_weak_spots | dis_flow_scan | 3 | 0.0344 +- 0.0018 | 0.0343 +- 0.0019 | 0.0367 +- 0.0031 | 19 +- 13 | 0.00 +- 0.00 |
| T14_weak_spots | full_dic_warm_scan | 3 | 0.0096 +- 0.0009 | 0.0095 +- 0.0009 | 0.0102 +- 0.0013 | 1473 +- 241 | 1.00 +- 0.00 |
| T14_weak_spots | gp_dic_flowprior_scan | 3 | 0.0099 +- 0.0010 | 0.0097 +- 0.0011 | 0.0118 +- 0.0007 | 387 +- 95 | 0.17 +- 0.00 |
| T14_weak_spots | gp_dic_flowprior_raw_scan | 3 | 0.0099 +- 0.0010 | 0.0097 +- 0.0010 | 0.0118 +- 0.0008 | 409 +- 41 | 0.17 +- 0.00 |
| T14_weak_spots | mixed_flow_scan | 1 | 0.0112 | 0.0112 | 0.0115 | 381 | 0.07 |
| T15_everything | ai_dic_scan | 1 | 0.1016 | 0.0996 | 0.1141 | 814 | 0.00 |
| T15_everything | dis_flow_scan | 1 | 0.1100 | 0.0993 | 0.1590 | 25 | 0.00 |
| T15_everything | full_dic_warm_scan | 1 | 0.1213 | 0.1070 | 0.1763 | 2186 | 1.00 |
| T15_everything | gp_dic_flowprior_scan | 1 | 0.1108 | 0.1050 | 0.1465 | 731 | 0.30 |
| T15_everything | gp_dic_flowprior_raw_scan | 1 | 0.1095 | 0.1039 | 0.1439 | 750 | 0.31 |

## Mean over the replicated cases, CI over replicates

T10 (15 % strain) is listed apart: reference-mode full DIC loses track there (tens of px) and would dominate.

| method | n reps | RMSE, cases without T10 | RMSE T10 | ms/frame |
|---|---|---|---|---|
| full_dic_warm_scan | 3 | 0.0428 +- 0.0005 | 20.224 +- 17.994 | 1603 +- 48 |
| gp_dic_flowprior_scan | 3 | 0.0354 +- 0.0017 | 0.206 +- 0.069 | 605 +- 13 |
| gp_dic_flowprior_raw_scan | 3 | 0.0348 +- 0.0017 | 0.169 +- 0.062 | 629 +- 16 |
| mixed_flow_scan | 1 | 0.0332 | 0.786 | 552 |
| ai_dic_scan | 1 | 0.0423 | 0.365 | 261 |
| dis_flow_scan | 3 | 0.0535 +- 0.0027 | 0.215 +- 0.062 | 18 +- 8 |
