## Item 1. Held-out refinement (cut-norm E step after soft EM; 20% of pairs held out; seeds 5-9 x 10 graphs)

Training worst cut: fresh 256-start ascent, relative to training pairs x density. Held-out error: e over the held-out pairs. (a) = training worst cut falls (interval of after - before below 0); (b) = held-out error interval above 0; noise fitting supported = (a) and (b).

| Family | n | DF | avg deg | Train worst cut, before -> after | after - before | (a) | Held-out error, before -> after | after - before | (b) | Supported | Held-out loglik, after - before |
|---|---|---|---|---|---|---|---|---|---|---|---|
| sbm5 | 100 | 0.25 | 0.83 | 0.2294 -> 0.0526 | -0.1769 [-0.2057, -0.1480] | yes | 0.798 -> 0.895 | +0.098 [+0.065, +0.130] | yes | **yes** | -0.0012 [-0.0019, -0.0006] |
| sbm5 | 100 | 0.5 | 1.66 | 0.1314 -> 0.0200 | -0.1114 [-0.1290, -0.0937] | yes | 0.828 -> 0.932 | +0.104 [+0.053, +0.155] | yes | **yes** | -0.0024 [-0.0036, -0.0012] |
| sbm5 | 100 | 1 | 3.31 | 0.0896 -> 0.0188 | -0.0708 [-0.0857, -0.0560] | yes | 0.849 -> 0.956 | +0.108 [+0.073, +0.143] | yes | **yes** | -0.0048 [-0.0067, -0.0029] |
| sbm5 | 300 | 0.25 | 2.50 | 0.0709 -> 0.0172 | -0.0537 [-0.0592, -0.0483] | yes | 0.882 -> 0.946 | +0.064 [+0.048, +0.079] | yes | **yes** | -0.0009 [-0.0010, -0.0007] |
| sbm5 | 300 | 0.5 | 5.00 | 0.0479 -> 0.0183 | -0.0297 [-0.0355, -0.0238] | yes | 0.812 -> 0.903 | +0.091 [+0.086, +0.096] | yes | **yes** | -0.0024 [-0.0026, -0.0022] |
| sbm5 | 300 | 1 | 10.00 | 0.0340 -> 0.0175 | -0.0166 [-0.0192, -0.0140] | yes | 0.311 -> 0.462 | +0.151 [+0.106, +0.195] | yes | **yes** | -0.0038 [-0.0052, -0.0023] |
| sbm5 | 1000 | 0.25 | 8.35 | 0.0290 -> 0.0163 | -0.0127 [-0.0160, -0.0095] | yes | 0.499 -> 0.576 | +0.077 [+0.059, +0.095] | yes | **yes** | -0.0007 [-0.0009, -0.0005] |
| sbm5 | 1000 | 0.5 | 16.71 | 0.0163 -> 0.0102 | -0.0061 [-0.0078, -0.0044] | yes | 0.131 -> 0.237 | +0.106 [+0.096, +0.116] | yes | **yes** | -0.0006 [-0.0007, -0.0005] |
| sbm5 | 1000 | 1 | 33.41 | 0.0127 -> 0.0094 | -0.0033 [-0.0041, -0.0024] | yes | 0.083 -> 0.120 | +0.036 [+0.025, +0.047] | yes | **yes** | -0.0002 [-0.0003, -0.0002] |
| ring | 100 | 0.25 | 0.83 | 0.1903 -> 0.0380 | -0.1523 [-0.1820, -0.1225] | yes | 0.801 -> 0.864 | +0.063 [+0.037, +0.089] | yes | **yes** | -0.0014 [-0.0026, -0.0003] |
| ring | 100 | 0.5 | 1.66 | 0.1487 -> 0.0262 | -0.1224 [-0.1327, -0.1121] | yes | 0.826 -> 0.864 | +0.038 [+0.023, +0.053] | yes | **yes** | -0.0020 [-0.0030, -0.0009] |
| ring | 100 | 1 | 3.31 | 0.1087 -> 0.0196 | -0.0891 [-0.1034, -0.0748] | yes | 0.810 -> 0.847 | +0.037 [+0.025, +0.049] | yes | **yes** | -0.0026 [-0.0041, -0.0010] |
| ring | 300 | 0.25 | 2.50 | 0.0924 -> 0.0201 | -0.0723 [-0.0777, -0.0669] | yes | 0.863 -> 0.885 | +0.023 [+0.015, +0.030] | yes | **yes** | -0.0004 [-0.0006, -0.0003] |
| ring | 300 | 0.5 | 5.00 | 0.0576 -> 0.0158 | -0.0418 [-0.0457, -0.0379] | yes | 0.718 -> 0.746 | +0.028 [+0.019, +0.037] | yes | **yes** | -0.0010 [-0.0013, -0.0007] |
| ring | 300 | 1 | 10.00 | 0.0496 -> 0.0126 | -0.0370 [-0.0434, -0.0307] | yes | 0.479 -> 0.512 | +0.033 [+0.028, +0.039] | yes | **yes** | -0.0014 [-0.0019, -0.0010] |
| ring | 1000 | 0.25 | 8.35 | 0.0301 -> 0.0117 | -0.0184 [-0.0200, -0.0168] | yes | 0.528 -> 0.550 | +0.022 [+0.018, +0.025] | yes | **yes** | -0.0002 [-0.0003, -0.0002] |
| ring | 1000 | 0.5 | 16.71 | 0.0257 -> 0.0090 | -0.0167 [-0.0177, -0.0156] | yes | 0.366 -> 0.388 | +0.022 [+0.020, +0.024] | yes | **yes** | -0.0003 [-0.0004, -0.0003] |
| ring | 1000 | 1 | 33.41 | 0.0239 -> 0.0082 | -0.0157 [-0.0163, -0.0151] | yes | 0.255 -> 0.279 | +0.025 [+0.023, +0.027] | yes | **yes** | -0.0005 [-0.0006, -0.0005] |
| smooth_decay | 100 | 0.25 | 0.83 | 0.1935 -> 0.0471 | -0.1464 [-0.1726, -0.1202] | yes | 0.707 -> 0.756 | +0.049 [+0.027, +0.070] | yes | **yes** | -0.0007 [-0.0015, +0.0002] |
| smooth_decay | 100 | 0.5 | 1.66 | 0.1533 -> 0.0256 | -0.1277 [-0.1419, -0.1135] | yes | 0.740 -> 0.797 | +0.057 [+0.032, +0.081] | yes | **yes** | -0.0028 [-0.0044, -0.0012] |
| smooth_decay | 100 | 1 | 3.31 | 0.0901 -> 0.0160 | -0.0740 [-0.0795, -0.0686] | yes | 0.705 -> 0.739 | +0.033 [+0.009, +0.058] | yes | **yes** | -0.0017 [-0.0031, -0.0003] |
| smooth_decay | 300 | 0.25 | 2.50 | 0.0731 -> 0.0146 | -0.0586 [-0.0701, -0.0471] | yes | 0.758 -> 0.778 | +0.020 [+0.012, +0.028] | yes | **yes** | -0.0005 [-0.0007, -0.0003] |
| smooth_decay | 300 | 0.5 | 5.00 | 0.0477 -> 0.0104 | -0.0374 [-0.0459, -0.0289] | yes | 0.595 -> 0.611 | +0.016 [+0.012, +0.021] | yes | **yes** | -0.0004 [-0.0006, -0.0002] |
| smooth_decay | 300 | 1 | 10.00 | 0.0331 -> 0.0078 | -0.0253 [-0.0289, -0.0217] | yes | 0.428 -> 0.444 | +0.016 [+0.014, +0.017] | yes | **yes** | -0.0004 [-0.0004, -0.0003] |
| smooth_decay | 1000 | 0.25 | 8.35 | 0.0249 -> 0.0079 | -0.0169 [-0.0209, -0.0130] | yes | 0.472 -> 0.483 | +0.012 [+0.010, +0.014] | yes | **yes** | -0.0001 [-0.0001, -0.0001] |
| smooth_decay | 1000 | 0.5 | 16.71 | 0.0185 -> 0.0058 | -0.0127 [-0.0148, -0.0105] | yes | 0.345 -> 0.355 | +0.010 [+0.009, +0.011] | yes | **yes** | -0.0001 [-0.0001, -0.0001] |
| smooth_decay | 1000 | 1 | 33.41 | 0.0137 -> 0.0043 | -0.0093 [-0.0111, -0.0076] | yes | 0.248 -> 0.257 | +0.009 [+0.007, +0.011] | yes | **yes** | -0.0001 [-0.0002, -0.0001] |
| powerlaw | 100 | 0.25 | 0.83 | 0.0995 -> 0.0262 | -0.0733 [-0.1023, -0.0442] | yes | 0.658 -> 0.674 | +0.015 [+0.003, +0.028] | yes | **yes** | -0.0002 [-0.0004, -0.0000] |
| powerlaw | 100 | 0.5 | 1.66 | 0.0639 -> 0.0186 | -0.0453 [-0.0635, -0.0272] | yes | 0.597 -> 0.610 | +0.013 [+0.003, +0.023] | yes | **yes** | -0.0002 [-0.0005, +0.0000] |
| powerlaw | 100 | 1 | 3.31 | 0.0410 -> 0.0129 | -0.0281 [-0.0298, -0.0264] | yes | 0.489 -> 0.504 | +0.015 [+0.010, +0.020] | yes | **yes** | -0.0002 [-0.0005, +0.0001] |
| powerlaw | 300 | 0.25 | 2.50 | 0.0249 -> 0.0155 | -0.0095 [-0.0146, -0.0043] | yes | 0.524 -> 0.533 | +0.008 [+0.007, +0.010] | yes | **yes** | -0.0000 [-0.0001, -0.0000] |
| powerlaw | 300 | 0.5 | 5.00 | 0.0199 -> 0.0098 | -0.0100 [-0.0137, -0.0063] | yes | 0.433 -> 0.443 | +0.011 [+0.007, +0.015] | yes | **yes** | -0.0001 [-0.0001, -0.0000] |
| powerlaw | 300 | 1 | 10.00 | 0.0144 -> 0.0068 | -0.0076 [-0.0095, -0.0056] | yes | 0.330 -> 0.339 | +0.009 [+0.006, +0.013] | yes | **yes** | -0.0001 [-0.0001, -0.0000] |
| powerlaw | 1000 | 0.25 | 8.35 | 0.0087 -> 0.0074 | -0.0013 [-0.0021, -0.0005] | yes | 0.356 -> 0.364 | +0.008 [+0.007, +0.009] | yes | **yes** | -0.0000 [-0.0000, -0.0000] |
| powerlaw | 1000 | 0.5 | 16.71 | 0.0071 -> 0.0052 | -0.0019 [-0.0023, -0.0014] | yes | 0.267 -> 0.273 | +0.006 [+0.004, +0.007] | yes | **yes** | -0.0000 [-0.0000, -0.0000] |
| powerlaw | 1000 | 1 | 33.41 | 0.0050 -> 0.0037 | -0.0014 [-0.0019, -0.0008] | yes | 0.194 -> 0.198 | +0.004 [+0.003, +0.005] | yes | **yes** | -0.0000 [-0.0000, -0.0000] |

Midway reference (H2 at n 300, 10% mask, seeds 0-2; e over all pairs): sbm5 cut - soft +0.159 [+0.150, +0.169]; ring cut - soft +0.035 [+0.028, +0.042]; smooth_decay cut - soft +0.017 [+0.013, +0.021]; powerlaw cut - soft +0.007 [+0.002, +0.013].

## Item 2. Hard EM protocol: H1 rerun on fresh seeds 5-9 (same rule; midway seeds 0-2 alongside)

| Family | Soft EM e (new / midway) | Hard EM, selected (new / midway) | Hard EM, Fiedler only | Soft EM, Fiedler only | Best competitor (new) | H1 new | H1 midway | (a) soft - hard, both selected: new / midway | (b) soft selected - soft Fiedler: new / midway | ll_c pick agrees with objective (1) |
|---|---|---|---|---|---|---|---|---|---|---|
| sbm5 | 0.247 / 0.229 | 0.368 / 0.362 | 0.481 | 0.336 | hard EM 0.368 | **-0.121 [-0.175, -0.068]** | -0.133 [-0.171, -0.095] | -0.121 [-0.175, -0.068] / -0.133 [-0.171, -0.095] | -0.089 [-0.161, -0.018] / -0.103 [-0.260, +0.054] | 50/50 |
| ring | 0.442 / 0.435 | 0.571 / 0.567 | 0.858 | 0.683 | angular rank 0.551 | **-0.109 [-0.117, -0.101]** | -0.115 [-0.122, -0.108] | -0.129 [-0.136, -0.122] / -0.133 [-0.154, -0.112] | -0.241 [-0.267, -0.216] / -0.250 [-0.310, -0.190] | 50/50 |

## Item 3. Grid sensitivity (n 300, true W, seeds 5-9; descriptive)

e against the 256-cell P; e_M against W_M at the true positions; truth floor = true positions under W_M. H1 is soft - best competitor (sbm5, ring); H2 is cut - soft.

| Family | M | Soft EM e (e_M) | Truth floor e | Best competitor | H1: soft - best | H2: cut - soft | Worst cut soft -> cut (truth) |
|---|---|---|---|---|---|---|---|
| sbm5 | 256 | 0.247 (0.247) | 0.000 | hard EM 0.368 | -0.121 [-0.175, -0.068] | +0.147 [+0.122, +0.171] | 0.0325 -> 0.0173 (0.1434) |
| sbm5 | 128 | 0.248 (0.248) | 0.083 | hard EM 0.375 | -0.127 [-0.158, -0.097] | +0.153 [+0.116, +0.191] | 0.0341 -> 0.0198 (0.1041) |
| sbm5 | 64 | 0.251 (0.288) | 0.162 | hard EM 0.376 | -0.126 [-0.155, -0.097] | +0.209 [+0.159, +0.258] | 0.0441 -> 0.0308 (0.0846) |
| sbm5 | 32 | 0.272 (0.413) | 0.336 | hard EM 0.397 | -0.125 [-0.174, -0.076] | +0.337 [+0.311, +0.363] | 0.0806 -> 0.0660 (0.1167) |
| sbm5 | 16 | 0.319 (0.536) | 0.517 | hard EM 0.475 | -0.156 [-0.215, -0.097] | +0.475 [+0.465, +0.484] | 0.1834 -> 0.1613 (0.2201) |
| sbm5 | 256, midway (seeds 0-2) | 0.229 | 0.000 | | -0.133 [-0.171, -0.095] | +0.159 [+0.150, +0.169] | 0.0332 -> 0.0174 (0.1430) |
| ring | 256 | 0.442 (0.442) | 0.000 | angular rank 0.551 | -0.109 [-0.117, -0.101] | +0.033 [+0.025, +0.041] | 0.0488 -> 0.0122 (0.1441) |
| ring | 128 | 0.441 (0.433) | 0.068 | angular rank 0.545 | -0.103 [-0.112, -0.095] | +0.036 [+0.029, +0.043] | 0.0492 -> 0.0126 (0.1054) |
| ring | 64 | 0.449 (0.433) | 0.111 | angular rank 0.545 | -0.096 [-0.105, -0.087] | +0.042 [+0.035, +0.048] | 0.0555 -> 0.0135 (0.0807) |
| ring | 32 | 0.489 (0.453) | 0.213 | angular rank 0.556 | -0.067 [-0.078, -0.055] | +0.076 [+0.070, +0.082] | 0.0779 -> 0.0177 (0.0910) |
| ring | 16 | 0.502 (0.434) | 0.291 | angular rank 0.535 | -0.033 [-0.040, -0.026] | +0.107 [+0.101, +0.112] | 0.1318 -> 0.0281 (0.1544) |
| ring | 256, midway (seeds 0-2) | 0.435 | 0.000 | | -0.115 [-0.122, -0.108] | +0.035 [+0.028, +0.042] | 0.0456 -> 0.0124 (0.1443) |
| smooth_decay | 256 | 0.406 (0.406) | 0.000 | hard EM 0.499 | (-0.093 [-0.097, -0.089]) | +0.017 [+0.015, +0.018] | 0.0316 -> 0.0074 (0.1453) |
| smooth_decay | 128 | 0.406 (0.405) | 0.012 | hard EM 0.501 | (-0.095 [-0.099, -0.091]) | +0.020 [+0.016, +0.023] | 0.0345 -> 0.0074 (0.1086) |
| smooth_decay | 64 | 0.408 (0.403) | 0.038 | hard EM 0.507 | (-0.098 [-0.103, -0.094]) | +0.031 [+0.025, +0.038] | 0.0440 -> 0.0082 (0.0924) |
| smooth_decay | 32 | 0.416 (0.398) | 0.093 | hard EM 0.527 | (-0.111 [-0.114, -0.107]) | +0.073 [+0.066, +0.079] | 0.0763 -> 0.0194 (0.1196) |
| smooth_decay | 16 | 0.455 (0.389) | 0.218 | hard EM 0.597 | (-0.142 [-0.146, -0.139]) | +0.144 [+0.134, +0.154] | 0.1740 -> 0.1107 (0.2517) |
| smooth_decay | 256, midway (seeds 0-2) | 0.406 | 0.000 | | -0.096 [-0.104, -0.088] | +0.017 [+0.013, +0.021] | 0.0308 -> 0.0073 (0.1448) |
| powerlaw | 256 | 0.311 (0.311) | 0.000 | degree rank 0.325 | (-0.014 [-0.015, -0.012]) | +0.010 [+0.007, +0.012] | 0.0139 -> 0.0069 (0.1413) |
| powerlaw | 128 | 0.311 (0.311) | 0.018 | degree rank 0.322 | (-0.011 [-0.012, -0.009]) | +0.010 [+0.008, +0.012] | 0.0139 -> 0.0064 (0.1052) |
| powerlaw | 64 | 0.311 (0.312) | 0.050 | degree rank 0.319 | (-0.008 [-0.009, -0.006]) | +0.010 [+0.008, +0.012] | 0.0141 -> 0.0069 (0.0843) |
| powerlaw | 32 | 0.312 (0.320) | 0.103 | degree rank 0.321 | (-0.009 [-0.010, -0.008]) | +0.012 [+0.008, +0.015] | 0.0144 -> 0.0064 (0.0821) |
| powerlaw | 16 | 0.319 (0.342) | 0.177 | degree rank 0.338 | (-0.019 [-0.020, -0.017]) | +0.019 [+0.017, +0.021] | 0.0168 -> 0.0067 (0.0914) |
| powerlaw | 256, midway (seeds 0-2) | 0.312 | 0.000 | | -0.014 [-0.027, -0.002] | +0.007 [+0.002, +0.013] | 0.0157 -> 0.0070 (0.1438) |

## Item 4. H3 confirmatory (PARAS at e9b9eab; seeds 5-9; fresh split per seed; every graph relabelled)

| Arm against fiedler | gph_sbm5_n300 | gph_ring_n300 | gph_smooth_decay_n300 | gph_powerlaw_n300 | dd | Pooled (25) |
|---|---|---|---|---|---|---|
| em_rank | +0.04 [-0.33, +0.41], 1/5 | -0.54 [-1.87, +0.80], 4/5 | -0.45 [-1.76, +0.86], 4/5 | -0.78 [-1.86, +0.29], 4/5 | +0.37 [-0.07, +0.80], 1/5 | **-0.27 [-0.62, +0.08]**, 14/25 |
| em_map | +0.88 [+0.63, +1.13], 0/5 | +0.19 [-1.28, +1.67], 2/5 | -0.54 [-1.67, +0.58], 3/5 | -0.41 [-1.53, +0.71], 3/5 | +0.43 [-0.01, +0.88], 0/5 | **+0.11 [-0.26, +0.49]**, 8/25 |
| em_jitter | +0.54 [+0.18, +0.89], 0/5 | -0.20 [-0.66, +0.27], 4/5 | +0.19 [-1.53, +1.91], 3/5 | -0.26 [-1.20, +0.68], 3/5 | +0.37 [-0.25, +0.98], 0/5 | **+0.13 [-0.19, +0.44]**, 10/25 |

Training graphs placed from the degree start, this run (relabelled) | midway run (unrelabelled, seeds 0-4):

| Dataset | fiedler | em_rank | em_map | em_jitter | midway em_rank | midway em_map |
|---|---|---|---|---|---|---|
| gph_sbm5_n300 | 106/320 | 106/320 | 106/320 | 106/320 | 131/320 | 131/320 |
| gph_ring_n300 | 73/320 | 73/320 | 73/320 | 73/320 | 52/320 | 52/320 |
| gph_smooth_decay_n300 | 0/320 | 0/320 | 0/320 | 0/320 | 0/320 | 0/320 |
| gph_powerlaw_n300 | 36/320 | 36/320 | 36/320 | 36/320 | 7/320 | 7/320 |
| dd | 62/4120 | 62/4120 | 62/4120 | 62/4120 | 56/4120 | 56/4120 |

## Every decision-rule outcome

| Test | Evidence | Outcome |
|---|---|---|
| 1. Noise fitting, sbm5 n 100 DF 0.25 | (a) cut falls: yes; (b) held-out error up: yes | **supported** |
| 1. Noise fitting, sbm5 n 100 DF 0.5 | (a) cut falls: yes; (b) held-out error up: yes | **supported** |
| 1. Noise fitting, sbm5 n 100 DF 1 | (a) cut falls: yes; (b) held-out error up: yes | **supported** |
| 1. Noise fitting, sbm5 n 300 DF 0.25 | (a) cut falls: yes; (b) held-out error up: yes | **supported** |
| 1. Noise fitting, sbm5 n 300 DF 0.5 | (a) cut falls: yes; (b) held-out error up: yes | **supported** |
| 1. Noise fitting, sbm5 n 300 DF 1 | (a) cut falls: yes; (b) held-out error up: yes | **supported** |
| 1. Noise fitting, sbm5 n 1000 DF 0.25 | (a) cut falls: yes; (b) held-out error up: yes | **supported** |
| 1. Noise fitting, sbm5 n 1000 DF 0.5 | (a) cut falls: yes; (b) held-out error up: yes | **supported** |
| 1. Noise fitting, sbm5 n 1000 DF 1 | (a) cut falls: yes; (b) held-out error up: yes | **supported** |
| 1. Noise fitting, ring n 100 DF 0.25 | (a) cut falls: yes; (b) held-out error up: yes | **supported** |
| 1. Noise fitting, ring n 100 DF 0.5 | (a) cut falls: yes; (b) held-out error up: yes | **supported** |
| 1. Noise fitting, ring n 100 DF 1 | (a) cut falls: yes; (b) held-out error up: yes | **supported** |
| 1. Noise fitting, ring n 300 DF 0.25 | (a) cut falls: yes; (b) held-out error up: yes | **supported** |
| 1. Noise fitting, ring n 300 DF 0.5 | (a) cut falls: yes; (b) held-out error up: yes | **supported** |
| 1. Noise fitting, ring n 300 DF 1 | (a) cut falls: yes; (b) held-out error up: yes | **supported** |
| 1. Noise fitting, ring n 1000 DF 0.25 | (a) cut falls: yes; (b) held-out error up: yes | **supported** |
| 1. Noise fitting, ring n 1000 DF 0.5 | (a) cut falls: yes; (b) held-out error up: yes | **supported** |
| 1. Noise fitting, ring n 1000 DF 1 | (a) cut falls: yes; (b) held-out error up: yes | **supported** |
| 1. Noise fitting, smooth_decay n 100 DF 0.25 | (a) cut falls: yes; (b) held-out error up: yes | **supported** |
| 1. Noise fitting, smooth_decay n 100 DF 0.5 | (a) cut falls: yes; (b) held-out error up: yes | **supported** |
| 1. Noise fitting, smooth_decay n 100 DF 1 | (a) cut falls: yes; (b) held-out error up: yes | **supported** |
| 1. Noise fitting, smooth_decay n 300 DF 0.25 | (a) cut falls: yes; (b) held-out error up: yes | **supported** |
| 1. Noise fitting, smooth_decay n 300 DF 0.5 | (a) cut falls: yes; (b) held-out error up: yes | **supported** |
| 1. Noise fitting, smooth_decay n 300 DF 1 | (a) cut falls: yes; (b) held-out error up: yes | **supported** |
| 1. Noise fitting, smooth_decay n 1000 DF 0.25 | (a) cut falls: yes; (b) held-out error up: yes | **supported** |
| 1. Noise fitting, smooth_decay n 1000 DF 0.5 | (a) cut falls: yes; (b) held-out error up: yes | **supported** |
| 1. Noise fitting, smooth_decay n 1000 DF 1 | (a) cut falls: yes; (b) held-out error up: yes | **supported** |
| 1. Noise fitting, powerlaw n 100 DF 0.25 | (a) cut falls: yes; (b) held-out error up: yes | **supported** |
| 1. Noise fitting, powerlaw n 100 DF 0.5 | (a) cut falls: yes; (b) held-out error up: yes | **supported** |
| 1. Noise fitting, powerlaw n 100 DF 1 | (a) cut falls: yes; (b) held-out error up: yes | **supported** |
| 1. Noise fitting, powerlaw n 300 DF 0.25 | (a) cut falls: yes; (b) held-out error up: yes | **supported** |
| 1. Noise fitting, powerlaw n 300 DF 0.5 | (a) cut falls: yes; (b) held-out error up: yes | **supported** |
| 1. Noise fitting, powerlaw n 300 DF 1 | (a) cut falls: yes; (b) held-out error up: yes | **supported** |
| 1. Noise fitting, powerlaw n 1000 DF 0.25 | (a) cut falls: yes; (b) held-out error up: yes | **supported** |
| 1. Noise fitting, powerlaw n 1000 DF 0.5 | (a) cut falls: yes; (b) held-out error up: yes | **supported** |
| 1. Noise fitting, powerlaw n 1000 DF 1 | (a) cut falls: yes; (b) held-out error up: yes | **supported** |
| 2. H1 (rerun, seeds 5-9), sbm5 | soft - hard EM -0.121 [-0.175, -0.068] | **holds** |
| 2. H1 (rerun, seeds 5-9), ring | soft - angular rank -0.109 [-0.117, -0.101] | **holds** |
| 2. H1 (rerun), both families | must hold on sbm5 and ring | **holds** |
| 3. Grid (descriptive; prediction: excess shrinks as M decreases), sbm5 | cut - soft at M 256..16, e: +0.147, +0.153, +0.209, +0.337, +0.475; e_M: +0.147, +0.153, +0.186, +0.238, +0.273 | **as M decreases the excess rises monotonically (e), rises monotonically (e_M)** |
| 3. Grid (descriptive; prediction: excess shrinks as M decreases), ring | cut - soft at M 256..16, e: +0.033, +0.036, +0.042, +0.076, +0.107; e_M: +0.033, +0.036, +0.042, +0.076, +0.122 | **as M decreases the excess rises monotonically (e), rises monotonically (e_M)** |
| 3. Grid (descriptive; prediction: excess shrinks as M decreases), smooth_decay | cut - soft at M 256..16, e: +0.017, +0.020, +0.031, +0.073, +0.144; e_M: +0.017, +0.019, +0.031, +0.069, +0.124 | **as M decreases the excess rises monotonically (e), rises monotonically (e_M)** |
| 3. Grid (descriptive; prediction: excess shrinks as M decreases), powerlaw | cut - soft at M 256..16, e: +0.010, +0.010, +0.010, +0.012, +0.019; e_M: +0.010, +0.012, +0.015, +0.025, +0.047 | **as M decreases the excess rises monotonically (e), rises monotonically (e_M)** |
| 4. H3 primary: even-spaced EM order vs Fiedler | pooled -0.27 [-0.62, +0.08]; datasets above 0: none | **does not win** |
| 4. Crowding | em_jitter pooled +0.13 [-0.19, +0.44]; em_map pooled +0.11 [-0.26, +0.49] | **not supported** |
