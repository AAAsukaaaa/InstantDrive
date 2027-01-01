# InstantDrive v0.3.0 matched reconstruction results

[Home](../README.md) · [Deployment](deployment.md) · [Editing](editing.md) · [Contributor fix](contributor-overflow.md) · [简体中文](validation-v0.3.0.zh-CN.md)

[4090 CSV](benchmarks/v0.3.0/rtx4090.csv) · [4060 CSV](benchmarks/v0.3.0/rtx4060.csv) · [Summary script](../tools/compare_v030.py) · [Baseline repeats](benchmarks/v0.3.0/repeatability.csv)

## Main findings

On the 4090 with matched profiles, update counts and observations, training time changed by -1.41% across the 18 Waymo pairs and -7.21% across the 30 nuScenes pairs. Mean RGB PSNR changed by -0.0132 and -0.0116 dB respectively. Results vary by scene. These are observed-view comparisons. They do not demonstrate statistical equivalence or quantify novel-view quality.

| Group | Pairs | Old s | New s | Time | Δ PSNR | Δ dynamic | Δ static | Δ human | Δ SSIM-Y | Δ LPIPS | Δ depth MAE m |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4090 Waymo | 18 | 21.225 | 20.925 | -1.41% | -0.0132 | +0.0175 | -0.0163 | -0.0137 | -0.000022 | +0.000120 | +0.00187 |
| 4090 nuScenes | 30 | 48.751 | 45.236 | -7.21% | -0.0116 | -0.0084 | -0.0118 | -0.0269 | -0.000082 | +0.000139 | +0.00024 |
| 4090 Turbo × 10 | 20 | 15.660 | 15.268 | -2.50% | -0.0181 | -0.0276 | -0.0198 | -0.0096 | -0.000032 | +0.000090 | +0.00338 |
| 4060 Waymo | 4 | 44.231 | 44.431 | +0.45% | -0.0399 | -0.0527 | -0.0448 | +0.0051 | -0.000254 | +0.000952 | — |
| 4060 Turbo × 10 | 20 | 52.188 | 52.238 | +0.10% | +0.0285 | +0.0643 | +0.0219 | +0.0232 | +0.000068 | -0.000223 | — |

Each pair matches dataset, scene, profile, seed and physical GPU. The first table uses equal weights per run and the ratio of mean training times. Deltas are current minus previous. Higher PSNR and SSIM-Y are better. Lower LPIPS, depth MAE and time are better. Turbo × 10 summarizes two scenes with ten seeds each on one device. For the 4090 this includes six original and 14 extra pairs. The 4060 includes two original and 18 extra pairs. Rows overlap and should not be added together.

## Matched 4090 runs

The main 4090 tests of the new trainer used the sources at `24d16ec`. Post-install checks and the 4060 runs of the new version used `259c6da`. We compared all 113 source files under `instantdrive/`. Only `render.py` changed, to use the original camera calibration across resolutions. The trainer and CUDA sources were identical. All image comparisons use the observed cameras at 960 pixels, including models trained at other widths.

The server used Linux, Python 3.11, PyTorch 2.7.0+cu128, CUDA Toolkit 12.8, GCC/G++ 12 and two 48 GB RTX 4090 cards. A fit occupied one card exclusively. The other could run an independent job. Training time is `training_sec` in `train.json`. Cumulative `save_s` ends after saving the checkpoint. Cumulative `layers_s` includes reference rendering and editable export. `process_s` is elapsed time for the training process. Independent verification, initial compilation, conversion and full evaluation are separate. The per-scene comparison tables show median times and mean image and depth metrics.

### Waymo 000 and 066

The baseline was public commit `bf695da` (v0.2.0). We used identical processed inputs, compatible pose annotations and a licensed body template. All five cameras covered 198 and 199 timestamps respectively, at 960 pixels wide throughout 41,400 updates. The primary comparison uses seeds 0, 1 and 2. Speed means `turbo960 --speed-priority`. The small first-round Turbo PSNR decrease prompted a further seven seeds, 3 through 9. Both results are retained.

| Scene | Profile | Pairs | Old s | New s | New through layers s | Old PSNR | New PSNR | Δ dynamic | Δ SSIM-Y | Δ LPIPS | Δ depth MAE m |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 000 | quality | 3 | 31.830 | 31.829 | 37.914 | 31.610 | 31.606 | +0.0278 | -0.00009 | +0.00011 | +0.0003 |
| 000 | turbo | 3 | 14.480 | 14.114 | 20.199 | 31.165 | 31.083 | -0.0979 | -0.00023 | +0.00084 | +0.0036 |
| 000 | speed | 3 | 12.279 | 12.018 | 17.701 | 30.688 | 30.707 | +0.1371 | +0.00004 | +0.00040 | -0.0002 |
| 066 | quality | 3 | 37.849 | 37.587 | 49.177 | 34.495 | 34.487 | +0.0266 | -0.00002 | +0.00005 | +0.0019 |
| 066 | turbo | 3 | 16.718 | 16.268 | 26.568 | 34.580 | 34.533 | +0.0140 | -0.00000 | +0.00003 | +0.0034 |
| 066 | speed | 3 | 14.460 | 14.033 | 23.848 | 34.073 | 34.116 | -0.0028 | +0.00016 | -0.00071 | +0.0023 |
| 000 | turbo × 10 | 10 | 14.520 | 14.179 | 20.197 | 31.124 | 31.098 | -0.0579 | -0.00007 | +0.00021 | +0.0015 |
| 066 | turbo × 10 | 10 | 16.807 | 16.369 | 27.925 | 34.621 | 34.611 | +0.0027 | +0.00000 | -0.00003 | +0.0052 |

For Turbo, both scenes had slightly lower mean PSNR and both had positive and negative changes across seeds. Below are paired full-image PSNR differences in dB. Positive means higher in the current version. The sample standard deviation describes the spread of the ten differences within each scene.

| Scene | Mean | Sample SD | Min | Max | Current higher |
| --- | ---: | ---: | ---: | ---: | ---: |
| 000 | -0.0258 | 0.0642 | -0.1189 | +0.0904 | 4/10 |
| 066 | -0.0104 | 0.1096 | -0.2063 | +0.1179 | 5/10 |

### All ten nuScenes mini scenes

The baseline is the pre-merge six-camera server development version. Public v0.2.0 supported five cameras. Both builds ran Quality with the original 649 half-width warmup steps included in the 41,400 updates. Seeds 0, 1 and 2 covered all 404 timestamps and 2,424 images per seed. The former server version lacked layer export. Compare its training loop time only.

| Scene | Profile | Pairs | Old s | New s | New through layers s | Old PSNR | New PSNR | Δ dynamic | Δ SSIM-Y | Δ LPIPS | Δ depth MAE m |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| scene-0061 | quality-warm | 3 | 47.122 | 45.236 | 50.345 | 31.791 | 31.775 | -0.0032 | +0.00001 | -0.00008 | -0.0007 |
| scene-0103 | quality-warm | 3 | 51.403 | 48.093 | 53.082 | 33.332 | 33.292 | -0.0228 | -0.00018 | +0.00035 | +0.0012 |
| scene-0553 | quality-warm | 3 | 24.962 | 24.320 | 28.249 | 37.799 | 37.756 | -0.0156 | -0.00003 | +0.00019 | -0.0005 |
| scene-0655 | quality-warm | 3 | 55.785 | 50.022 | 54.755 | 35.871 | 35.873 | -0.0115 | +0.00001 | -0.00015 | +0.0016 |
| scene-0757 | quality-warm | 3 | 39.229 | 38.133 | 42.327 | 34.326 | 34.289 | -0.0343 | -0.00010 | +0.00007 | -0.0001 |
| scene-0796 | quality-warm | 3 | 68.019 | 59.478 | 64.252 | 33.771 | 33.786 | +0.0581 | +0.00008 | -0.00030 | +0.0004 |
| scene-0916 | quality-warm | 3 | 45.393 | 43.681 | 49.120 | 30.177 | 30.194 | -0.0270 | +0.00001 | +0.00008 | -0.0002 |
| scene-1077 | quality-warm | 3 | 59.099 | 52.195 | 57.164 | 32.837 | 32.833 | -0.0356 | -0.00035 | +0.00090 | +0.0008 |
| scene-1094 | quality-warm | 3 | 52.839 | 49.085 | 54.253 | 29.135 | 29.135 | +0.0009 | -0.00039 | +0.00049 | +0.0005 |
| scene-1100 | quality-warm | 3 | 42.930 | 42.086 | 46.578 | 27.636 | 27.625 | +0.0069 | +0.00013 | -0.00015 | -0.0005 |

### nuScenes at 960 × 540 from the first update

The current-version runs below used seed 0 and 41,400 updates each. Q means `quality --full-resolution`. T means `turbo960`. Turbo uses smaller static and high-order appearance budgets. Quality retains considerably more detail in some scenes, especially 0796. For a detailed background use Quality when feasible.

| Scene | Frames | Tracks | Q s | Q PSNR | Q dynamic | Q depth m | T s | T PSNR | T dynamic | T depth m |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| scene-0061 | 39 | 80 | 45.821 | 31.543 | 33.926 | 0.423 | 11.642 | 29.334 | 32.309 | 1.032 |
| scene-0103 | 40 | 72 | 49.095 | 32.739 | 33.998 | 0.310 | 12.105 | 30.357 | 32.545 | 0.714 |
| scene-0553 | 41 | 25 | 26.054 | 37.502 | 29.405 | 0.107 | 14.110 | 37.915 | 32.716 | 0.156 |
| scene-0655 | 41 | 52 | 52.260 | 35.675 | 36.191 | 0.290 | 12.929 | 32.799 | 33.119 | 0.685 |
| scene-0757 | 41 | 19 | 39.525 | 33.908 | 31.361 | 0.235 | 11.447 | 32.415 | 31.515 | 0.642 |
| scene-0796 | 40 | 36 | 61.478 | 33.458 | 35.421 | 0.326 | 12.959 | 28.613 | 32.158 | 1.128 |
| scene-0916 | 41 | 86 | 45.351 | 29.729 | 34.353 | 0.713 | 12.043 | 27.603 | 33.668 | 1.539 |
| scene-1077 | 41 | 54 | 53.925 | 32.642 | 28.253 | 0.187 | 11.727 | 30.500 | 28.129 | 0.704 |
| scene-1094 | 40 | 80 | 50.719 | 28.841 | 28.572 | 0.541 | 11.482 | 27.622 | 29.613 | 1.307 |
| scene-1100 | 40 | 29 | 43.700 | 27.338 | 25.430 | 0.241 | 11.618 | 27.057 | 26.696 | 0.557 |

### Variation and lossless storage

Mean absolute differences below compare two fits from the same initialization. Older builds were repeated for 18 Waymo and ten nuScenes configurations (seed 0 on nuScenes). These describe measurement variation. No tolerance or correction based on those repeats has been applied.

| Dataset | Pairs | Old/old PSNR | Old/new PSNR | Old/old SSIM-Y | Old/new SSIM-Y | Old/old LPIPS | Old/new LPIPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Waymo | 18 | 0.054367 | 0.043630 | 0.000139 | 0.000141 | 0.000373 | 0.000436 |
| nuScenes | 10 | 0.024186 | 0.036903 | 0.000195 | 0.000206 | 0.000575 | 0.000429 |

On the merged trainer, the RGB storage comparison alternated raw bytes and lossless packing for three seeds per scene. `--verify` checks every packed stack byte for byte. The first step matched on forward RGB, ordinal, transmittance bits, image and background gradients. See [000](benchmarks/v0.3.0/storage_000.csv) and [066](benchmarks/v0.3.0/storage_066.csv). Parallel accumulation order can affect the final fit.

| Scene | RGB | Train s | PSNR | Dynamic | SSIM-Y | LPIPS | Target MiB | Peak MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 000 | raw | 14.204 | 31.138 | 32.066 | 0.91835 | 0.25137 | 1526.0 | 3912.6 |
| 000 | packed | 14.443 | 31.159 | 31.971 | 0.91845 | 0.25115 | 1019.3 | 3424.0 |
| 066 | raw | 16.354 | 34.567 | 28.083 | 0.97555 | 0.04948 | 1533.7 | 3619.8 |
| 066 | packed | 16.697 | 34.539 | 28.032 | 0.97532 | 0.04983 | 1035.6 | 3140.7 |

## RTX 4060 Laptop 8 GB

The 62 primary Windows runs include four prior and four current warm-cache fits, two cold current fits, ten mini fits, six dense-scene fits and 36 extra training runs. At 960 pixels and 41,400 updates, 37 of 37 current fits finished training within one minute. The longest was 066 turbo (58.93 s). For 21 runs, the local launcher also completed checkpoint and layer export and independent verification within 60 seconds. Verification can overlap layer export. `through_verify_s` excludes subsequent sequence scoring and video export. Periodic `nvidia-smi` board samples include desktop applications and can miss transients. Every run passed step, reload and layer checks. In the table, `created` means a cold input cache and `hit` means a warm one. Both used the same seed and received complete sequence scoring.

| Scene | Version | Profile | Cache | Train s | Save s | Layers s | Through verify s | PSNR | Dynamic | LPIPS | Board peak MiB | Free low MiB |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 000 | v0.2.0 | speed | hit | 40.516 | 45.210 | 45.594 | 46.332 | 30.733 | 31.972 | 0.270 | 5882 | 2075 |
| 000 | v0.3.0 | speed | hit | 40.715 | 45.637 | 46.017 | 46.812 | 30.722 | 32.007 | 0.271 | 5882 | 2075 |
| 000 | v0.2.0 | turbo | hit | 49.957 | 54.814 | 55.267 | 56.032 | 31.147 | 32.223 | 0.249 | 6190 | 1767 |
| 000 | v0.3.0 | turbo | created | 50.022 | 59.529 | 59.933 | 60.719 | 31.083 | 32.078 | 0.250 | 6186 | 1771 |
| 000 | v0.3.0 | turbo | hit | 50.249 | 54.567 | 54.966 | 55.678 | 31.118 | 32.018 | 0.250 | 6186 | 1771 |
| 066 | v0.2.0 | speed | hit | 38.720 | 43.513 | 44.462 | 44.973 | 34.317 | 28.037 | 0.055 | 5240 | 2717 |
| 066 | v0.3.0 | speed | hit | 39.013 | 44.202 | 45.142 | 45.663 | 34.340 | 28.076 | 0.056 | 5338 | 2619 |
| 066 | v0.2.0 | turbo | hit | 47.732 | 53.217 | 54.195 | 54.710 | 34.856 | 28.337 | 0.048 | 5512 | 2445 |
| 066 | v0.3.0 | turbo | created | 47.790 | 61.422 | 62.272 | 62.785 | 34.661 | 28.288 | 0.048 | 5442 | 2515 |
| 066 | v0.3.0 | turbo | hit | 47.746 | 52.670 | 53.650 | 54.140 | 34.713 | 28.257 | 0.049 | 5442 | 2515 |

### Turbo across seeds

The initial 066 pair showed a PSNR difference of −0.143 dB. We therefore added seeds 1 and 2 on both scenes, alternating which version ran first and disabling the input cache on both sides. For 066, the three-seed PSNR difference was −0.117 dB. For 000, all three left side camera scores were lower, with an average PSNR change of −0.146 dB. We extended both scenes through seed 9 with caching disabled on both builds. The table retains the first three seeds, including the original warm-cache pair. The ten-seed row includes those three seeds. Times are medians and image metrics are means. The 4060 Waymo row in the first table keeps the original four pairs. There was no predefined equivalence margin. Each high-load power value averages samples at GPU utilization of at least 90% within a run, then weights the ten runs equally. Laptop clocks and power were not locked. All pairs were retained. These results cover two scenes on one laptop.

| Scene | Pairs | Old s | New s | Old PSNR | New PSNR | Δ PSNR | Δ dynamic | Δ SSIM-Y | Δ LPIPS | PSNR delta range |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 000 | 3 | 49.646 | 49.766 | 31.148 | 31.145 | -0.0029 | -0.0332 | +0.00001 | +0.00004 | -0.0293 … +0.0208 |
| 000 | 10 | 49.699 | 50.022 | 31.119 | 31.122 | +0.0035 | +0.0262 | +0.00001 | +0.00004 | -0.0293 … +0.0390 |
| 066 | 3 | 47.732 | 47.746 | 34.680 | 34.563 | -0.1166 | -0.0930 | -0.00036 | -0.00000 | -0.2686 … +0.0615 |
| 066 | 10 | 55.012 | 54.535 | 34.628 | 34.681 | +0.0535 | +0.1024 | +0.00012 | -0.00049 | -0.2686 … +0.2445 |

For **000**, the new build had higher full-frame PSNR in 4 of the ten pairs. The mean difference was +0.0035 dB and the sample standard deviation was 0.0207 dB. Mean training time changed by +2.03%.

Training times ranged from 48.87–55.71 s on the previous build and 49.33–56.97 s on the current build. Mean high-load power reached 105.5 W and 104.6 W respectively. The median paired change was +0.23 seconds and 0 pairs were faster on the new build. The largest difference in high-load mean power was 10.1 W at seed 5.

<details>
<summary>Show timing, power and quality for each 000 seed</summary>

| Seed | Old s | New s | Δ s | Old W | New W | Old PSNR | New PSNR | Δ PSNR | Δ dynamic | Δ LPIPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 49.957 | 50.249 | +0.292 | 103.6 | 105.7 | 31.147 | 31.118 | -0.0293 | -0.2056 | +0.00100 |
| 1 | 48.869 | 49.332 | +0.462 | 104.5 | 106.1 | 31.132 | 31.153 | +0.0208 | +0.1173 | -0.00101 |
| 2 | 49.646 | 49.766 | +0.120 | 107.4 | 107.2 | 31.164 | 31.164 | -0.0002 | -0.0114 | +0.00014 |
| 3 | 54.790 | 54.874 | +0.083 | 99.7 | 98.3 | 31.030 | 31.017 | -0.0131 | +0.0654 | +0.00130 |
| 4 | 55.712 | 56.947 | +1.235 | 100.0 | 99.4 | 31.117 | 31.136 | +0.0191 | -0.0196 | -0.00051 |
| 5 | 49.532 | 56.966 | +7.434 | 108.0 | 98.0 | 31.241 | 31.261 | +0.0206 | +0.0154 | -0.00037 |
| 6 | 49.752 | 49.949 | +0.197 | 108.1 | 107.6 | 31.050 | 31.039 | -0.0109 | +0.0448 | +0.00041 |
| 7 | 49.389 | 49.492 | +0.103 | 108.0 | 107.6 | 30.978 | 31.017 | +0.0390 | +0.1223 | -0.00026 |
| 8 | 49.966 | 50.094 | +0.128 | 107.9 | 108.2 | 31.158 | 31.149 | -0.0092 | -0.0516 | +0.00023 |
| 9 | 49.459 | 49.717 | +0.258 | 108.0 | 107.7 | 31.170 | 31.168 | -0.0020 | +0.1849 | -0.00053 |

</details>

For **066**, the new build had higher full-frame PSNR in 7 of the ten pairs. The mean difference was +0.0535 dB and the sample standard deviation was 0.1652 dB. Mean training time changed by -1.73%.

Training times ranged from 47.41–59.78 s on the previous build and 47.29–58.93 s on the current build. Mean high-load power reached 98.5 W and 99.1 W respectively. The median paired change was -0.46 seconds and 7 pairs were faster on the new build. The largest difference in high-load mean power was 5.3 W at seed 3.

<details>
<summary>Show timing, power and quality for each 066 seed</summary>

| Seed | Old s | New s | Δ s | Old W | New W | Old PSNR | New PSNR | Δ PSNR | Δ dynamic | Δ LPIPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 47.732 | 47.746 | +0.014 | 104.0 | 104.0 | 34.856 | 34.713 | -0.1427 | -0.0796 | +0.00137 |
| 1 | 48.204 | 47.945 | -0.259 | 104.7 | 104.7 | 34.611 | 34.672 | +0.0615 | +0.0530 | -0.00128 |
| 2 | 47.407 | 47.292 | -0.115 | 105.8 | 105.1 | 34.573 | 34.304 | -0.2686 | -0.2524 | -0.00010 |
| 3 | 54.964 | 48.920 | -6.044 | 96.6 | 101.9 | 34.558 | 34.803 | +0.2445 | +0.1043 | -0.00211 |
| 4 | 56.539 | 55.739 | -0.800 | 94.5 | 96.5 | 34.697 | 34.711 | +0.0142 | +0.0402 | -0.00062 |
| 5 | 59.785 | 58.925 | -0.860 | 92.7 | 93.0 | 34.480 | 34.665 | +0.1851 | +0.5364 | -0.00121 |
| 6 | 57.133 | 55.118 | -2.015 | 95.1 | 96.6 | 34.737 | 34.708 | -0.0289 | -0.0494 | +0.00051 |
| 7 | 55.243 | 55.805 | +0.563 | 96.4 | 95.7 | 34.666 | 34.795 | +0.1288 | +0.0514 | -0.00038 |
| 8 | 55.059 | 55.942 | +0.882 | 96.8 | 96.0 | 34.628 | 34.735 | +0.1065 | +0.0826 | +0.00038 |
| 9 | 54.617 | 53.952 | -0.665 | 98.5 | 98.0 | 34.471 | 34.706 | +0.2344 | +0.5373 | -0.00143 |

</details>

### Per-camera Turbo comparisons

The per-camera files for the [4060](benchmarks/v0.3.0/rtx4060-cameras.csv) and [4090](benchmarks/v0.3.0/rtx4090-cameras.csv) cover all timestamps. Each row compares two versions over ten matched seeds for a single camera. The final column counts pairs with higher current PSNR. The 4090 used available SMPL priors and the 4060 did not. Read the version deltas within each row. The next section uses matched profiles across devices.

For the left side camera in 000 on the 4060, the first three pairs averaged −0.146 dB. All ten averaged -0.0555 dB and the extra seven averaged -0.0167 dB. For the right side camera in 066, the ten-pair mean was +0.3358 dB, the median was +0.1215 dB and the range was -0.9203 to +1.8870 dB. Individual camera changes can differ in sign from the full scene.

| GPU | Scene | Camera | Old PSNR | New PSNR | Δ PSNR | Δ dynamic | Δ SSIM-Y | Δ LPIPS | Higher PSNR |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4060 | 000 | 0 Front | 30.246 | 30.265 | +0.0194 | +0.0262 | -0.00020 | +0.00063 | 8/10 |
| 4060 | 000 | 1 Front left | 32.543 | 32.587 | +0.0439 | — | +0.00025 | -0.00055 | 6/10 |
| 4060 | 000 | 2 Front right | 29.890 | 29.880 | -0.0102 | — | -0.00006 | +0.00014 | 5/10 |
| 4060 | 000 | 3 Side left | 32.439 | 32.383 | -0.0555 | — | +0.00002 | +0.00016 | 3/10 |
| 4060 | 000 | 4 Side right | 31.728 | 31.732 | +0.0045 | — | +0.00008 | -0.00018 | 7/10 |
| 4060 | 066 | 0 Front | 34.017 | 34.024 | +0.0068 | +0.0389 | -0.00022 | +0.00010 | 7/10 |
| 4060 | 066 | 1 Front left | 34.333 | 34.290 | -0.0426 | -0.0088 | -0.00020 | +0.00038 | 3/10 |
| 4060 | 066 | 2 Front right | 34.809 | 34.798 | -0.0110 | +0.0021 | -0.00003 | -0.00014 | 5/10 |
| 4060 | 066 | 3 Side left | 35.852 | 35.923 | +0.0708 | +0.0870 | +0.00018 | -0.00065 | 7/10 |
| 4060 | 066 | 4 Side right | 34.755 | 35.090 | +0.3358 | +0.3054 | +0.00124 | -0.00213 | 7/10 |
| 4090 | 000 | 0 Front | 30.282 | 30.159 | -0.1224 | -0.0579 | -0.00032 | +0.00074 | 2/10 |
| 4090 | 000 | 1 Front left | 32.568 | 32.541 | -0.0267 | — | -0.00009 | +0.00022 | 3/10 |
| 4090 | 000 | 2 Front right | 29.870 | 29.904 | +0.0331 | — | +0.00023 | -0.00038 | 9/10 |
| 4090 | 000 | 3 Side left | 32.429 | 32.449 | +0.0206 | — | -0.00019 | +0.00048 | 6/10 |
| 4090 | 000 | 4 Side right | 31.716 | 31.724 | +0.0075 | — | +0.00004 | -0.00003 | 6/10 |
| 4090 | 066 | 0 Front | 34.003 | 34.027 | +0.0242 | -0.0117 | -0.00003 | +0.00012 | 3/10 |
| 4090 | 066 | 1 Front left | 34.245 | 34.320 | +0.0754 | +0.0001 | +0.00031 | -0.00032 | 8/10 |
| 4090 | 066 | 2 Front right | 34.778 | 34.615 | -0.1634 | +0.0239 | -0.00024 | +0.00021 | 3/10 |
| 4090 | 066 | 3 Side left | 35.684 | 35.638 | -0.0463 | -0.0117 | -0.00027 | +0.00025 | 3/10 |
| 4090 | 066 | 4 Side right | 35.032 | 35.063 | +0.0315 | +0.0199 | +0.00023 | -0.00039 | 5/10 |

To recover scene scores, the checker pools MSE across RGB values for PSNR and counts valid 11 × 11 windows for SSIM-Y, giving less weight to 443-row side views than to 640-row forward views. LPIPS weights every image equally.

### Matched profiles across devices

Both devices ran v0.3.0, without SMPL for Waymo 000 and 066. Image deltas are 4060 minus 4090. Reference images and mask counts matched. Memory policy follows the device. All 960-pixel profiles ran full width. Laptop is a separate 640-pixel regression. Each row uses one seed.

| Scene | Profile | 4090 s | 4060 s | 4090 PSNR | 4060 PSNR | Δ dynamic | Δ SSIM-Y | Δ LPIPS | 4060 peak MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 000 | speed | 12.056 | 40.715 | 30.746 | 30.722 | +0.1898 | -0.00039 | +0.00131 | 5882 |
| 000 | turbo | 14.235 | 50.249 | 31.163 | 31.118 | -0.1824 | +0.00001 | +0.00025 | 6186 |
| 066 | speed | 13.012 | 39.013 | 34.280 | 34.340 | -0.0042 | +0.00017 | +0.00021 | 5338 |
| 066 | turbo | 15.188 | 47.746 | 34.702 | 34.713 | -0.0272 | -0.00017 | +0.00111 | 5442 |
| 295 | laptop | 5.107 | 14.877 | 25.665 | 25.653 | +0.0681 | +0.00006 | -0.00056 | 4386 |
| 295 | turbo | 14.664 | 49.490 | 27.241 | 27.177 | -0.2155 | -0.00011 | +0.00050 | 6236 |
| 731 | laptop | 5.006 | 14.403 | 26.454 | 26.445 | -0.0057 | +0.00008 | -0.00063 | 4374 |
| 731 | turbo | 14.271 | 47.240 | 28.310 | 28.306 | -0.0389 | +0.00009 | -0.00002 | 5992 |
| 779 | laptop | 4.898 | 14.150 | 26.324 | 26.310 | -0.0638 | -0.00024 | +0.00092 | 4398 |
| 779 | turbo | 13.979 | 47.161 | 28.066 | 28.130 | +0.0778 | +0.00018 | -0.00083 | 6276 |
| scene-0061 | turbo | 11.642 | 36.289 | 29.334 | 29.316 | +0.0615 | +0.00008 | +0.00032 | 3792 |
| scene-0103 | turbo | 12.105 | 37.228 | 30.357 | 30.362 | -0.0253 | -0.00051 | +0.00108 | 3850 |
| scene-0553 | turbo | 14.110 | 47.331 | 37.915 | 37.918 | +0.0368 | +0.00010 | -0.00039 | 3672 |
| scene-0655 | turbo | 12.929 | 37.530 | 32.799 | 32.796 | -0.0042 | -0.00031 | +0.00054 | 3886 |
| scene-0757 | turbo | 11.447 | 36.920 | 32.415 | 32.414 | -0.0572 | -0.00003 | +0.00030 | 3738 |
| scene-0796 | turbo | 12.959 | 37.129 | 28.613 | 28.616 | -0.0247 | +0.00030 | -0.00014 | 3768 |
| scene-0916 | turbo | 12.043 | 37.448 | 27.603 | 27.607 | -0.0008 | +0.00020 | -0.00019 | 3978 |
| scene-1077 | turbo | 11.727 | 34.145 | 30.500 | 30.492 | +0.0582 | -0.00003 | -0.00004 | 3856 |
| scene-1094 | turbo | 11.482 | 35.654 | 27.622 | 27.629 | -0.0309 | +0.00007 | +0.00050 | 3954 |
| scene-1100 | turbo | 11.618 | 38.911 | 27.057 | 27.058 | +0.0561 | +0.00065 | -0.00056 | 3804 |

We transferred four Linux checkpoints from v0.1.0, v0.2.0 and v0.3.0 with their reference images to the 4060. Worst per-view mean absolute error across [63 reference views](benchmarks/v0.3.0/portable.csv) was 1.2371337e-05.

## After installation

After installing commit `259c6da` and rebuilding on Linux, we repeated these four fits at full width (960 pixels, 41,400 updates). We timed each once, loaded the checkpoint independently and reconstructed it from layers. Every model tensor matched element for element. These extra runs are separate from the paired comparisons.

| Scene | Profile | Views | Training s | Through layers s | Matching tensors | Reload MAE |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 000 | Turbo | 990 | 14.30 | 20.26 | 20 | 0 |
| 066 | Turbo | 995 | 16.40 | 27.37 | 20 | 0 |
| 731 | Quality | 990 | 30.57 | 39.85 | 19 | 0 |
| scene-0655 | Turbo | 246 | 12.81 | 17.24 | 20 | 0 |

A hidden Tk window on Windows loaded vehicle 52 in 066 and vehicle 11 in scene-0655. The test switched cameras and all five preview modes, stepped through frames, hid the actor, set a keyframe and saved the edit log. After reset and replay, the preview matched pixel for pixel and all source layer file digests were unchanged. It did not evaluate physical display layout or mouse input.

## Measurement details

- The 4090 CSV covers 173 production fits, 7,086,000 updates and 111,687 scored image pairs. Each model reloaded in a separate process at three timestamps per camera. The worst per-view mean absolute error was zero. All 143 models with export support reproduced every model tensor exactly when recomposed from layers. Failed legacy runs, diagnostic builds and repeat controls are separate.
- The scores use undistorted references on the original cameras and timestamps. Input fingerprints check alignment across versions. PSNR pools squared error over all selected RGB samples before taking the logarithm. Dynamic, static and human scores use the corresponding masks. Missing regions stay blank. SSIM-Y uses luminance and a valid 11 × 11 Gaussian window with σ=1.5. LPIPS uses AlexNet 0.1, averaged over individual views. No video encoding is involved.
- Geometry uses the nearest projected LiDAR point per pixel with time-aligned sensors. Waymo uses longitudinal ego coordinates between −2 and 80 m. nuScenes uses a horizontal radius below 80 m. Projected camera depth must lie between 0.2 and 80 m. An evaluation build omits the sky and affine correction and composites depth and coverage using the same geometry. Divide weighted depth by accumulated weight when the latter exceeds 0.05. The 1,835,684,426 target samples count repeated evaluations of the same inputs. `coverage` is the covered fraction. `depth_mae_m` and `depth_rmse_m` use covered points. `within_1m_of_all` divides by all targets. `training_depth_mae_m` summarizes training samples. The geometry check used an experimental build. The public render command reproduces image metrics.
- `options` includes `quality8 --full-resolution` and `fast960 --max-actor-scale 0.6`. `common` omits the body prior for device comparisons. `bugs`, `dense_turbo` and the mobile `dense` runs are described in [the contributor regression](contributor-overflow.md). `peak_allocated_mib` is the peak PyTorch allocation. Board samples include driver and desktop allocations.
- Editing tests exercised background and actor changes, visibility, keyframes, recomposition and motion export on 000, 066 and scene-0655. CLI checks exercised actor 52 on 066, road estimation and actor 11 in a six-camera scene. Reloaded edited copies matched the preview pixel for pixel. These were headless backend tests. Desktop mouse interaction was not tested manually.

## Check the records and repeat a fit

`python tools/compare_v030.py` uses the standard library to validate combinations, update counts, reloads and score coverage, then recomputes the comparisons. `python tools/check_contributor.py` checks the separate diagnostics. Neither command needs a dataset or GPU.

For a real fit, see [deployment](deployment.md) and [preprocessing](preprocessing.md). Replace paths in these Bash examples and choose a separate directory per fit. Without a licensed template, omit `--smpl-model "$M"` and use Turbo for comparison with the `common` runs.

```bash
export CUDA_VISIBLE_DEVICES=0
W=/datasets/waymo_processed
N=/datasets/nuscenes_processed
B=outputs/bench
S=066
M=/models/SMPL_NEUTRAL.pkl
python -m instantdrive train --data "$W" --scene "$S" --seed 0 --decode fast --workers 32 \
  --profile quality --full-resolution --steps 41400 --smpl-model "$M" --layers --verify -o "$B/waymo"
python -m instantdrive verify "$B/waymo"
python -m instantdrive render "$B/waymo" --camera 0 1 2 3 4 --width 960 \
  --evaluate "$W" --detailed-metrics --no-video -o "$B/waymo/metrics"
python -m instantdrive train --data "$N" --scene scene-0655 --seed 0 --decode fast --workers 32 \
  --profile quality --steps 41400 --layers --verify -o "$B/mini"
python -m instantdrive verify "$B/mini"
python -m instantdrive render "$B/mini" --camera 0 1 2 3 4 5 --width 960 \
  --evaluate "$N" --detailed-metrics --no-video -o "$B/mini/metrics"
```

Change the seed, scene and profile as needed. For full-width six-camera Quality add `--full-resolution`. To compare Turbo storage pass `--rgb-storage raw` or `packed`. On the laptop, use `--input-cache` for the initial Waymo comparison. Populate the cache before timing warm runs, use a new directory for cold starts, and omit the flag for the supplementary seeds. See [the LPIPS tool](../tools/measure_lpips.py) for its evaluation dependencies. Keep licensed data and weights in the authorized environment. The repository includes aggregate measurements only.
