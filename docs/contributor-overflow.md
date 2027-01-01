# Pixel contributor overflow on dense scenes

[Home](../README.md) · [Deployment](deployment.md) · [Editing](editing.md) · [Measurements](validation-v0.3.0.md) · [简体中文](contributor-overflow.zh-CN.md)

**Recovery**  Upgrade to v0.3.0 and rebuild the CUDA extension in the active Python environment. Keep the input, point budget, profile and resolution. Run again in a fresh output directory. In earlier builds `contributors of a pixel must be below the contributor word limit` indicates a range error. Adding device memory cannot enlarge the field. Follow [the upgrade steps](deployment.md#upgrade-an-existing-checkout).

## What exceeded the limit

Each pixel remembers the 1-based position of its last accepted candidate in a depth-sorted tile list. Zero means that no candidate contributed. Rejected candidates still occupy positions. The second of two accepted splats can be number 131,072 in the list. Neither the total point count nor the number of successful blends reliably predicts safety.

The former word combined a 17-bit ordinal with the 15 nonsign bits of the nonnegative FP16 residual transmittance. Position 131,071 was a hard-error sentinel. The largest valid ordinal was 131,070. The [shared accessor](../instantdrive/csrc/rasterizer/contributor.h) stores the low 16 bits, an extension flag and the same 15 transmittance bits in a common word. Only flagged pixels use the high array. A subsequent small ordinal clears the flag, making stale high bits irrelevant. Positions through 2,147,483,646 are valid. The next value still signals failure. Split processing retains its independent stop bit.

- Both forward variants, tile reduction, reverse traversal, sky, depth and matte supervision use the same encoding. Paired loads guard the last pixel of an odd-height column.
- The buffer grows from four to six bytes per padded pixel, about 1.17 MiB extra per 960 × 640 view or 2.34 MiB for two. Whole-run allocation peaks appear separately below.
- The change affects training scratch. It preserves candidate traversal, splat support and alpha cutoffs. It keeps the configured optimizer schedule and serialized scene format.

## Field reproduction

We converted the three Waymo records using the same training list and the standard camera layout. The additional observations and ordering used by the original reporter were unavailable. The tests reproduce the capacity error under a different acquisition path. The original first-step timing remains unverified.

1. For unmodified v0.1.0, the converter's XYZ coordinates were stored in zero-based columns 3–5 of legacy 14-column point files and checked on readback. Five of six configurations stopped with the reported error. Scene 731 completed on Laptop. Legacy progress logging is sparse.
2. Two isolated builds of the merged trainer compared the 17-bit and 31-bit representations. Initial points, colors, rotations, scales, opacity, sky, camera parameters and the first batch were checked. An event means the first update with an ordinal of at least 131,071. Event timing may differ across floating-point runs. Peak list length and peak accepted ordinal can come from different tiles or steps.
3. An instrumented build kept the full pre-encoding ordinal and transmittance bits per pixel and checked them at compositing. Counts exclude speculative attempts discarded before committing an optimizer update. The 255,000 committed updates covered 150,225,121,920 pixel samples, including 56,502 at or above the former limit. We found zero mismatches in ordinals, transmittance bits or per-step maxima. All eight reloads passed.

| Scene | Profile | v0.1.0 | First max | 17-bit first event | 31-bit first event | 31-bit peak | Peak list | Steps ≥ limit | Updates |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 066 | quality | — | 2834 | — | — | 4152 | 4296 | 0 | 41400 |
| 295 | laptop | hit | 43152 | 358 | 358 | 135094 | 135098 | 1 | 16000 |
| 295 | quality | hit | 100684 | 254 | 254 | 238957 | 239224 | 47 | 41400 |
| 731 | laptop | pass | 51156 | — | — | 125646 | 132154 | 0 | 16000 |
| 731 | quality | hit | 121174 | 178 | 178 | 210920 | 211299 | 24 | 41400 |
| 779 | laptop | hit | 55019 | 360 | 360 | 140313 | 140324 | 6 | 16000 |
| 779 | quality | hit | 98327 | 356 | 356 | 196643 | 285499 | 28 | 41400 |
| scene-0655 | quality | — | 74590 | 179 | 179 | 370931 | 371107 | 2604 | 41400 |

The first-step column is the observed maximum for the default initial batch. See [records by camera, frame, pixel and tile](benchmarks/v0.3.0/full_summary.csv) for first events, peaks and retries. Scene 066 ran at full width. The other Quality runs used default warmup. Dashes indicate no event or no matching original-tag case. An additional [view-order check](benchmarks/v0.3.0/front_pair.csv) moved selected real front-camera frames to the first batch while keeping initialization fixed. 0 of 8 selected pairs reached the old limit on step one. Those trials are separate from the default order below.

## Numerical checks

On first steps within the former range we repeated each of eight configurations twice per layout, producing one old/old, two old/new and one new/new comparison per configuration. The 32 comparisons include [26 fields](benchmarks/v0.3.0/first_step_summary.csv). Forward RGB, ordinal, residual transmittance bits, the image-loss gradient and background gradient matched exactly. The order of parallel floating-point accumulation affects other gradients and Adam state. The table reports observed maxima. Some fields differ even in old/old comparisons.

| First-step field | Old vs old max abs | Old vs new max abs | New vs new max abs |
| --- | ---: | ---: | ---: |
| ordinal | 0 | 0 | 0 |
| exit_t_bits | 0 | 0 | 0 |
| forward_rgb | 0 | 0 | 0 |
| loss_gradient | 0 | 0 | 0 |
| bg_gradient | 0 | 0 | 0 |
| xyz_gradient | 5.199e-06 | 6.083e-06 | 6.083e-06 |
| sky_gradient | 5.821e-11 | 5.821e-11 | 5.821e-11 |
| camera_gradient | 0.0001273 | 7.814e-05 | 3.433e-05 |
| lidar_gradient | 7.451e-09 | 1.118e-08 | 7.451e-09 |
| matte_gradient | 4.657e-10 | 1.048e-09 | 3.492e-10 |
| depth_gradient | 2.095e-09 | 1.397e-09 | 9.313e-10 |
| adam_scale | 0.01639 | 0.02377 | 0.02377 |
| adam_camera | 3.492e-10 | 2.328e-10 | 3.492e-10 |

The [synthetic fixture](../tests/overflow_scene.py) places a far splat behind 131,200 nearer entries on the first update. Its position is 131,201. The old word read back 131,071. The new representation agreed on the exact fields above with an independent full-width ordinal and separate half-precision transmittance. The far splat’s DC color changed by up to 0.013261. See [all four 26-field comparisons](benchmarks/v0.3.0/wide_reference.csv).

## Production builds

The following runs used no instrumentation. Peak allocation is the PyTorch tensor peak. Training time covers synchronized optimization. Quality and Laptop use their default warmup and Turbo runs full-width. All images are evaluated at 960 pixels wide on the original cameras. Depth MAE uses covered projected points. Unmeasured entries are blank.

| GPU | Scene | Profile | Width | Updates | Train s | µs/step | Peak MiB | PSNR | SSIM-Y | Depth MAE m |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4090 | 295 | laptop | 640 | 16000 | 5.107 | 319.2 | 2050 | 25.665 | 0.8118 | 1.0531 |
| 4090 | 295 | quality | 960 | 41400 | 31.549 | 762.1 | 5363 | 27.484 | 0.8765 | 0.8582 |
| 4090 | 295 | turbo | 960 | 41400 | 14.664 | 354.2 | 3916 | 27.241 | 0.8479 | 1.1925 |
| 4090 | 731 | laptop | 640 | 16000 | 5.006 | 312.9 | 2040 | 26.454 | 0.8770 | 0.6678 |
| 4090 | 731 | quality | 960 | 41400 | 29.154 | 704.2 | 5360 | 28.482 | 0.9188 | 0.4957 |
| 4090 | 731 | turbo | 960 | 41400 | 14.271 | 344.7 | 3917 | 28.310 | 0.9007 | 0.6977 |
| 4090 | 779 | laptop | 640 | 16000 | 4.898 | 306.1 | 2068 | 26.324 | 0.8156 | 0.7691 |
| 4090 | 779 | quality | 960 | 41400 | 29.398 | 710.1 | 5387 | 28.360 | 0.8754 | 0.6235 |
| 4090 | 779 | turbo | 960 | 41400 | 13.979 | 337.7 | 3939 | 28.066 | 0.8492 | 0.8683 |

## Reproduce without a dataset

Use a [development install](deployment.md) and run these commands at the repository root. The example targets Ada on Linux. Adjust the target and compiler if needed. `overflow_scene.py` imports the installed package.

```bash
python -m instantdrive build --arch 8.9
python tests/overflow_scene.py
WORK=$(mktemp -d)
nvcc -std=c++17 -O2 -arch=sm_89 -I instantdrive/csrc tests/contributor_state.cu -o "$WORK/id_contributor_test"
"$WORK/id_contributor_test"
python tools/check_contributor.py
```

The [CUDA test](../tests/contributor_state.cu) exercises 589,824 legacy round trips, 15 boundary values and 60 layouts, including batches of one and two views, heights 443, 540 and 640, padding and stale high words. We compiled and ran it on Linux with an RTX 4090 and Windows with an RTX 4060 Laptop. Each completed with zero errors and passed all 68 tests with CUDA integration enabled. On Linux, NVIDIA Compute Sanitizer reported zero errors for unit `memcheck`, `initcheck` and `synccheck` plus a separate `memcheck` of the synthetic update. The last Python command validates the published records offline.

When reporting a future failure, include version, GPU, profile, width, seed, scene label and a redacted log excerpt. Keep data and weights private.
