# How competitive is Precision?

**Precision reduced held-out reprojection RMS on 16 of 18 public camera sets** compared with Automatic at `e3abc32`. One tied and one regressed by 0.0021 px. The median reduction across paired sets was 15.67%. This is a development comparison. On [five additional cameras](#fresh-video-check), the median reduction was 0.75% and two results got worse.

The biggest gains came from difficult wide-angle lenses. On the original seven sets the median RMS changed from 0.2563 to 0.2310 px. Every one of the 45 Precision fits in the main table still raised a review flag at the default 0.5 px limit. Sparse coverage, disagreement between fits or weak pose diversity can leave a seemingly good result provisional. Read the [error guide](quality.md#read-the-errors) before using a result.

[Pixel errors](#held-out-photos) · [Stricter splits](#similar-poses) · [Fresh videos](#fresh-video-check) · [Second print](#a-second-printed-target) · [Simulation](#known-geometry) · [Capture guide](#capture-guide-check) · [Robot data](#real-robot-check) · [Reproduce](#reproduce-the-comparisons)

## Which research informed the design?

- [Schöps et al.](https://arxiv.org/abs/1912.02908) studied generic lens models and accurate feature localization. [mrcal's lens models](https://mrcal.secretsauce.net/docs-3.0/lensmodels.html) and [calibration guide](https://mrcal.secretsauce.net/docs-3.0/how-to-calibrate.html) give practical examples of stereographic splines and estimating target warp. FocalBench compares two spline projections with simpler models and can refine ChArUco intersections by local intensity symmetry. A dense model needs data across the sensor.
- [Hagemann, Knorr and Stiller](https://arxiv.org/abs/2110.07322) studied changing target deformation. Precision asks a narrower question. Does **one fixed** quadratic shape predict held-out photos better than the same lens with a flat print? It fits center bow, an axis difference and twist, with a symmetric alternative for ambiguous square checkerboards. A separate diagnostic permits per-photo bending and S-shaped curl to flag possible flex. It cannot identify the cause from pixels alone.
- [Hagemann et al. on bias and uncertainty](https://arxiv.org/abs/2107.13484), [mrcal's cross-validation example](https://mrcal.secretsauce.net/docs-3.0/tour-cross-validation.html) and [Hu's 2026 preprint](https://arxiv.org/abs/2609.10082) motivate checking stability, screening training views and testing model choice on unseen data. We keep the folds together by pose, check different corners within each test photo, map weak areas and report rejected fits.
- [Ruppel et al.](https://arxiv.org/abs/2608.05066) discuss the limits of image error for 3D work. We check simulated rays and triangulation, then use independent encoder measurements and camera-pose references on real images. [RayCal](https://arxiv.org/abs/2612.16551) studies a different problem, estimating rays from ordinary videos without a printed board. The results below concern fixed-intrinsics cameras and planar calibration targets.

These are independent implementations and experiments. The comparisons do not reproduce the papers' leaderboards. The 2026 papers linked above are preprints. [Model details](calibration.md) and [selection rules](quality.md#what-precision-adds) give the assumptions and failure checks.

## Held-out photos

Each cell is a **pooled two-dimensional RMS in pixels** across the same held-out observations for that row. Lower is better. Columns with a dash lack a complete result. The 305 test photos supplied 43,131 corners. Each camera counts once in the paired summary, regardless of its number of corners.

| Camera | Photos | Automatic before | OpenCV 5 | OpenCV fisheye | mrcal OpenCV8 | mrcal spline | Precision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Bouguet | 23 | 0.2379 | 0.2380 | 0.2381 | 0.2355 | 0.2382 | 0.2310 |
| OpenCalib | 22 | 0.2673 | 0.2657 | 0.2666 | 0.2390 | 0.2248 | 0.2083 |
| OpenCV left | 11 | 0.2621 | 0.2621 | — | 0.2572 | 0.2778 | 0.2610 |
| OpenCV right | 11 | 0.2563 | 0.2572 | — | 0.2534 | 0.3229 | 0.2584 |
| ROS left | 12 | 0.2090 | 0.2900 | — | 0.2608 | 0.4517 | 0.1843 |
| ROS right | 12 | 0.1886 | 0.1861 | — | 0.1652 | 0.7742 | 0.1676 |
| Samyang | 84 | 0.5314 | 65.5351 | 0.5312 | 1.5208 | 0.5220 | 0.4959 |
| OV 130108MP | 15 | 12.6797 | 11.8169 | — | 2.8662 | 0.5862 | 0.4536 |
| OV 2012-A0 | 13 | 6.0148 | 1.4418 | 0.6252 | 0.4889 | 0.3837 | 0.4655 |
| OV 3136-H0 | 9 | 0.9456 | 0.9098 | 0.8977 | 0.9389 | 0.9516 | 0.9456 |
| OV 5501-C4 | 4 | 6.9342 | 31.6708 | 0.4725 | 0.4424 | 0.3182 | 0.3808 |
| OpenCV fisheye left | 34 | 0.2689 | 0.6638 | 0.2689 | 0.2530 | 0.2580 | 0.2212 |
| OpenCV fisheye right | 34 | 0.2857 | 0.7006 | 0.2857 | 0.2512 | 0.2756 | 0.2469 |
| OC Fisheye1 | 5 | 8.9644 | 11.7085 | — | 0.7203 | 0.6622 | 0.6052 |
| OC Fisheye2 | 5 | 2.3776 | 2.1644 | — | 0.4858 | 0.5372 | 0.4918 |
| OC Fisheye190deg | 3 | 2.1894 | 3.7329 | — | 0.6429 | 0.6534 | 0.6463 |
| OC GOPR | 4 | 1.1649 | 8.3035 | 1.1194 | 1.3131 | 3.3765 | 1.0192 |
| OC Ladybug | 4 | 1.3234 | 1.0827 | 0.7388 | 0.7860 | 1.9797 | 0.7562 |

Precision had lower RMS on 12/18 sets against mrcal OpenCV8 and 16/18 against the mrcal spline. It beat **both** on 10/18. The paired median reductions against each configuration were 4.29% and 8.53%. Against OpenCV's five-coefficient fit it improved 16/18, and against OpenCV fisheye it improved 8/10 completed sets. Fisheye failed conditioning on 130108MP and the three OC Fisheye sets. On the OpenCV and ROS stereo pairs, our pose scorer rejected ambiguous fisheye inverses. Failed scores are excluded, never counted as wins.

Compared with Automatic, 16/18 improved on each of the separate-corner RMS and P95 metrics. The paired median reductions were 14.15% and 19.45%. On OpenCV right P95 rose from 0.5188 to 0.5295 px. On 3136-H0 both methods retained 0.9456 px RMS, and several references did better. Small differences may be within measurement noise. These sets include related left/right cameras, and the development process used their results. They cannot establish superiority on an arbitrary new camera.

### What changes if I switch modes today?

We also reran **current Automatic** on all 18 sets, the nine stricter splits and the five additional videos. Precision still improved 16 of 18 sets, with the same 15.67% median reduction. Only one of the 18 Automatic scores changed at the precision shown. On 2012-A0 the old solver fell back to pinhole (6.0148 px). Current Automatic chose fisheye (0.6289 px) and Precision chose a stereographic spline (0.4655 px). Most of that improvement is available in either mode.

On the nine stricter splits, current Automatic changed from 5.6555 to 4.3828 px on 2012-A0 and from 1.3654 to 1.3675 px on 3136-H0. Precision still improved eight sets. On the five additional checkerboard videos the Automatic RMS values were unchanged to four decimal places.

### How the scores were obtained

1. Keep camera coordinates, resolution, corner IDs and board layout fixed across methods. Repeat detections with the checkpoint detector for the baseline. The comparison script verifies input digests, test membership and counts. Nominal board pitches in image-only comparisons give scale to regularization. They provide no physical ground truth.
2. Preserve the published train/test splits for the four OV and five OC sets from [BabelCalib](https://ylochman.github.io/babelcalib.html). For the other nine sets assign distinct pose groups round-robin to four outer folds in input order. Each image takes a single turn as test data. Select the model, screen training outliers and estimate any shared shape inside the training portion. Use seed 117, the full image and the default 0.5 px limit. No optional post-detection refinement or gradient weighting.
3. Freeze the lens and print shape. For each test photo, fit only its six pose parameters. Compute the square root of the **mean of squared 2D distances**, pooling corners before taking the root. The separate-corner measure fits pose with alternating intersections and predicts the others, then swaps halves. External tests keep every held-out corner. The paired reduction is 100 times one minus the after/before ratio for each camera, summarized by the median.
4. OpenCV 5 uses `calibrateCamera` with five distortion coefficients. OpenCV fisheye fixes skew, recomputes extrinsics and checks conditioning, with a 20-iteration limit and 1e-6 convergence threshold. Both OpenCV references and Precision use the current fixed-lens pose solver. Automatic before uses the checkpoint's own solver throughout.
5. The optional mrcal adapter fits a stereographic seed, then OpenCV8 or a cubic stereographic spline with six horizontal intervals. It uses the training seed to set the field, enables regularization and outlier rejection, and optimizes both board warp terms. Initial focal length is 0.8 times image width, or 1900 px for Samyang. Test poses use mrcal projection with SciPy Levenberg–Marquardt. Optimizer and initialization differences remain. Two fixed configurations cannot represent every possible tuning of mrcal.

### Similar poses

On the published splits, 31 of 62 held-out OV/OC photos share a pose group with training data. There were no identical detections. Groups connect overlapping corner sets with RMS displacement below 1.2% of the image diagonal, accounting for flips on complete checkerboards. The overlap affected 5/15 photos on 130108MP, 13/13 on 2012-A0, 9/9 on 3136-H0, 3/4 on 5501-C4 and 1/4 on Ladybug.

As a **separate stress test**, combine each camera's published partitions and make four new folds keeping these groups intact. On 38,446 test corners across the nine sets, Precision improved RMS on eight. It worsened 3136-H0 from 1.3654 to 1.3840 px. For 5501-C4, with just three groups left for training in each fold, RMS changed from 6.5611 to 2.5664 px. One test fold still gave 5.8359 px. This is a serious failure for a subpixel application. The two protocols answer different questions.

## Fresh video check

After developing the selection rules, we ran them unchanged on the five intrinsic videos in [Caliscope's sample project](https://mprib.github.io/caliscope/sample_project/). Take every fifteenth frame starting at zero. A complete 9 × 6 grid of inner checkerboard corners was detected in 216 of 287 sampled frames. Use four pose-grouped outer folds per camera, nominal 25 mm pitch and identical inputs across methods. This is a check on one additional setup with related cameras, using 11,664 corners.

| Video | Usable / sampled | Automatic RMS (px) | Precision RMS (px) | Automatic P95 (px) | Precision P95 (px) |
| --- | ---: | ---: | ---: | ---: | ---: |
| lab-0 | 34 / 40 | 0.2887 | 0.2902 | 0.5708 | 0.5722 |
| lab-1 | 34 / 55 | 0.3460 | 0.3234 | 0.6613 | 0.6270 |
| lab-2 | 40 / 59 | 0.4081 | 0.3890 | 0.8167 | 0.7829 |
| lab-3 | 65 / 78 | 0.2836 | 0.2869 | 0.5567 | 0.5627 |
| lab-4 | 43 / 55 | 0.3470 | 0.3444 | 0.6857 | 0.6811 |

Precision improved three cameras and regressed on lab-0 and lab-3. Against the two mrcal configurations, it had lower RMS on 3/5 for OpenCV8 and 5/5 for the spline. Its median reduction against Automatic was 0.83% for separate corners. These results support checking whether the extra computation is worth it on a given camera.

### A second printed target

Does a fit to one pattern predict the geometry of another? For each camera, fit the lens once on all usable checkerboard frames. Freeze it. In the same camera's separate extrinsic video in the Caliscope v0.8.0 archive, locate the square ArUco marker (ID 0, `DICT_4X4_50`). Use only the four outer corners to estimate the target pose. Predict three internal black and white crossings on its six-module grid. Measure the actual crossings in the original image. The homography column uses a direct four-corner planar mapping without a lens model. All errors are 2D RMS in pixels.

| Video | Decoded / sampled | Checked frames | Homography | Automatic at `e3abc32` | Automatic now | Precision now |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lab-0 | 43 / 98 | 25 | 0.4665 | 0.4208 | 0.4238 | 0.4176 |
| lab-1 | 87 / 97 | 83 | 0.4418 | 0.3621 | 0.3621 | 0.3609 |
| lab-2 | 91 / 98 | 71 | 0.4379 | 0.3322 | 0.3309 | 0.3309 |
| lab-3 | 71 / 98 | 57 | 0.5279 | 0.4303 | 0.4292 | 0.4281 |
| lab-4 | 66 / 97 | 56 | 0.3323 | 0.2546 | 0.2567 | 0.2583 |
| Pooled | 358 / 488 | 292 | 0.4431 | 0.3576 | 0.3576 | 0.3566 |

Across **876 measured crossings**, the two modes were effectively tied. Precision improved slightly on four cameras compared with the checkpoint and regressed on lab-4. Pooled P95 went from 0.6130 to 0.6066 px. The same training and test measurements were verified by digest for all three fits.

This is a **development check**. Small squares exposed unstable planar pose updates. With the same Precision lenses, checking alternate planar poses and shortening steps that increased the residual reduced pooled RMS from 0.3996 to 0.3566 px. See [pose estimation](calibration.md#check-on-other-photos) for details. A marker can occupy a small part of the field and a pose fit can absorb lens errors. The outer corners guide the search for the inner points, so the measurements are correlated. This experiment cannot establish accuracy in millimetres.

The runner samples every fifteenth frame from zero at the training resolution. It requires one decoded ID 0, subpixel outer corners, a shortest side of at least 18 px and all three crossings. It uses the homography to choose each patch, then fits a quadratic to at least 12 native intensity samples per crossing. It checks the expected quadrant contrast (at least 12 grey levels), a well-conditioned saddle and displacement within 0.45 module on both axes. The filters are common to all methods.

## Known geometry

A synthetic test separates a change in pixel fit from a better estimate of the viewing rays. The camera has known distortion. Some trials add a 0.45 px nonparametric lens ripple. The bent print has 0.5 mm center bow, 0.5 mm axis difference and 0.3 mm twist with no frame-to-frame variation. Its paired flat control shares the same visible corner IDs, poses and noise draws. Use seed 117, nominal corner noise 0.12 px and five trials. Both selectors completed all trials.

One common rotation aligns the estimated and true rays on a separate 40 × 30 grid. For each depth, reconstruct 221 noise-free landmarks seen from two known parallel positions of this camera, 100 mm apart. The table gives **median trial RMS**. The pixel column measures the aligned ray errors projected by the known lens. The millimetres are 3D Euclidean position errors at the stated depths.

| Target and lens | Method | Ray RMS (px) | 350 mm | 700 mm | 1400 mm |
| --- | --- | ---: | ---: | ---: | ---: |
| Bent, ripple | Automatic | 1.8551 | 1.8562 | 3.6530 | 7.2870 |
| Bent, ripple | Precision | 0.2119 | 0.2861 | 0.6612 | 1.3848 |
| Flat, ripple | Automatic | 0.5480 | 0.6458 | 1.4018 | 2.8654 |
| Flat, ripple | Precision | 0.2073 | 0.3058 | 0.7121 | 1.4720 |
| Bent, smooth | Automatic | 1.4687 | 1.5415 | 3.0486 | 6.0832 |
| Bent, smooth | Precision | 0.1289 | 0.1339 | 0.2622 | 0.5215 |
| Flat, smooth | Both | 0.0563 | 0.0673 | 0.1474 | 0.3038 |

The known rotation alignment and baseline isolate lens error. The print model in the simulation is among the models Precision can fit. Real-world depth, stereo extrinsics and measurement accuracy need independent checks. Run these commands after [installation](../README.md#run-the-sample).

```sh
mkdir -p results/geometry
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for ripple in 0.45 0; do
  focalbench benchmark --trials 5 --axis-difference-mm 0.5 --twist-mm 0.3 \
    --variation-mm 0 --ripple-px "$ripple" --include-selection \
    -o "results/geometry/geometry-$ripple.json"
done
```

## Capture guide check

A useful suggestion should bring a **detected grid crossing** inside the requested 10% × 10% corner box. A nearby board edge is insufficient. The [guide](quality.md#start-with-better-observations) now reserves part of the live search for orientations that align a printed edge with the frame. It evaluates each curved outline through the fitted lens, checks that the pattern fits and preserves the minimum marker pitch. If possible it leaves room for movement inside the box. A nearly front-facing pose can help when space is tight.

| Simulation | Requested boxes | Predicted at `e3abc32` | Detected at `e3abc32` | Predicted now | Detected now |
| --- | ---: | ---: | ---: | ---: | ---: |
| Development, clean | 120 | 20 | 18 | 120 | 120 |
| Development, noisy | 144 | 39 | 43 | 139 | 126 |
| New random cameras | 192 | 61 | 62 | 168 | 160 |

Each camera starts with seven synthetic views. Fit a pinhole lens with k3 fixed and try 64 poses per corner, the live guide's search budget. The full review allows 320 per corner. Render one proposed placement per box by mapping the known camera's rays onto the default ChArUco print. Run the standard detector on the blurred image and count boxes with at least one original detection. The script also checks alignment and frame quality with a repeated still image. It omits the separate print-flex check for compatibility with the checkpoint. Unavailable plans, including a failed inversion in both versions, count as misses.

The two development grids informed the sampling rules. The last run used 48 further simulated cameras with different sizes, randomized distortion, focal lengths, principal points and aspect ratios. It added 0.10 px standard deviation to training coordinates and two gray levels of sensor noise to the rendered images. The new guide reached only **2 of 24** boxes on the 640 × 360 subset. On the other seven sizes it reached **158 of 168**. Predictions and detections can differ in either direction because the estimated lens can be wrong at the edges. These are one-shot placements without operator correction. They do not measure hand-held success rates or final calibration accuracy.

After defining the paths in [Reproduce the comparisons](#reproduce-the-comparisons), run the same script against both source trees. This check needs no downloads or camera.

```sh
PYTHONPATH="$old" python scripts/check_guidance.py
PYTHONPATH="$new" python scripts/check_guidance.py
```

## Real robot check

We used the [METRIC data by Allegro, Terreran and Ghidoni](https://zenodo.org/records/7976757) (CC BY 4.0) and their [description of the setup](https://www.mdpi.com/2078-2489/14/6/314). Use the real D455 small-workcell sequences, cameras 1 and 2. Each folder contains 251 frames with robot poses. The PNGs are 1280 × 720. Both targets have 5 × 4 squares at nominal 50 mm pitch. The ChArUco target uses the legacy layout, 6X6_250 dictionary and an estimated 40 mm marker width. The archived intrinsics differ between target sessions. We analyzed them separately.

Camera 1 informed the recovery and limited-coverage changes. Camera 2 was processed after those choices were fixed. Each frame was considered once. Detection yield matters because this comparison includes only poses with usable observations.

| Camera and target | Before | After | Corners after | Pose groups |
| --- | ---: | ---: | ---: | ---: |
| 1 checkerboard | 60 / 251 | 60 / 251 | 720 | 19 |
| 2 checkerboard | 52 / 251 | 52 / 251 | 624 | 15 |
| 1 ChArUco | 0 / 251 | 38 / 251 | 431 | 18 |
| 2 ChArUco | 2 / 251 | 32 / 251 | 347 | 16 |

The checkerboard detector returned complete grids with inconsistent rows on four camera 1 photos (0155, 0158, 0182, 0184) and two camera 2 photos (0247, 0251). Retrying with a second detector corrected them. The [small-marker retry](quality.md#recovered-corners) recovered 38 and 30 additional ChArUco views. Most of the original photos still lack enough measured corners. The old detector supplied too few ChArUco views to fit a camera.

### What each number checks

- **Pixel RMS** measures predictions on held-out photos, fitting the board pose from the visible corners.
- **Motion RMS and P95** measure the 3D distance between two estimates of the board center in the robot base frame. For training views only, solve `R c + t = G a + g`. The camera estimates the center `c` in camera coordinates. The robot provides tool-to-base rotation and translation `G, g`. The unknowns are camera-to-base rotation and translation `R, t` and the fixed center `a` of the print in the tool frame. Scale is fixed. Hold these quantities constant on each test fold. A constant depth bias may be absorbed into the fitted transform.
- **Camera position and angle** compare the estimated camera-to-base transform against the dataset's separate AprilTag-based reference. Report RMS across four training registrations. The reference rotation blocks deviate slightly from orthogonality (largest singular value 1.000123 rounded up). We use the nearest proper rotation by SVD for the angular comparison and preserve the published translation. Encoder, mount, print-scale, synchronization and reference errors can affect these comparisons. This is an external cross-check with no traceable accuracy bound.

Use four grouped outer folds per sequence. For each checkerboard session the first two rows use **the same frames and assignments** with different detected corners. The following rows use the corrected observations. Recorded uses the supplied intrinsics and distortion and still estimates registration from training data. Automatic always uses the checkpoint solver.

| Camera and target | Observations and lens | Pixel RMS | Motion RMS (mm) | Motion P95 (mm) | Camera position (mm) | Angle (°) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 checkerboard | Original · Automatic | 6.3834 | 176.714 | 194.632 | 291.78 | 14.576 |
| | Corrected · Automatic | 0.1836 | 9.571 | 15.745 | 212.06 | 3.296 |
| | Corrected · Precision | 0.1709 | 7.362 | 12.171 | 93.00 | 2.173 |
| | Corrected · Recorded | 0.1977 | 6.577 | 11.812 | 98.60 | 1.866 |
| 2 checkerboard | Original · Automatic | 8.1396 | 255.825 | 247.006 | 1694.90 | 24.026 |
| | Corrected · Automatic | 0.1858 | 12.202 | 19.224 | 281.63 | 3.751 |
| | Corrected · Precision | 0.1760 | 10.572 | 17.293 | 72.75 | 2.082 |
| | Corrected · Recorded | 0.2030 | 11.227 | 17.565 | 82.70 | 1.115 |
| 1 ChArUco | Recovered set · Automatic | 0.1248 | 10.933 | 17.273 | 222.77 | 6.652 |
| | Recovered set · Precision | 0.1389 | 6.820 | 10.196 | 121.48 | 2.444 |
| | Recovered set · Recorded | 0.1458 | 5.094 | 8.311 | 89.18 | 1.606 |
| 2 ChArUco | Recovered set · Automatic | 0.1150 | 12.548 | 21.105 | 237.12 | 3.089 |
| | Recovered set · Precision | 0.1303 | 9.095 | 13.496 | 176.99 | 3.979 |
| | Recovered set · Recorded | 0.1369 | 9.486 | 15.079 | 79.62 | 1.642 |

**The detector accounts for most of the checkerboard gain.** On both ChArUco sets Precision made pixel RMS worse while improving relative motion agreement. On camera 2 it also worsened angular agreement. Recorded intrinsics often did better on physical checks. Precision's camera-position disagreement ranged from 73 to 177 mm despite motion errors under 11 mm. Check distances using [a second, measured target](quality.md#check-a-measured-distance) at the working depths. Verify absolute poses independently if you need them.

### Sensitivity to scale

In a follow-up we fitted one extra multiplier on camera-space coordinates using only training poses and robot encoders. The registration becomes `s R c + t = G a + g`. The independent camera references stay out of this fit. The primary scores above always use `s = 1`.

| Precision session | Mean multiplier | Motion RMS fixed → estimated (mm) | Camera-position RMS fixed → estimated (mm) |
| --- | ---: | ---: | ---: |
| 1 checkerboard | 0.9568 | 7.362 → 4.958 | 93.00 → 60.88 |
| 1 ChArUco | 0.9579 | 6.820 → 4.388 | 121.48 → 112.94 |
| 2 checkerboard | 0.9372 | 10.572 → 5.308 | 72.75 → 133.06 |
| 2 ChArUco | 0.9358 | 9.095 → 4.349 | 176.99 → 263.39 |

Motion agreement improved in all four sessions, yet both camera 2 position estimates **got worse**. The different multipliers across cameras also occur with the recorded intrinsics. They cannot identify the true print scale. Focal length, a limited range of poses and registration errors can trade off against this multiplier. FocalBench never applies it to the camera or target. [Measure the printed grid directly](quality.md#check-the-print-scale).

## Reproduce the comparisons

Use the [development installation](../README.md#scope-and-development) from the repository root. The study used Python 3.12, NumPy 2.5.5 and opencv-python-headless 4.14.0.94. Detector versions, video decoders and floating point libraries can change individual results. All raw inputs belong in `captures/` and all study outputs in `results/`. Both directories are ignored. The following commands assume a POSIX shell, Git, tar and curl. Choose a new output directory on each run.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
out=results/replication
mkdir -p "$out/checkpoint" "$out/before" "$out/after"
git archive e3abc32 src/focalbench | tar -x -C "$out/checkpoint"
old="$PWD/$out/checkpoint/src"
new="$PWD/src"
PYTHONPATH="$old" python -c 'import focalbench; print(focalbench.__file__)'
```

### Camera data and pixel scores

Download whichever sets you intend to evaluate. See the [first seven camera sources](quality.md#repeat-the-seven-camera-comparison) for Bouguet, OpenCalib, ROS, OpenCV and Samyang. The OpenCV fisheye pair uses the [published XML coordinates](https://github.com/opencv/opencv_extra/tree/4.x/testdata/cv/cameracalibration/fisheye/calib-3_stereo_from_JY) from the [OpenCV test](https://github.com/opencv/opencv/blob/4.x/modules/calib3d/test/test_fisheye.cpp). Both sides have 34 views of 8 × 6 inner corners at 24.4 mm pitch and resolution 1280 × 800.

```sh
data=captures/comparison
mkdir -p "$data/opencv-fisheye"
base=https://raw.githubusercontent.com/opencv/opencv_extra/4.x/testdata/cv/cameracalibration/fisheye/calib-3_stereo_from_JY
for name in object left right; do
  curl -fL -o "$data/opencv-fisheye/$name.xml" "$base/$name.xml"
done
```

The [BabelCalib archives](https://ylochman.github.io/babelcalib.html) supply Deltille `.orpc` coordinates. Use OV single-plane grids with 22 × 22 indexed intersections. Use nominal 40 mm pitch from the project page. OV's descriptor lists a different spacing, so avoid metric interpretation. OC uses the five OCamCalib fisheye sets, 30 mm nominal pitch and the fast-changing coordinate as column. The four catadioptric sets lie outside this comparison. The OV range below is the single-plane portion plus ZIP directory. The full ZIP also works at that path.

```sh
base=https://github.com/ylochman/babelcalib/releases/download/datasets
curl -fL --range 350974184-411993267 -o "$data/OV-single-plane.zip" "$base/OV.zip"
curl -fL -o "$data/OCamCalib.zip" "$base/OCamCalib.zip"
curl -fL -o "$data/lab_test_data.zip" \
  https://github.com/mprib/caliscope/releases/download/v0.8.0/lab_test_data.zip
```

The Caliscope archive SHA-256 is `01f065735918da581e7d2ecd22aeced74320dc5a03ff993e0addb3541ec989cc`. The runner extracts only the chosen intrinsic video to a temporary directory. The following example runs one pair and checks consistency. For the main comparison replace the dataset name with each of the 18 arguments below. Keep the five lab sets and the stricter grouped experiment in separate directories.

```sh
dataset=fisheye-left
PYTHONPATH="$old" python scripts/check_selection.py "$dataset" --method automatic \
  --jobs 4 -o "$out/before/$dataset.json"
PYTHONPATH="$new" python scripts/check_selection.py "$dataset" --method precision \
  --jobs 4 -o "$out/after/$dataset.json"
python scripts/compare_scores.py "$out/before" "$out/after"
```

| Group | Dataset arguments |
| --- | --- |
| Original | `bouguet` `opencalib` `opencv-left` `opencv-right` `ros-left` `ros-right` `samyang` |
| Fisheye | `fisheye-left` `fisheye-right` |
| OV | `130108MP` `2012-A0` `3136-H0` `5501-C4` |
| OC | `Fisheye1` `Fisheye2` `Fisheye190deg` `GOPR` `Ladybug` |
| Additional video check | `lab-0` `lab-1` `lab-2` `lab-3` `lab-4` |

Use `--grouped` on both OV and OC commands for the separate grouped test. For the current Automatic control, repeat the first command with `PYTHONPATH="$new"` and a separate output directory. For the OpenCV references use the current runner with `--method opencv` and `--method opencv-fisheye`. Keep one method per output directory. Failed runs have no score. By default, the comparison script rejects missing pairs, changed measurements or mismatched partitions. `--common` lists missing scores and compares only completed pairs. It checks pooled RMS and separate-corner RMS against per-image measurements.

### Repeat the second print check

Use the same `lab_test_data.zip` for both clips. The output includes every frame scored, the three errors per frame and the training and test digests. Compare matching camera IDs and check both digests before pooling the squared errors.

```sh
mkdir -p "$out/transfer/before" "$out/transfer/current" "$out/transfer/after"
for camera in 0 1 2 3 4; do
  PYTHONPATH="$old" python scripts/check_target_transfer.py "$data/lab_test_data.zip" \
    --camera "$camera" --method automatic -o "$out/transfer/before/lab-$camera.json"
  PYTHONPATH="$new" python scripts/check_target_transfer.py "$data/lab_test_data.zip" \
    --camera "$camera" --method automatic -o "$out/transfer/current/lab-$camera.json"
  PYTHONPATH="$new" python scripts/check_target_transfer.py "$data/lab_test_data.zip" \
    --camera "$camera" --method precision -o "$out/transfer/after/lab-$camera.json"
done
```

### Optional mrcal references

This isolated environment is only for the offline comparison. mrcal 2.5.2.post1 was the build tested, while the explanatory links above refer to the 3.0 documentation. The Python adapter in [reference_mrcal.py](../scripts/reference_mrcal.py) uses the installed optimizer. A compatible binary wheel or a system with the required native libraries is needed.

```sh
python -m venv "$out/mrcal-env"
py="$out/mrcal-env/bin/python"
"$py" -m pip install --no-deps mrcal==2.5.2.post1 scipy==1.18.1 numpysane==0.45 \
  gnuplotlib==0.47 shapely==2.2.0 pyyaml==6.0.5 numpy==2.5.5 \
  opencv-python-headless==4.14.0.94 packaging==26.4
for method in mrcal-opencv8 mrcal-spline; do
  mkdir -p "$out/$method"
  PYTHONPATH="$new" "$py" scripts/check_selection.py "$dataset" --method "$method" \
    -o "$out/$method/$dataset.json"
  python scripts/compare_scores.py "$out/$method/$dataset.json" "$out/after/$dataset.json"
done
```

### METRIC ranges and scoring

The [METRIC archive](https://zenodo.org/records/7976757) is about 26 GB. Fetch only the byte ranges below, about 1.22 GB total. The server must support range requests. Each fragment has a pinned SHA-256 in [prepare_metric.py](../scripts/prepare_metric.py). Local ZIP headers and entry checksums are also verified. No archive filenames are extracted to disk.

```sh
d=captures/comparison/metric
mkdir -p "$d"
url=https://zenodo.org/api/records/7976757/files/METRIC%20dataset.zip/content
curl -fL --range 25938292457-25944578403 --max-filesize 6285947 -o "$d/index.zip" "$url"
curl -fL --range 22925812296-23219265277 --max-filesize 293452982 -o "$d/checkerboard.bin" "$url"
curl -fL --range 25310750463-25607771051 --max-filesize 297020589 -o "$d/charuco.bin" "$url"
curl -fL --range 22625104722-22925812295 --max-filesize 300707574 -o "$d/checkerboard-2.bin" "$url"
curl -fL --range 24988787360-25310750462 --max-filesize 321963103 -o "$d/charuco-2.bin" "$url"
curl -fL --range 23219265278-23219266385 --max-filesize 1108 -o "$d/checkerboard-gt.bin" "$url"
curl -fL --range 25607771052-25607772134 --max-filesize 1083 -o "$d/charuco-gt.bin" "$url"
```

Run this loop with the checkpoint and source paths defined above. The optional `--reference-dir` loads the two small GT fragments after the fits. Without it only pixel errors and motion agreement are reported. The reference transforms use metres in the archive and millimetres internally. The optional `--scale-check` adds a separate sensitivity result.

```sh
for camera in 1 2; do
  dir="$out/camera$camera"
  mkdir -p "$dir"
  for kind in checkerboard charuco; do
    file="$dir/$kind"
    PYTHONPATH="$old" python scripts/prepare_metric.py "$kind" --camera "$camera" \
      -o "$file-old.json"
    retry=
    if [ "$kind" = charuco ]; then retry=--recover-markers; fi
    PYTHONPATH="$new" python scripts/prepare_metric.py "$kind" --camera "$camera" \
      $retry -o "$file.json"
    if [ "$kind" = checkerboard ]; then
      PYTHONPATH="$old" python scripts/check_robot.py "$file-old.json" --method automatic \
        --groups-from "$file.json" --reference-dir "$d" -o "$file-old-automatic.json"
    fi
    for method in automatic precision recorded; do
      src="$new"
      if [ "$method" = automatic ]; then src="$old"; fi
      PYTHONPATH="$src" python scripts/check_robot.py "$file.json" --method "$method" \
        --reference-dir "$d" --scale-check -o "$file-$method.json"
    done
  done
done
```
