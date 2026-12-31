# Where to take the FocalBench desktop app

The most useful next release would help an operator answer three questions in order.

1. **Which photo should I take next?** Show where the camera needs evidence and which board pose can supply it.
2. **Did the last change help?** Keep the previous result and check the same points under both calibrations.
3. **Can I use this camera for my measurement?** Show the result in the user's working area, with separate evidence for pixel error, ray stability and physical accuracy.

FocalBench already offers grouped model selection, splines, print bending, linked 3D poses, a live guide, uncertainty maps and external validation. The [Precision study](precision.md) gives a reason to focus on decisions. Precision improved 16 of 18 development sets against Automatic, yet only three of five additional cameras improved. All 45 main Precision fits still raised at least one review flag. A user needs to see which checks matter on their camera.

## What the tools suggest

These are design references and proposed experiments. The published feature lists do not establish an accuracy ranking. The links cover the closest comparisons. The other named tools are grouped by the use cases in the original shortlist.

| Reference | Idea to adapt | FocalBench application |
| --- | --- | --- |
| [mrcal](https://mrcal.secretsauce.net/tour-cross-validation.html) and [Calib.io](https://calib.io/products/calib) | Show projection differences and uncertainty across the sensor. | The new **Compare runs** tab links an aligned ray map to matched check photos. Next, compare independent capture sessions and highlight repeatable spatial patterns. |
| [MathWorks Camera Calibrator](https://uk.mathworks.com/help/vision/ug/using-the-single-camera-calibrator-app.html) | Link error bars, previews and 3D pose selection. Inspect corrected lines visually. | FocalBench already links the charts. **Split view** now provides a movable before/after boundary. Add straight-line probes and warn when removing an image would leave a region unobserved. |
| [BoofCV](https://boofcv.org/index.php?title=Tutorial_Camera_Calibration), [OpenCV](https://docs.opencv.org/3.4.20/d7/d21/tutorial_interactive_calibration.html), ROS Camera Calibration and [camcalib](https://www.camcalib.io/) | Guide acquisition, qualify exposures and track pose variety. | The optional burst selector now tests a focus cue. Next, visualize tilt about both axes and the range of observed board sizes. Show the improvement after each accepted capture. |
| [TIER IV](https://github.com/tier4/CalibrationTools/blob/tier4/universe/docs/tutorials/intrinsic_camera_calibrator.md) and [MetriCal](https://docs.tangramvision.com/metrical/18.0/results/report/) | Separate evaluation from calibration and explain filtering. | Keep development photos separate from a final test set. Link every skipped view to its reason, original image and coverage impact. |
| [Schöps et al.](https://arxiv.org/abs/1912.02908) and [Calibmar](https://github.com/MDSKiel/calibmar) | Investigate remaining geometric bias and optics that require specialized models. | Collect rigid targets at several depths. Check whether the same sensor positions show depth-dependent bias before adding noncentral or refractive models. |
| HALCON, VisionPro, Aurora Vision, Metashape, PhotoModeler and 3DEqualizer | Start from the task the operator needs to verify. | Offer separate workflows for a measured plane, pose tracking and lens correction. Each should have its own test, image overlay and export. |
| [Kalibr](https://github.com/ethz-asl/kalibr/wiki/Camera-IMU-calibration), Basalt, MultiCal, Caliscope and CALICO | Give rigs an explicit representation of spatial relationships, time and shared observations. | Start with synchronized stereo. Display overlap, pose constraints, epipolar error and measured depth error before tackling arbitrary camera networks or inertial sensors. |
| COLMAP and GeoCalib | Explore calibration from a scene without a printed target. | Offer a separate initialization experiment. Compare resulting rays against a target-based fit on the same locked camera. |
| [eKalibr](https://github.com/CloudEngineHub/eKalibr/blob/master/docs/details/news.md) and [EF-Calib](https://github.com/ShaoanWang/EF-Calib) | Preserve event timestamps and model motion through time. | Start with a synchronized event/frame viewer, selectable time windows and target tracks. Require known timing-offset recovery before enabling a joint solve. |

## What we measured

[Try the new controls](quality.md#compare-two-runs) in FocalBench 1.0.0. The solver and automatic model selection rules are unchanged.

**Real images.** On the [Bouguet split](quality.md#reproduce-the-bouguet-check), the comparison reproduced both standalone validation scores on identical original corners. Of 20 training images, 19 were usable. Four of five check images supplied 624 corners. Image23 lacked a complete checkerboard. The modes below already existed. This checks the comparison and illustrates a choice between them.

| Mode | Fit RMS (px) | New photo RMS (px) | New photo P95 (px) | Separate-corner RMS (px) | Separate-corner P95 (px) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Automatic | 0.2339 | 0.2449 | 0.4691 | 0.2817 | 0.5623 |
| Precision | 0.2240 | 0.2369 | 0.4518 | 0.2745 | 0.5485 |

Precision had lower error here. Its separate-corner P95 still exceeded the default 0.5 px limit. This is the kind of distinction the GUI should keep visible.

**Simulated capture.** Run `python scripts/check_burst.py` from the repository root after the [source installation](../README.md#run-the-sample). The script uses temporary images. It compares the last of three qualifying frames with the strongest corner edges among those same three. Each of the 12 poses has a different ordering of blur strengths so each strength comes last four times. The check photos are the same eight new demo views. The pinhole lens fixes k3 at zero.

| Simulated condition | Fit RMS, last → strongest (px) | Held-out RMS, last → strongest (px) | Known-ray RMS, last → strongest (px) |
| --- | ---: | ---: | ---: |
| Gaussian blur, σ = 0, 1, 2 px | 0.04638 → 0.04568 | 0.10920 → 0.10999 | 0.14792 → 0.12434 |
| Horizontal box blur, widths 1, 4, 7 px | 0.04254 → 0.04568 | 0.10936 → 0.10999 | 0.12305 → 0.12434 |
| Gaussian blur plus seeded noise, σ = 6 levels | 0.06783 → 0.05789 | 0.10849 → 0.10972 | 0.09699 → 0.11357 |

OpenCV 4.14 and NumPy 2.5.5 produced these results. The known-ray check compares the 40 × 30 benchmark directions with the simulated camera after one rotation. The experiment uses a fixed pose sequence. It does not test live replanning or real autofocus. **Keep the sharpness option off by default.** It increased held-out RMS slightly in all three cases. The known-ray results were mixed.

## Proposed release order

### 1. Measure what each capture adds

Show one action above the live preview, such as **Tilt the top edge away**. Beside it, show a map of the working area, a small plot of horizontal and vertical tilt, and a trace of stability after each saved pose. Use the actual pose from the preview fit. Leave the plot empty while that fit is unreliable.

- Record the planned crossing, predicted change in uncertainty and measured coverage gain. After replanning, show which gaps closed and where uncertainty increased.
- Compare the current guide, a coverage-only guide and a pose-diversity strategy using identical initial views and capture budgets. Repeat at 640 × 360 and a higher resolution. Record rejected frames, failed inversions, corner ray RMS and paired external RMS and P95.
- Distinguish **Target reached**, **Progress stalled** and **More evidence needed**. A coverage goal can pause collection. Reserve accuracy claims for independent checks at the chosen tolerance.

### 2. Find inconsistent sessions before fitting one camera

Add a filmstrip of capture time or file order, edge strength, target scale and recorded focus or zoom settings when available. Let the operator drag across a suspected transition to compare the groups on the same check photos. A blurry frame alone cannot establish that intrinsics changed.

Test fixed-focus controls, repeated poses, varying illumination, true focus changes and synthetic focal-length steps. Report false alarms and missed changes by camera. Keep the original selection and require enough pose variety on both sides before reporting a shift.

### 3. Explain spatial errors and test the measurement

Offer linked maps in sensor coordinates and target coordinates. A pattern that repeats at a sensor location suggests investigating the lens. A pattern that follows a target ID suggests checking the print or detection. Compare on a second rigid print to investigate the cause. Show the number of distinct poses behind every cell.

For metrology, extend **Check distance** to multiple independently measured spans across the frame and at multiple depths. Plot signed bias and worst absolute error in millimetres with reference uncertainty. Test 3D reconstruction against independent landmarks before making 3D accuracy claims. A single pixel-to-millimetre conversion across the image would hide depth and orientation effects.

### 4. Expand to rigs after the single-camera checks hold up

Start with two cameras and a shared target. Calibrate each lens, inspect synchronized pairs, estimate the relative pose and show rectified scanlines. Test vertical disparity, baseline repeatability and independently measured depth at near and far distances. Add timing, inertial and event workflows only when their recordings and evaluation targets are available.
