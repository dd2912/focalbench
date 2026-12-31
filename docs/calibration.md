# Models and diagnostics

## Coordinate conventions

FocalBench uses the stored image orientation, with pixel (0, 0) at the top left, positive u to the right and positive v down. The camera looks along +Z, with +X right and +Y down. The lens matrix is

```text
K = [fx  0 cx]
    [ 0 fy cy]
    [ 0  0  1]
```

All four entries are in pixels. Skew stays zero. The board frame starts at its outer top-left corner with X right, Y down and Z into the printed sheet. For a board with C columns of squares, corner ID i has coordinates in millimetres

```text
X = (1 + i % (C - 1)) * square_mm
Y = (1 + i // (C - 1)) * square_mm
Z = 0  (flat target)
```

ChArUco corner IDs differ from the marker IDs inside the squares. A plain checkerboard has no absolute orientation tag. Its frame follows the detector ordering and may flip between views. Use ChArUco if the physical origin must remain identifiable. For older even-row ChArUco targets with a white top-left square, enable **Legacy even-row layout** or pass `--legacy`. The default pattern starts with black. See [OpenCV’s ChArUco detection guide](https://docs.opencv.org/4.x/df/d4a/tutorial_charuco_detection.html).

Each pose maps board coordinates into camera coordinates. Translation uses the same scale as the supplied square size. If you print at half scale and enter the nominal size, the translation estimates double.

```python
import cv2 as cv
import numpy as np


def camera_center_in_board_mm(view):
    R = cv.Rodrigues(np.array(view["rvec_rad"]))[0]
    t = np.array(view["tvec_mm"])
    return -R.T @ t
```

The 3D pane uses orthographic rendering. The triangles show viewing direction and the dashed lines connect the selected camera to the target's four corners. The frustum outlines are orientation guides. The camera centers and target positions are metric.

## Lens choice

| Model | Coefficient order | Projection |
| --- | --- | --- |
| Pinhole | k1, k2, p1, p2, k3 | Polynomial radial terms with two tangential terms |
| Rational | k1, k2, p1, p2, k3, k4, k5, k6 | Adds a radial denominator to the pinhole model |
| Fisheye | k1, k2, k3, k4 | Polynomial in ray angle around an equidistant projection |
| Spline | k1, k2, p1, p2, k3 and a 2D control grid | Adds smooth pixel displacements after pinhole projection |
| Stereographic | k1, k2, p1, p2, k3 and a 2D control grid | Uses a stereographic plane before global distortion and local pixel displacements |

The first two models follow [OpenCV projectPoints](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html). Fisheye uses the [OpenCV fisheye model](https://docs.opencv.org/4.x/db/d58/group__calib3d__fisheye.html) for projection. These three models and the pinhole spline require positive camera Z. The stereographic model retains oriented directions across the horizon. The rectified view keeps K and the original output size, so some scene content can be cropped and some edge pixels may have no source.

For fisheye inversion, FocalBench solves `r = θ (1 + k1 θ² + k2 θ⁴ + k3 θ⁶ + k4 θ⁸)` for the incident angle `0 ≤ θ < π/2`. The measured radius `r` in focal-length units can exceed π/2. Roots of the derivative in θ² bound the increasing branch from the optical axis. Bisection recovers the angle only if the radius is reachable and unambiguous in the forward hemisphere. Every inverse is checked by projecting back to the sensor within 0.0001 px.

Start with a simple lens model. Fixing a distortion term sets it to zero. Fixing cx or cy uses (width − 1)/2 or (height − 1)/2. The solver always estimates fx and fy separately. For example, `--fix k3 --fix p1 --fix p2` estimates two radial terms and no tangential distortion in the pinhole model. Rational models can give large, mutually cancelling coefficients when edge data is scarce. Compare on held-out photos before choosing a more complex model.

Both spline models fit the global lens first, then jointly refine the lens, grid, poses and any enabled bow terms. For a camera-frame point `(X,Y,Z)`, the pinhole spline (`--model spline`) starts with `(X,Y)/Z`. The stereographic spline (`--model stereographic`) starts with

```text
q = 2 (X,Y) / (sqrt(X² + Y² + Z²) + Z)
|q| = 2 tan(θ/2)
```

Apply the usual Brown radial and tangential terms on that plane, then scale by the focal lengths, add the principal point and apply the grid. To recover a stereographic ray, invert the grid and global distortion, then normalize `(qx, qy, 1 − |q|²/4)` to unit length. A radius of 2 is the horizon. Larger radii have negative camera Z. Fitting uses a homography from board coordinates to oriented rays, resolves the sign with the observed bearings and refines the pose in pixels. Initialization tries five focal estimates. A projection onto a plane at Z = 1 still requires a forward ray. NPZ maps always start from a rectilinear output ray through K.

Inversion checks require agreement with the original pixel to 0.0001 px. A failed or ambiguous inverse can reject an entire candidate. A masked stability cell has no comparable shift. The stability calculation never uses a zero error in its place. Sampling cannot establish invertibility everywhere between samples.

The correction is a uniform tensor-product cubic B-spline with two sensor-pixel offsets per control point. Set the long-side interval count with `--spline-cells` (2–12, default 6). The other count follows the aspect ratio with a minimum of two. The control array has three extra rows and columns for cubic support. In each axis use `(pixel + 0.5) * intervals / size`, clamped to the interval range. Each evaluation blends 4 × 4 controls. `--smoothing` scales the squared second differences and a small ridge that limits affine drift.

Use `focalbench-camera-v2` JSON or NPZ remap tables for spline fits. Exporting just the Brown parameters would lose the correction. The spline warp must keep a positive Jacobian determinant at the sampled grid points. Validate between observations and near the edges before relying on it.

## What the fit measures

OpenCV supplies a planar intrinsic estimate, conventional pose initialization and projection Jacobians. FocalBench jointly adjusts one set of intrinsics and six pose parameters per view. Each damped least-squares step eliminates the local variables using a Schur complement. The dense solve grows with the free lens parameters, spline controls and any shared bow. The Huber loss acts on each two-dimensional residual after optional relative weighting. Its default threshold is 1 px. Choose `--huber-px 0` for squared loss.

The optional `--sensor-prior` in manual modes adds three squared residuals. A 0.01 change in log(fx/fy), or a principal point offset of 3% of the corresponding image dimension, each costs as much as a 0.5 px miss in unweighted least squares. All free parameters can still move. Precision tries this preference on low-order models when detections cover less than a quarter of the sensor. It can bias estimates for cropped sensors, shifted lenses, non-square pixels or unequal resizing. Inspect the selected settings and check fresh views.

`--iterations` accepts any positive integer. The desktop control supports up to 2,147,483,647. The default is 60 trials per fit. Rejected trials increase damping. The solver stops early if the accepted loss decreases by less than `1e-10 * max(1, previous_loss)` or damping exceeds its limit. Convergence shows accepted updates. Raising the ceiling after convergence gives the same solution.

### Board shape

Let `u = 2X / board_width − 1` and `v = 2Y / board_height − 1`. The board-frame height in millimetres uses the following basis, in JSON coefficient order.

```text
Z = center × (1 − (u² + v²)/2)
  + axis_difference × (v² − u²)/2 + twist × u v
  + horizontal_cubic × u³ + vertical_cubic × v³
```

| `--deformation` | Terms | What carries over to validation on the same print |
| --- | --- | --- |
| `flat` | None | A plane |
| `shared` | One common center bow | One common bow |
| `quadratic` | First three, shared by all views | The complete fixed shape |
| `per_view` | One center bow per photo | A plane |
| `flexible` | All five per photo | A plane |

Positive Z goes into the paper. Center measures height relative to the mean of the four outer vertices. Axis difference measures horizontal minus vertical midline bow. Twist raises opposite corners together. Odd cubic terms allow changing, S-shaped curl. A zero-centered prior adds `(0.2 × term_mm / bow_sigma_mm)²` to the loss for each fitted term. The default scale is 0.5 mm. Constant and linear displacements would largely repeat the pose parameters. The 3D pane shows the nominal plane. **Target bow** shows the estimated shape.

An unmarked square checkerboard can swap axes. Use a scalar shared bow in that case. Precision never selects a shape independently for each photo. Per-view shapes can absorb lens or motion errors. Always check on new photos. A different board supplied via `--board-project` and all measured-span checks assume a separate flat target.

### Residuals and confidence

The residual is measured minus projected. All reported RMS values include large errors even when the Huber loss downweights them. Global RMS is the square root of the sum of squared residual lengths divided by the number of corners. A frame with more detections contributes more weight. These values describe corner agreement in pixels.

- **Errors** shows per-view RMS, a dashed global RMS line and signed residuals. Orange marks the selected view. Click a bar to inspect it.
- **Residual field** draws measured-minus-predicted offsets at detected corners, with a magnified scale. Area averages first combine corners within a similar-pose group, then give each group one vote. The plot requires three groups per cell. Repeating a single pose cannot demonstrate a persistent spatial pattern.
- **Coverage** counts detections in a 12 × 8 image grid. The percentage counts cells with at least one detection. Also check the 3D view for varied board normals.
- **Correlation** displays the signed correlations of free intrinsic parameters. Values near either extreme indicate strong coupling.
- **Uncertainty** in the desktop workspace samples a uniform 12 × 8 grid of sensor pixels. It inverts each valid pixel to a camera ray and holds that ray fixed while propagating intrinsic covariance through the projection Jacobian. Ellipses show magnified one-standard-deviation axes. Orange marks dependence on spline coefficients with no direct training observations. Hover for values in pixels. The Python method `Calibration.projection_grid()` retains its ideal pinhole grid. Use `focalbench.quality.projection_samples(fit)` for a sensor grid.
- **Convergence** plots the objective after each accepted solver step on a logarithmic scale. Step 0 is the initialization.
- **Parameters** lists estimates and standard errors. Fixed terms have no estimated uncertainty.
- Target bow and spline displacement plots appear for fits that use them. Interpret the plotted corrections alongside the independent error and [stability maps](quality.md).

Covariance uses the inverse of the undamped, pose-marginalized normal matrix scaled by the final loss divided by the residual degrees of freedom. This local approximation assumes independent localization noise after weighting. Robust losses and regularization affect its scale. The intrinsic block marginalizes any fitted grid and bow. The uncertainty plot includes grid correlations. Unmodeled print errors, flex, rolling shutter, focus changes and systematic lens errors can still dominate. Poorly conditioned fits trigger warnings or omit covariance.

## Check on other photos

Reserve sharp images at new angles, including near the edges. Use the same camera settings and pixel dimensions. Validation keeps K, distortion and spline fixed and estimates a board pose per validation photo. The separate-corner score uses alternating grid intersections to estimate a pose, predicts the other half of the corners and swaps halves. Each side needs at least four non-collinear anchors. The report lists skipped images and their reasons. Identical detected coordinates are skipped, even under different filenames. Similar poses count together in the independence check. Keep the datasets separate because a transformed copy can escape detection.

Small or distant planar targets can admit two plausible tilts. Pose refinement halves an unsuccessful step up to ten times. With four anchors, a target spanning less than 15% of the respective focal length on both axes, or a failed or shortened step, the solver also tries both [IPPE solutions](https://github.com/tobycollins/IPPE) from [OpenCV](https://docs.opencv.org/4.x/d5/d1f/calib3d_solvePnP.html). The virtual camera looks along the mean observed ray so a small target can cross the original camera's horizon. After rotation back into the physical camera frame, each candidate is refined against the original pixels with the fixed lens and any known target deformation. Only the **pose anchors** choose between candidates. Similar pixel errors can still correspond to different 3D orientations.

For a reproducible example in a POSIX shell, split the generated sample by filename.

```sh
focalbench demo demo-images
focalbench calibrate demo-images/frame_0*.jpg -o train.json
focalbench validate train.json demo-images/frame_1*.jpg -o check.json
```

The first command expects a new or empty folder. The next two fit nine images and check three. Compare different models on the same held-out photos and inspect the worst views. If performance depends strongly on an individual frame, gather more varied observations.

## Reproduce a real-image check

The [OpenCV ChArUco tutorial](https://docs.opencv.org/4.x/da/d13/tutorial_aruco_calibration.html) identifies a four-photo example. Download the public JPEGs from [OpenCV's example data](https://github.com/opencv/opencv_contrib/tree/4.6.0/modules/aruco/tutorials/aruco_calibration/images) into a separate directory. No external photos are bundled or needed by the automated tests.

```sh
mkdir -p captures/opencv
curl -fsSL 'https://raw.githubusercontent.com/opencv/opencv_contrib/4.6.0/modules/aruco/tutorials/aruco_calibration/images/img_0[0-3].jpg' \
  -o 'captures/opencv/img_0#1.jpg'
focalbench calibrate captures/opencv --columns 5 --rows 7 --square-mm 40 \
  --marker-mm 20 --dictionary 6X6_250 --huber-px 0 -o opencv-example.json
```

OpenCV 4.10 and 4.14 detected 96 corners across the four images and yielded about 0.188 px RMS in local tests. Treat this as a compatibility check. The four photos have limited coverage and board-tilt diversity.
